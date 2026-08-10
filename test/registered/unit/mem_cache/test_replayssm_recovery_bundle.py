import pytest
import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.replayssm_recovery_bundle import (
    ReplaySSMLogicalStatePool,
    ReplaySSMRecoveryBundlePool,
)


def _freeze_factor(allocator: ReplaySSMFactorPageAllocator, owner: str, length: int):
    page = allocator.alloc(1, owner=owner)
    assert page is not None
    return allocator.freeze(page[0], owner=owner, length=length)


def test_sibling_endpoints_share_checkpoint_and_keep_private_conv():
    factor_allocator = ReplaySSMFactorPageAllocator(size=8)
    temporal = torch.randn(2, 10, 4, 8, 8)
    conv = [torch.randn(2, 10, 12, 3)]
    pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=2,
        endpoint_capacity=8,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )

    base_temporal = temporal[:, 1].clone()
    expected_conv = []
    bundles = []
    for branch in range(8):
        active_slot = branch + 1
        temporal[:, active_slot].copy_(base_temporal)
        conv[0][:, active_slot].fill_(branch + 1)
        expected_conv.append(conv[0][:, active_slot].clone())
        bundles.append(
            pool.commit(
                source_key=("node", 19),
                active_temporal=temporal,
                active_conv=conv,
                active_slot=active_slot,
                factor_span=_freeze_factor(
                    factor_allocator, f"branch-{branch}", (branch % 15) + 1
                ),
            )
        )

    assert all(bundle is not None for bundle in bundles)
    assert pool.available_checkpoint_size() == 1
    assert pool.available_endpoint_size() == 0
    assert pool.checkpoint_ref_count(bundles[0].checkpoint) == 8
    assert {bundle.checkpoint for bundle in bundles} == {bundles[0].checkpoint}

    temporal.zero_()
    conv[0].zero_()
    pool.restore_many(
        bundles,
        active_temporal=temporal,
        active_conv=conv,
        active_slots=torch.arange(1, 9),
    )
    for branch in range(8):
        torch.testing.assert_close(temporal[:, branch + 1], base_temporal)
        torch.testing.assert_close(conv[0][:, branch + 1], expected_conv[branch])

    temporal.zero_()
    conv[0].zero_()
    for branch, bundle in enumerate(bundles):
        pool.acquire(bundle)
        pool.restore(
            bundle,
            active_temporal=temporal,
            active_conv=conv,
            active_slot=branch + 1,
        )
        torch.testing.assert_close(temporal[:, branch + 1], base_temporal)
        torch.testing.assert_close(conv[0][:, branch + 1], expected_conv[branch])
        pool.release_reader(bundle)

    for bundle in bundles:
        pool.release_cache(bundle)
    assert pool.available_checkpoint_size() == 2
    assert pool.available_endpoint_size() == 8
    assert factor_allocator.available_size() == 8


def test_evicted_bundle_remains_live_until_reader_finishes():
    factor_allocator = ReplaySSMFactorPageAllocator(size=2)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    factor = _freeze_factor(factor_allocator, "branch", 3)
    bundle = pool.commit(
        source_key=("node", 1),
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=factor,
    )
    assert bundle is not None

    pool.acquire(bundle)
    pool.release_cache(bundle)
    assert pool.ref_counts(bundle) == (0, 1)
    assert pool.available_endpoint_size() == 0
    assert factor_allocator.ref_counts(factor) == (0, 1)

    pool.restore(
        bundle,
        active_temporal=temporal,
        active_conv=conv,
        active_slot=2,
    )
    pool.release_reader(bundle)
    assert pool.available_endpoint_size() == 1
    assert pool.available_checkpoint_size() == 1
    assert factor_allocator.available_size() == 2
    assert not pool.is_live(bundle)
    with pytest.raises(ValueError, match="stale|not live"):
        pool.acquire(bundle)


def test_capacity_failure_preserves_factor_ownership():
    factor_allocator = ReplaySSMFactorPageAllocator(size=2)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    first_factor = _freeze_factor(factor_allocator, "first", 2)
    first = pool.commit(
        source_key="first",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=first_factor,
    )
    assert first is not None

    second_factor = _freeze_factor(factor_allocator, "second", 2)
    second = pool.commit(
        source_key="second",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=2,
        factor_span=second_factor,
    )
    assert second is None
    assert factor_allocator.ref_counts(second_factor) == (1, 0)

    factor_allocator.release_cache(second_factor)
    pool.release_cache(first)


def test_logical_cursor_prepares_private_state_and_survives_cache_eviction():
    factor_allocator = ReplaySSMFactorPageAllocator(size=4)
    temporal = torch.randn(1, 4, 2, 4, 4)
    conv = [torch.randn(1, 4, 6, 3)]
    factor_d = torch.randn(1, 5, 2, 16, 4)
    factor_k = torch.randn(1, 5, 1, 16, 4)
    factor_g = torch.randn(1, 5, 2, 16)
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    frozen = _freeze_factor(factor_allocator, "cached", 8)
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
    )
    assert bundle is not None
    expected_conv = conv[0][:, 1].clone()
    expected_d = factor_d[:, frozen.page_id, :, :8].clone()
    expected_k = factor_k[:, frozen.page_id, :, :8].clone()
    expected_g = factor_g[:, frozen.page_id, :, :8].clone()

    logical_pool = ReplaySSMLogicalStatePool(
        capacity=2,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
    )
    cursor = logical_pool.acquire(bundle, logical_seq_len=200)
    logical_handle = logical_pool.logical_handle(cursor)
    assert logical_pool.virtual_state_table.is_live(logical_handle)
    private_page = factor_allocator.alloc(1, owner="request")[0]
    logical_pool.prepare_many(
        cursors=[cursor], private_factor_pages=torch.tensor([private_page])
    )

    torch.testing.assert_close(logical_pool.conv[0][:, cursor.slot_id], expected_conv)
    torch.testing.assert_close(factor_d[:, private_page, :, :8], expected_d)
    torch.testing.assert_close(factor_k[:, private_page, :, :8], expected_k)
    torch.testing.assert_close(factor_g[:, private_page, :, :8], expected_g)
    assert logical_pool.pending_len(cursor) == 8
    assert logical_pool.logical_seq_len(cursor) == 200
    assert bundle_pool.ref_counts(bundle) == (1, 1)

    bundle_pool.release_cache(bundle)
    assert bundle_pool.ref_counts(bundle) == (0, 1)
    logical_pool.advance_many([cursor], 4)
    assert logical_pool.pending_len(cursor) == 12
    logical_pool.release(cursor)
    assert not logical_pool.is_live(cursor)
    assert not logical_pool.virtual_state_table.is_live(logical_handle)
    assert bundle_pool.available_endpoint_size() == 1
    factor_allocator.free([private_page])


def test_logical_cursor_generation_and_materialization_bound():
    factor_allocator = ReplaySSMFactorPageAllocator(size=2)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    factor_d = torch.randn(1, 3, 2, 16, 4)
    factor_k = torch.randn(1, 3, 1, 16, 4)
    factor_g = torch.randn(1, 3, 2, 16)
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=_freeze_factor(factor_allocator, "cached", 15),
    )
    assert bundle is not None
    logical_pool = ReplaySSMLogicalStatePool(
        capacity=1,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
    )

    first = logical_pool.acquire(bundle, logical_seq_len=100)
    with pytest.raises(ValueError, match="materialization bound"):
        logical_pool.advance_many([first], 1)
    logical_pool.release(first)
    second = logical_pool.acquire(bundle, logical_seq_len=100)
    assert second.slot_id == first.slot_id
    assert second.generation != first.generation
    with pytest.raises(ValueError, match="stale"):
        logical_pool.pending_len(first)
    logical_pool.release(second)
    bundle_pool.release_cache(bundle)


def test_logical_cursor_materializes_exact_temporal_and_conv_state():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for ReplaySSM factor materialization")
    torch.manual_seed(43)
    factor_allocator = ReplaySSMFactorPageAllocator(size=3)
    temporal = torch.randn(1, 4, 2, 8, 32, device="cuda")
    conv = [torch.randn(1, 4, 12, 3, device="cuda")]
    factor_d = torch.randn(1, 4, 2, 16, 8, device="cuda") * 0.03
    factor_k = torch.randn(1, 4, 1, 16, 32, device="cuda") * 0.03
    factor_g = torch.empty(1, 4, 2, 16, device="cuda").uniform_(-0.05, 0.0)
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    frozen = _freeze_factor(factor_allocator, "cached", 8)
    checkpoint = temporal[:, 1].clone()
    expected_conv = conv[0][:, 1].clone()
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
    )
    assert bundle is not None
    logical_pool = ReplaySSMLogicalStatePool(
        capacity=2,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
    )
    cursor = logical_pool.acquire(bundle, logical_seq_len=200)

    expected = checkpoint.clone()
    for head_v in range(expected.shape[1]):
        d = factor_d[0, frozen.page_id, head_v, :8]
        k = factor_k[0, frozen.page_id, 0, :8]
        g = factor_g[0, frozen.page_id, head_v, :8]
        weights = torch.exp(g.sum() - g.cumsum(dim=0))
        expected[0, head_v] = expected[0, head_v] * torch.exp(g.sum()) + torch.einsum(
            "tv,tk,t->vk", d, k, weights
        )

    temporal[:, 2].zero_()
    conv[0][:, 2].zero_()
    logical_pool.materialize_many(
        [cursor],
        active_temporal=temporal,
        active_conv=conv,
        active_slots=torch.tensor([2], dtype=torch.long, device="cuda"),
        dot_dtype=torch.float32,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(temporal[:, 2], expected, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(conv[0][:, 2], expected_conv)
    assert not logical_pool.is_live(cursor)
    assert bundle_pool.ref_counts(bundle) == (1, 0)
    bundle_pool.release_cache(bundle)
