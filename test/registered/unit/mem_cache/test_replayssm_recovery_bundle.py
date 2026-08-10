import pytest
import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.replayssm_recovery_bundle import (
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
