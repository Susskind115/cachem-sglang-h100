from collections import defaultdict
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMPrefixRuntime
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDeferredPrefixBinding,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixStateBinding,
    ReplaySSMReplicaTier,
)
from sglang.srt.mem_cache.replayssm_recovery_bundle import (
    ReplaySSMLogicalStatePool,
    ReplaySSMRecoveryBundlePool,
)
from sglang.srt.mem_cache.replayssm_virtual_state import (
    ReplaySSMVirtualStateStore,
    extend_replayssm_virtual_state,
    split_replayssm_virtual_state,
    virtual_state_from_recovery_bundle,
)
from sglang.srt.mem_cache.unified_cache.components import mamba_component
from sglang.srt.mem_cache.unified_cache.components.mamba_component import (
    MambaComponent,
)
from sglang.srt.mem_cache.unified_cache.components.tree_component import (
    CacheTransferPhase,
    ComponentType,
    EvictLayer,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode


def _conv_recovery_pools(conv, factor_d):
    layers, pages = factor_d.shape[:2]
    conv_dim, window = conv[0].shape[2:]
    return (
        torch.randn(layers, pages, conv_dim, factor_d.shape[-2]),
        torch.randn(layers, pages, conv_dim, window),
    )


@pytest.mark.parametrize(
    "metadata_key",
    [
        mamba_component._REPLAYSSM_RECOVERY_BUNDLE_KEY,
        mamba_component._REPLAYSSM_VIRTUAL_STATE_KEY,
        mamba_component._REPLAYSSM_PREFIX_STATE_BINDING_KEY,
        mamba_component._REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY,
    ],
)
def test_hicache_does_not_backup_logical_replayssm_ids_as_physical_slots(
    metadata_key,
):
    node = UnifiedTreeNode((ComponentType.FULL, ComponentType.MAMBA))
    cd = node.component_data[ComponentType.MAMBA]
    cd.value = torch.tensor([32], dtype=torch.int64)
    cd.metadata[metadata_key] = object()
    component = object.__new__(MambaComponent)

    assert (
        component.build_hicache_transfers(node, CacheTransferPhase.BACKUP_HOST) is None
    )


def _prefix_state_binding():
    return ReplaySSMPrefixStateBinding(
        node=ReplaySSMLogicalNodeId("seed-chain", "prefix-64", 64),
        compatibility=ReplaySSMCompatibilityKey(
            model_id="qwen3.5-9b",
            model_revision="r1",
            tp_rank=0,
            tp_size=1,
            dtype="fp32",
            layer_group="all-gdn",
        ),
    )


def test_planner_seed_prepare_binds_logical_state_without_native_slot_copy():
    binding = _prefix_state_binding()
    freed = []

    class Runtime:
        @staticmethod
        def capture_seed_state(**kwargs):
            assert kwargs["token_length"] == 64
            assert kwargs["active_slot"] == 2
            return binding

        @staticmethod
        def has_state_binding(candidate):
            return candidate == binding

    req_pool = SimpleNamespace(
        replayssm_prefix_runtime=Runtime(),
        translate_mamba_indices=lambda indices: indices,
        device=torch.device("cpu"),
        free_mamba_cache=lambda req: freed.append(req.mamba_pool_idx.item()),
        release_replayssm_seed_track_slot=lambda req: setattr(
            req, "replayssm_seed_track_idx", None
        ),
    )
    component = object.__new__(MambaComponent)
    component.cache = SimpleNamespace(
        req_to_token_pool=req_pool,
        enable_mamba_extra_buffer=False,
    )
    req = SimpleNamespace(
        prefix_indices=tuple(range(32)),
        origin_input_ids=list(range(70)),
        output_ids=[],
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        mamba_logical_cursor=None,
        replayssm_seed_track_idx=torch.tensor(2),
        replayssm_seed_track_length=64,
    )
    params = InsertParams()
    args = SimpleNamespace(linear_replayssm_prefix_static_policy="planner_v2")

    with mock.patch.object(mamba_component, "get_server_args", return_value=args):
        cache_len = component.prepare_for_caching_req(req, params, 70, True)

    assert cache_len == 64
    assert params.mamba_prefix_state_binding == binding
    assert params.mamba_value.tolist() == [0]
    req.prefix_indices = tuple(range(64))
    reused = InsertParams()
    with mock.patch.object(mamba_component, "get_server_args", return_value=args):
        reused_len = component.prepare_for_caching_req(req, reused, 80, False)
    assert reused_len == 64
    assert reused.mamba_planner_managed
    assert reused.mamba_prefix_state_binding == binding
    component.cleanup_after_caching_req(
        req,
        is_finished=True,
        insert_result=InsertResult(prefix_len=64, mamba_exist=False),
        insert_params=params,
    )
    assert freed == [1]


def test_planner_capture_publishes_factor_while_radix_keeps_state_binding():
    allocator = ReplaySSMFactorPageAllocator(size=2)
    temporal = torch.zeros(1, 3, 1, 1, 1)
    conv = [torch.zeros(1, 3, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=temporal,
        active_conv=conv,
    )
    binding = _prefix_state_binding()
    runtime.capture_endpoint_state(
        node=binding.node, compatibility=binding.compatibility, active_slot=1
    )
    child = ReplaySSMLogicalNodeId("seed-chain", "prefix-80", 80)
    edge = ReplaySSMLogicalEdgeId(binding.node, child)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="seed-chain",
        compatibility=binding.compatibility,
        block=runtime.block,
        state_replicas={binding.node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )
    runtime.reconcile(layout)
    mutable = allocator.alloc(1, owner=("request", "capture"))
    assert mutable is not None
    span = allocator.freeze(mutable[0], owner=("request", "capture"), length=16)
    req_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        translate_mamba_indices=lambda indices: indices,
        device=torch.device("cpu"),
        freeze_replayssm_factor_page=lambda req, valid_length: span,
        release_replayssm_seed_track_slot=lambda req: None,
    )
    component = object.__new__(MambaComponent)
    component.cache = SimpleNamespace(
        req_to_token_pool=req_pool,
        enable_mamba_extra_buffer=False,
    )
    req = SimpleNamespace(
        origin_input_ids=list(range(80)),
        output_ids=[],
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        mamba_logical_cursor=None,
        replayssm_prefix_state_binding=binding,
        replayssm_seed_track_idx=None,
        replayssm_seed_track_length=None,
        replayssm_factor_capture_edge=edge,
        replayssm_factor_capture_length=16,
    )
    params = InsertParams()
    args = SimpleNamespace(linear_replayssm_prefix_static_policy="planner_v2")

    with mock.patch.object(mamba_component, "get_server_args", return_value=args):
        cache_len = component.prepare_for_caching_req(req, params, 80, True)

    assert cache_len == 80
    assert params.mamba_prefix_state_binding.node == edge.child
    assert runtime.has_state_binding(params.mamba_prefix_state_binding)
    assert req.replayssm_factor_capture_edge is None
    assert runtime.telemetry().factor_block_offers == 1
    assert runtime.telemetry().factor_replicas_hbm == 1


def test_factor_page_rotation_is_transactional():
    allocator = ReplaySSMFactorPageAllocator(size=2)
    owner = ("request", "rotate")
    old_page = allocator.alloc(1, owner=owner)[0]
    pool = object.__new__(HybridReqToTokenPool)
    pool.replayssm_factor_page_allocator = allocator
    pool._replayssm_factor_page_by_req = [old_page]
    pool._replayssm_factor_owner_by_req = [owner]
    pool.req_index_to_replayssm_factor_page_mapping = torch.tensor(
        [old_page], dtype=torch.int32
    )
    req = SimpleNamespace(req_pool_idx=0)

    span = pool.rotate_replayssm_factor_page(req, valid_length=16)

    assert span is not None and span.page_id == old_page
    new_page = pool._replayssm_factor_page_by_req[0]
    assert new_page != old_page
    assert pool.req_index_to_replayssm_factor_page_mapping.tolist() == [new_page]
    assert allocator.usage_counts() == {"free": 0, "mutable": 1, "frozen": 1}


def test_factor_page_rotation_keeps_old_mapping_when_replacement_is_unavailable():
    allocator = ReplaySSMFactorPageAllocator(size=1)
    owner = ("request", "no-space")
    old_page = allocator.alloc(1, owner=owner)[0]
    pool = object.__new__(HybridReqToTokenPool)
    pool.replayssm_factor_page_allocator = allocator
    pool._replayssm_factor_page_by_req = [old_page]
    pool._replayssm_factor_owner_by_req = [owner]
    pool.req_index_to_replayssm_factor_page_mapping = torch.tensor(
        [old_page], dtype=torch.int32
    )
    req = SimpleNamespace(req_pool_idx=0)

    assert pool.rotate_replayssm_factor_page(req, valid_length=16) is None
    assert pool._replayssm_factor_page_by_req == [old_page]
    assert pool.req_index_to_replayssm_factor_page_mapping.tolist() == [old_page]
    assert allocator.usage_counts() == {"free": 0, "mutable": 1, "frozen": 0}


def test_planner_seed_match_allocates_restore_slot_without_native_cow():
    binding = _prefix_state_binding()
    node = UnifiedTreeNode((ComponentType.FULL, ComponentType.MAMBA))
    cd = node.component_data[ComponentType.MAMBA]
    cd.value = torch.tensor([0], dtype=torch.int64)
    cd.metadata[mamba_component._REPLAYSSM_PREFIX_STATE_BINDING_KEY] = binding
    runtime = SimpleNamespace(has_state_binding=lambda candidate: candidate == binding)
    req_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        mamba_allocator=SimpleNamespace(alloc=lambda count: torch.tensor([3])),
    )
    component = object.__new__(MambaComponent)
    component.cache = SimpleNamespace(req_to_token_pool=req_pool)
    component.tree_core = SimpleNamespace(
        get_component_device_value=lambda node_id, component_type: cd.value,
        node_by_id=lambda node_id: node,
    )
    req = SimpleNamespace(
        mamba_pool_idx=None,
        mamba_cow_src_index=None,
        mamba_needs_clear=True,
        replayssm_prefix_state_binding=None,
    )
    result = MatchResult(
        device_indices=torch.arange(64),
        last_device_node=node.id,
        last_host_node=node.id,
        best_match_node=node.id,
    )

    actual = component.finalize_match_result_in_cache(
        MatchPrefixParams(key=None, cow_mamba=True, req=req), result
    )

    assert actual is result
    assert req.mamba_pool_idx.item() == 3
    assert req.mamba_cow_src_index is None
    assert not req.mamba_needs_clear
    assert req.replayssm_prefix_state_binding == binding


def test_deferred_prefix_match_keeps_target_while_restoring_from_source():
    source = _prefix_state_binding()
    target = ReplaySSMPrefixStateBinding(
        ReplaySSMLogicalNodeId("seed-chain", "prefix-96", 96),
        source.compatibility,
    )
    deferred = ReplaySSMDeferredPrefixBinding(target=target, source=source)
    node = UnifiedTreeNode((ComponentType.FULL, ComponentType.MAMBA))
    cd = node.component_data[ComponentType.MAMBA]
    cd.value = torch.tensor([0], dtype=torch.int64)
    cd.metadata[mamba_component._REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY] = deferred
    planner = SimpleNamespace(
        validate_deferred_prefix_binding=lambda candidate: candidate == deferred
    )
    runtime = SimpleNamespace(online_planner=planner)
    req_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        mamba_allocator=SimpleNamespace(alloc=lambda count: torch.tensor([3])),
    )
    component = object.__new__(MambaComponent)
    component.cache = SimpleNamespace(req_to_token_pool=req_pool)
    component.tree_core = SimpleNamespace(
        get_component_device_value=lambda node_id, component_type: cd.value,
        node_by_id=lambda node_id: node,
    )
    req = SimpleNamespace(
        mamba_pool_idx=None,
        mamba_needs_clear=True,
        replayssm_prefix_state_binding=None,
        replayssm_deferred_prefix_binding=None,
    )
    result = MatchResult(
        device_indices=torch.arange(96),
        last_device_node=node.id,
        last_host_node=node.id,
        best_match_node=node.id,
    )

    validator = component.create_match_validator(match_device_only=True)
    actual = component.finalize_match_result_in_cache(
        MatchPrefixParams(key=None, cow_mamba=True, req=req), result
    )

    assert validator(node)
    assert actual is result
    assert req.mamba_pool_idx.item() == 3
    assert req.replayssm_prefix_state_binding == target
    assert req.replayssm_deferred_prefix_binding == deferred


def test_planner_caches_deferred_prefix_without_a_factor_payload():
    source = _prefix_state_binding()
    target = ReplaySSMPrefixStateBinding(
        ReplaySSMLogicalNodeId("seed-chain", "prefix-96", 96),
        source.compatibility,
    )
    deferred = ReplaySSMDeferredPrefixBinding(target=target, source=source)
    planner = SimpleNamespace(
        prepare_deferred_prefix_binding=lambda **kwargs: deferred
    )
    runtime = SimpleNamespace(
        online_planner=planner,
        has_state_binding=lambda binding: binding == source,
    )
    component = object.__new__(MambaComponent)
    component.cache = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            device=torch.device("cpu"),
        ),
        enable_mamba_extra_buffer=False,
    )
    req = SimpleNamespace(
        origin_input_ids=list(range(96)),
        output_ids=[],
        extra_key=None,
        mamba_logical_cursor=None,
        replayssm_prefix_state_binding=source,
        replayssm_deferred_prefix_binding=None,
        replayssm_seed_track_idx=None,
        replayssm_seed_track_length=None,
        replayssm_factor_capture_edge=None,
        replayssm_factor_capture_length=None,
        replayssm_segmented_factor_capture_edge=None,
    )
    params = InsertParams()
    args = SimpleNamespace(
        linear_replayssm_prefix_static_policy=(
            "planner_v3_cluster_milp_authoritative"
        )
    )

    with mock.patch.object(mamba_component, "get_server_args", return_value=args):
        cache_len = component.prepare_for_caching_req(req, params, 96, True)

    assert cache_len == 96
    assert params.mamba_deferred_prefix_binding == deferred
    assert params.mamba_prefix_state_binding is None
    assert params.mamba_value.tolist() == [0]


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
    conv_inputs, base_conv = _conv_recovery_pools(conv, factor_d)
    expected_conv_inputs = conv_inputs[:, frozen.page_id, :, :8].clone()
    expected_base_conv = base_conv[:, frozen.page_id].clone()

    logical_pool = ReplaySSMLogicalStatePool(
        capacity=2,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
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
    torch.testing.assert_close(
        conv_inputs[:, private_page, :, :8], expected_conv_inputs
    )
    torch.testing.assert_close(base_conv[:, private_page], expected_base_conv)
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
    conv_inputs, base_conv = _conv_recovery_pools(conv, factor_d)
    logical_pool = ReplaySSMLogicalStatePool(
        capacity=1,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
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


def test_cache_owned_virtual_cursor_survives_parent_eviction_and_releases_refs():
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
    frozen = _freeze_factor(factor_allocator, "cached", 10)
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
        checkpoint_seq_len=64,
        logical_seq_len=74,
    )
    assert bundle is not None

    conv_inputs, base_conv = _conv_recovery_pools(conv, factor_d)
    descriptor = virtual_state_from_recovery_bundle(
        bundle, conv_window_length=conv[0].shape[-1]
    )
    prefix = split_replayssm_virtual_state(descriptor, prefix_pending_len=6).prefix
    virtual_store = ReplaySSMVirtualStateStore(
        capacity=1,
        max_factor_spans=1,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )
    handle = virtual_store.publish(prefix)
    assert handle is not None
    virtual_store.acquire(handle)

    logical_pool = ReplaySSMLogicalStatePool(
        capacity=1,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
    )
    cursor = logical_pool.acquire_virtual(
        handle,
        virtual_table=virtual_store.table,
        logical_seq_len=70,
        release_reader=virtual_store.release_reader,
    )
    with pytest.raises(ValueError, match="request-local"):
        logical_pool.logical_handle(cursor)
    assert logical_pool.state_descriptor(cursor) == prefix

    virtual_store.release_cache(handle)
    assert virtual_store.table.ref_counts(handle) == (0, 1)

    expected_conv = conv_inputs[
        :, frozen.page_id, :, prefix.pending_len - 3 : prefix.pending_len
    ]
    private_page = factor_allocator.alloc(1, owner="request")[0]
    logical_pool.prepare_many([cursor], [private_page])
    torch.testing.assert_close(logical_pool.conv[0][:, cursor.slot_id], expected_conv)
    torch.testing.assert_close(
        factor_d[:, private_page, :, : prefix.pending_len],
        factor_d[:, frozen.page_id, :, : prefix.pending_len],
    )
    logical_pool.describe_many([cursor], device="cpu")

    logical_pool.release(cursor)
    assert not virtual_store.table.is_live(handle)
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 1
    assert factor_allocator.ref_counts(frozen) == (1, 0)
    factor_allocator.free([private_page])
    bundle_pool.release_cache(bundle)


def test_cache_owned_virtual_parent_supports_sibling_readers_after_eviction():
    factor_allocator = ReplaySSMFactorPageAllocator(size=2)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    frozen = _freeze_factor(factor_allocator, "cached", 10)
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
        checkpoint_seq_len=64,
        logical_seq_len=74,
    )
    assert bundle is not None
    prefix = split_replayssm_virtual_state(
        virtual_state_from_recovery_bundle(
            bundle, conv_window_length=conv[0].shape[-1]
        ),
        prefix_pending_len=6,
    ).prefix
    store = ReplaySSMVirtualStateStore(
        capacity=1,
        max_factor_spans=1,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )
    handle = store.publish(prefix)
    assert handle is not None

    store.acquire(handle)
    store.acquire(handle)
    assert store.table.ref_counts(handle) == (1, 2)
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 4
    assert factor_allocator.ref_counts(frozen) == (2, 2)

    store.release_cache(handle)
    assert store.table.ref_counts(handle) == (0, 2)
    assert store.resolve(handle, allow_orphan=True) == prefix
    store.release_reader(handle)
    assert store.table.ref_counts(handle) == (0, 1)
    assert store.resolve(handle, allow_orphan=True) == prefix
    store.release_reader(handle)

    assert not store.table.is_live(handle)
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 1
    assert factor_allocator.ref_counts(frozen) == (1, 0)
    bundle_pool.release_cache(bundle)


def test_cache_owned_virtual_handle_generation_reuse_stress():
    factor_allocator = ReplaySSMFactorPageAllocator(size=1)
    temporal = torch.randn(1, 2, 2, 4, 4)
    conv = [torch.randn(1, 2, 6, 3)]
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    frozen = _freeze_factor(factor_allocator, "cached", 10)
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
        checkpoint_seq_len=64,
        logical_seq_len=74,
    )
    assert bundle is not None
    prefix = split_replayssm_virtual_state(
        virtual_state_from_recovery_bundle(
            bundle, conv_window_length=conv[0].shape[-1]
        ),
        prefix_pending_len=6,
    ).prefix
    store = ReplaySSMVirtualStateStore(
        capacity=1,
        max_factor_spans=1,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )

    stale_handles = []
    for _ in range(128):
        handle = store.publish(prefix)
        assert handle is not None
        stale_handles.append(handle)
        store.acquire(handle)
        store.release_cache(handle)
        store.release_reader(handle)
        assert not store.table.is_live(handle)
        assert store.table.available_size() == 1
        assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 1
        assert factor_allocator.ref_counts(frozen) == (1, 0)

    assert len({handle.generation for handle in stale_handles}) == len(stale_handles)
    for handle in stale_handles:
        with pytest.raises(ValueError, match="stale|not live"):
            store.resolve(handle, allow_orphan=True)
    bundle_pool.release_cache(bundle)


def test_virtual_state_publication_adopts_private_tail_ownership():
    factor_allocator = ReplaySSMFactorPageAllocator(size=3)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    base = _freeze_factor(factor_allocator, "base", 6)
    bundle = bundle_pool.commit(
        source_key="checkpoint",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=base,
        checkpoint_seq_len=64,
        logical_seq_len=70,
    )
    assert bundle is not None
    descriptor = split_replayssm_virtual_state(
        virtual_state_from_recovery_bundle(
            bundle, conv_window_length=conv[0].shape[-1]
        ),
        prefix_pending_len=4,
    ).prefix
    tail = factor_allocator.freeze(
        factor_allocator.alloc(1, owner="request")[0],
        owner="request",
        offset=4,
        length=2,
    )
    extended = extend_replayssm_virtual_state(descriptor, tail_span=tail)
    store = ReplaySSMVirtualStateStore(
        capacity=1,
        max_factor_spans=3,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )

    handle = store.publish(extended, adopted_spans=(tail,))

    assert handle is not None
    assert store.resolve(handle) == extended
    assert factor_allocator.ref_counts(base) == (2, 0)
    assert factor_allocator.ref_counts(tail) == (1, 0)
    store.acquire(handle)
    store.release_cache(handle)
    assert factor_allocator.ref_counts(base) == (1, 1)
    assert factor_allocator.ref_counts(tail) == (0, 1)
    store.release_reader(handle)
    assert not factor_allocator.is_live(tail)
    assert factor_allocator.ref_counts(base) == (1, 0)
    bundle_pool.release_cache(bundle)


def test_full_virtual_state_table_leaves_tail_ownership_with_caller():
    factor_allocator = ReplaySSMFactorPageAllocator(size=3)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    base = _freeze_factor(factor_allocator, "base", 6)
    bundle = bundle_pool.commit(
        source_key="checkpoint",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=base,
        checkpoint_seq_len=64,
        logical_seq_len=70,
    )
    assert bundle is not None
    descriptor = split_replayssm_virtual_state(
        virtual_state_from_recovery_bundle(
            bundle, conv_window_length=conv[0].shape[-1]
        ),
        prefix_pending_len=4,
    ).prefix
    store = ReplaySSMVirtualStateStore(
        capacity=1,
        max_factor_spans=3,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )
    occupied = store.publish(descriptor)
    assert occupied is not None
    tail = factor_allocator.freeze(
        factor_allocator.alloc(1, owner="request")[0],
        owner="request",
        offset=4,
        length=2,
    )
    extended = extend_replayssm_virtual_state(descriptor, tail_span=tail)

    assert store.publish(extended, adopted_spans=(tail,)) is None
    assert factor_allocator.ref_counts(tail) == (1, 0)
    factor_allocator.release_cache(tail)
    assert not factor_allocator.is_live(tail)
    store.release_cache(occupied)
    bundle_pool.release_cache(bundle)


def test_unified_nested_mid_edge_split_publishes_and_evicts_logical_parents():
    factor_allocator = ReplaySSMFactorPageAllocator(size=2)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    frozen = _freeze_factor(factor_allocator, "cached", 10)
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
        checkpoint_seq_len=64,
        logical_seq_len=74,
    )
    assert bundle is not None
    store = ReplaySSMVirtualStateStore(
        capacity=2,
        max_factor_spans=1,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )

    class ReqPool:
        replayssm_virtual_state_store = store

        @staticmethod
        def publish_replayssm_virtual_state(descriptor):
            return store.publish(descriptor)

        @staticmethod
        def release_replayssm_virtual_state_cache(handle):
            store.release_cache(handle)

    class EmptyLRU:
        @staticmethod
        def in_list(node):
            return False

        @staticmethod
        def remove_node(node):
            return None

        @staticmethod
        def insert_mru(node):
            return None

    component_types = (ComponentType.FULL, ComponentType.MAMBA)
    root = UnifiedTreeNode(component_types)
    parent = UnifiedTreeNode(component_types)
    child = UnifiedTreeNode(component_types)
    parent.parent = root
    parent.key = list(range(70))
    child.parent = parent
    child.key = list(range(4))
    child_cd = child.component_data[ComponentType.MAMBA]
    child_cd.value = torch.tensor([7], dtype=torch.int64)
    child_cd.metadata[mamba_component._REPLAYSSM_RECOVERY_BUNDLE_KEY] = bundle

    component = object.__new__(MambaComponent)
    component.cache = SimpleNamespace(req_to_token_pool=ReqPool())
    component.enable_replayssm_factor_prefix_cache = True
    component._evict_replayssm_factor_pages = True
    component.tree_core = SimpleNamespace(
        component_evictable_size_={ComponentType.MAMBA: 0},
        host_lru_lists={ComponentType.MAMBA: EmptyLRU()},
    )
    args = SimpleNamespace(linear_replayssm_factor_prefix_hit_mode="logical")
    with mock.patch.object(mamba_component, "get_server_args", return_value=args):
        component.redistribute_on_node_split(new_parent=parent, child=child)

    parent_cd = parent.component_data[ComponentType.MAMBA]
    handle = parent_cd.metadata[mamba_component._REPLAYSSM_VIRTUAL_STATE_KEY]
    descriptor = store.resolve(handle)
    assert descriptor.logical_seq_len == 70
    assert descriptor.pending_len == 6
    assert descriptor.factor_spans[0].page_id == frozen.page_id
    assert child_cd.metadata[mamba_component._REPLAYSSM_RECOVERY_BUNDLE_KEY] == bundle
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 2
    assert factor_allocator.ref_counts(frozen) == (2, 0)

    grandparent = UnifiedTreeNode(component_types)
    grandparent.parent = root
    grandparent.key = list(range(68))
    parent.parent = grandparent
    parent.key = [68, 69]
    with mock.patch.object(mamba_component, "get_server_args", return_value=args):
        component.redistribute_on_node_split(new_parent=grandparent, child=parent)

    grandparent_cd = grandparent.component_data[ComponentType.MAMBA]
    short_handle = grandparent_cd.metadata[mamba_component._REPLAYSSM_VIRTUAL_STATE_KEY]
    short_descriptor = store.resolve(short_handle)
    assert short_descriptor.logical_seq_len == 68
    assert short_descriptor.pending_len == 4
    assert store.resolve(handle) == descriptor
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 3
    assert factor_allocator.ref_counts(frozen) == (3, 0)

    freed, _ = component.evict_component(
        grandparent,
        defaultdict(list),
        defaultdict(list),
        target=EvictLayer.DEVICE,
    )
    assert freed == 1
    assert grandparent_cd.value is None
    assert not store.table.is_live(short_handle)
    assert store.resolve(handle) == descriptor
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 2
    assert factor_allocator.ref_counts(frozen) == (2, 0)

    freed, _ = component.evict_component(
        parent,
        defaultdict(list),
        defaultdict(list),
        target=EvictLayer.DEVICE,
    )
    assert freed == 1
    assert parent_cd.value is None
    assert not store.table.is_live(handle)
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 1
    assert factor_allocator.ref_counts(frozen) == (1, 0)
    bundle_pool.release_cache(bundle)


def test_unified_exact_endpoint_split_republishes_logical_parent():
    factor_allocator = ReplaySSMFactorPageAllocator(size=1)
    temporal = torch.randn(1, 3, 2, 4, 4)
    conv = [torch.randn(1, 3, 6, 3)]
    bundle_pool = ReplaySSMRecoveryBundlePool(
        checkpoint_capacity=1,
        endpoint_capacity=1,
        active_temporal=temporal,
        active_conv=conv,
        factor_allocator=factor_allocator,
    )
    frozen = _freeze_factor(factor_allocator, "cached", 1)
    bundle = bundle_pool.commit(
        source_key="base",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
        checkpoint_seq_len=73,
        logical_seq_len=74,
    )
    assert bundle is not None
    store = ReplaySSMVirtualStateStore(
        capacity=1,
        max_factor_spans=1,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )

    class ReqPool:
        replayssm_virtual_state_store = store

        @staticmethod
        def publish_replayssm_virtual_state(descriptor):
            return store.publish(descriptor)

    component_types = (ComponentType.FULL, ComponentType.MAMBA)
    root = UnifiedTreeNode(component_types)
    parent = UnifiedTreeNode(component_types)
    child = UnifiedTreeNode(component_types)
    parent.parent = root
    parent.key = list(range(73))
    child.parent = parent
    child.key = [73]
    child_cd = child.component_data[ComponentType.MAMBA]
    child_cd.value = torch.tensor([7], dtype=torch.int64)
    child_cd.metadata[mamba_component._REPLAYSSM_RECOVERY_BUNDLE_KEY] = bundle

    component = object.__new__(MambaComponent)
    component.cache = SimpleNamespace(req_to_token_pool=ReqPool())
    component.enable_replayssm_factor_prefix_cache = True
    args = SimpleNamespace(linear_replayssm_factor_prefix_hit_mode="logical")
    with mock.patch.object(mamba_component, "get_server_args", return_value=args):
        component.redistribute_on_node_split(new_parent=parent, child=child)

    parent_cd = parent.component_data[ComponentType.MAMBA]
    handle = parent_cd.metadata[mamba_component._REPLAYSSM_VIRTUAL_STATE_KEY]
    descriptor = store.resolve(handle)
    assert descriptor.logical_seq_len == 73
    assert descriptor.pending_len == 0
    assert descriptor.factor_spans == ()
    assert descriptor.conv_recovery.base_conv_slot == frozen.page_id
    assert descriptor.conv_recovery.base_conv_generation == frozen.generation
    assert descriptor.conv_recovery.base_tail_length == 3
    assert descriptor.conv_recovery.input_spans == ()
    assert parent_cd.value.item() == handle.object_id
    assert child_cd.metadata[mamba_component._REPLAYSSM_RECOVERY_BUNDLE_KEY] == bundle
    assert bundle_pool.checkpoint_ref_count(bundle.checkpoint) == 2
    assert factor_allocator.ref_counts(frozen) == (2, 0)

    store.release_cache(handle)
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
    conv_inputs, base_conv = _conv_recovery_pools(conv, factor_d)
    logical_pool = ReplaySSMLogicalStatePool(
        capacity=2,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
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

    private_page = factor_allocator.alloc(1, owner="request")[0]
    private_d = factor_d[:, private_page].clone()
    private_k = factor_k[:, private_page].clone()
    private_g = factor_g[:, private_page].clone()
    logical_pool.prepare_for_materialization_many([cursor], [private_page])
    torch.testing.assert_close(factor_d[:, private_page], private_d)
    torch.testing.assert_close(factor_k[:, private_page], private_k)
    torch.testing.assert_close(factor_g[:, private_page], private_g)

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
    factor_allocator.free([private_page])
    bundle_pool.release_cache(bundle)


def test_checkpoint_only_cursor_materializes_exact_temporal_and_conv_state():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for ReplaySSM factor materialization")
    torch.manual_seed(47)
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
    frozen = _freeze_factor(factor_allocator, "boundary", 1)
    expected_temporal = temporal[:, 1].clone()
    expected_conv = conv[0][:, 1].clone()
    bundle = bundle_pool.commit(
        source_key="boundary-checkpoint",
        active_temporal=temporal,
        active_conv=conv,
        active_slot=1,
        factor_span=frozen,
        checkpoint_seq_len=207,
        logical_seq_len=208,
    )
    assert bundle is not None

    conv_inputs, base_conv = _conv_recovery_pools(conv, factor_d)
    base_conv[:, frozen.page_id].copy_(expected_conv)
    descriptor = split_replayssm_virtual_state(
        virtual_state_from_recovery_bundle(
            bundle, conv_window_length=conv[0].shape[-1]
        ),
        prefix_pending_len=0,
    ).prefix
    store = ReplaySSMVirtualStateStore(
        capacity=1,
        max_factor_spans=1,
        bundle_pool=bundle_pool,
        factor_allocator=factor_allocator,
    )
    handle = store.publish(descriptor)
    assert handle is not None
    store.acquire(handle)

    logical_pool = ReplaySSMLogicalStatePool(
        capacity=1,
        cache_len=16,
        bundle_pool=bundle_pool,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
    )
    cursor = logical_pool.acquire_virtual(
        handle,
        virtual_table=store.table,
        logical_seq_len=207,
        release_reader=store.release_reader,
    )
    store.release_cache(handle)
    private_page = factor_allocator.alloc(1, owner="request")[0]
    logical_pool.prepare_many([cursor], [private_page])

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

    torch.testing.assert_close(temporal[:, 2], expected_temporal)
    torch.testing.assert_close(conv[0][:, 2], expected_conv)
    assert not logical_pool.is_live(cursor)
    assert not store.table.is_live(handle)
    assert factor_allocator.ref_counts(frozen) == (1, 0)
    factor_allocator.free([private_page])
    bundle_pool.release_cache(bundle)
