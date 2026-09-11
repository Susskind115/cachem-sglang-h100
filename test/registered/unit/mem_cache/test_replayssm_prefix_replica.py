import hashlib
from array import array
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocation import alloc_req_slots
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.replayssm_prefix_physical_budget import (
    gdn_replayssm_prefix_object_bytes,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMFactorBlockStore,
    ReplaySSMHBMRealizationAdapter,
    ReplaySSMPrefixRuntime,
    ReplaySSMStateReplicaPool,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMPrefixStateBinding,
    ReplaySSMRadixRetirementResult,
    ReplaySSMRealizationManager,
    ReplaySSMReplicaCatalog,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaTier,
    ReplaySSMReplicaUpdate,
    ReplaySSMRestoreCosts,
    ReplaySSMRestoreMode,
)
from sglang.srt.server_args import ServerArgs


def _compat():
    return ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )


def _node(length):
    return ReplaySSMLogicalNodeId("epoch-1", f"prefix-{length}", length)


def _edge(start, end):
    return ReplaySSMLogicalEdgeId(_node(start), _node(end))


def _hashed_node(namespace, token_ids, length):
    prefix_hash = hashlib.sha256(array("q", token_ids[:length]).tobytes()).hexdigest()
    return ReplaySSMLogicalNodeId(namespace, prefix_hash, length)


def _state_pool(capacity=2):
    temporal = torch.randn(2, 4, 3, 5, 5)
    conv = [torch.randn(2, 4, 9, 3)]
    return ReplaySSMStateReplicaPool(
        capacity=capacity, active_temporal=temporal, active_conv=conv
    )


def _frozen(allocator, owner, length, *, offset=0):
    page = allocator.alloc(1, owner=owner)
    assert page is not None
    return allocator.freeze(page[0], owner=owner, offset=offset, length=length)


def test_state_replica_storage_has_no_unbudgeted_sentinel_tensor():
    empty = _state_pool(capacity=0)
    assert empty.temporal.shape[1] == 0
    assert empty.conv[0].shape[1] == 0
    assert empty.storage_bytes() == 0
    assert empty.capture(1) is None

    pool = _state_pool(capacity=2)
    one_state_bytes = pool.active_temporal[:, 0].numel() * (
        pool.active_temporal.element_size()
    ) + sum(tensor[:, 0].numel() * tensor.element_size() for tensor in pool.active_conv)
    assert pool.storage_bytes() == 2 * one_state_bytes


def test_complete_state_replica_restores_temporal_and_conv_after_cache_eviction():
    pool = _state_pool(capacity=1)
    expected_temporal = pool.active_temporal[:, 2].clone()
    expected_conv = pool.active_conv[0][:, 2].clone()
    ref = pool.capture(2)
    assert ref is not None
    pool.acquire(ref)
    pool.release_cache(ref)
    assert pool.ref_counts(ref) == (0, 1)

    pool.active_temporal[:, 1].zero_()
    pool.active_conv[0][:, 1].zero_()
    pool.restore(ref, active_slot=1)
    torch.testing.assert_close(pool.active_temporal[:, 1], expected_temporal)
    torch.testing.assert_close(pool.active_conv[0][:, 1], expected_conv)
    pool.release_reader(ref)
    assert not pool.is_live(ref)
    assert pool.available_size() == 1


def test_state_replica_batch_restore_matches_independent_sources():
    pool = _state_pool(capacity=2)
    expected_temporal = [pool.active_temporal[:, slot].clone() for slot in (0, 1)]
    expected_conv = [pool.active_conv[0][:, slot].clone() for slot in (0, 1)]
    refs = [pool.capture(slot) for slot in (0, 1)]
    assert all(ref is not None for ref in refs)
    pool.active_temporal[:, 2:4].zero_()
    pool.active_conv[0][:, 2:4].zero_()

    pool.restore_many(refs, active_slots=(2, 3))

    for index, destination in enumerate((2, 3)):
        torch.testing.assert_close(
            pool.active_temporal[:, destination], expected_temporal[index]
        )
        torch.testing.assert_close(
            pool.active_conv[0][:, destination], expected_conv[index]
        )
    with pytest.raises(ValueError, match="destinations must be unique"):
        pool.restore_many(refs, active_slots=(2, 2))


def test_factor_block_uses_one_ref_per_unique_page_without_copying_spans():
    allocator = ReplaySSMFactorPageAllocator(size=3)
    first = _frozen(allocator, "first", 16)
    second = _frozen(allocator, "second", 16)
    store = ReplaySSMFactorBlockStore(allocator)
    block = store.publish((first, second, first))
    assert block.spans == (first, second, first)
    assert block.token_length == 48
    assert allocator.ref_counts(first) == (2, 0)
    assert allocator.ref_counts(second) == (2, 0)

    store.acquire(block)
    assert allocator.ref_counts(first) == (2, 1)
    assert allocator.ref_counts(second) == (2, 1)
    store.release_cache(block)
    allocator.release_cache(first)
    allocator.release_cache(second)
    assert store.is_live(block)
    store.release_reader(block)
    assert allocator.available_size() == 3


def test_hbm_adapter_realizes_offered_state_and_factor_then_releases_on_retire():
    state_pool = _state_pool(capacity=1)
    allocator = ReplaySSMFactorPageAllocator(size=1)
    factor_store = ReplaySSMFactorBlockStore(allocator)
    adapter = ReplaySSMHBMRealizationAdapter(
        state_pool=state_pool, factor_store=factor_store
    )
    catalog = ReplaySSMReplicaCatalog(
        capacity=4, release_payload=adapter.release_record
    )
    manager = ReplaySSMRealizationManager(catalog=catalog, adapter=adapter)

    state = state_pool.capture(1)
    assert state is not None
    edge = ReplaySSMLogicalEdgeId(_node(64), _node(80))
    factor = factor_store.publish(
        (_frozen(allocator, "tail", 16),), adopt_cache_refs=True
    )
    adapter.offer_state(node=_node(64), compatibility=_compat(), payload=state)
    adapter.offer_factor(edge=edge, compatibility=_compat(), payload=factor)
    desired = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={_node(64): frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
        endpoint_factors=frozenset({edge}),
    )
    result = manager.reconcile(desired)
    assert result.complete
    assert {record.handle.kind for record in catalog.snapshot().records} == {
        ReplaySSMReplicaKind.STATE,
        ReplaySSMReplicaKind.FACTOR,
    }

    empty = ReplaySSMDesiredLayout(
        epoch=2,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={},
    )
    assert manager.reconcile(empty).complete
    assert state_pool.available_size() == 1
    assert allocator.available_size() == 1


def test_hbm_adapter_does_not_consume_offer_for_dram_request():
    state_pool = _state_pool(capacity=1)
    allocator = ReplaySSMFactorPageAllocator(size=1)
    adapter = ReplaySSMHBMRealizationAdapter(
        state_pool=state_pool,
        factor_store=ReplaySSMFactorBlockStore(allocator),
    )
    catalog = ReplaySSMReplicaCatalog(
        capacity=2, release_payload=adapter.release_record
    )
    manager = ReplaySSMRealizationManager(catalog=catalog, adapter=adapter)
    state = state_pool.capture(1)
    assert state is not None
    adapter.offer_state(node=_node(64), compatibility=_compat(), payload=state)
    result = manager.reconcile(
        ReplaySSMDesiredLayout(
            epoch=1,
            namespace="epoch-1",
            compatibility=_compat(),
            block=ReplaySSMPrefixBlockConfig(64),
            state_replicas={_node(64): frozenset({ReplaySSMReplicaTier.DRAM})},
            factor_replicas={},
        )
    )
    assert not result.complete
    assert state_pool.available_size() == 0
    adapter.discard_offers()
    assert state_pool.available_size() == 1


def test_hybrid_request_pool_allocates_prefix_runtime_only_when_enabled():
    with envs.SGLANG_MAMBA_SSM_DTYPE.override("float32"):
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=64,
            n_groups=1,
            num_heads=2,
            head_dim=16,
            state_size=16,
            conv_kernel=4,
        )
        cache_params = Mamba2CacheParams(shape=shape, layers=[0])

    common = {
        "size": 2,
        "mamba_size": 4,
        "mamba_spec_state_size": 2,
        "max_context_len": 64,
        "device": "cpu",
        "enable_memory_saver": False,
        "cache_params": cache_params,
        "mamba_layer_ids": [0],
        "enable_mamba_extra_buffer": False,
        "enable_linear_replayssm": True,
        "linear_replayssm_cache_len": 16,
        "linear_replayssm_factor_pool_mode": "dynamic",
        "linear_replayssm_factor_pool_size": 4,
        "enable_linear_replayssm_shared_checkpoint_prefix_cache": True,
        "linear_replayssm_shared_checkpoint_pool_size": 2,
        "linear_replayssm_recovery_endpoint_pool_size": 4,
    }
    baseline = HybridReqToTokenPool(**common)
    assert baseline.replayssm_prefix_runtime is None

    enabled = HybridReqToTokenPool(
        **common,
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
    )
    assert enabled.replayssm_prefix_runtime.block.factor_block_size == 16
    assert enabled.replayssm_prefix_runtime.block.state_stride == 64
    assert enabled.replayssm_prefix_runtime.state_capacity == 2
    assert enabled.replayssm_prefix_runtime.catalog_capacity == 70

    tiered = HybridReqToTokenPool(
        **common,
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
        enable_linear_replayssm_prefix_dram=True,
        linear_replayssm_prefix_dram_state_pool_size=3,
        linear_replayssm_prefix_dram_factor_pool_size=5,
    )
    assert tiered.replayssm_prefix_runtime.dram_state_capacity == 3
    assert tiered.replayssm_prefix_runtime.dram_factor_capacity == 5
    assert tiered.replayssm_prefix_runtime.catalog_capacity == 78

    object_bytes = gdn_replayssm_prefix_object_bytes(
        cache_params=cache_params, factor_page_tokens=16
    )
    requested = object_bytes.state + 2 * object_bytes.factor_physical_page
    partitioned = HybridReqToTokenPool(
        **common,
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
        linear_replayssm_prefix_hbm_pool_budget_bytes=requested,
        linear_replayssm_prefix_hbm_state_ratio=(object_bytes.state / requested),
    )
    budget = partitioned.replayssm_prefix_physical_budget
    assert budget.state_capacity == 1
    assert budget.persistent_factor_pages == 2
    assert budget.prefix_reserved_bytes == requested
    assert partitioned.replayssm_prefix_runtime.state_capacity == 1
    assert partitioned.replayssm_prefix_runtime.persistent_factor_page_capacity == 2
    assert partitioned.replayssm_factor_page_allocator.size == 6

    partitioned_with_staging = HybridReqToTokenPool(
        **common,
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
        linear_replayssm_prefix_hbm_pool_budget_bytes=requested,
        linear_replayssm_prefix_hbm_state_ratio=(object_bytes.state / requested),
        enable_linear_replayssm_prefix_dram=True,
        linear_replayssm_prefix_dram_state_pool_size=1,
        linear_replayssm_prefix_dram_factor_pool_size=1,
    )
    staged_budget = partitioned_with_staging.replayssm_prefix_physical_budget
    assert staged_budget.active_factor_reserve_pages == 4
    assert staged_budget.staging_factor_reserve_pages == 2
    assert staged_budget.total_factor_pool_pages == 8
    assert partitioned_with_staging.replayssm_factor_page_allocator.size == 8

    dram_requested = 3 * object_bytes.state + 7 * object_bytes.factor_replica
    byte_partitioned_dram = HybridReqToTokenPool(
        **common,
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
        linear_replayssm_prefix_hbm_pool_budget_bytes=requested,
        linear_replayssm_prefix_hbm_state_ratio=(object_bytes.state / requested),
        enable_linear_replayssm_prefix_dram=True,
        linear_replayssm_prefix_dram_pool_budget_bytes=dram_requested,
        linear_replayssm_prefix_dram_state_ratio=(
            3 * object_bytes.state / dram_requested
        ),
    )
    dram_budget = byte_partitioned_dram.replayssm_prefix_dram_physical_budget
    runtime = byte_partitioned_dram.replayssm_prefix_runtime
    assert dram_budget.state_capacity == 3
    assert dram_budget.factor_capacity == 7
    assert runtime.dram_state_capacity == 3
    assert runtime.dram_factor_capacity == 7
    assert runtime._dram_state_pool.storage_bytes() == dram_budget.state_reserved_bytes
    assert (
        runtime._dram_factor_pool.storage_bytes() == dram_budget.factor_reserved_bytes
    )


def test_prefix_runtime_captures_reconciles_compiles_and_pins_state():
    state_pool = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=2),
        active_temporal=state_pool.active_temporal,
        active_conv=state_pool.active_conv,
    )
    node = _node(64)
    assert (
        runtime.capture_state(node=node, compatibility=_compat(), active_slot=1)
        is not None
    )
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
    )
    assert runtime.reconcile(layout).complete
    with runtime.compile_restore(
        root=_node(0),
        edges=(ReplaySSMLogicalEdgeId(_node(0), node),),
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    ) as execution:
        assert execution.program.steps[0].mode == ReplaySSMRestoreMode.LOAD_STATE
        assert len(execution.records) == 1


def test_prefix_runtime_opportunistically_captures_desired_target_state():
    active = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    node = _node(64)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        state_replicas={node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
    )
    assert runtime.reconcile(layout).pending
    captured = runtime.capture_desired_state(
        layout=layout,
        node=node,
        active_slot=1,
    )
    assert captured is not None
    assert runtime.reconcile(layout).complete
    assert runtime.snapshot().records[0].logical_id == node

    assert (
        runtime.capture_desired_state(layout=layout, node=node, active_slot=1) is None
    )


def test_radix_owned_state_retirement_detaches_before_releasing_physical_slot():
    active = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    node = _node(64)
    binding = ReplaySSMPrefixStateBinding(node, _compat())
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace=node.namespace,
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        state_replicas={node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
    )
    assert runtime.capture_desired_state(
        layout=layout, node=node, active_slot=1
    ) is not None
    assert runtime.reconcile(layout).complete
    assert runtime._state_pool.available_size() == 0

    class _Owner:
        def __init__(self):
            self.calls = []

        def detach_planner_state_bindings(self, bindings):
            bindings = tuple(bindings)
            self.calls.append(bindings)
            return ReplaySSMRadixRetirementResult(retired=bindings)

    owner = _Owner()
    runtime.attach_radix_binding_owner(owner)
    result = runtime.retire_radix_state_bindings((binding,))

    assert owner.calls == [(binding,)]
    assert result.retired == (binding,)
    assert runtime.snapshot().records == ()
    assert runtime._state_pool.available_size() == 1


def test_capture_gated_state_swap_waits_for_reader_then_reuses_full_pool():
    active = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    old = _node(64)
    new = _node(128)
    compatibility = _compat()
    current = ReplaySSMDesiredLayout(
        epoch=1,
        namespace=old.namespace,
        compatibility=compatibility,
        block=runtime.block,
        state_replicas={old: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
        endpoint_states=frozenset({old}),
    )
    assert runtime.capture_endpoint_state(
        node=old, compatibility=compatibility, active_slot=1
    )
    assert runtime.reconcile(current).complete

    pending = ReplaySSMDesiredLayout(
        epoch=2,
        namespace=old.namespace,
        compatibility=compatibility,
        block=runtime.block,
        state_replicas={
            old: frozenset({ReplaySSMReplicaTier.HBM}),
            new: frozenset({ReplaySSMReplicaTier.HBM}),
        },
        factor_replicas={},
        endpoint_states=frozenset({old}),
    )
    assert runtime.reconcile(pending).pending
    revised = ReplaySSMDesiredLayout(
        epoch=3,
        namespace=old.namespace,
        compatibility=compatibility,
        block=runtime.block,
        state_replicas={new: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
    )

    class _Planner:
        def __init__(self):
            self.commits = []

        def prepare_state_swap(self, *, layout, node):
            assert layout == pending
            assert node == new
            return revised, ReplaySSMPrefixStateBinding(old, compatibility)

        def commit_state_swap(self, *, layout, victim):
            self.commits.append((layout, victim))

    class _Owner:
        def __init__(self):
            self.calls = []

        def detach_planner_state_bindings(self, bindings):
            bindings = tuple(bindings)
            self.calls.append(bindings)
            return ReplaySSMRadixRetirementResult(retired=bindings)

    planner = _Planner()
    owner = _Owner()
    runtime.attach_online_planner(planner)
    runtime.attach_radix_binding_owner(owner)
    execution = runtime.compile_restore(
        root=_node(0),
        edges=tuple(_edge(start, end) for start, end in ((0, 16), (16, 32), (32, 48), (48, 64))),
        compatibility=compatibility,
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )

    assert runtime.capture_desired_state(
        layout=pending, node=new, active_slot=2
    ) is None
    assert owner.calls == []
    assert runtime.snapshot().records[0].logical_id == old

    execution.release()
    assert runtime.capture_desired_state(
        layout=pending, node=new, active_slot=2
    ) is not None
    assert runtime.reconcile(pending).complete
    assert owner.calls == [
        (ReplaySSMPrefixStateBinding(old, compatibility),)
    ]
    assert planner.commits == [
        (revised, ReplaySSMPrefixStateBinding(old, compatibility))
    ]
    assert [record.logical_id for record in runtime.snapshot().records] == [new]
    assert runtime.desired_store.get(old.namespace, compatibility) == revised


def test_only_endpoint_state_bindings_are_planner_retirement_candidates():
    active = _state_pool(capacity=2)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=2,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    shared = _node(64)
    endpoint = _node(128)
    assert runtime.capture_state(
        node=shared, compatibility=_compat(), active_slot=1
    ) is not None
    assert runtime.capture_endpoint_state(
        node=endpoint, compatibility=_compat(), active_slot=2
    ) is not None
    bindings = (
        ReplaySSMPrefixStateBinding(shared, _compat()),
        ReplaySSMPrefixStateBinding(endpoint, _compat()),
    )

    assert runtime.filter_planner_retirable_state_bindings(bindings) == (
        bindings[1],
    )


def test_prefix_runtime_captures_planner_owned_seed_endpoint():
    active = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    runtime.attach_online_planner(
        SimpleNamespace(
            compatibility=_compat(),
            resolve_chain=lambda token_ids, matched, extra_key: SimpleNamespace(
                namespace="seed-chain"
            ),
        )
    )

    binding = runtime.capture_seed_state(
        token_ids=tuple(range(70)),
        token_length=70,
        extra_key=None,
        active_slot=1,
    )

    assert binding is not None
    assert binding.node.namespace == "seed-chain"
    assert binding.node.token_length == 70
    assert binding.compatibility == _compat()
    assert runtime.has_state_binding(binding)
    layout = runtime.desired_store.get("seed-chain", _compat())
    assert layout.state_replicas == {
        binding.node: frozenset({ReplaySSMReplicaTier.HBM})
    }
    assert layout.endpoint_states == frozenset({binding.node})
    assert runtime.reconcile(layout).complete

    advanced = runtime.capture_seed_state(
        token_ids=tuple(range(130)),
        token_length=128,
        extra_key=None,
        active_slot=1,
    )
    assert advanced is not None
    assert advanced.node.token_length == 128
    assert runtime.has_state_binding(advanced)
    assert not runtime.has_state_binding(binding)
    assert len(runtime.snapshot().records) == 1


def test_prefix_runtime_selects_deepest_pending_desired_state_on_token_path():
    active = _state_pool(capacity=2)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=2,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    token_ids = list(range(160))
    nodes = {
        length: _hashed_node("desired-chain", token_ids, length)
        for length in (64, 128)
    }
    planner = SimpleNamespace(
        compatibility=_compat(),
        resolve_chain=lambda tokens, matched, extra_key: SimpleNamespace(
            namespace="desired-chain"
        ),
    )
    runtime.attach_online_planner(planner)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="desired-chain",
        compatibility=_compat(),
        block=runtime.block,
        state_replicas={
            node: frozenset({ReplaySSMReplicaTier.HBM}) for node in nodes.values()
        },
        factor_replicas={},
    )
    runtime.reconcile(layout)

    assert (
        runtime.match_desired_state_capture(
            token_ids=token_ids,
            prefix_length=0,
            sequence_length=150,
            extra_key=None,
        )
        == 128
    )
    assert (
        runtime.match_desired_state_capture(
            token_ids=token_ids,
            prefix_length=128,
            sequence_length=150,
            extra_key=None,
        )
        is None
    )


def test_desired_state_capture_does_not_replace_global_plan_with_seed_plan():
    active = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    token_ids = list(range(64))
    node = _hashed_node("desired-chain", token_ids, 64)
    registrations = []
    planner = SimpleNamespace(
        compatibility=_compat(),
        resolve_chain=lambda tokens, matched, extra_key: SimpleNamespace(
            namespace="desired-chain"
        ),
        register_seed_plan=lambda **kwargs: registrations.append(kwargs),
    )
    runtime.attach_online_planner(planner)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="desired-chain",
        compatibility=_compat(),
        block=runtime.block,
        state_replicas={node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
    )
    runtime.reconcile(layout)

    binding = runtime.capture_seed_state(
        token_ids=token_ids,
        token_length=64,
        extra_key=None,
        active_slot=1,
    )

    assert binding is not None and binding.node == node
    assert registrations == []
    assert runtime.desired_store.get("desired-chain", _compat()) == layout


def test_shared_branch_seed_is_not_advanced_like_session_tail_endpoint():
    active = _state_pool(capacity=2)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=2,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    planner = SimpleNamespace(
        compatibility=_compat(),
        resolve_chain=lambda tokens, matched, extra_key: SimpleNamespace(
            namespace="shared-chain"
        ),
        register_seed_plan=lambda **kwargs: None,
    )
    runtime.attach_online_planner(planner)

    shared = runtime.capture_seed_state(
        token_ids=tuple(range(64)),
        token_length=64,
        extra_key=None,
        active_slot=1,
        endpoint=False,
    )
    advanced = runtime.capture_seed_state(
        token_ids=tuple(range(128)),
        token_length=128,
        extra_key=None,
        active_slot=1,
        endpoint=False,
    )

    assert shared is not None
    assert advanced is None
    layout = runtime.desired_store.get("shared-chain", _compat())
    assert layout.endpoint_states == frozenset()
    assert set(layout.state_replicas) == {shared.node}
    assert runtime.has_state_binding(shared)


def test_prefix_runtime_matches_only_pending_desired_factor_on_exact_token_path():
    active = _state_pool(capacity=1)
    allocator = ReplaySSMFactorPageAllocator(size=2)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    token_ids = list(range(80))
    parent = _hashed_node("capture-chain", token_ids, 64)
    child = _hashed_node("capture-chain", token_ids, 80)
    edge = ReplaySSMLogicalEdgeId(parent, child)
    binding = ReplaySSMPrefixStateBinding(parent, _compat())
    assert runtime.capture_state(node=parent, compatibility=_compat(), active_slot=1)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="capture-chain",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        state_replicas={parent: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )
    assert runtime.reconcile(layout).pending

    assert (
        runtime.match_desired_factor_capture(
            binding=binding, token_ids=token_ids, target_length=80
        )
        == edge
    )
    wrong_path = token_ids.copy()
    wrong_path[79] = 999
    assert (
        runtime.match_desired_factor_capture(
            binding=binding, token_ids=wrong_path, target_length=80
        )
        is None
    )
    assert (
        runtime.match_desired_factor_capture(
            binding=binding, token_ids=token_ids, target_length=79
        )
        is None
    )

    span = _frozen(allocator, "captured", 16)
    runtime.offer_factor_block(
        edge=edge,
        compatibility=_compat(),
        spans=(span,),
        adopt_cache_refs=True,
    )
    assert runtime.reconcile(layout).complete
    assert any(
        record.handle.kind == ReplaySSMReplicaKind.FACTOR and record.logical_id == edge
        for record in runtime.snapshot().records
    )
    assert (
        runtime.match_desired_factor_capture(
            binding=binding, token_ids=token_ids, target_length=80
        )
        is None
    )
    child_binding = ReplaySSMPrefixStateBinding(child, _compat())
    assert runtime.has_state_binding(child_binding)
    execution = runtime.compile_state_binding_restore(
        child_binding,
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.8, 2.0),
    )
    assert execution is not None
    assert [step.mode for step in execution.program.steps] == [
        ReplaySSMRestoreMode.LOAD_STATE,
        ReplaySSMRestoreMode.FOLD_FACTORS,
    ]
    assert execution.program.target == child
    execution.release()


def test_prefix_runtime_matches_pending_factor_crossed_inside_long_extend():
    active = _state_pool(capacity=1)
    allocator = ReplaySSMFactorPageAllocator(size=2)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    token_ids = list(range(112))
    parent = _hashed_node("segmented-capture", token_ids, 64)
    child = _hashed_node("segmented-capture", token_ids, 80)
    edge = ReplaySSMLogicalEdgeId(parent, child)
    assert runtime.capture_state(
        node=parent, compatibility=_compat(), active_slot=1
    ) is not None
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace=parent.namespace,
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        state_replicas={parent: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )
    assert runtime.reconcile(layout).pending

    assert (
        runtime.match_desired_segmented_factor_capture(
            binding=ReplaySSMPrefixStateBinding(parent, _compat()),
            token_ids=token_ids,
            prefix_length=64,
            sequence_length=112,
        )
        == edge
    )
    wrong_path = token_ids.copy()
    wrong_path[79] = 999
    assert (
        runtime.match_desired_segmented_factor_capture(
            binding=ReplaySSMPrefixStateBinding(parent, _compat()),
            token_ids=wrong_path,
            prefix_length=64,
            sequence_length=112,
        )
        is None
    )
def test_prefix_runtime_skips_undesired_or_capacity_blocked_state_capture():
    active = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    desired = _node(64)
    other = _node(128)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        state_replicas={desired: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
    )
    assert (
        runtime.capture_desired_state(layout=layout, node=other, active_slot=1) is None
    )
    occupied = runtime.capture_state(node=other, compatibility=_compat(), active_slot=1)
    assert occupied is not None
    assert (
        runtime.capture_desired_state(layout=layout, node=desired, active_slot=1)
        is None
    )


def test_prefix_runtime_factor_block_survives_plan_retire_until_restore_releases():
    active = _state_pool(capacity=1)
    allocator = ReplaySSMFactorPageAllocator(size=4)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=64,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    spans = tuple(_frozen(allocator, f"page-{index}", 16) for index in range(4))
    edge = ReplaySSMLogicalEdgeId(_node(0), _node(64))
    runtime.offer_factor_block(
        edge=edge,
        compatibility=_compat(),
        spans=spans,
        adopt_cache_refs=True,
    )
    desired = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )
    assert runtime.reconcile(desired).complete
    resident = runtime.telemetry()
    assert resident.state_replicas_hbm == 0
    assert resident.state_replicas_dram == 0
    assert resident.factor_replicas_hbm == 1
    assert resident.factor_replicas_dram == 0
    assert resident.factor_spans_hbm == 4
    assert resident.unique_factor_pages_hbm == 4
    assert resident.factor_tokens_hbm == 64
    execution = runtime.compile_restore(
        root=_node(0),
        edges=(edge,),
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )
    assert execution.program.steps[1].mode == ReplaySSMRestoreMode.FOLD_FACTORS
    assert len(execution.records) == 1

    empty = ReplaySSMDesiredLayout(
        epoch=2,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={},
    )
    assert runtime.reconcile(empty).complete
    assert allocator.available_size() == 0
    execution.release()
    assert allocator.available_size() == 4
    telemetry = runtime.telemetry()
    assert telemetry.factor_block_offers == 1
    assert telemetry.factor_tokens_offered == 64
    assert telemetry.restore_compiles == 1
    assert telemetry.replicas_hbm == 0
    assert telemetry.factor_replicas_hbm == 0
    assert telemetry.unique_factor_pages_hbm == 0


def test_prefix_runtime_factor_pressure_evicts_cold_replica_first():
    active = _state_pool(capacity=1)
    allocator = ReplaySSMFactorPageAllocator(size=2)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=4,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    edges = (_edge(0, 4), _edge(4, 8))
    for index, edge in enumerate(edges):
        span = _frozen(allocator, f"pressure-{index}", 4)
        runtime.offer_factor_block(
            edge=edge,
            compatibility=_compat(),
            spans=(span,),
            adopt_cache_refs=True,
        )
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(4),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM}) for edge in edges},
    )
    assert runtime.reconcile(layout).complete
    hot = runtime.compile_restore(
        root=_node(0),
        edges=(edges[0],),
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )
    hot.release()
    assert runtime.evict_hbm_factor_replicas(min_pages=1) == 1
    records = runtime.snapshot().records
    assert len(records) == 1
    assert records[0].logical_id == edges[0]


def test_prefix_runtime_clear_releases_payloads_and_resets_epochs():
    active = _state_pool(capacity=1)
    allocator = ReplaySSMFactorPageAllocator(size=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=4,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    edge = _edge(0, 4)
    span = _frozen(allocator, "clear", 4)
    runtime.offer_factor_block(
        edge=edge,
        compatibility=_compat(),
        spans=(span,),
        adopt_cache_refs=True,
    )
    layout = ReplaySSMDesiredLayout(
        epoch=runtime.allocate_plan_epoch(),
        namespace="epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(4),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )
    assert runtime.reconcile(layout).complete
    runtime.clear()
    assert runtime.snapshot().epoch == 0
    assert runtime.snapshot().records == ()
    assert allocator.available_size() == 1
    assert runtime.allocate_plan_epoch() == 1
    assert runtime.telemetry().reconciles == 0


def test_prefix_runtime_caches_restore_index_only_within_catalog_epoch():
    active = _state_pool(capacity=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=1),
        active_temporal=active.active_temporal,
        active_conv=active.active_conv,
    )
    edge = _edge(0, 16)
    costs = ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0)
    first = runtime.compile_restore(
        root=_node(0), edges=(edge,), compatibility=_compat(), costs=costs
    )
    first.release()
    second = runtime.compile_restore(
        root=_node(0), edges=(edge,), compatibility=_compat(), costs=costs
    )
    second.release()
    telemetry = runtime.telemetry()
    assert telemetry.restore_index_builds == 1
    assert telemetry.restore_index_hits == 1

    runtime._catalog.apply(ReplaySSMReplicaUpdate())
    third = runtime.compile_restore(
        root=_node(0), edges=(edge,), compatibility=_compat(), costs=costs
    )
    third.release()
    telemetry = runtime.telemetry()
    assert telemetry.restore_index_builds == 2
    assert telemetry.restore_index_hits == 1


def _prefix_runtime_server_args(**overrides):
    values = {
        "model_path": "dummy",
        "mamba_ssm_dtype": "float32",
        "linear_attn_backend": "triton",
        "linear_attn_decode_backend": "triton",
        "enable_linear_replayssm": True,
        "linear_replayssm_cache_len": 16,
        "linear_replayssm_factor_pool_mode": "dynamic",
        "enable_linear_replayssm_factor_prefix_cache": True,
        "enable_linear_replayssm_shared_checkpoint_prefix_cache": True,
        "enable_linear_replayssm_prefix_runtime": True,
    }
    values.update(overrides)
    args = ServerArgs(**values)
    args._mamba_cache_chunk_size = 64
    return args


@pytest.mark.parametrize("block_size", [None, 16, 32, 64])
def test_prefix_runtime_server_args_accept_factor_block_sizes(block_size):
    args = _prefix_runtime_server_args(
        linear_replayssm_prefix_block_size=block_size,
        linear_replayssm_prefix_state_stride=64,
    )
    with envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True):
        args._handle_linear_attn_backend()


def test_prefix_runtime_server_args_accept_all_state_control_policy():
    args = _prefix_runtime_server_args(
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
        linear_replayssm_prefix_static_policy="all_state",
    )
    with envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True):
        args._handle_linear_attn_backend()


@pytest.mark.parametrize(
    "policy",
    [
        "planner_v2",
        "planner_v3_cluster",
        "planner_v3_cluster_milp_shadow",
        "planner_v3_cluster_milp_advisory",
        "planner_v3_cluster_milp_authoritative",
    ],
)
def test_prefix_runtime_server_args_validate_online_planner_controls(policy):
    args = _prefix_runtime_server_args(
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
        linear_replayssm_prefix_static_policy=policy,
        linear_replayssm_planner_hbm_budget_mb=64,
        linear_replayssm_planner_dram_budget_mb=0,
    )
    with envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True):
        args._handle_linear_attn_backend()

    invalid = _prefix_runtime_server_args(
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_planner_estimator_decay=1.0,
    )
    with (
        pytest.raises(ValueError, match="estimator decay"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid._handle_linear_attn_backend()

    invalid_dram = _prefix_runtime_server_args(
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_planner_dram_budget_mb=64,
    )
    with (
        pytest.raises(ValueError, match="DRAM budget"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid_dram._handle_linear_attn_backend()

    invalid_chain_limit = _prefix_runtime_server_args(
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_planner_max_dirty_chains_per_epoch=0,
    )
    with (
        pytest.raises(ValueError, match="chain limits"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid_chain_limit._handle_linear_attn_backend()

    invalid_deadline = _prefix_runtime_server_args(
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_planner_soft_deadline_ms=20,
        linear_replayssm_planner_hard_deadline_ms=10,
    )
    with (
        pytest.raises(ValueError, match="deadlines"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid_deadline._handle_linear_attn_backend()


def test_prefix_runtime_server_args_accept_seed_only_planner():
    args = ServerArgs(
        model_path="dummy",
        mamba_ssm_dtype="float32",
        linear_attn_backend="triton",
        linear_attn_decode_backend="triton",
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_seed_only=True,
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_prefix_state_stride=64,
        linear_replayssm_prefix_hbm_pool_budget_mb=128,
    )
    args._mamba_cache_chunk_size = 64
    with envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True):
        args._handle_linear_attn_backend()

    invalid = _prefix_runtime_server_args(
        linear_replayssm_prefix_seed_only=True,
        linear_replayssm_prefix_static_policy="planner_v2",
    )
    with (
        pytest.raises(ValueError, match="cannot enable ReplaySSM Factor"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid._handle_linear_attn_backend()


def test_seed_only_admission_ignores_catalog_factor_allocator():
    pool = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
    pool.mamba_allocator = SimpleNamespace(schedulable_available_size=lambda: 128)
    pool.enable_mamba_extra_buffer_lazy = False
    pool.replayssm_factor_page_allocator = ReplaySSMFactorPageAllocator(size=1)
    pool.req_index_to_replayssm_factor_page_mapping = None
    pool.alloc = lambda reqs: list(range(len(reqs)))
    reqs = [SimpleNamespace(mamba_logical_cursor=None) for _ in range(6)]
    tree = SimpleNamespace(supports_mamba=lambda: True)

    assert alloc_req_slots(pool, reqs, tree) == list(range(6))


def test_prefix_runtime_server_args_validate_physical_hbm_budget():
    args = _prefix_runtime_server_args(
        linear_replayssm_prefix_hbm_pool_budget_mb=128,
        linear_replayssm_prefix_hbm_state_ratio=0.5,
    )
    with envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True):
        args._handle_linear_attn_backend()

    invalid_budget = _prefix_runtime_server_args(
        linear_replayssm_prefix_hbm_pool_budget_mb=-1,
    )
    with (
        pytest.raises(ValueError, match="physical HBM budget"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid_budget._handle_linear_attn_backend()

    invalid_ratio = _prefix_runtime_server_args(
        linear_replayssm_prefix_hbm_state_ratio=1.1,
    )
    with (
        pytest.raises(ValueError, match="State ratio"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid_ratio._handle_linear_attn_backend()

    unscoped = _prefix_runtime_server_args(
        enable_linear_replayssm_prefix_runtime=False,
        linear_replayssm_prefix_hbm_pool_budget_mb=128,
    )
    with pytest.raises(ValueError, match="requires.*prefix-runtime"):
        unscoped._handle_linear_attn_backend()

    pipeline_without_dram = _prefix_runtime_server_args(
        disable_linear_replayssm_prefix_dram_factor_pipeline=True,
    )
    with pytest.raises(ValueError, match="pipeline requires prefix DRAM"):
        pipeline_without_dram._handle_linear_attn_backend()

    dram_budget = _prefix_runtime_server_args(
        enable_linear_replayssm_prefix_dram=True,
        linear_replayssm_prefix_dram_pool_budget_mb=256,
        linear_replayssm_prefix_dram_state_ratio=0.5,
    )
    with envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True):
        dram_budget._handle_linear_attn_backend()

    invalid_dram_budget = _prefix_runtime_server_args(
        enable_linear_replayssm_prefix_dram=True,
        linear_replayssm_prefix_dram_pool_budget_mb=0,
    )
    with (
        pytest.raises(ValueError, match="DRAM budget must be positive"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        invalid_dram_budget._handle_linear_attn_backend()

    unscoped_dram_budget = _prefix_runtime_server_args(
        linear_replayssm_prefix_dram_pool_budget_mb=256,
    )
    with pytest.raises(ValueError, match="DRAM budget requires prefix DRAM"):
        unscoped_dram_budget._handle_linear_attn_backend()


def test_tiered_prefix_runtime_allows_hicache_but_device_only_mode_does_not():
    args = _prefix_runtime_server_args(
        enable_hierarchical_cache=True,
        enable_linear_replayssm_prefix_dram=True,
    )
    with envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True):
        args._handle_linear_attn_backend()

    args = _prefix_runtime_server_args(
        enable_hierarchical_cache=True,
        enable_linear_replayssm_prefix_runtime=False,
    )
    with pytest.raises(ValueError, match="does not yet support HiCache"):
        args._handle_linear_attn_backend()


def test_prefix_runtime_server_args_reject_misaligned_or_unscoped_block_size():
    with (
        pytest.raises(ValueError, match="cache-len"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        _prefix_runtime_server_args(
            linear_replayssm_prefix_block_size=24
        )._handle_linear_attn_backend()

    with (
        pytest.raises(ValueError, match="state-stride.*Factor block"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(True),
    ):
        _prefix_runtime_server_args(
            linear_replayssm_prefix_block_size=48,
            linear_replayssm_prefix_state_stride=64,
        )._handle_linear_attn_backend()

    args = _prefix_runtime_server_args(
        enable_linear_replayssm_prefix_runtime=False,
        linear_replayssm_prefix_block_size=64,
    )
    with pytest.raises(ValueError, match="requires.*prefix-runtime"):
        args._handle_linear_attn_backend()

    args = _prefix_runtime_server_args(
        enable_linear_replayssm_prefix_runtime=False,
        linear_replayssm_prefix_state_stride=64,
    )
    with pytest.raises(ValueError, match="requires.*prefix-runtime"):
        args._handle_linear_attn_backend()

    args = _prefix_runtime_server_args(
        enable_linear_replayssm_prefix_runtime=False,
        linear_replayssm_prefix_static_policy="recompute",
    )
    with pytest.raises(ValueError, match="requires.*prefix-runtime"):
        args._handle_linear_attn_backend()


def test_mamba_cache_chunk_size_uses_fla_default_when_model_value_is_none(
    monkeypatch,
):
    args = ServerArgs(model_path="dummy", page_size=None)
    monkeypatch.setattr(
        args,
        "get_model_config",
        lambda: type(
            "ModelConfig",
            (),
            {"hf_config": type("HF", (), {"mamba_chunk_size": None})()},
        )(),
    )
    assert args.mamba_cache_chunk_size == 64

    args = _prefix_runtime_server_args(
        enable_linear_replayssm_shared_checkpoint_prefix_cache=False
    )
    with pytest.raises(ValueError, match="requires.*shared-checkpoint"):
        args._handle_linear_attn_backend()

    args = _prefix_runtime_server_args()
    with (
        pytest.raises(ValueError, match="UNIFIED_RADIX_TREE"),
        envs.SGLANG_ENABLE_UNIFIED_RADIX_TREE.override(False),
    ):
        args._handle_linear_attn_backend()

    args = _prefix_runtime_server_args(
        enable_linear_replayssm_prefix_runtime=False,
        enable_linear_replayssm_prefix_dram=True,
    )
    with pytest.raises(ValueError, match="prefix-dram requires"):
        args._handle_linear_attn_backend()
