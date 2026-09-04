import pytest
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCatalogCapacityError,
    ReplaySSMCatalogEpochError,
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMDesiredLayoutStore,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMRealizationManager,
    ReplaySSMReplicaCatalog,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaSpec,
    ReplaySSMReplicaTier,
    ReplaySSMReplicaUpdate,
    ReplaySSMRestoreCosts,
    ReplaySSMRestoreMode,
    ReplaySSMRestoreProgramCompiler,
    ReplaySSMStaticLayoutAdapter,
    ReplaySSMStaticPolicy,
)


def _compat(revision: str = "r1") -> ReplaySSMCompatibilityKey:
    return ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision=revision,
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )


def _node(length: int, branch: str = "main") -> ReplaySSMLogicalNodeId:
    return ReplaySSMLogicalNodeId("model-epoch-1", f"{branch}-{length}", length)


def _edge(start: int, end: int) -> ReplaySSMLogicalEdgeId:
    return ReplaySSMLogicalEdgeId(_node(start), _node(end))


def _spec(kind, logical_id, tier, payload, compatibility=None):
    return ReplaySSMReplicaSpec(
        kind=kind,
        logical_id=logical_id,
        tier=tier,
        compatibility=compatibility or _compat(),
        payload=payload,
    )


def test_desired_layout_enforces_block_states_and_allows_endpoint_exception():
    block = ReplaySSMPrefixBlockConfig(64)
    endpoint = _node(150)
    endpoint_edge = ReplaySSMLogicalEdgeId(_node(128), endpoint)
    layout = ReplaySSMDesiredLayout(
        epoch=7,
        namespace="model-epoch-1",
        compatibility=_compat(),
        block=block,
        state_replicas={
            _node(64): frozenset({ReplaySSMReplicaTier.HBM}),
            endpoint: frozenset({ReplaySSMReplicaTier.DRAM}),
        },
        factor_replicas={
            _edge(0, 64): frozenset(
                {ReplaySSMReplicaTier.HBM, ReplaySSMReplicaTier.DRAM}
            ),
            endpoint_edge: frozenset({ReplaySSMReplicaTier.HBM}),
        },
        endpoint_states=frozenset({endpoint}),
        endpoint_factors=frozenset({endpoint_edge}),
    )
    assert layout.state_replicas[endpoint] == frozenset({ReplaySSMReplicaTier.DRAM})
    assert layout.endpoint_factors == frozenset({endpoint_edge})

    with pytest.raises(ValueError, match="block-aligned"):
        ReplaySSMDesiredLayout(
            epoch=8,
            namespace="model-epoch-1",
            compatibility=_compat(),
            block=block,
            state_replicas={endpoint: frozenset({ReplaySSMReplicaTier.HBM})},
            factor_replicas={},
        )


def test_desired_layout_separates_factor_edges_from_state_candidates():
    block = ReplaySSMPrefixBlockConfig(16, state_stride=64)
    factor_edges = tuple(_edge(start, start + 16) for start in range(0, 64, 16))
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="model-epoch-1",
        compatibility=_compat(),
        block=block,
        state_replicas={_node(64): frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={
            edge: frozenset({ReplaySSMReplicaTier.HBM}) for edge in factor_edges
        },
    )
    assert layout.block.factor_block_size == 16
    assert layout.block.state_stride == 64

    with pytest.raises(ValueError, match="State candidate"):
        ReplaySSMDesiredLayout(
            epoch=2,
            namespace="model-epoch-1",
            compatibility=_compat(),
            block=block,
            state_replicas={_node(16): frozenset({ReplaySSMReplicaTier.HBM})},
            factor_replicas={},
        )


def test_catalog_keeps_hbm_and_dram_replicas_for_one_logical_object():
    catalog = ReplaySSMReplicaCatalog(capacity=4)
    node = _node(64)
    commit = catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    node,
                    ReplaySSMReplicaTier.HBM,
                    "state-hbm",
                ),
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    node,
                    ReplaySSMReplicaTier.DRAM,
                    "state-dram",
                ),
            )
        ),
        expected_epoch=0,
    )
    snapshot = catalog.snapshot()
    assert commit.epoch == snapshot.epoch == 1
    assert {
        snapshot.find(ReplaySSMReplicaKind.STATE, node, tier, _compat()).payload
        for tier in ReplaySSMReplicaTier
    } == {"state-hbm", "state-dram"}

    with pytest.raises(ReplaySSMCatalogEpochError):
        catalog.apply(ReplaySSMReplicaUpdate(), expected_epoch=0)


def test_catalog_update_is_atomic_on_capacity_failure():
    catalog = ReplaySSMReplicaCatalog(capacity=1)
    first = catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    _node(64),
                    ReplaySSMReplicaTier.HBM,
                    "first",
                ),
            )
        )
    )
    before = catalog.snapshot()
    with pytest.raises(ReplaySSMCatalogCapacityError):
        catalog.apply(
            ReplaySSMReplicaUpdate(
                publishes=(
                    _spec(
                        ReplaySSMReplicaKind.FACTOR,
                        _edge(64, 128),
                        ReplaySSMReplicaTier.HBM,
                        "factor",
                    ),
                )
            ),
            expected_epoch=first.epoch,
        )
    assert catalog.snapshot() == before


def test_reader_survives_retirement_and_stale_handle_is_rejected_after_reuse():
    released = []
    catalog = ReplaySSMReplicaCatalog(
        capacity=2, release_payload=lambda record: released.append(record.payload)
    )
    commit = catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    _edge(0, 64),
                    ReplaySSMReplicaTier.HBM,
                    "old-factor",
                ),
            )
        )
    )
    old = commit.published[0]
    lease = catalog.acquire_many([old])
    catalog.apply(ReplaySSMReplicaUpdate(retires=(old,)))
    assert released == []
    assert lease.records[0].payload == "old-factor"
    lease.release()
    assert released == ["old-factor"]

    replacement = catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    _edge(0, 64),
                    ReplaySSMReplicaTier.HBM,
                    "new-factor",
                ),
            )
        )
    ).published[0]
    assert (
        replacement.generation != old.generation or replacement.slot_id != old.slot_id
    )
    with pytest.raises(ValueError, match="stale"):
        catalog.acquire_many([old])


def test_restore_compiler_emits_factor_recompute_factor_program():
    edges = (_edge(0, 64), _edge(64, 128), _edge(128, 192))
    catalog = ReplaySSMReplicaCatalog(capacity=6)
    catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edges[0],
                    ReplaySSMReplicaTier.HBM,
                    "f0",
                ),
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edges[2],
                    ReplaySSMReplicaTier.DRAM,
                    "f2",
                ),
            )
        )
    )
    compiler = ReplaySSMRestoreProgramCompiler(
        ReplaySSMRestoreCosts(
            state_hbm=0.2,
            state_dram=1.0,
            factor_hbm=0.1,
            factor_dram=0.4,
            recompute=2.0,
        )
    )
    program = compiler.compile(
        snapshot=catalog.snapshot(),
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
    )
    assert [step.mode for step in program.steps] == [
        ReplaySSMRestoreMode.ROOT_STATE,
        ReplaySSMRestoreMode.FOLD_FACTORS,
        ReplaySSMRestoreMode.RECOMPUTE,
        ReplaySSMRestoreMode.FOLD_FACTORS,
    ]
    assert program.steps[-1].tier == ReplaySSMReplicaTier.DRAM
    assert program.expected_cost == pytest.approx(2.5)
    with catalog.acquire_many(program.replica_handles) as lease:
        assert {record.payload for record in lease.records} == {"f0", "f2"}


def test_restore_compiler_uses_compatible_deeper_state_and_coalesces_factor_run():
    edges = (_edge(0, 64), _edge(64, 128), _edge(128, 192))
    catalog = ReplaySSMReplicaCatalog(capacity=8)
    catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    _node(128),
                    ReplaySSMReplicaTier.DRAM,
                    "state-128",
                ),
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    _node(192),
                    ReplaySSMReplicaTier.HBM,
                    "wrong-revision",
                    compatibility=_compat("r2"),
                ),
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edges[2],
                    ReplaySSMReplicaTier.HBM,
                    "f2",
                ),
            )
        )
    )
    program = ReplaySSMRestoreProgramCompiler(
        ReplaySSMRestoreCosts(0.1, 0.5, 0.2, 0.8, 3.0)
    ).compile(
        snapshot=catalog.snapshot(),
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
    )
    assert [step.mode for step in program.steps] == [
        ReplaySSMRestoreMode.LOAD_STATE,
        ReplaySSMRestoreMode.FOLD_FACTORS,
    ]
    assert program.steps[0].start == _node(128)
    assert program.target == _node(192)
    assert program.expected_cost == pytest.approx(0.7)


def test_restore_compiler_recomputes_when_realized_factor_is_more_expensive():
    edge = _edge(0, 64)
    catalog = ReplaySSMReplicaCatalog(capacity=2)
    catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edge,
                    ReplaySSMReplicaTier.HBM,
                    "expensive-factor",
                ),
            )
        )
    )
    program = ReplaySSMRestoreProgramCompiler(
        ReplaySSMRestoreCosts(0.1, 1.0, 5.0, 6.0, 0.5)
    ).compile(
        snapshot=catalog.snapshot(),
        root=_node(0),
        edges=(edge,),
        compatibility=_compat(),
    )
    assert program.steps[1].mode == ReplaySSMRestoreMode.RECOMPUTE
    assert program.replica_handles == ()
    assert program.expected_cost == pytest.approx(0.5)


def test_restore_index_rejects_another_catalog_generation():
    edge = _edge(0, 64)
    catalog = ReplaySSMReplicaCatalog(capacity=2)
    compiler = ReplaySSMRestoreProgramCompiler(
        ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0)
    )
    snapshot = catalog.snapshot()
    index = compiler.build_index(
        snapshot=snapshot,
        root=_node(0),
        edges=(edge,),
        compatibility=_compat(),
    )
    catalog.apply(ReplaySSMReplicaUpdate())
    with pytest.raises(ValueError, match="Catalog generation"):
        compiler.compile(
            snapshot=catalog.snapshot(),
            root=_node(0),
            edges=(edge,),
            compatibility=_compat(),
            index=index,
        )


def test_restore_index_matches_brute_force_source_cost_for_every_target():
    edges = (_edge(0, 64), _edge(64, 128), _edge(128, 192))
    catalog = ReplaySSMReplicaCatalog(capacity=6)
    catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edges[0],
                    ReplaySSMReplicaTier.HBM,
                    "factor-0",
                ),
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edges[1],
                    ReplaySSMReplicaTier.DRAM,
                    "expensive-factor-1",
                ),
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    _node(64),
                    ReplaySSMReplicaTier.HBM,
                    "state-1",
                ),
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    _node(128),
                    ReplaySSMReplicaTier.DRAM,
                    "state-2",
                ),
            )
        )
    )
    costs = ReplaySSMRestoreCosts(0.3, 0.4, 0.2, 5.0, 1.0)
    index = ReplaySSMRestoreProgramCompiler(costs).build_index(
        snapshot=catalog.snapshot(),
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
    )
    assert index.edge_prefix_cost == pytest.approx((0.0, 0.2, 1.2, 2.2))
    assert index.best_cost == pytest.approx((0.0, 0.2, 0.4, 1.4))
    assert index.best_source == (0, 0, 2, 2)


def test_restore_compiler_rejects_noncanonical_edge_sequence():
    with pytest.raises(ValueError, match="canonical chain"):
        ReplaySSMRestoreProgramCompiler(ReplaySSMRestoreCosts(0, 0, 0, 0, 1)).compile(
            snapshot=ReplaySSMReplicaCatalog(capacity=1).snapshot(),
            root=_node(0),
            edges=(_edge(64, 128),),
            compatibility=_compat(),
        )


def test_restore_program_keeps_block_edges_inside_coalesced_recompute_run():
    edges = (_edge(0, 64), _edge(64, 128), _edge(128, 192))
    program = ReplaySSMRestoreProgramCompiler(
        ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0)
    ).compile(
        snapshot=ReplaySSMReplicaCatalog(capacity=1).snapshot(),
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
    )
    assert program.steps[1].mode == ReplaySSMRestoreMode.RECOMPUTE
    assert program.steps[1].edges == edges


def test_static_policies_keep_regular_blocks_and_partial_endpoint_distinct():
    edges = (
        _edge(0, 64),
        _edge(64, 128),
        ReplaySSMLogicalEdgeId(_node(128), _node(150)),
    )
    periodic = ReplaySSMStaticLayoutAdapter.build(
        policy=ReplaySSMStaticPolicy.PERIODIC,
        epoch=3,
        block=ReplaySSMPrefixBlockConfig(64),
        edges=edges,
        compatibility=_compat(),
        state_period_blocks=2,
    )
    assert periodic.state_replicas == {
        _node(128): frozenset({ReplaySSMReplicaTier.HBM})
    }
    assert set(periodic.factor_replicas) == {edges[0], edges[2]}
    assert periodic.endpoint_factors == frozenset({edges[2]})

    all_state = ReplaySSMStaticLayoutAdapter.build(
        policy=ReplaySSMStaticPolicy.ALL_STATE,
        epoch=4,
        block=ReplaySSMPrefixBlockConfig(64),
        edges=edges,
        compatibility=_compat(),
    )
    assert set(all_state.state_replicas) == {_node(64), _node(128), _node(150)}
    assert all_state.endpoint_states == frozenset({_node(150)})


def test_static_all_state_uses_state_stride_on_finer_factor_edges():
    edges = tuple(_edge(start, start + 16) for start in range(0, 128, 16))
    layout = ReplaySSMStaticLayoutAdapter.build(
        policy=ReplaySSMStaticPolicy.ALL_STATE,
        epoch=5,
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        edges=edges,
        compatibility=_compat(),
    )
    assert set(layout.state_replicas) == {_node(64), _node(128)}
    assert set(layout.factor_replicas) == {
        edge for edge in edges if edge.child.token_length not in (64, 128)
    }


def test_static_recompute_policy_requests_no_persistent_replicas():
    edges = tuple(_edge(start, start + 16) for start in range(0, 64, 16))
    layout = ReplaySSMStaticLayoutAdapter.build(
        policy=ReplaySSMStaticPolicy.RECOMPUTE,
        epoch=6,
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        edges=edges,
        compatibility=_compat(),
    )
    assert layout.state_replicas == {}
    assert layout.factor_replicas == {}


def test_static_prefix_factor_half_covers_only_the_first_half_of_chain():
    edges = tuple(_edge(start, start + 16) for start in range(0, 128, 16))
    layout = ReplaySSMStaticLayoutAdapter.build(
        policy=ReplaySSMStaticPolicy.PREFIX_FACTOR_HALF,
        epoch=7,
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        edges=edges,
        compatibility=_compat(),
    )
    assert layout.state_replicas == {}
    assert set(layout.factor_replicas) == set(edges[:4])


def test_static_prefix_factor_limit_selects_exact_leading_blocks():
    edges = tuple(_edge(start, start + 16) for start in range(0, 128, 16))
    layout = ReplaySSMStaticLayoutAdapter.build(
        policy=ReplaySSMStaticPolicy.PREFIX_FACTOR_HALF,
        epoch=8,
        block=ReplaySSMPrefixBlockConfig(16, state_stride=64),
        edges=edges,
        compatibility=_compat(),
        factor_prefix_blocks=2,
    )
    assert layout.state_replicas == {}
    assert set(layout.factor_replicas) == set(edges[:2])


class _RealizationAdapter:
    def __init__(self, *, pending_payloads=()):
        self.pending_payloads = set(pending_payloads)
        self.prepared = []
        self.released = []

    def prepare(self, request, snapshot):
        payload = (
            request.kind.value,
            request.logical_id,
            request.tier.value,
        )
        if payload in self.pending_payloads:
            return None
        spec = ReplaySSMReplicaSpec(
            kind=request.kind,
            logical_id=request.logical_id,
            tier=request.tier,
            compatibility=request.compatibility,
            payload=payload,
        )
        self.prepared.append(spec)
        return spec

    def validate(self, spec):
        return True

    def release(self, spec):
        self.released.append(spec)


def test_realization_waits_without_retiring_source_when_one_replica_is_pending():
    edge = _edge(0, 64)
    catalog = ReplaySSMReplicaCatalog(capacity=4)
    hbm = catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edge,
                    ReplaySSMReplicaTier.HBM,
                    "hbm-source",
                ),
            )
        )
    ).published[0]
    pending_payload = (
        ReplaySSMReplicaKind.FACTOR.value,
        edge,
        ReplaySSMReplicaTier.DRAM.value,
    )
    adapter = _RealizationAdapter(pending_payloads={pending_payload})
    manager = ReplaySSMRealizationManager(catalog=catalog, adapter=adapter)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="model-epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.DRAM})},
    )
    result = manager.reconcile(layout)
    assert not result.complete
    assert len(result.pending) == 1
    assert catalog.snapshot().records[0].handle == hbm
    assert catalog.epoch == 1
    assert manager.desired_store.get(layout.namespace, layout.compatibility) == layout


def test_realization_publishes_ready_object_while_later_object_is_pending():
    first = _edge(0, 64)
    second = _edge(64, 128)
    pending_payload = (
        ReplaySSMReplicaKind.FACTOR.value,
        second,
        ReplaySSMReplicaTier.HBM.value,
    )
    adapter = _RealizationAdapter(pending_payloads={pending_payload})
    catalog = ReplaySSMReplicaCatalog(capacity=4)
    manager = ReplaySSMRealizationManager(catalog=catalog, adapter=adapter)
    result = manager.reconcile(
        ReplaySSMDesiredLayout(
            epoch=1,
            namespace="model-epoch-1",
            compatibility=_compat(),
            block=ReplaySSMPrefixBlockConfig(64),
            state_replicas={},
            factor_replicas={
                first: frozenset({ReplaySSMReplicaTier.HBM}),
                second: frozenset({ReplaySSMReplicaTier.HBM}),
            },
        )
    )
    assert not result.complete
    assert catalog.epoch == 1
    assert [record.logical_id for record in catalog.snapshot().records] == [first]
    assert adapter.released == []

    adapter.pending_payloads.clear()
    completed = manager.reconcile(
        ReplaySSMDesiredLayout(
            epoch=1,
            namespace="model-epoch-1",
            compatibility=_compat(),
            block=ReplaySSMPrefixBlockConfig(64),
            state_replicas={},
            factor_replicas={
                first: frozenset({ReplaySSMReplicaTier.HBM}),
                second: frozenset({ReplaySSMReplicaTier.HBM}),
            },
        )
    )
    assert completed.complete
    assert {record.logical_id for record in catalog.snapshot().records} == {
        first,
        second,
    }


def test_realization_incrementally_fills_two_tiers_of_one_logical_object():
    edge = _edge(0, 64)
    pending_payload = (
        ReplaySSMReplicaKind.FACTOR.value,
        edge,
        ReplaySSMReplicaTier.DRAM.value,
    )
    adapter = _RealizationAdapter(pending_payloads={pending_payload})
    catalog = ReplaySSMReplicaCatalog(capacity=4)
    manager = ReplaySSMRealizationManager(catalog=catalog, adapter=adapter)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="model-epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={
            edge: frozenset(
                {ReplaySSMReplicaTier.HBM, ReplaySSMReplicaTier.DRAM}
            )
        },
    )
    partial = manager.reconcile(layout)
    assert not partial.complete
    assert {record.handle.tier for record in catalog.snapshot().records} == {
        ReplaySSMReplicaTier.HBM
    }

    adapter.pending_payloads.clear()
    complete = manager.reconcile(layout)
    assert complete.complete
    assert {record.handle.tier for record in catalog.snapshot().records} == set(
        ReplaySSMReplicaTier
    )


def test_desired_layout_store_tracks_scopes_before_realization_completes():
    store = ReplaySSMDesiredLayoutStore()
    main = ReplaySSMDesiredLayout(
        epoch=3,
        namespace="model-epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={_edge(0, 64): frozenset({ReplaySSMReplicaTier.HBM})},
    )
    other = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="other-chain",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={},
    )
    assert store.publish(main)
    assert not store.publish(main)
    assert store.publish(other)
    assert store.get(main.namespace, main.compatibility) == main
    assert store.get(other.namespace, other.compatibility) == other

    with pytest.raises(ReplaySSMCatalogEpochError, match="backwards"):
        store.publish(
            ReplaySSMDesiredLayout(
                epoch=2,
                namespace=main.namespace,
                compatibility=main.compatibility,
                block=main.block,
                state_replicas={},
                factor_replicas={},
            )
        )

    with pytest.raises(ReplaySSMCatalogEpochError, match="reused"):
        store.publish(
            ReplaySSMDesiredLayout(
                epoch=3,
                namespace=main.namespace,
                compatibility=main.compatibility,
                block=main.block,
                state_replicas={},
                factor_replicas={},
            )
        )


def test_realization_promotes_before_atomically_retiring_old_tier(monkeypatch):
    edge = _edge(0, 64)
    released_payloads = []
    catalog = ReplaySSMReplicaCatalog(
        capacity=4,
        release_payload=lambda record: released_payloads.append(record.payload),
    )
    catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.FACTOR,
                    edge,
                    ReplaySSMReplicaTier.HBM,
                    "hbm-source",
                ),
            )
        )
    )
    adapter = _RealizationAdapter()
    manager = ReplaySSMRealizationManager(catalog=catalog, adapter=adapter)
    layout = ReplaySSMDesiredLayout(
        epoch=5,
        namespace="model-epoch-1",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(64),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.DRAM})},
    )
    result = manager.reconcile(layout)
    assert result.complete
    records = catalog.snapshot().records
    assert [(record.handle.tier, record.payload) for record in records] == [
        (
            ReplaySSMReplicaTier.DRAM,
            (ReplaySSMReplicaKind.FACTOR.value, edge, "dram"),
        )
    ]
    assert released_payloads == ["hbm-source"]

    stable_epoch = catalog.epoch
    original_snapshot = catalog.snapshot
    snapshot_calls = 0

    def counted_snapshot():
        nonlocal snapshot_calls
        snapshot_calls += 1
        return original_snapshot()

    monkeypatch.setattr(catalog, "snapshot", counted_snapshot)
    repeated = manager.reconcile(layout)
    assert repeated.complete
    assert repeated.commit is None
    assert catalog.epoch == stable_epoch
    assert snapshot_calls == 0

    catalog.apply(
        ReplaySSMReplicaUpdate(
            publishes=(
                _spec(
                    ReplaySSMReplicaKind.STATE,
                    _node(64),
                    ReplaySSMReplicaTier.HBM,
                    "external-state",
                ),
            )
        )
    )
    invalidated = manager.reconcile(layout)
    assert invalidated.complete
    assert snapshot_calls > 0
    assert all(
        record.handle.kind == ReplaySSMReplicaKind.FACTOR
        for record in original_snapshot().records
    )

    with pytest.raises(ReplaySSMCatalogEpochError, match="backwards"):
        manager.reconcile(
            ReplaySSMDesiredLayout(
                epoch=4,
                namespace="model-epoch-1",
                compatibility=_compat(),
                block=ReplaySSMPrefixBlockConfig(64),
                state_replicas={},
                factor_replicas={},
            )
        )

    with pytest.raises(ReplaySSMCatalogEpochError, match="reused"):
        manager.reconcile(
            ReplaySSMDesiredLayout(
                epoch=5,
                namespace="model-epoch-1",
                compatibility=_compat(),
                block=ReplaySSMPrefixBlockConfig(64),
                state_replicas={},
                factor_replicas={},
            )
        )


def test_realization_releases_adapter_payload_when_prepared_identity_is_wrong():
    class WrongAdapter(_RealizationAdapter):
        def prepare(self, request, snapshot):
            spec = super().prepare(request, snapshot)
            assert spec is not None
            return ReplaySSMReplicaSpec(
                kind=spec.kind,
                logical_id=spec.logical_id,
                tier=ReplaySSMReplicaTier.DRAM,
                compatibility=spec.compatibility,
                payload=spec.payload,
            )

    adapter = WrongAdapter()
    catalog = ReplaySSMReplicaCatalog(capacity=2)
    manager = ReplaySSMRealizationManager(catalog=catalog, adapter=adapter)
    edge = _edge(0, 64)
    with pytest.raises(ValueError, match="wrong request"):
        manager.reconcile(
            ReplaySSMDesiredLayout(
                epoch=1,
                namespace="model-epoch-1",
                compatibility=_compat(),
                block=ReplaySSMPrefixBlockConfig(64),
                state_replicas={},
                factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
            )
        )
    assert len(adapter.released) == 1
    assert catalog.snapshot().records == ()
