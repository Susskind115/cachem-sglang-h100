"""Page-prefix search and Factor lifecycle with real pools and UnifiedTree."""

from array import array
from itertools import product
import random
from types import SimpleNamespace
from unittest import mock

import pytest

from sglang.srt.mem_cache.base_prefix_cache import (
    ConvReplayLogicalSpanBinding,
    ConvReplaySourceStateBinding,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.convreplay_factor_transition import FactorInstall
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import (
    DemandRow,
    FamilyPlanInput,
    FactorRuntime,
    UnifiedFamilyStats,
    UnifiedPlannerConfig,
    UnifiedRuntimeFamily,
    UnifiedValuePlanner,
    RESTORE_CURVE,
    batch_ms,
    runtime_units,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayFactorPool,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from test_convreplay_plan_transition import runtime_fixture, request, forward_batch
import test_unified_radix_cache_unittest as tree_fixtures


def core(**kwargs):
    return UnifiedValuePlanner(
        restore_table=RESTORE_CURVE, config=UnifiedPlannerConfig(**kwargs)
    )


def test_all_page_prefixes_cross_cold_gap_and_partial_restoration():
    planner = core()
    rows = (DemandRow(80, 64, 0.1), DemandRow(128, 64, 0.9))
    candidates = planner.factor_prefix_candidates(
        rows, 64, 128, 8, UnifiedRuntimeFamily("g")
    )
    assert [f.stop for f in candidates] == [80, 96, 112, 128]
    # Even the 96 endpoint saves work for the later 128 demand.
    assert planner._portfolio_active(
        rows,
        (64,),
        (candidates[1],),
        expected_native=0,
        illegal_endpoint_penalty_tokens=0,
    ) == pytest.approx(92.8)
    assert planner._portfolio_restore(
        rows, (64, 128), (candidates[-1],), expected_native=0
    ) < planner._portfolio_restore(rows, (64,), (candidates[-1],), expected_native=0)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("existing", [False, True])
def test_factor_segment_pareto_matches_complete_product(seed, existing):
    rng = random.Random(seed)
    planner = core(max_local_budget_state_equivalents=3, prior_strength=0)
    counts = {(endpoint, 64): rng.randint(1, 9) for endpoint in (80, 112, 144, 176)}
    data = FamilyPlanInput(UnifiedFamilyStats("g", 10, counts), 192, (), 10, 0, True)
    rows, native = planner.posterior_demand(data)
    states = (64, 128)
    inventory = UnifiedRuntimeFamily("g", states={64: 0})
    if existing:
        inventory.factors[(64, 128)] = FactorRuntime(64, 128, 4, {128}, 0)
        native = 96
    future = planner.config.base_future_consumers + data.effective_sample_size
    portfolios = planner._factor_portfolios(
        rows, states, data, inventory, native, future
    )
    all_choices = [
        [None, *planner.factor_prefix_candidates(rows, s, end, 8, inventory)]
        for s, end in ((64, 128), (128, 192))
    ]

    def score(factors):
        active = planner._portfolio_active(
            rows,
            states,
            factors,
            expected_native=native,
            illegal_endpoint_penalty_tokens=64,
        )
        restore = planner._portfolio_restore(
            rows, states, factors, expected_native=native
        )
        action = planner._action_cost(
            inventory, states, factors, capture_row_available=True
        )
        return future * (batch_ms(active) + restore) + action

    expected = {}
    for choices in product(*all_choices):
        factors = tuple(f for f in choices if f)
        pages = sum(f.pages for f in factors)
        if pages <= 8:
            expected[pages] = min(expected.get(pages, float("inf")), score(factors))
    actual = {}
    for factors in portfolios:
        pages = sum(f.pages for f in factors)
        actual[pages] = min(actual.get(pages, float("inf")), score(factors))
    assert actual == pytest.approx(expected)
    cached = planner._factor_portfolios(
        rows, states, data, inventory, native, future, cache={}, with_costs=True
    )
    for factors, active, restore, action in cached:
        assert future * (batch_ms(active) + restore) + action == pytest.approx(
            score(factors)
        )


def fixture():
    manager, states, cache = runtime_fixture(capacity=8)
    manager._online_planner = ConvReplayOnlinePlanner(
        enable_factors=True, policy="unified"
    )
    manager._state_transition = None
    manager.shared_factor_pool = ReplaySSMConvReplayFactorPool(page_capacity=32)
    manager._get_state_transition()
    tree, allocator, tree_pool = tree_fixtures.build_fixture(
        tree_fixtures.TestUnifiedMambaPreserveFullKv.cfg
    )
    tree_pool._convreplay_runtime_manager = manager
    native = tree_pool.mamba_allocator.alloc(1)
    tree.insert(
        InsertParams(
            key=RadixKey(array("q", range(64))),
            value=allocator.alloc(64),
            mamba_value=native,
        )
    )
    spare = tree_pool.mamba_allocator.alloc(1)
    inserted = tree.insert(
        InsertParams(
            key=RadixKey(array("q", range(128))),
            value=allocator.alloc(128),
            mamba_value=spare,
            mamba_prefix_len=64,
        )
    )
    if inserted.mamba_exist:
        tree_pool.mamba_allocator.free(spare)
    manager._state_transition.update(0, {("g", 64): _token_prefix_identity(range(64))})
    req = request(end=64)
    manager.prepare_state_only_batch([req])
    fb = forward_batch([req])
    manager.begin_capture(fb)
    manager.capture(fb)
    manager.register_tree_spans_for_request(tree, req, array("q", range(128)))
    return manager, states, tree


def captured(manager, stop=128, owner="producer"):
    source = ReplaySSMLogicalNodeId("g", "source64", 64)
    end = ReplaySSMLogicalNodeId("g", f"group-g:state-{stop}", stop)
    pool = manager.shared_factor_pool
    ref = pool.publish(ReplaySSMConvReplayFactorDescriptor(source, end))
    source_ref = manager._state_replica_refs[("g", 64)]
    record = FactorInstall(
        pool,
        ref,
        prefix_identity=_token_prefix_identity(range(stop)),
        prefix_tokens=tuple(range(stop)),
        source_generation=source_ref.generation,
        owner=owner,
        phase="captured",
    )
    manager._factors[("g", stop)] = record
    return record


def binding(record):
    return ConvReplayLogicalSpanBinding(
        "g",
        64,
        record.ref.stop.token_length,
        record.ref.pages[0].generation,
        record.source_generation,
    )


def desire(manager, stop):
    manager._factor_transition.update(
        {("g", stop): (64, _token_prefix_identity(range(stop)))} if stop else {}
    )


def test_payload_is_pending_until_full_kv_and_source_binding_exist():
    manager, _, tree = fixture()
    desire(manager, 160)
    record = captured(manager, 160)
    assert not manager._bind_online_factor(
        tree, ("g", 160), record, list(range(160)), None
    )
    assert not manager.has_logical_span(binding(record), 160)
    assert (64, 160) in manager.planner_inventory()["g"].pending_factors
    manager.finish_state_installs("producer")
    assert not manager._factors
    assert manager.shared_factor_pool.available_pages == 32
    # Same desired plan can try again on a later producer.
    assert (
        captured(manager, 160).ref.pages[0].generation != record.ref.pages[0].generation
    )


def test_plan_change_does_not_hide_old_factor_before_explicit_retirement():
    manager, _, tree = fixture()
    desire(manager, 128)
    record = captured(manager)
    assert manager._bind_online_factor(tree, ("g", 128), record, list(range(128)), None)
    desire(manager, 160)
    manager._factor_transition.settle()
    assert manager.has_logical_span(binding(record), 100)
    assert record.phase == "ready"


def test_prefix_reuse_detaches_split_nodes_and_drains_existing_readers():
    manager, states, tree = fixture()
    desire(manager, 128)
    parent = captured(manager)
    assert manager._bind_online_factor(tree, ("g", 128), parent, list(range(128)), None)
    assert manager.ensure_logical_factor_view(binding(parent), 112)
    tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(112)))))
    assert manager.acquire_route_lease("reader", "g", 112)
    desire(manager, 96)
    manager._reuse_factor_prefixes()
    manager._factor_transition.settle()
    child = manager._factors[("g", 96)]
    assert child.phase == "ready" and child.ref.pages == parent.ref.pages[:2]
    assert parent.phase == "retiring"
    assert not manager.has_logical_span(binding(parent), 112)
    assert not manager.acquire_route_lease("late", "g", 112)
    assert (
        len(
            tree.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", range(128))))
            ).device_indices
        )
        == 96
    )
    assert manager.shared_factor_pool.available_pages == 28
    manager.release_route_lease("reader")
    assert set(manager._factors) == {("g", 96)}
    assert manager.shared_factor_pool.available_pages == 30
    assert runtime_units(manager.planner_inventory()["g"]) == 1.25


def test_source_kv_eviction_cascades_but_does_not_release_in_use_source():
    manager, states, tree = fixture()
    desire(manager, 128)
    parent = captured(manager)
    assert manager._bind_online_factor(tree, ("g", 128), parent, list(range(128)), None)
    assert manager.acquire_route_lease("reader", "g", 128)
    ref = manager._state_replica_refs[("g", 64)]
    manager.invalidate_source_state(
        ConvReplaySourceStateBinding("g", 64, ref.generation)
    )
    assert not manager.has_logical_span(binding(parent), 112)
    assert states.is_live(ref)
    manager.release_route_lease("reader")
    assert not manager._factors and not states.is_live(ref)


def test_state_budget_includes_factor_pages_and_pending_source_dependencies():
    manager, states, tree = fixture()
    desire(manager, 128)
    captured(manager)
    manager._state_transition.budget = 2
    desired = {
        ("g", 64): _token_prefix_identity(range(64)),
        ("g", 192): _token_prefix_identity(range(192)),
    }
    manager._state_transition.update(1, desired)
    assert (
        manager._state_transition.reserve(("g", 192), desired[("g", 192)], "new")
        is None
    )
    desire(manager, None)
    manager._factor_transition.settle(pressure=True)
    assert (
        manager._state_transition.reserve(("g", 192), desired[("g", 192)], "new")
        is not None
    )


def test_pressure_can_release_obsolete_factor_before_new_source_is_ready():
    manager, states, tree = fixture()
    desire(manager, 128)
    record = captured(manager)
    assert manager._bind_online_factor(tree, ("g", 128), record, range(128), None)
    manager._state_transition.budget = 2
    manager._factor_transition.update(
        {("g", 256): (192, _token_prefix_identity(range(256)))}
    )
    manager._state_transition.update(
        1, {("g", 192): _token_prefix_identity(range(192))}
    )
    ticket = manager._state_transition.reserve(
        ("g", 192), _token_prefix_identity(range(192)), "new"
    )
    assert ticket is not None and not manager._factors


def test_stale_graph_completion_does_not_touch_replacement_pages():
    manager, _, tree = fixture()
    desire(manager, 128)
    old = captured(manager)
    manager.finish_state_installs("producer")
    newer = captured(manager)
    state = mock.Mock()
    pending = SimpleNamespace(
        state=state,
        profile_gpu_started=None,
        ticket=old,
        group="g",
        stop=128,
        ref=old.ref,
        scatter_graph=mock.Mock(),
    )
    manager._finish_graph_install(None, pending)
    pending.scatter_graph.replay.assert_not_called()
    state.reset.assert_called_once()
    assert manager._factors[("g", 128)] is newer


def test_publication_covers_existing_interior_tree_nodes():
    manager, _, tree = fixture()
    tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(array("q", range(80))), convreplay_restore_endpoint=80
        )
    )
    desire(manager, 128)
    record = captured(manager)
    assert manager._bind_online_factor(tree, ("g", 128), record, range(128), None)
    assert (
        len(
            tree.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", range(80))))
            ).device_indices
        )
        == 80
    )


def test_longer_replacement_waits_for_old_endpoint_readers():
    manager, _, tree = fixture()
    desire(manager, 96)
    old = captured(manager, 96)
    assert manager._bind_online_factor(tree, ("g", 96), old, range(96), None)
    assert manager.ensure_logical_factor_view(binding(old), 80)
    assert manager.acquire_route_lease("old-reader", "g", 80)
    desire(manager, 128)
    new = captured(manager, 128, "new-producer")
    assert not manager._bind_online_factor(tree, ("g", 128), new, range(128), None)
    assert new.phase == "binding"
    manager.finish_state_installs("new-producer")
    assert manager._factors[("g", 128)] is new
    manager.release_route_lease("old-reader")
    assert new.phase == "ready"
    assert manager.ensure_logical_factor_view(binding(new), 80)
    assert (
        manager._factors[("g", 80)].ref.pages[0].generation
        == new.ref.pages[0].generation
    )


def test_failed_restore_withdraws_binding_and_releases_after_lease():
    manager, _, tree = fixture()
    desire(manager, 128)
    record = captured(manager)
    assert manager._bind_online_factor(tree, ("g", 128), record, range(128), None)
    assert manager.acquire_route_lease("reader", "g", 128)
    with mock.patch.object(
        record.pool, "gather", create=True, side_effect=RuntimeError("injected failure")
    ):
        with pytest.raises(RuntimeError, match="injected failure"):
            manager._restore_factor_state("g", 128, materialize=False)
    assert not manager.has_logical_span(binding(record), 128)
    assert record.pool.available_pages == 28
    manager.release_route_lease("reader")
    assert not manager._factors and record.pool.available_pages == 32


def test_factor_capture_considers_shared_frontier_for_current_family_row():
    manager, _, tree = fixture()
    group = "online-frontier-shared"
    route = (group, 64)
    manager._states[route] = manager._states[("g", 64)]
    manager._state_replica_refs[route] = manager._state_replica_refs[("g", 64)]
    manager._state_prefix_identities[route] = _token_prefix_identity(range(64))
    factor = SimpleNamespace(source=64, stop=96, length=32, factor_id="factor")
    plan = SimpleNamespace(
        group_id=group, plan_id="frontier-test", factors=(factor,), endpoint_views=()
    )
    manager._runtime_plan_catalog.plans = {group: plan}
    batch = forward_batch([request(prefix=64, end=96)])
    batch.convreplay_prefix_tokens = [list(range(96))]
    batch.convreplay_online_groups = ["g"]
    manager._mixed_row_capture_enabled = True
    with mock.patch.object(
        manager._online_planner, "capture_prefix_matches", return_value=True
    ):
        manager._maybe_begin_planned_capture(batch)
    assert batch.convreplay_capture_groups == [group]
    assert batch.convreplay_capture_source == 64 and batch.convreplay_capture_stop == 96


def test_physical_state_lease_survives_retiring_factor_at_same_endpoint():
    manager, states, tree = fixture()
    desire(manager, 128)
    factor = captured(manager)
    assert manager._bind_online_factor(tree, ("g", 128), factor, range(128), None)
    assert manager.acquire_route_lease("factor-reader", "g", 128)
    manager._state_transition.update(
        1,
        {
            ("g", 64): _token_prefix_identity(range(64)),
            ("g", 128): _token_prefix_identity(range(128)),
        },
    )
    producer = request("state-producer", prefix=64, end=128)
    manager.prepare_state_only_batch([producer])
    fb = forward_batch([producer])
    manager.begin_capture(fb)
    manager.capture(fb)
    manager.register_tree_spans_for_request(tree, producer, array("q", range(128)))
    physical = manager._state_replica_refs[("g", 128)]
    manager._factor_transition.retire(("g", 128), factor)
    assert manager.acquire_route_lease("state-reader", "g", 128)
    assert manager._active_route_leases["state-reader"] == (None, None, physical)
    desire(manager, None)
    manager._state_transition.update(2, {("g", 64): _token_prefix_identity(range(64))})
    assert states.is_live(physical)
    manager.release_route_lease("state-reader")
    assert not states.is_live(physical)
    manager.release_route_lease("factor-reader")
