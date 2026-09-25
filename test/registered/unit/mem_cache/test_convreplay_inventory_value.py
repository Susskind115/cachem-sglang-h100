"""Resident-aware action costs and consistent State-only valuation."""

from types import SimpleNamespace
from dataclasses import replace
from unittest import mock

import pytest
import torch

from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import (
    DemandRow,
    FactorCandidate,
    FamilyPlanInput,
    RESTORE_CURVE,
    UnifiedFamilyStats,
    UnifiedPlannerConfig,
    UnifiedRuntimeFamily,
    UnifiedValuePlanner,
    route_runtime,
    runtime_units,
)
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayFactorPool,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
    _ReadyConvReplayFactor,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMStateReplicaPool
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId


def solver(**config):
    return UnifiedValuePlanner(
        restore_table=RESTORE_CURVE, config=UnifiedPlannerConfig(**config)
    )


def test_state_prefilter_and_portfolio_have_identical_cost():
    core = solver()
    rows = (DemandRow(448, 64, 1),)
    assert core.state_active(rows, (448,), expected_native=320) == 64
    assert (
        core._portfolio_active(
            rows, (448,), (), expected_native=320, illegal_endpoint_penalty_tokens=0
        )
        == 64
    )


def test_state_only_never_builds_or_scores_factor_candidates():
    core = solver(enable_factors=False, prior_strength=0, max_state_count=2)
    data = FamilyPlanInput(
        UnifiedFamilyStats("g", 2, {(320, 64): 1, (448, 64): 1}), 448, (), 2, 0, True
    )
    with mock.patch.object(
        core,
        "factor_chain_candidate",
        side_effect=AssertionError("State-only queried Factor costs"),
    ):
        options = core.build_family_options(data, UnifiedRuntimeFamily("g"))
    assert options
    assert all(not o.factors and o.restore_ms == 0 for o in options)
    assert next(o for o in options if o.states == (320, 448)).layout_active_tokens == 64


def inventory_fixture(include_pending=True):
    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace())
    pool = ReplaySSMStateReplicaPool(
        capacity=4,
        active_temporal=torch.zeros(1, 4, 2, 2),
        active_conv=[torch.zeros(1, 4, 2, 4)],
    )
    manager.materialized_state_pool = pool
    ref = pool.capture(active_slot=0)
    manager._state_replica_refs[("g", 256)] = ref
    manager._states[("g", 256)] = (torch.empty(0), torch.empty(0))
    manager._state_prefix_identities[("g", 256)] = "content-g-256"
    manager._state_ready_events[("g", 256)] = mock.Mock(
        query=mock.Mock(side_effect=AssertionError("GPU query"))
    )
    if include_pending:
        manager._state_replica_refs[("g", 384)] = pool.reserve()
    factors = ReplaySSMConvReplayFactorPool(page_capacity=16)
    node = lambda length: ReplaySSMLogicalNodeId("g", str(length), length)
    parent = factors.publish(ReplaySSMConvReplayFactorDescriptor(node(256), node(320)))
    view = factors.publish_view(parent, node(288))
    manager._factors[("g", 320)] = _ReadyConvReplayFactor(
        factors, parent, manager._state_ready_events[("g", 256)], "content-g-320"
    )
    manager._factors[("g", 288)] = _ReadyConvReplayFactor(
        factors, view, None, "content-g-320"
    )
    manager.shared_factor_pool = factors
    if include_pending:
        pending = factors.reserve(
            ReplaySSMConvReplayFactorDescriptor(node(384), node(448))
        )
        manager._pending_graph_installs = [
            SimpleNamespace(
                group="g",
                source=384,
                stop=448,
                ref=pending,
                endpoints=(448,),
                prefix_identity="content-g-448",
            )
        ]
    return manager, pool, factors, parent


def test_inventory_separates_ready_and_pending_and_deduplicates_pages():
    manager, pool, _, _ = inventory_fixture()
    snap = manager.planner_inventory()["g"]
    assert set(snap.states) == {256}
    assert snap.pending_states == {384}
    assert set(snap.factors) == {(256, 288), (256, 320)}
    assert set(snap.pending_factors) == {(384, 448)}
    # Two State slots and eight distinct Factor pages; the prefix view adds none.
    assert runtime_units(snap) == 3
    result = route_runtime(
        snap,
        position=0,
        token_count=512,
        prefix_legal_limit=448,
        baseline_cached_tokens=0,
    )
    assert result["endpoint"] == 320
    assert result["endpoint"] != 448
    assert (
        route_runtime(
            snap,
            position=0,
            token_count=400,
            prefix_legal_limit=304,
            baseline_cached_tokens=0,
        )["endpoint"]
        == 304
    )
    manager._state_ready_events[("g", 256)].query.assert_not_called()
    pool.release_cache(manager._state_replica_refs[("g", 256)])
    newer = manager.planner_inventory()["g"]
    assert not newer.states
    assert not newer.factors
    assert set(snap.states) == {256}


def test_installed_and_pending_objects_are_not_charged_again():
    manager, _, _, _ = inventory_fixture()
    snap = manager.planner_inventory()["g"]
    core = solver(retire_cost_ms=0)
    old = FactorCandidate(256, 320, 4, (320,))
    new = FactorCandidate(384, 448, 4, (448,))
    assert core._action_cost(snap, (256,), (old,), capture_row_available=True) == 0
    assert core._action_cost(snap, (384,), (new,), capture_row_available=False) == 0
    assert core._action_cost(snap, (512,), (), capture_row_available=True) == 2


def test_publication_moves_pending_objects_to_usable_inventory():
    manager, pool, factors, _ = inventory_fixture()
    before = manager.planner_inventory()["g"]
    pool.publish_reserved(manager._state_replica_refs[("g", 384)])
    manager._states[("g", 384)] = (torch.empty(0), torch.empty(0))
    pending = manager._pending_graph_installs.pop()
    ready = factors.mark_ready(pending.ref)
    manager._factors[("g", 448)] = _ReadyConvReplayFactor(
        factors, ready, None, pending.prefix_identity
    )
    after = manager.planner_inventory()["g"]
    assert after.pending_states == set()
    assert after.pending_factors == {}
    assert set(after.states) == {256, 384}
    assert (
        route_runtime(
            after,
            position=0,
            token_count=512,
            prefix_legal_limit=448,
            baseline_cached_tokens=0,
        )["endpoint"]
        == 448
    )
    assert runtime_units(after) == runtime_units(before) == 3
    assert before.pending_states == {384}


def test_factor_views_are_not_charged_as_separate_retirements():
    manager, _, _, _ = inventory_fixture()
    snap = manager.planner_inventory()["g"]
    core = solver()
    assert core._action_cost(
        snap, (256,), (), capture_row_available=True
    ) == pytest.approx(0.05)
    prefix = FactorCandidate(256, 288, 2, (288,))
    assert core._action_cost(snap, (256,), (prefix,), capture_row_available=True) == 0


def test_runtime_observation_passes_real_registered_inventory():
    manager, _, _, _ = inventory_fixture()
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    prompt = list(range(448))
    planner.observe(prompt)
    group = planner.last_event["family_id"]
    for attr in (
        "_states",
        "_state_replica_refs",
        "_state_prefix_identities",
        "_state_ready_events",
        "_factors",
    ):
        setattr(
            manager,
            attr,
            {
                (group, endpoint): value
                for (_, endpoint), value in getattr(manager, attr).items()
            },
        )
    manager._pending_graph_installs[0].group = group
    manager._online_planner = planner
    core = planner._unified_planner
    with mock.patch.object(
        core, "build_family_options", wraps=core.build_family_options
    ) as build, mock.patch.object(manager, "_get_state_transition", return_value=None):
        manager._observe_online_request(prompt)
    stock = next(
        call.args[1]
        for call in build.call_args_list
        if call.args[0].family.family_id == group
    )
    assert stock.states == {256: 0}
    assert stock.pending_states == {384}
    assert runtime_units(stock) == 3


def test_online_solver_receives_supplied_inventory_and_invalidates_cached_costs():
    planner = ConvReplayOnlinePlanner(
        policy="unified", min_join_tokens=256, enable_factors=False
    )
    # Fix the test budget so inventory changes affect fees, not layout size.
    planner._unified_planner.config = replace(
        planner._unified_planner.config, max_state_count=1
    )
    first = list(range(448))
    planner.observe(first)
    group = planner.last_event["family_id"]
    stock = UnifiedRuntimeFamily(group, states={384: 0})
    core = planner._unified_planner
    with mock.patch.object(
        core, "build_family_options", wraps=core.build_family_options
    ) as build:
        planner.observe(first, runtimes={group: stock})
        assert any(call.args[1] is stock for call in build.call_args_list)
    other = list(range(1000, 1448))
    previous = planner.observe(other, runtimes={group: stock})
    changed = UnifiedRuntimeFamily(group, states={448: 0})
    with mock.patch.object(
        core, "build_family_options", wraps=core.build_family_options
    ) as build:
        current = planner.observe(other, runtimes={group: changed})
        assert any(
            call.args[0].family.family_id == group and call.args[1] is changed
            for call in build.call_args_list
        )
    old_plan = next(p for p in previous.plans if p.group_id == group)
    new_plan = next(p for p in current.plans if p.group_id == group)
    assert (
        old_plan.selected_lattice_states == new_plan.selected_lattice_states == (448,)
    )
    assert (
        new_plan.expected_benefit.planned_value_ms
        > old_plan.expected_benefit.planned_value_ms
    )
