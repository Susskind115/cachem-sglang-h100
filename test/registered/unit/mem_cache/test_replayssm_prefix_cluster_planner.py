import json
import time
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from sglang.srt.mem_cache.replayssm_prefix_cluster_online_runtime import (
    ReplaySSMClusterOnlinePlannerRuntime,
)
from sglang.srt.mem_cache.replayssm_prefix_cluster_planner import (
    ReplaySSMClusterPath,
    ReplaySSMClusterPlacementCosts,
    ReplaySSMClusterPlannerConfig,
    solve_cluster_placement,
)
from sglang.srt.mem_cache.replayssm_prefix_latency_profile import (
    load_replayssm_manual_layout,
)
from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMLatencyProfilePoint,
    ReplaySSMLatencyV3Model,
    ReplaySSMMILPClusterCandidate,
    ReplaySSMMILPClusterSnapshot,
    ReplaySSMMILPPlanningSnapshot,
)
from sglang.srt.mem_cache.replayssm_prefix_milp_solver import solve_snapshot
from sglang.srt.mem_cache.replayssm_prefix_online_runtime import (
    ReplaySSMOnlinePlannerRuntimeConfig,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMDesiredLayoutStore,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaTier,
)


def _block(value):
    return tuple(range(value, value + 16))


def _costs():
    return ReplaySSMClusterPlacementCosts(
        state_bytes=64,
        factor_bytes=16,
        state_load_ms=1.0,
        factor_replay_ms=1.0,
        recompute_ms=10.0,
    )


def test_cluster_solver_shares_anchor_and_prebranch_factor_blocks():
    shared = tuple(_block(index * 100) for index in range(5))
    paths = (
        ReplaySSMClusterPath(shared + (_block(1000),), (0, 0, 0, 0, 0, 0, 1)),
        ReplaySSMClusterPath(shared + (_block(2000),), (0, 0, 0, 0, 0, 0, 1)),
    )

    placement = solve_cluster_placement(
        paths,
        costs=_costs(),
        config=ReplaySSMClusterPlannerConfig(state_stride_blocks=4),
        hbm_budget_bytes=112,
        state_budget_bytes=64,
        factor_budget_bytes=48,
    )

    assert placement.state_prefixes == (tuple(sum(shared[:4], ())),)
    assert len(placement.factor_edges) == 3
    assert placement.hbm_bytes == 112
    assert placement.expected_restore_ms == 6


def test_exact_cluster_lane_matches_exhaustive_factor_target_choices():
    anchor = tuple(_block(index * 100) for index in range(4))
    tails = (_block(1000), _block(2000), _block(3000))
    paths = tuple(
        ReplaySSMClusterPath(anchor + (tail,), (0, 0, 0, 0, 0, weight))
        for tail, weight in zip(tails, (1, 2, 3), strict=True)
    )
    placement = solve_cluster_placement(
        paths,
        costs=_costs(),
        config=ReplaySSMClusterPlannerConfig(state_stride_blocks=4),
        hbm_budget_bytes=96,
        state_budget_bytes=64,
        factor_budget_bytes=32,
    )

    brute = min(
        (
            sum(
                weight * (2 if chosen else 11)
                for weight, chosen in zip((1, 2, 3), choices, strict=True)
            ),
            choices,
        )
        for choices in product((False, True), repeat=3)
        if sum(choices) <= 2
    )

    assert placement.expected_restore_ms == brute[0]
    assert placement.exact_windows == 1
    assert placement.heuristic_windows == 0


def test_zero_budget_returns_recompute_without_persistent_objects():
    path = ReplaySSMClusterPath(
        tuple(_block(index * 100) for index in range(8)),
        (0, 0, 0, 0, 0, 0, 0, 0, 1),
    )

    placement = solve_cluster_placement(
        (path,),
        costs=_costs(),
        config=ReplaySSMClusterPlannerConfig(state_stride_blocks=4),
        hbm_budget_bytes=0,
        state_budget_bytes=0,
        factor_budget_bytes=0,
    )

    assert placement.state_prefixes == ()
    assert placement.factor_edges == ()
    assert placement.expected_restore_ms == placement.baseline_restore_ms


class _Runtime:
    block = ReplaySSMPrefixBlockConfig(16, state_stride=64)
    state_capacity = 4

    def __init__(self):
        self.desired_store = ReplaySSMDesiredLayoutStore()
        self.layouts = []
        self.records = ()
        self.epoch = 0

    def allocate_plan_epoch(self):
        self.epoch += 1
        return self.epoch

    def reconcile(self, layout):
        self.desired_store.publish(layout)
        self.layouts.append(layout)
        return SimpleNamespace(complete=False)

    def snapshot(self):
        return SimpleNamespace(records=self.records)


def _compatibility():
    return ReplaySSMCompatibilityKey(
        model_id="model",
        model_revision="revision",
        tp_rank=0,
        tp_size=1,
        dtype="bf16",
        layer_group="gdn",
    )


def _online_config():
    return ReplaySSMOnlinePlannerRuntimeConfig(
        epoch_opportunities=2,
        estimator_decay=0.0,
        confidence_prior_mass=1.0,
        min_sample_mass=1.0,
        hbm_budget_bytes=80,
        dram_budget_bytes=0,
        state_bytes=64,
        factor_bytes=16,
        hbm_state_budget_bytes=64,
        hbm_factor_budget_bytes=16,
        dram_state_budget_bytes=0,
        dram_factor_budget_bytes=0,
        state_hbm_ms=1.0,
        state_dram_ms=10.0,
        factor_hbm_ms=1.0,
        factor_dram_ms=10.0,
        recompute_ms=10.0,
        cost_decay=0.5,
        lambda_hbm_values=(0.0,),
        lambda_dram_values=(0.0,),
        min_relative_gain=0.0,
        min_net_benefit=0.0,
        max_migration_bytes_per_epoch=1024,
        min_plan_lifetime_epochs=0,
        horizon_hits=1.0,
    )


def _latency_v3_profile():
    return tuple(
        ReplaySSMLatencyProfilePoint(recovery, factor, suffix, state, latency)
        for recovery, factor, suffix, state, latency in (
            (0, 0, 1, True, 30.0),
            (0, 0, 8, True, 32.0),
            (32, 0, 1, True, 50.0),
            (32, 16, 1, True, 45.0),
            (32, 32, 1, True, 42.0),
            (32, 0, 8, True, 52.0),
            (32, 16, 8, True, 47.0),
            (32, 32, 8, True, 44.0),
            (96, 0, 1, False, 90.0),
            (96, 16, 1, False, 80.0),
            (96, 96, 1, False, 70.0),
            (96, 0, 8, False, 92.0),
            (96, 16, 8, False, 82.0),
            (96, 96, 8, False, 72.0),
        )
    )


def _latency_v3_model():
    return ReplaySSMLatencyV3Model(
        endpoint_state_ms=((1, 30.0), (8, 32.0)),
        state_bucket_coefficients=(10.0, 2.0, -4.0, -2.0, 1.0),
        max_state_recovery_tokens=256,
        p95_error_ms=2.0,
    )


def test_latency_v3_objective_does_not_enable_rollout_by_itself():
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=_Runtime(),
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            milp_objective_mode="latency_v3",
            milp_latency_profile=_latency_v3_profile(),
            milp_latency_v3_model=_latency_v3_model(),
        ),
    )
    try:
        state = planner.internal_state()
        assert state["strategy"] == "planner_v3_cluster"
        assert state["milp_objective_mode"] == "latency_v3"
        assert planner._milp_worker is None
    finally:
        planner.shutdown()


def test_manual_layout_loader_reads_upper_bound_output(tmp_path):
    state = tuple(range(64))
    child = tuple(range(80))
    path = tmp_path / "manual.json"
    path.write_text(
        json.dumps(
            {
                "best_manual_layout": {
                    "namespace": "offline",
                    "state_prefixes": [state],
                    "factor_edges": [[state, child]],
                }
            }
        ),
        encoding="utf-8",
    )

    candidate = load_replayssm_manual_layout(str(path))

    assert candidate.namespace == "offline"
    assert candidate.state_prefixes == (state,)
    assert candidate.factor_edges == ((state, child),)


def test_manual_layout_installs_only_on_matching_cluster_and_stays_fixed():
    runtime = _Runtime()
    blocks = tuple(_block(index * 100) for index in range(6))
    state = tuple(sum(blocks[:4], ()))
    child = state + blocks[4]
    candidate = ReplaySSMMILPClusterCandidate(
        namespace="offline",
        state_prefixes=(state,),
        factor_edges=((state, child),),
    )
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=_online_config(),
        manual_candidate=candidate,
    )
    try:
        planner.resolve_chain(tuple(range(10_000, 10_096)), 96, None)
        assert planner.telemetry.manual_layout_root_misses == 1
        assert planner.telemetry.manual_layout_installs == 0

        tokens = tuple(sum(blocks, ()))
        chain = planner.resolve_chain(tokens, len(tokens), None)
        layout = runtime.desired_store.get(chain.namespace, _compatibility())
        assert layout is not None
        assert {node.token_length for node in layout.state_replicas} == {64}
        assert {edge.child.token_length for edge in layout.factor_replicas} == {80}
        assert planner.telemetry.manual_layout_installs == 1
        published = len(runtime.layouts)

        for _ in range(2):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=80,
                physical_recoverable_tokens=80,
                extra_key=None,
            )
        assert len(runtime.layouts) == published
        assert planner.telemetry.replans == 0
        assert planner.internal_state()["strategy"] == "planner_v3_cluster_manual"
        assert planner._milp_worker is None
    finally:
        planner.shutdown()


def test_manual_layout_rejects_configured_budget_overflow():
    state_a = tuple(range(64))
    state_b = tuple(range(128))
    candidate = ReplaySSMMILPClusterCandidate(
        namespace="offline",
        state_prefixes=(state_a, state_b),
        factor_edges=(),
    )

    with pytest.raises(ValueError, match="exceeds configured HBM budgets"):
        ReplaySSMClusterOnlinePlannerRuntime(
            runtime=_Runtime(),
            compatibility=_compatibility(),
            config=_online_config(),
            manual_candidate=candidate,
        )


def test_milp_worker_only_resumes_after_idle_grace():
    planner = ReplaySSMClusterOnlinePlannerRuntime.__new__(
        ReplaySSMClusterOnlinePlannerRuntime
    )
    planner.config = replace(_online_config(), milp_idle_grace_seconds=0.05)
    planner._milp_worker = Mock()
    planner._milp_idle_since = None
    planner._milp_idle_released = False

    planner.on_scheduler_busy()
    planner._milp_worker.suspend.assert_called_once_with()

    with patch(
        "sglang.srt.mem_cache.replayssm_prefix_cluster_online_runtime.time.monotonic",
        side_effect=(10.0, 10.04, 10.05, 10.10),
    ):
        planner.on_scheduler_idle()
        planner.on_scheduler_idle()
        planner._milp_worker.resume.assert_not_called()
        planner.on_scheduler_idle()
        planner.on_scheduler_idle()

    planner._milp_worker.resume.assert_called_once_with()
    planner.on_scheduler_busy()
    assert planner._milp_worker.suspend.call_count == 2


def test_zero_idle_grace_keeps_milp_worker_unmanaged():
    planner = ReplaySSMClusterOnlinePlannerRuntime.__new__(
        ReplaySSMClusterOnlinePlannerRuntime
    )
    planner.config = _online_config()
    planner._milp_worker = Mock()
    planner._milp_idle_since = None
    planner._milp_idle_released = False

    planner.on_scheduler_busy()
    planner.on_scheduler_idle()

    planner._milp_worker.suspend.assert_not_called()
    planner._milp_worker.resume.assert_not_called()


def test_idle_sleeper_forces_worker_resume_before_scheduler_parks():
    planner = ReplaySSMClusterOnlinePlannerRuntime.__new__(
        ReplaySSMClusterOnlinePlannerRuntime
    )
    planner.config = replace(_online_config(), milp_idle_grace_seconds=1.0)
    planner._milp_worker = Mock()
    planner._milp_idle_since = None
    planner._milp_idle_released = False

    planner.on_scheduler_busy()
    planner.on_scheduler_idle(force=True)

    planner._milp_worker.resume.assert_called_once_with()


def test_seed_registration_defers_full_telemetry_refresh_until_read():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=_online_config(),
    )
    tokens = tuple(sum((_block(index * 100) for index in range(5)), ()))
    chain = planner.resolve_chain(tokens, len(tokens), None)
    node = ReplaySSMLogicalNodeId(chain.namespace, "seed", len(tokens))
    refresh = Mock(wraps=planner._refresh_telemetry)
    planner._refresh_telemetry = refresh

    planner.register_seed_plan(chain=chain, node=node)

    refresh.assert_not_called()
    assert planner.telemetry.bootstrap_plans_registered == 1
    state = planner.internal_state()
    refresh.assert_called_once_with()
    assert state["tracked_clusters"] == 1
    assert state["tracked_trajectories"] == 1


def test_resolve_chain_reuses_normalized_full_length_token_tuple():
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=_Runtime(),
        compatibility=_compatibility(),
        config=_online_config(),
    )
    tokens = tuple(sum((_block(index * 100) for index in range(5)), ()))

    chain = planner.resolve_chain(tokens, len(tokens), None)

    assert chain.token_ids is tokens


def test_online_cluster_groups_divergent_paths_and_publishes_shared_layout():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=_online_config(),
    )
    shared = tuple(sum((_block(index * 100) for index in range(5)), ()))
    first = shared + _block(1000)
    second = shared + _block(2000)

    first_chain = planner.resolve_chain(first, len(first), None)
    second_chain = planner.resolve_chain(second, len(second), None)
    assert first_chain.namespace == second_chain.namespace
    assert first_chain.trajectory_id != second_chain.trajectory_id
    assert second_chain.registry_matched_tokens == 0

    planner.observe_request(
        token_ids=first,
        lexical_matched_tokens=0,
        physical_recoverable_tokens=0,
        extra_key=None,
    )
    second_chain = planner.resolve_chain(second, len(second), None)
    assert second_chain.registry_matched_tokens == 80
    planner.observe_request(
        token_ids=second,
        lexical_matched_tokens=0,
        physical_recoverable_tokens=0,
        extra_key=None,
    )

    assert planner.telemetry.replans == 1
    assert planner.telemetry.accepted_plans == 1
    assert planner.telemetry.branch_nodes == 1
    assert len(runtime.layouts) == 1
    assert len(runtime.layouts[0].state_replicas) == 1
    assert len(runtime.layouts[0].factor_replicas) == 1
    assert planner.telemetry.pending_objects == 2


def test_milp_shadow_reprices_partial_factor_without_publishing_candidate():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            horizon_hits=32.0,
            milp_factor_min_observations=1,
            milp_partial_factor_min_observations=1,
        ),
        milp_shadow=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    try:
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        published_layouts = len(runtime.layouts)
        deadline = time.monotonic() + 30
        while (
            planner.telemetry.milp_last_fast_objective_ms <= 0
            and time.monotonic() < deadline
        ):
            planner.poll_async()
            time.sleep(0.01)

        assert planner.telemetry.milp_optimal_results == 1
        assert planner.telemetry.milp_last_fast_objective_ms == 42
        assert planner.telemetry.milp_last_candidate_objective_ms == 24
        assert planner.telemetry.milp_last_relative_gain == 3 / 7
        assert len(runtime.layouts) == published_layouts
        assert planner.internal_state()["strategy"] == "planner_v3_cluster_milp_shadow"
    finally:
        planner.shutdown()


def test_latency_v3_shadow_solves_without_publishing_candidate():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            milp_factor_min_observations=1,
            milp_objective_mode="latency_v3",
            milp_latency_profile=_latency_v3_profile(),
            milp_latency_v3_model=_latency_v3_model(),
        ),
        milp_shadow=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    try:
        for _ in range(4):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(tokens),
                physical_recoverable_tokens=64,
                extra_key=None,
            )
        published_layouts = len(runtime.layouts)
        deadline = time.monotonic() + 30
        while planner.telemetry.milp_results < 1 and time.monotonic() < deadline:
            planner.poll_async()
            time.sleep(0.01)

        state = planner.internal_state()
        assert planner.telemetry.milp_optimal_results == 1
        assert len(runtime.layouts) == published_layouts
        assert state["strategy"] == "planner_v3_cluster_milp_shadow"
        assert state["milp_objective_mode"] == "latency_v3"
        assert state["milp_cost_version"] == 3
        assert state["milp_last_guard_reason"] == "shadow_only"
        assert state["milp_last_model_uncertainty_ms"] > 0
        diff_fields = (
            "milp_last_candidate_states_added",
            "milp_last_candidate_states_removed",
            "milp_last_candidate_factors_added",
            "milp_last_candidate_factors_removed",
        )
        assert all(state[field] >= 0 for field in diff_fields)
    finally:
        planner.shutdown()


def test_latency_v3_authoritative_rejects_candidate_below_net_benefit_guard():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            min_relative_gain=0.05,
            min_net_benefit=1_000_000.0,
            milp_factor_min_observations=1,
            milp_objective_mode="latency_v3",
            milp_latency_profile=_latency_v3_profile(),
            milp_latency_v3_model=_latency_v3_model(),
        ),
        milp_authoritative=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    try:
        for _ in range(4):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(tokens),
                physical_recoverable_tokens=64,
                extra_key=None,
            )
        published_layouts = len(runtime.layouts)
        deadline = time.monotonic() + 30
        while planner.telemetry.milp_results < 1 and time.monotonic() < deadline:
            planner.poll_async()
            time.sleep(0.01)

        assert planner.telemetry.milp_optimal_results == 1
        assert planner.telemetry.milp_last_net_benefit_ms > 0
        assert planner.telemetry.milp_net_benefit_guard_rejections == 1
        assert planner.telemetry.milp_last_guard_reason == "net_benefit_guard"
        assert planner.telemetry.milp_authoritative_accepts == 0
        assert len(runtime.layouts) == published_layouts
    finally:
        planner.shutdown()


def test_latency_v3_authoritative_requires_guarded_rollout_thresholds():
    with pytest.raises(ValueError, match="guarded authoritative"):
        ReplaySSMClusterOnlinePlannerRuntime(
            runtime=_Runtime(),
            compatibility=_compatibility(),
            config=replace(
                _online_config(),
                min_relative_gain=0.0,
                min_net_benefit=0.0,
                milp_objective_mode="latency_v3",
                milp_latency_profile=_latency_v3_profile(),
                milp_latency_v3_model=_latency_v3_model(),
            ),
            milp_authoritative=True,
        )


def test_latency_v3_authoritative_rejects_nonoptimal_solver_result():
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=_Runtime(),
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            min_relative_gain=0.05,
            min_net_benefit=1.0,
            milp_objective_mode="latency_v3",
            milp_latency_profile=_latency_v3_profile(),
            milp_latency_v3_model=_latency_v3_model(),
        ),
        milp_authoritative=True,
    )
    try:
        planner._handle_milp_result(
            SimpleNamespace(
                snapshot_epoch=1,
                status="limit",
                success=True,
                candidates=(),
                cost_version=3,
            )
        )

        assert planner.telemetry.milp_limited_results == 1
        assert planner.telemetry.milp_v3_nonoptimal_guard_rejections == 1
        assert planner.telemetry.milp_last_guard_reason == "solver_not_optimal"
        assert planner.telemetry.milp_authoritative_accepts == 0
    finally:
        planner.shutdown()


def test_milp_result_older_than_control_epoch_limit_is_rejected():
    runtime = _Runtime()
    config = _online_config()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=config,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    planner.observe_request(
        token_ids=tokens,
        lexical_matched_tokens=0,
        physical_recoverable_tokens=0,
        extra_key=None,
    )
    planner.observe_request(
        token_ids=tokens,
        lexical_matched_tokens=0,
        physical_recoverable_tokens=0,
        extra_key=None,
    )
    cluster = next(iter(planner._clusters.values()))
    cluster_snapshot = planner._milp_cluster_snapshot(cluster)
    snapshot = ReplaySSMMILPPlanningSnapshot(
        snapshot_epoch=1,
        control_epoch=planner._control_epoch,
        topology_hash=planner._milp_topology_hash((cluster_snapshot,)),
        cost_version=planner._milp_cost_version,
        clusters=(cluster_snapshot,),
        state_stride_blocks=4,
        state_bytes=config.state_bytes,
        factor_bytes=config.factor_bytes,
        hbm_budget_bytes=config.hbm_budget_bytes,
        state_budget_bytes=config.hbm_state_budget_bytes,
        factor_budget_bytes=config.hbm_factor_budget_bytes,
        state_load_ms=config.state_hbm_ms,
        factor_replay_ms=config.factor_hbm_ms,
        recompute_ms=config.recompute_ms,
    )
    result = solve_snapshot(snapshot)
    planner._control_epoch += config.milp_max_snapshot_age_epochs + 1

    planner._handle_milp_result(result)

    assert planner.telemetry.milp_stale_rejections == 1
    assert planner.telemetry.milp_last_fast_objective_ms == 0


def test_milp_advisory_adds_factor_without_changing_state_placement():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            horizon_hits=32.0,
            milp_factor_min_observations=1,
        ),
        milp_advisory=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    try:
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        fast_layout = runtime.layouts[-1]
        deadline = time.monotonic() + 30
        while (
            planner.telemetry.milp_advisory_accepts < 1
            and time.monotonic() < deadline
        ):
            planner.poll_async()
            time.sleep(0.01)

        advisory_layout = runtime.layouts[-1]
        assert planner.telemetry.milp_advisory_accepts == 1
        assert planner.telemetry.milp_advisory_factors_added == 1
        assert advisory_layout.state_replicas == fast_layout.state_replicas
        assert len(fast_layout.factor_replicas) == 0
        assert len(advisory_layout.factor_replicas) == 1
        assert planner.internal_state()["strategy"] == (
            "planner_v3_cluster_milp_advisory"
        )
    finally:
        planner.shutdown()


def test_milp_authoritative_prunes_factors_before_state_swap_and_finalizes():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(_online_config(), milp_factor_min_observations=1),
        milp_authoritative=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(8)), ()))
    try:
        chain = planner.resolve_chain(tokens, len(tokens), None)
        cluster = planner._clusters_by_namespace[chain.namespace]
        state_64 = tokens[:64]
        state_128 = tokens[:128]
        factor = (state_64, tokens[:80])
        current = ReplaySSMMILPClusterCandidate(
            namespace=cluster.namespace,
            state_prefixes=(state_64,),
            factor_edges=(factor,),
        )
        runtime.reconcile(planner._candidate_layout(cluster, current))
        snapshot = ReplaySSMMILPClusterSnapshot(
            namespace=cluster.namespace,
            paths=(),
            current_state_prefixes=current.state_prefixes,
            current_factor_edges=current.factor_edges,
        )
        target = ReplaySSMMILPClusterCandidate(
            namespace=cluster.namespace,
            state_prefixes=(state_128,),
            factor_edges=(),
        )

        planner._apply_milp_authoritative(
            (snapshot,), {cluster.namespace: target}
        )

        prune, transition = runtime.layouts[-2:]
        assert not prune.factor_replicas
        assert not transition.factor_replicas
        assert {node.token_length for node in transition.state_replicas} == {64, 128}
        prepared = planner.prepare_state_swap(layout=transition, node=next(
            node for node in transition.state_replicas if node.token_length == 128
        ))
        assert prepared is not None
        revised, victim = prepared
        assert victim.node.token_length == 64
        planner.commit_state_swap(layout=revised, victim=victim)
        assert {node.token_length for node in runtime.layouts[-1].state_replicas} == {
            128
        }
        assert planner.telemetry.milp_authoritative_accepts == 1
        assert planner.telemetry.milp_authoritative_states_added == 1
        assert planner.telemetry.milp_authoritative_states_removed == 1
        assert planner.telemetry.milp_authoritative_factors_removed == 1
        assert planner.internal_state()["strategy"] == (
            "planner_v3_cluster_milp_authoritative"
        )
    finally:
        planner.shutdown()


def test_milp_authoritative_direct_replaces_infeasible_state_transition_peak():
    runtime = _Runtime()
    runtime.shared_layout_fits = lambda layouts: all(
        len(layout.state_replicas) <= 2 for layout in layouts
    )
    runtime._state_pool = SimpleNamespace(shared_store=object())
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            hbm_budget_bytes=128,
            hbm_state_budget_bytes=128,
            hbm_factor_budget_bytes=0,
            milp_recovery_mode="selected",
            milp_objective_mode="latency_v2",
            milp_latency_profile=_latency_v3_profile(),
        ),
        milp_authoritative=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(12)), ()))
    try:
        for _ in range(2):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=0,
                physical_recoverable_tokens=0,
                extra_key=None,
            )
        chain = planner.resolve_chain(tokens, len(tokens), None)
        cluster = planner._clusters_by_namespace[chain.namespace]
        state_64 = tokens[:64]
        state_128 = tokens[:128]
        state_192 = tokens[:192]
        current = ReplaySSMMILPClusterCandidate(
            namespace=cluster.namespace,
            state_prefixes=(state_64, state_128),
            factor_edges=(),
        )
        current_layout = planner._candidate_layout(cluster, current)
        current_layout = ReplaySSMDesiredLayout(
            epoch=runtime.allocate_plan_epoch(),
            namespace=current_layout.namespace,
            compatibility=current_layout.compatibility,
            block=current_layout.block,
            state_replicas=current_layout.state_replicas,
            factor_replicas=current_layout.factor_replicas,
            endpoint_states=current_layout.endpoint_states,
            endpoint_factors=current_layout.endpoint_factors,
            factor_page_groups=current_layout.factor_page_groups,
        )
        runtime.reconcile(current_layout)
        runtime.records = tuple(
            SimpleNamespace(
                handle=SimpleNamespace(
                    kind=ReplaySSMReplicaKind.STATE,
                    tier=ReplaySSMReplicaTier.HBM,
                ),
                compatibility=planner.compatibility,
                logical_id=node,
            )
            for node in current_layout.state_replicas
        )
        snapshot = planner._milp_cluster_snapshot(cluster)
        assert snapshot is not None
        assert snapshot.current_state_prefixes == current.state_prefixes
        planner._milp_cluster_snapshot = lambda item: (
            snapshot if item is cluster else None
        )
        planner._repair_milp_candidate_for_tail = lambda *_args, **_kwargs: None
        planner._selected_admission_costs = lambda: (0.0, 0.0)
        planner._predicted_tail_regresses = lambda *_args, **_kwargs: False
        planner._milp_submission_contexts[1] = {
            "history_ids": {
                cluster.namespace: tuple(sorted(cluster.trajectories)),
            },
            "topologies": {
                cluster.namespace: planner._snapshot_topology_shape(snapshot),
            },
            "residents": {
                cluster.namespace: planner._snapshot_resident_shape(snapshot),
            },
        }
        target = ReplaySSMMILPClusterCandidate(
            namespace=cluster.namespace,
            state_prefixes=(state_64, state_192),
            factor_edges=(),
        )
        result = SimpleNamespace(
            snapshot_epoch=1,
            control_epoch=planner._control_epoch,
            topology_hash=planner._milp_topology_hash((snapshot,), demand_only=True),
            cost_version=planner._milp_cost_version,
            status="optimal",
            success=True,
            candidates=(target,),
        )

        planner._handle_milp_result(result)

        assert planner.telemetry.milp_last_candidate_state_lengths == (64, 192)
        assert planner.telemetry.milp_last_guard_reason == "accepted"
        assert planner.telemetry.milp_last_transition_mode == "direct"
        assert planner.telemetry.milp_transition_capacity_rejections == 0
        assert planner.telemetry.shared_transition_direct_replaces == 1
        assert planner.telemetry.milp_authoritative_accepts == 1
        assert len(runtime.layouts) == 4
        assert {node.token_length for node in runtime.layouts[-2].state_replicas} == {
            64,
        }
        assert {node.token_length for node in runtime.layouts[-1].state_replicas} == {
            64,
            192,
        }
    finally:
        planner.shutdown()


def test_milp_authoritative_builds_and_validates_none_endpoint_binding():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(_online_config(), milp_deferred_min_tokens=1),
        milp_authoritative=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(8)), ()))
    try:
        chain = planner.resolve_chain(tokens, len(tokens), None)
        cluster = planner._clusters_by_namespace[chain.namespace]
        source_prefix = tokens[:64]
        candidate = ReplaySSMMILPClusterCandidate(
            namespace=cluster.namespace,
            state_prefixes=(source_prefix,),
            factor_edges=(),
        )
        target = planner._candidate_layout(cluster, candidate)
        cluster.target_layout = target
        runtime.reconcile(target)
        runtime.has_state_binding = lambda binding: (
            binding.node.token_length == 64
        )

        deferred = planner.prepare_deferred_prefix_binding(
            token_ids=tokens, target_length=128, extra_key=None
        )

        assert deferred is not None
        assert deferred.source.node.token_length == 64
        assert deferred.target.node.token_length == 128
        assert planner.validate_deferred_prefix_binding(deferred)
    finally:
        planner.shutdown()


def test_milp_snapshot_starts_at_observation_threshold_on_changing_topology():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            epoch_opportunities=8,
            milp_factor_min_observations=8,
        ),
        milp_shadow=True,
    )
    shared = _block(0)
    try:
        for request_index in range(7):
            tokens = shared + tuple(
                sum(
                    (
                        _block(1000 * request_index + index * 100)
                        for index in range(1, 6)
                    ),
                    (),
                )
            )
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(shared),
                physical_recoverable_tokens=0,
                extra_key=None,
            )
        assert planner.telemetry.milp_snapshots_submitted == 0

        tokens = shared + tuple(
            sum((_block(8000 + index * 100) for index in range(1, 6)), ())
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=len(shared),
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        assert planner.telemetry.milp_snapshots_submitted == 1
        assert planner.telemetry.milp_topology_deferred == 0

        for request_index in range(8, 16):
            tokens = shared + tuple(
                sum(
                    (
                        _block(1000 * request_index + index * 100)
                        for index in range(1, 6)
                    ),
                    (),
                )
            )
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(shared),
                physical_recoverable_tokens=0,
                extra_key=None,
            )
        assert planner.telemetry.milp_snapshots_submitted == 2
    finally:
        planner.shutdown()


def test_milp_snapshot_skips_unchanged_topology_duplicates():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            milp_factor_min_observations=1,
        ),
        milp_shadow=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    try:
        for _ in range(2):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(tokens),
                physical_recoverable_tokens=0,
                extra_key=None,
            )
        assert planner.telemetry.milp_snapshots_submitted == 1

        for _ in range(2):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(tokens),
                physical_recoverable_tokens=0,
                extra_key=None,
            )
        assert planner.telemetry.milp_snapshots_submitted == 1
        assert (
            planner.telemetry.milp_duplicate_snapshot_skips
            + planner.telemetry.milp_refresh_deferred
            == 1
        )
    finally:
        planner.shutdown()


def test_milp_snapshot_refreshes_stable_topology_after_age_interval():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            milp_factor_min_observations=1,
            milp_max_snapshot_age_epochs=2,
        ),
        milp_shadow=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    try:
        for _ in range(2):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(tokens),
                physical_recoverable_tokens=0,
                extra_key=None,
            )
        assert planner.telemetry.milp_snapshots_submitted == 1

        for _ in range(8):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=len(tokens),
                physical_recoverable_tokens=0,
                extra_key=None,
            )

        assert planner.telemetry.milp_snapshots_submitted == 2
    finally:
        planner.shutdown()


def test_milp_factor_solve_waits_for_observation_break_even():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(_online_config(), horizon_hits=32.0),
        milp_advisory=True,
    )
    tokens = tuple(sum((_block(index * 100) for index in range(6)), ()))
    try:
        for _ in range(4):
            planner.observe_request(
                token_ids=tokens,
                lexical_matched_tokens=0,
                physical_recoverable_tokens=0,
                extra_key=None,
            )
        assert planner.telemetry.milp_snapshots_submitted == 0
        assert planner.telemetry.milp_factor_solve_deferred == 2
        assert planner.telemetry.milp_advisory_accepts == 0
    finally:
        planner.shutdown()


def test_partial_factor_advisory_is_rejected_before_observation_break_even():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            horizon_hits=128.0,
            milp_factor_min_observations=1,
        ),
        milp_advisory=True,
    )
    tokens = tuple(range(71))
    try:
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=71,
            physical_recoverable_tokens=64,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=71,
            physical_recoverable_tokens=64,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=71,
            physical_recoverable_tokens=64,
            extra_key=None,
        )
        deadline = time.monotonic() + 30
        while planner.telemetry.milp_results < 1 and time.monotonic() < deadline:
            planner.poll_async()
            time.sleep(0.01)

        assert planner.telemetry.milp_optimal_results == 1
        assert planner.telemetry.milp_advisory_accepts == 0
        assert planner.telemetry.milp_partial_factors_observation_rejected >= 1
        assert all(not layout.factor_replicas for layout in runtime.layouts)
    finally:
        planner.shutdown()


def test_milp_advisory_publishes_exact_seven_token_factor_span():
    runtime = _Runtime()
    planner = ReplaySSMClusterOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compatibility(),
        config=replace(
            _online_config(),
            horizon_hits=128.0,
            milp_factor_min_observations=1,
            milp_partial_factor_min_observations=1,
        ),
        milp_advisory=True,
    )
    tokens = tuple(range(71))
    try:
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=71,
            physical_recoverable_tokens=64,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=71,
            physical_recoverable_tokens=64,
            extra_key=None,
        )
        planner.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=71,
            physical_recoverable_tokens=64,
            extra_key=None,
        )
        deadline = time.monotonic() + 30
        while (
            planner.telemetry.milp_advisory_accepts < 1
            and time.monotonic() < deadline
        ):
            planner.poll_async()
            time.sleep(0.01)

        layout = runtime.layouts[-1]
        partial_edges = tuple(layout.endpoint_factors)
        assert planner.telemetry.milp_advisory_accepts == 1
        assert len(partial_edges) == 1
        assert partial_edges[0].parent.token_length == 64
        assert partial_edges[0].child.token_length == 71
        assert partial_edges[0].token_length == 7
        assert planner.telemetry.milp_last_fast_objective_ms == 10.75
        assert planner.telemetry.milp_last_candidate_objective_ms == 2.875
    finally:
        planner.shutdown()
