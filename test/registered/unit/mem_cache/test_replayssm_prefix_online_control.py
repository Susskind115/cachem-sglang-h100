from dataclasses import replace

import pytest
from sglang.srt.mem_cache.replayssm_prefix_online_control import (
    ReplaySSMChainWorkloadEstimator,
    ReplaySSMOnlineReplanCoordinator,
    ReplaySSMPlanAcceptance,
    ReplaySSMPlanAcceptanceConfig,
    ReplaySSMPlanMigrationEstimate,
    ReplaySSMPlanTransitionEstimate,
)
from sglang.srt.mem_cache.replayssm_prefix_planner import ReplaySSMPlannerConfig
from sglang.srt.mem_cache.replayssm_prefix_price_controller import (
    ReplaySSMGridPriceController,
)


def test_workload_estimator_reports_conditional_overlap_and_hit_intensity():
    estimator = ReplaySSMChainWorkloadEstimator(num_edges=2, decay=0.0)
    estimator.observe_overlap(1)
    estimator.observe_overlap(2, count=3)
    profile = estimator.advance_epoch(entry_opportunities=10)
    assert profile.probabilities == pytest.approx((0.0, 0.25, 0.75))
    assert profile.hit_intensity == pytest.approx(0.4)
    assert 0 < profile.confidence < 1


def test_workload_estimator_ewma_retains_history_and_decays_cold_intensity():
    estimator = ReplaySSMChainWorkloadEstimator(num_edges=2, decay=0.5)
    estimator.observe_overlap(2, count=4)
    first = estimator.advance_epoch(entry_opportunities=4)
    assert first.probabilities == pytest.approx((0.5, 0.0, 0.5))
    assert first.hit_intensity == pytest.approx(0.5)

    estimator.observe_overlap(2, count=4)
    second = estimator.advance_epoch(entry_opportunities=4)
    assert second.probabilities == pytest.approx((0.25, 0.0, 0.75))
    assert second.hit_intensity == pytest.approx(0.75)

    cold = estimator.advance_epoch(entry_opportunities=4)
    assert cold.probabilities == second.probabilities
    assert cold.hit_intensity == pytest.approx(0.375)


def test_workload_estimator_preview_is_request_visible_and_non_consuming():
    estimator = ReplaySSMChainWorkloadEstimator(num_edges=2, decay=0.0)
    estimator.observe_overlap(2)

    preview = estimator.preview_epoch(entry_opportunities=2)

    assert preview.probabilities == (0.0, 0.0, 1.0)
    assert preview.hit_intensity == pytest.approx(0.5)
    assert estimator.sample_mass == 1
    committed = estimator.advance_epoch(entry_opportunities=2)
    assert committed == preview
    assert estimator.sample_mass == 1


def _acceptance(**overrides):
    values = {
        "min_relative_gain": 0.05,
        "min_net_benefit": 1.0,
        "max_migration_bytes_per_epoch": 100,
        "min_plan_lifetime_epochs": 3,
    }
    values.update(overrides)
    return ReplaySSMPlanAcceptance(ReplaySSMPlanAcceptanceConfig(**values))


def test_plan_acceptance_applies_horizon_gain_and_migration_cost():
    decision = _acceptance().evaluate(
        ReplaySSMPlanTransitionEstimate(
            old_restore_cost=10.0,
            new_restore_cost=8.0,
            horizon_hits=10.0,
            migration_cost=3.0,
            migration_bytes=80,
        ),
        current_epoch=5,
        last_switch_epoch=1,
    )
    assert decision.accepted
    assert decision.net_benefit == pytest.approx(17.0)
    assert decision.relative_gain == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("estimate", "current_epoch", "reason"),
    [
        (
            ReplaySSMPlanTransitionEstimate(10, 9.8, 10, 0, 10),
            5,
            "relative_gain",
        ),
        (
            ReplaySSMPlanTransitionEstimate(10, 8, 1, 2, 10),
            5,
            "net_benefit",
        ),
        (
            ReplaySSMPlanTransitionEstimate(10, 8, 10, 0, 101),
            5,
            "migration_bytes",
        ),
        (
            ReplaySSMPlanTransitionEstimate(10, 8, 10, 0, 10),
            2,
            "minimum_lifetime",
        ),
    ],
)
def test_plan_acceptance_rejects_each_churn_guard(estimate, current_epoch, reason):
    decision = _acceptance().evaluate(
        estimate, current_epoch=current_epoch, last_switch_epoch=1
    )
    assert not decision.accepted
    assert decision.reason == reason


def test_memory_emergency_bypasses_only_minimum_lifetime():
    estimate = ReplaySSMPlanTransitionEstimate(10, 8, 10, 0, 10)
    assert (
        _acceptance()
        .evaluate(
            estimate,
            current_epoch=2,
            last_switch_epoch=1,
            memory_emergency=True,
        )
        .accepted
    )

    oversized = ReplaySSMPlanTransitionEstimate(10, 8, 10, 0, 101)
    decision = _acceptance().evaluate(
        oversized,
        current_epoch=2,
        last_switch_epoch=1,
        memory_emergency=True,
    )
    assert not decision.accepted
    assert decision.reason == "migration_bytes"


def test_online_replan_coordinator_accepts_budgeted_improvement_without_mutation():
    coordinator = ReplaySSMOnlineReplanCoordinator(
        price_controller=ReplaySSMGridPriceController((0.0, 2.0), (0.0,)),
        plan_acceptance=_acceptance(min_plan_lifetime_epochs=0),
    )
    problem = _controller_problem()
    planner_config = ReplaySSMPlannerConfig(2, 0.0, 0.0)
    current = ReplaySSMGridPriceController((2.0,), (0.0,)).solve(
        problems=(problem,),
        planner_config=planner_config,
        hbm_budget_bytes=0,
        dram_budget_bytes=0,
    )
    result = coordinator.replan(
        problems=(problem,),
        planner_config=planner_config,
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
        current=current,
        migration_estimator=lambda old, new: ReplaySSMPlanMigrationEstimate(1.0, 10),
        horizon_multiplier=10,
        current_epoch=5,
        last_switch_epoch=1,
    )
    assert result.acceptance.accepted
    assert result.candidate.predicted_restore_cost == 0
    assert current.predicted_restore_cost == 10


def test_online_replan_coordinator_treats_same_placement_as_unchanged():
    coordinator = ReplaySSMOnlineReplanCoordinator(
        price_controller=ReplaySSMGridPriceController((0.0,), (0.0,)),
        plan_acceptance=_acceptance(min_plan_lifetime_epochs=0),
    )
    problem = _controller_problem()
    planner_config = ReplaySSMPlannerConfig(2, 0.0, 0.0)
    current = ReplaySSMGridPriceController((0.0,), (0.0,)).solve(
        problems=(problem,),
        planner_config=planner_config,
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
    )
    result = coordinator.replan(
        problems=(problem,),
        planner_config=planner_config,
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
        current=replace(
            current, predicted_restore_cost=current.predicted_restore_cost + 1
        ),
        migration_estimator=lambda old, new: ReplaySSMPlanMigrationEstimate(1, 10),
        horizon_multiplier=10,
        current_epoch=5,
        last_switch_epoch=1,
    )
    assert not result.acceptance.accepted
    assert result.acceptance.reason == "unchanged"


def test_online_replan_accepts_equal_cost_resource_reclaim():
    coordinator = ReplaySSMOnlineReplanCoordinator(
        price_controller=ReplaySSMGridPriceController((1.0,), (0.0,)),
        plan_acceptance=_acceptance(min_plan_lifetime_epochs=0),
    )
    problem = _controller_problem()
    planner_config = ReplaySSMPlannerConfig(2, 0.0, 0.0)
    current = ReplaySSMGridPriceController((0.0,), (0.0,)).solve(
        problems=(problem,),
        planner_config=planner_config,
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
    )
    zero_profile_problem = replace(
        problem,
        profile=replace(problem.profile, hit_intensity=0.0),
    )
    result = coordinator.replan(
        problems=(zero_profile_problem,),
        planner_config=planner_config,
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
        current=replace(current, predicted_restore_cost=0.0),
        migration_estimator=lambda old, new: ReplaySSMPlanMigrationEstimate(0, 0),
        horizon_multiplier=10,
        current_epoch=5,
        last_switch_epoch=1,
    )
    assert result.acceptance.accepted
    assert result.acceptance.reason == "resource_reclaim"


def _controller_problem():
    from sglang.srt.mem_cache.replayssm_prefix_planner import (
        ReplaySSMPlannerCosts,
        ReplaySSMPlannerResourceUsage,
        ReplaySSMWorkloadProfile,
    )
    from sglang.srt.mem_cache.replayssm_prefix_price_controller import (
        ReplaySSMChainPlanningProblem,
    )

    return ReplaySSMChainPlanningProblem(
        profile=ReplaySSMWorkloadProfile((0.0, 1.0)),
        costs=ReplaySSMPlannerCosts(
            state_hbm_load=0,
            state_dram_load=0,
            factor_hbm=0,
            factor_dram=5,
            recompute=10,
            state_hbm_usage=ReplaySSMPlannerResourceUsage(100, 0),
            state_dram_usage=ReplaySSMPlannerResourceUsage(0, 100),
            factor_hbm_usage=ReplaySSMPlannerResourceUsage(10, 0),
            factor_dram_usage=ReplaySSMPlannerResourceUsage(0, 10),
            allow_state_hbm=False,
            allow_state_dram=False,
            allow_factor_dram=False,
        ),
    )
