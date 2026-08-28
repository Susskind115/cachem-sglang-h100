import random

import pytest

from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMEdgeMode,
    ReplaySSMPlannerConfig,
    ReplaySSMPlannerCosts,
    ReplaySSMPlannerResourceUsage,
    ReplaySSMWorkloadProfile,
)
from sglang.srt.mem_cache.replayssm_prefix_price_controller import (
    ReplaySSMChainPlanningProblem,
    ReplaySSMDualPriceController,
    ReplaySSMDualPriceControllerConfig,
    ReplaySSMGridPriceController,
)


def _problem(*, hit_intensity=1.0):
    return ReplaySSMChainPlanningProblem(
        profile=ReplaySSMWorkloadProfile((0.0, 1.0), hit_intensity=hit_intensity),
        costs=ReplaySSMPlannerCosts(
            state_hbm_load=0.0,
            state_dram_load=0.0,
            factor_hbm=0.0,
            factor_dram=5.0,
            recompute=10.0,
            state_hbm_usage=ReplaySSMPlannerResourceUsage(hbm_bytes=100),
            state_dram_usage=ReplaySSMPlannerResourceUsage(dram_bytes=100),
            factor_hbm_usage=ReplaySSMPlannerResourceUsage(hbm_bytes=10),
            factor_dram_usage=ReplaySSMPlannerResourceUsage(dram_bytes=10),
            allow_state_hbm=False,
            allow_state_dram=False,
            allow_factor_dram=False,
        ),
    )


def _planner_config(generation=0):
    return ReplaySSMPlannerConfig(
        search_window=2,
        lambda_hbm=0.0,
        lambda_dram=0.0,
        generation=generation,
    )


def _tiered_problem():
    return ReplaySSMChainPlanningProblem(
        profile=ReplaySSMWorkloadProfile((0.0, 1.0)),
        costs=ReplaySSMPlannerCosts(
            state_hbm_load=0.0,
            state_dram_load=0.0,
            factor_hbm=0.0,
            factor_dram=4.0,
            recompute=10.0,
            state_hbm_usage=ReplaySSMPlannerResourceUsage(hbm_bytes=100),
            state_dram_usage=ReplaySSMPlannerResourceUsage(dram_bytes=100),
            factor_hbm_usage=ReplaySSMPlannerResourceUsage(
                hbm_bytes=10,
                hbm_factor_bytes=10,
            ),
            factor_dram_usage=ReplaySSMPlannerResourceUsage(
                dram_bytes=10,
                dram_factor_bytes=10,
            ),
            allow_state_hbm=False,
            allow_state_dram=False,
        ),
    )


def test_grid_controller_selects_lowest_unpriced_feasible_plan():
    result = ReplaySSMGridPriceController(
        lambda_hbm_values=(0.0, 2.0), lambda_dram_values=(0.0,)
    ).solve(
        problems=(_problem(),),
        planner_config=_planner_config(generation=7),
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
    )
    assert result.feasible
    assert result.lambda_hbm == 0.0
    assert result.predicted_restore_cost == 0.0
    assert result.usage.hbm_bytes == 10
    assert result.plans[0].generation == 7
    assert result.plans[0].edge_mode[1] == ReplaySSMEdgeMode.FACTOR_HBM


def test_grid_controller_respects_zero_budget():
    result = ReplaySSMGridPriceController(
        lambda_hbm_values=(0.0, 2.0), lambda_dram_values=(0.0,)
    ).solve(
        problems=(_problem(),),
        planner_config=_planner_config(),
        hbm_budget_bytes=0,
        dram_budget_bytes=0,
    )
    assert result.usage == ReplaySSMPlannerResourceUsage()
    assert result.plans[0].edge_mode[1] == ReplaySSMEdgeMode.RECOMPUTE
    assert result.predicted_restore_cost == pytest.approx(10.0)


def test_grid_controller_uses_aggregate_multi_chain_budget():
    result = ReplaySSMGridPriceController(
        lambda_hbm_values=(0.0, 2.0), lambda_dram_values=(0.0,)
    ).solve(
        problems=(_problem(), _problem()),
        planner_config=_planner_config(),
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
    )
    assert result.selection_mode == "global_exact"
    assert result.usage.hbm_bytes == 10
    assert result.predicted_restore_cost == pytest.approx(10.0)
    assert [plan.edge_mode[1] for plan in result.plans].count(
        ReplaySSMEdgeMode.FACTOR_HBM
    ) == 1
    assert [plan.edge_mode[1] for plan in result.plans].count(
        ReplaySSMEdgeMode.RECOMPUTE
    ) == 1


def test_global_candidate_selection_breaks_symmetric_price_tie_across_tiers():
    result = ReplaySSMGridPriceController(
        lambda_hbm_values=(0.0, 1.0),
        lambda_dram_values=(0.0, 1.0),
    ).solve(
        problems=(_tiered_problem(), _tiered_problem()),
        planner_config=_planner_config(),
        hbm_budget_bytes=10,
        dram_budget_bytes=10,
    )
    assert result.feasible
    assert result.selection_mode == "global_exact"
    assert result.predicted_restore_cost == pytest.approx(4.0)
    assert result.usage.hbm_bytes == 10
    assert result.usage.dram_bytes == 10
    assert {plan.edge_mode[1] for plan in result.plans} == {
        ReplaySSMEdgeMode.FACTOR_HBM,
        ReplaySSMEdgeMode.FACTOR_DRAM,
    }


def test_global_greedy_assigns_mixed_tiers_beyond_exact_chain_limit():
    result = ReplaySSMGridPriceController(
        lambda_hbm_values=(0.0, 1.0),
        lambda_dram_values=(0.0, 1.0),
        exact_chain_limit=6,
        greedy_repair_passes=2,
    ).solve(
        problems=tuple(_tiered_problem() for _ in range(7)),
        planner_config=_planner_config(),
        hbm_budget_bytes=30,
        dram_budget_bytes=20,
    )
    modes = [plan.edge_mode[1] for plan in result.plans]
    assert result.selection_mode == "global_greedy"
    assert result.predicted_restore_cost == pytest.approx(28.0)
    assert modes.count(ReplaySSMEdgeMode.FACTOR_HBM) == 3
    assert modes.count(ReplaySSMEdgeMode.FACTOR_DRAM) == 2
    assert modes.count(ReplaySSMEdgeMode.RECOMPUTE) == 2


def test_large_price_grid_uses_bounded_axis_and_diagonal_probes():
    grid = tuple(index / 10 for index in range(11))
    result = ReplaySSMGridPriceController(
        lambda_hbm_values=grid,
        lambda_dram_values=grid,
        max_price_pairs=32,
    ).solve(
        problems=(_tiered_problem(), _tiered_problem()),
        planner_config=_planner_config(),
        hbm_budget_bytes=10,
        dram_budget_bytes=10,
    )
    assert result.iterations <= 32
    assert result.selection_mode == "global_exact"
    assert result.predicted_restore_cost == pytest.approx(4.0)


def test_production_price_probes_match_full_grid_on_fixed_exact_workload():
    generator = random.Random(1)
    base = _tiered_problem()
    problems = []
    for _ in range(4):
        raw = [generator.random() for _ in range(9)]
        total = sum(raw)
        problems.append(
            ReplaySSMChainPlanningProblem(
                profile=ReplaySSMWorkloadProfile(
                    tuple(value / total for value in raw),
                    hit_intensity=0.5 + generator.random(),
                ),
                costs=base.costs,
            )
        )
    grid = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    planner_config = ReplaySSMPlannerConfig(
        search_window=9,
        lambda_hbm=0.0,
        lambda_dram=0.0,
        state_candidate_stride=4,
    )
    production = ReplaySSMGridPriceController(
        grid, grid, max_price_pairs=28
    ).solve(
        problems=tuple(problems),
        planner_config=planner_config,
        hbm_budget_bytes=20,
        dram_budget_bytes=20,
    )
    full = ReplaySSMGridPriceController(grid, grid, max_price_pairs=36).solve(
        problems=tuple(problems),
        planner_config=planner_config,
        hbm_budget_bytes=20,
        dram_budget_bytes=20,
    )
    assert production.predicted_restore_cost == pytest.approx(
        full.predicted_restore_cost
    )


def test_grid_controller_rejects_typed_pool_overflow_with_total_bytes_available():
    problem = ReplaySSMChainPlanningProblem(
        profile=ReplaySSMWorkloadProfile((0.0, 1.0)),
        costs=ReplaySSMPlannerCosts(
            state_hbm_load=0.0,
            state_dram_load=0.0,
            factor_hbm=0.0,
            factor_dram=5.0,
            recompute=10.0,
            state_hbm_usage=ReplaySSMPlannerResourceUsage(
                hbm_bytes=100,
                hbm_state_bytes=100,
            ),
            state_dram_usage=ReplaySSMPlannerResourceUsage(
                dram_bytes=100,
                dram_state_bytes=100,
            ),
            factor_hbm_usage=ReplaySSMPlannerResourceUsage(
                hbm_bytes=10,
                hbm_factor_bytes=10,
            ),
            factor_dram_usage=ReplaySSMPlannerResourceUsage(
                dram_bytes=10,
                dram_factor_bytes=10,
            ),
            allow_state_hbm=False,
            allow_state_dram=False,
            allow_factor_dram=False,
        ),
    )
    controller = ReplaySSMGridPriceController(
        lambda_hbm_values=(0.0, 2.0),
        lambda_dram_values=(0.0,),
        usage_validator=lambda usage: usage.hbm_factor_bytes <= 0,
    )
    result = controller.solve(
        problems=(problem,),
        planner_config=_planner_config(),
        hbm_budget_bytes=10,
        dram_budget_bytes=0,
    )
    assert result.feasible
    assert result.usage.hbm_bytes == 0
    assert result.plans[0].edge_mode[1] == ReplaySSMEdgeMode.RECOMPUTE


def test_dual_controller_moves_from_over_budget_to_feasible_plan():
    controller = ReplaySSMDualPriceController(
        ReplaySSMDualPriceControllerConfig(
            max_iterations=4,
            eta_hbm=0.2,
            eta_dram=0.0,
            smoothing=1.0,
        )
    )
    result = controller.solve(
        problems=(_problem(),),
        planner_config=_planner_config(),
        hbm_budget_bytes=0,
        dram_budget_bytes=0,
    )
    assert result.feasible
    assert result.usage.hbm_bytes == 0
    assert result.plans[0].edge_mode[1] == ReplaySSMEdgeMode.RECOMPUTE
    assert result.iterations <= 4
    assert any(not sample.feasible for sample in result.history)
    assert any(sample.feasible for sample in result.history)


def test_price_controllers_reject_empty_problem_sets():
    with pytest.raises(ValueError, match="at least one chain"):
        ReplaySSMGridPriceController((0.0,), (0.0,)).solve(
            problems=(),
            planner_config=_planner_config(),
            hbm_budget_bytes=0,
            dram_budget_bytes=0,
        )
