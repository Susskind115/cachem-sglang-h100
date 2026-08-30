import random

import pytest
from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMEdgeMode,
    ReplaySSMPlannerConfig,
    ReplaySSMPlannerCosts,
    ReplaySSMPlannerResourceUsage,
    ReplaySSMPricedChainPlanner,
    ReplaySSMStateTier,
    ReplaySSMWorkloadProfile,
    exhaustive_priced_chain_plan,
)


def _usage(hbm=0, dram=0):
    return ReplaySSMPlannerResourceUsage(hbm_bytes=hbm, dram_bytes=dram)


def _costs(**overrides):
    values = {
        "state_hbm_load": 0.1,
        "state_dram_load": 1.0,
        "factor_hbm": 0.2,
        "factor_dram": 0.8,
        "recompute": 2.0,
        "state_hbm_usage": _usage(hbm=40),
        "state_dram_usage": _usage(dram=40),
        "factor_hbm_usage": _usage(hbm=10),
        "factor_dram_usage": _usage(dram=10),
    }
    values.update(overrides)
    return ReplaySSMPlannerCosts(**values)


def test_factor_pricer_prefers_less_persistent_mode_on_exact_tie():
    planner = ReplaySSMPricedChainPlanner(
        costs=_costs(factor_hbm=1.0, factor_dram=1.0, recompute=1.0),
        config=ReplaySSMPlannerConfig(search_window=4, lambda_hbm=0.0, lambda_dram=0.0),
    )
    decision = planner.evaluate_edge(0.75)
    assert decision.mode == ReplaySSMEdgeMode.RECOMPUTE
    assert decision.priced_cost == pytest.approx(0.75)


def test_factor_pricer_forms_hbm_dram_recompute_order_as_reach_decreases():
    planner = ReplaySSMPricedChainPlanner(
        costs=_costs(
            factor_hbm=0.2,
            factor_dram=0.8,
            recompute=2.0,
            factor_hbm_usage=_usage(hbm=1),
            factor_dram_usage=_usage(dram=1),
        ),
        config=ReplaySSMPlannerConfig(
            search_window=4, lambda_hbm=0.1, lambda_dram=0.02
        ),
    )
    assert [planner.evaluate_edge(reach).mode for reach in (0.5, 0.1, 0.01)] == [
        ReplaySSMEdgeMode.FACTOR_HBM,
        ReplaySSMEdgeMode.FACTOR_DRAM,
        ReplaySSMEdgeMode.RECOMPUTE,
    ]


def test_hit_intensity_changes_factor_value_without_changing_storage_price():
    costs = _costs(
        factor_hbm=0.0,
        recompute=10.0,
        factor_hbm_usage=_usage(hbm=1),
        allow_factor_dram=False,
        allow_state_hbm=False,
        allow_state_dram=False,
    )
    planner = ReplaySSMPricedChainPlanner(
        costs=costs,
        config=ReplaySSMPlannerConfig(search_window=2, lambda_hbm=1.0, lambda_dram=0.0),
    )
    cold = planner.solve(ReplaySSMWorkloadProfile((0.0, 1.0), hit_intensity=0.05))
    hot = planner.solve(ReplaySSMWorkloadProfile((0.0, 1.0), hit_intensity=1.0))
    assert cold.edge_mode[1] == ReplaySSMEdgeMode.RECOMPUTE
    assert hot.edge_mode[1] == ReplaySSMEdgeMode.FACTOR_HBM


def test_state_candidates_respect_independent_stride():
    planner = ReplaySSMPricedChainPlanner(
        costs=_costs(
            state_hbm_load=0.0,
            state_hbm_usage=_usage(),
            allow_state_dram=False,
            allow_factor_hbm=False,
            allow_factor_dram=False,
        ),
        config=ReplaySSMPlannerConfig(
            search_window=3,
            lambda_hbm=0.0,
            lambda_dram=0.0,
            state_candidate_stride=2,
        ),
    )
    plan = planner.solve(ReplaySSMWorkloadProfile((0.0, 0.0, 0.0, 0.0, 1.0)))
    assert all(
        tier is None or boundary % 2 == 0
        for boundary, tier in enumerate(plan.node_state)
    )
    assert plan.node_state[2] == ReplaySSMStateTier.HBM


def test_sparse_long_profile_reuses_identical_edge_decisions():
    probabilities = [0.0] * 129
    probabilities[0] = 0.5
    probabilities[64] = 0.25
    probabilities[128] = 0.25
    planner = ReplaySSMPricedChainPlanner(
        costs=_costs(allow_state_dram=False, allow_factor_dram=False),
        config=ReplaySSMPlannerConfig(
            search_window=129,
            lambda_hbm=0.01,
            lambda_dram=0.0,
            state_candidate_stride=4,
        ),
    )

    planner.solve(ReplaySSMWorkloadProfile(tuple(probabilities)))

    assert len(planner._edge_decision_cache) <= 16


def test_reference_planner_matches_exhaustive_oracle_on_random_small_chains():
    rng = random.Random(20260827)
    for size in [size for size in range(1, 7) for _ in range(3)]:
        masses = [rng.random() for _ in range(size + 1)]
        total = sum(masses)
        profile = ReplaySSMWorkloadProfile(
            tuple(value / total for value in masses),
            hit_intensity=rng.uniform(0.2, 3.0),
        )
        costs = _costs(
            state_hbm_load=rng.uniform(0.0, 2.0),
            state_dram_load=rng.uniform(0.0, 3.0),
            factor_hbm=rng.uniform(0.0, 2.0),
            factor_dram=rng.uniform(0.0, 3.0),
            recompute=rng.uniform(1.0, 5.0),
            state_hbm_usage=_usage(hbm=rng.randint(2, 8)),
            state_dram_usage=_usage(dram=rng.randint(2, 8)),
            factor_hbm_usage=_usage(hbm=rng.randint(1, 3)),
            factor_dram_usage=_usage(dram=rng.randint(1, 3)),
        )
        config = ReplaySSMPlannerConfig(
            search_window=size + 1,
            lambda_hbm=rng.uniform(0.0, 1.0),
            lambda_dram=rng.uniform(0.0, 1.0),
            state_candidate_stride=1 if size == 1 else rng.randint(1, 2),
        )
        actual = ReplaySSMPricedChainPlanner(costs=costs, config=config).solve(profile)
        expected = exhaustive_priced_chain_plan(
            profile=profile, costs=costs, config=config
        )
        assert actual.priced_objective == pytest.approx(
            expected.priced_objective, abs=1e-10
        )
        assert actual.predicted_restore_cost + config.price(
            actual.usage
        ) == pytest.approx(actual.priced_objective, abs=1e-10)


def test_spc_special_case_matches_exhaustive_state_recompute_oracle():
    profile = ReplaySSMWorkloadProfile((0.05, 0.1, 0.2, 0.25, 0.4))
    costs = _costs(
        allow_factor_hbm=False,
        allow_factor_dram=False,
        allow_state_dram=False,
    )
    config = ReplaySSMPlannerConfig(
        search_window=5,
        lambda_hbm=0.03,
        lambda_dram=0.0,
        state_candidate_stride=2,
    )
    actual = ReplaySSMPricedChainPlanner(costs=costs, config=config).solve(profile)
    expected = exhaustive_priced_chain_plan(profile=profile, costs=costs, config=config)
    assert actual.priced_objective == pytest.approx(expected.priced_objective)
    assert ReplaySSMStateTier.DRAM not in actual.node_state
    assert {mode for mode in actual.edge_mode[1:] if mode is not None} == {
        ReplaySSMEdgeMode.RECOMPUTE
    }


def test_segment_cost_matches_direct_target_by_target_restore_simulation():
    profile = ReplaySSMWorkloadProfile((0.05, 0.1, 0.15, 0.25, 0.45), hit_intensity=2.5)
    costs = _costs()
    config = ReplaySSMPlannerConfig(
        search_window=5,
        lambda_hbm=0.01,
        lambda_dram=0.02,
        state_candidate_stride=2,
        generation=17,
    )
    plan = ReplaySSMPricedChainPlanner(costs=costs, config=config).solve(profile)
    direct = 0.0
    for target, probability in enumerate(profile.probabilities):
        source = max(
            (
                boundary
                for boundary in range(target + 1)
                if boundary == 0 or plan.node_state[boundary] is not None
            ),
        )
        source_tier = None if source == 0 else plan.node_state[source]
        restore = costs.state_load(source_tier)
        for edge in range(source + 1, target + 1):
            restore += costs.edge_cost(plan.edge_mode[edge])
        direct += profile.hit_intensity * probability * restore
    assert plan.generation == 17
    assert plan.predicted_restore_cost == pytest.approx(direct, abs=1e-10)


def test_exhaustive_oracle_supports_eight_edge_spc_domain():
    profile = ReplaySSMWorkloadProfile(tuple([1 / 9] * 9))
    costs = _costs(
        allow_factor_hbm=False,
        allow_factor_dram=False,
        allow_state_dram=False,
    )
    config = ReplaySSMPlannerConfig(
        search_window=9,
        lambda_hbm=0.01,
        lambda_dram=0.0,
        state_candidate_stride=2,
    )
    expected = exhaustive_priced_chain_plan(profile=profile, costs=costs, config=config)
    actual = ReplaySSMPricedChainPlanner(costs=costs, config=config).solve(profile)
    assert actual.priced_objective == pytest.approx(expected.priced_objective)


def test_restore_distance_is_independent_from_search_window():
    profile = ReplaySSMWorkloadProfile((0.0, 0.0, 0.0, 0.0, 1.0))
    costs = _costs(allow_state_hbm=False, allow_state_dram=False)
    planner = ReplaySSMPricedChainPlanner(
        costs=costs,
        config=ReplaySSMPlannerConfig(
            search_window=5,
            lambda_hbm=0.0,
            lambda_dram=0.0,
            max_restore_distance=1,
        ),
    )
    with pytest.raises(ValueError, match="no feasible State segmentation"):
        planner.solve(profile)


def test_exhaustive_oracle_rejects_large_domains():
    profile = ReplaySSMWorkloadProfile(tuple([0.1] * 10))
    with pytest.raises(ValueError, match="at most 8"):
        exhaustive_priced_chain_plan(
            profile=profile,
            costs=_costs(),
            config=ReplaySSMPlannerConfig(10, 0.0, 0.0),
        )
