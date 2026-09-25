"""Exhaustive reference checks for State skeleton search and resident retention."""

from itertools import combinations
import random

import pytest

from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput,
    RESTORE_CURVE,
    UnifiedFamilyStats,
    UnifiedPlannerConfig,
    UnifiedRuntimeFamily,
    UnifiedValuePlanner,
    batch_ms,
)
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner


def make_input(counts, limit=448, native=(), capture=True):
    return FamilyPlanInput(
        UnifiedFamilyStats("g", 1, counts), limit, native, 0, 0, capture
    )


def core(**kwargs):
    return UnifiedValuePlanner(
        restore_table=RESTORE_CURVE,
        config=UnifiedPlannerConfig(
            enable_factors=False,
            prior_strength=0,
            **kwargs,
        ),
    )


def test_two_checkpoint_optimum_is_not_two_best_single_checkpoints():
    planner = core(
        max_state_count=2,
        max_state_search_candidates=2,
        state_capture_cost_ms=0,
        retire_cost_ms=0,
        illegal_endpoint_penalty_tokens=0,
    )
    data = make_input({(320, 64): 1, (448, 64): 1})
    options = planner.build_family_options(data, UnifiedRuntimeFamily("g"))
    one = next(o for o in options if len(o.states) == 1)
    two = next(o for o in options if len(o.states) == 2)
    assert one.states == (320,)
    assert one.layout_active_tokens == 128
    assert two.states == (320, 448)
    assert two.layout_active_tokens == 64


def test_existing_source_survives_single_checkpoint_pruning():
    planner = core(
        max_state_count=1, max_state_search_candidates=2, state_capture_cost_ms=10
    )
    stock = UnifiedRuntimeFamily("g", states={256: 0})
    options = planner.build_family_options(make_input({(448, 64): 1}), stock)
    assert min(options, key=lambda o: o.score_ms).states == (256,)


def test_online_state_budget_comes_from_memory_not_mode():
    for enabled in (False, True):
        planner = ConvReplayOnlinePlanner(policy="unified", enable_factors=enabled)
        cfg = planner._unified_planner.config
        assert cfg.max_state_count is None


def test_state_only_matches_exhaustive_scores_with_action_costs():
    rng = random.Random(9401)
    for _ in range(40):
        sites = tuple(range(64, 513, 64))
        counts = {
            (t, rng.choice((1, 32, 96))): rng.randint(1, 4)
            for t in rng.sample(range(65, 513), 5)
        }
        ready = set(rng.sample(sites, rng.randint(0, 3)))
        pending = set(rng.sample([s for s in sites if s not in ready], 2))
        runtime = UnifiedRuntimeFamily(
            "g", states={s: 0 for s in ready}, pending_states=pending
        )
        planner = core(
            max_state_count=3,
            max_state_search_candidates=3,
            state_capture_cost_ms=rng.choice((0, 2, 10)),
            retire_cost_ms=rng.choice((0, 0.05, 1)),
        )
        data = make_input(
            counts,
            limit=512,
            native=(rng.choice((0, 128, 320)),),
            capture=rng.choice((False, True)),
        )
        rows, native = planner.posterior_demand(data)
        baseline = planner.baseline_active(rows, expected_native=native)
        returned = {
            len(o.states): o for o in planner.build_family_options(data, runtime)
        }
        for budget in (1, 2, 3):
            best = float("inf")
            for states in combinations(sites, budget):
                # Independent direct routing arithmetic, including the legacy
                # fallback and illegal-endpoint penalty still used by this solver.
                active = 0.0
                for row in rows:
                    base = max(0, row.total_tokens - native)
                    legal = [s for s in states if s <= row.endpoint]
                    active += row.weight * (
                        min(base, row.total_tokens - max(legal))
                        if legal
                        else base + planner.config.illegal_endpoint_penalty_tokens
                    )
                score = -(
                    planner.config.base_future_consumers + data.effective_sample_size
                ) * (batch_ms(baseline) - batch_ms(active))
                score += planner._action_cost(
                    runtime,
                    states,
                    (),
                    capture_row_available=data.capture_row_available,
                )
                best = min(best, score)
            assert returned[budget].score_ms == pytest.approx(best, abs=1e-8)


def test_search_candidates_count_does_not_bound_state_count():
    planner = core(
        max_state_count=3,
        max_state_search_candidates=1,
        state_capture_cost_ms=0,
        retire_cost_ms=0,
    )
    options = planner.build_family_options(
        make_input({(128, 64): 1, (320, 64): 1, (448, 64): 1}),
        UnifiedRuntimeFamily("g"),
    )
    assert next(o for o in options if len(o.states) == 3).states == (128, 320, 448)


def test_state_only_dp_handles_batch_curve_breakpoints():
    planner = core(max_state_count=3, state_capture_cost_ms=2, retire_cost_ms=0.5)
    data = make_input({(192, 800): 1, (640, 800): 2, (1408, 800): 1}, limit=1536)
    runtime = UnifiedRuntimeFamily(
        "g", states={128: 0, 512: 0, 1344: 0}, pending_states={1408}
    )
    rows, native = planner.posterior_demand(data)
    baseline = planner.baseline_active(rows, expected_native=native)
    options = planner.build_family_options(data, runtime)
    for budget in (1, 2, 3):
        best = float("inf")
        for states in combinations(range(64, 1537, 64), budget):
            active = sum(
                row.weight
                * (
                    row.total_tokens - max(s for s in states if s <= row.endpoint)
                    if any(s <= row.endpoint for s in states)
                    else row.total_tokens + 64
                )
                for row in rows
            )
            score = -1.25 * (batch_ms(baseline) - batch_ms(active))
            score += planner._action_cost(
                runtime, states, (), capture_row_available=True
            )
            best = min(best, score)
        assert next(
            o for o in options if len(o.states) == budget
        ).score_ms == pytest.approx(best, abs=1e-8)


def test_state_count_respects_local_and_global_memory_budgets():
    for local, global_ in ((2, 96), (4, 1), (4, 0)):
        planner = core(
            max_local_budget_state_equivalents=local,
            global_budget_state_equivalents=global_,
        )
        options = planner.build_family_options(
            make_input({(320, 64): 1, (448, 64): 1}), UnifiedRuntimeFamily("g")
        )
        assert {len(o.states) for o in options} == set(
            range(1, min(local, global_) + 1)
        )


def test_factor_small_space_keeps_every_legal_skeleton():
    planner = UnifiedValuePlanner(
        restore_table=RESTORE_CURVE,
        config=UnifiedPlannerConfig(
            enable_factors=True,
            prior_strength=0,
            max_state_count=2,
            max_state_search_candidates=2,
        ),
    )
    data = make_input({(333, 64): 1, (448, 64): 1})
    rows, native = planner.posterior_demand(data)
    skeletons = planner._state_skeletons(
        rows, data, UnifiedRuntimeFamily("g", states={256: 0}), native
    )
    for budget in (1, 2):
        assert set(skeletons[budget]) == set(combinations(range(64, 449, 64), budget))
    assert planner.last_state_search["algorithm"] == "factor_exhaustive_skeletons"
    assert not planner.last_state_search["factor_joint_optimality_claimed"]


def test_factor_large_space_keeps_old_new_pairs_and_multiple_budgets():
    planner = UnifiedValuePlanner(
        restore_table=RESTORE_CURVE,
        config=UnifiedPlannerConfig(
            enable_factors=True,
            prior_strength=0,
            max_state_count=3,
            max_exact_factor_skeletons=1,
        ),
    )
    data = make_input({(333, 64): 1, (4090, 64): 1}, limit=4096)
    runtime = UnifiedRuntimeFamily("g", states={256: 0}, pending_states={384})
    rows, native = planner.posterior_demand(data)
    skeletons = planner._state_skeletons(rows, data, runtime, native)
    assert {1, 2, 3} == set(skeletons)
    assert {(256,), (384,), (4096,)} <= set(skeletons[1])
    assert {(256, 384), (256, 4032), (384, 4096)} <= set(skeletons[2])
    assert (256, 384, 4032) in skeletons[3]
    assert planner.last_state_search["algorithm"] == "factor_dp_and_inventory_frontier"
    assert not planner.last_state_search["factor_joint_optimality_claimed"]
