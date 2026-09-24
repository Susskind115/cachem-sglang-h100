"""Numerical contracts for the shared overlap probability model."""

import math
import random

import pytest

from sglang.srt.mem_cache.convreplay_demand_profile import (
    GroupDemandProfile,
    posterior_probabilities,
)
from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput,
    RESTORE_CURVE,
    UnifiedFamilyStats,
    UnifiedPlannerConfig,
    UnifiedValuePlanner,
)


def test_hand_counted_histogram_without_decay():
    profile = GroupDemandProfile(gamma=1.0)
    for t in (320, 336, 336, 448):
        profile.observe(t, t + 64)
    snapshot = profile.snapshot()
    assert snapshot.probabilities() == {
        (320, 64): 0.25,
        (336, 64): 0.5,
        (448, 64): 0.25,
    }
    assert snapshot.hit_mass == 4
    assert snapshot.effective_sample_size == 4
    assert snapshot.hit_rate == 1


def test_hand_counted_decay_and_prior():
    profile = GroupDemandProfile(gamma=0.5)
    for t in (320, 336, 336, 448):
        profile.observe(t, t + 64)
    snap = profile.snapshot()
    assert dict(snap.joint_counts) == {
        (320, 64): 0.125,
        (336, 64): 0.75,
        (448, 64): 1.0,
    }
    assert snap.probabilities() == pytest.approx(
        {(320, 64): 1 / 15, (336, 64): 2 / 5, (448, 64): 8 / 15}
    )
    p = snap.probabilities(prior={(320, 64): 1}, prior_strength=2)
    assert p == pytest.approx(
        {(320, 64): 2.125 / 3.875, (336, 64): 0.75 / 3.875, (448, 64): 1 / 3.875}
    )
    assert math.fsum(p.values()) == pytest.approx(1)


def test_lazy_decay_matches_direct_updates_with_misses_and_missing_evidence():
    profile = GroupDemandProfile(gamma=0.99)
    expected = {}
    hit_weights = []
    observed_mass = 0.0
    rng = random.Random(9401)
    for _ in range(250):
        endpoint = rng.choice([None, 0, 320, 336, 448])
        suffix = rng.choice([0, 32, 64, 128])
        length = (endpoint or 0) + suffix
        expected = {k: v * 0.99 for k, v in expected.items()}
        hit_weights = [w * 0.99 for w in hit_weights]
        observed_mass *= 0.99
        if endpoint is not None:
            observed_mass += 1
        if endpoint:
            key = endpoint, suffix
            expected[key] = expected.get(key, 0) + 1
            hit_weights.append(1)
        profile.observe(endpoint, length)
        snap = profile.snapshot()
        assert dict(snap.joint_counts) == pytest.approx(expected)
        assert snap.observed_mass == pytest.approx(observed_mass)
        if hit_weights:
            assert snap.effective_sample_size == pytest.approx(
                sum(hit_weights) ** 2 / sum(w * w for w in hit_weights)
            )
            assert math.fsum(snap.probabilities().values()) == pytest.approx(1)
    assert snap.arrivals == 250
    assert snap.hits + snap.misses + snap.unavailable == 250


def test_snapshot_does_not_change_after_future_arrivals():
    profile = GroupDemandProfile(gamma=0.5)
    profile.observe(320, 384)
    before = profile.snapshot()
    assert profile.snapshot() is before
    profile.observe(448, 512)
    assert profile.snapshot() is not before
    assert before.probabilities() == {(320, 64): 1}
    assert profile.snapshot().probabilities() == pytest.approx(
        {(320, 64): 1 / 3, (448, 64): 2 / 3}
    )


def test_empty_histogram_and_misses_do_not_become_fake_overlap():
    profile = GroupDemandProfile()
    profile.observe(0, 320)
    profile.observe(None, 448)
    snap = profile.snapshot()
    assert snap.probabilities() == {}
    assert snap.hit_rate == 0
    assert snap.hits == 0 and snap.misses == 1 and snap.unavailable == 1
    assert snap.probabilities(prior={(256, 64): 2, (320, 64): 2}, prior_strength=4) == {
        (256, 64): 0.5,
        (320, 64): 0.5,
    }


@pytest.mark.parametrize("gamma", [0, -1, 1.1, float("nan"), float("inf")])
def test_invalid_decay_is_rejected(gamma):
    with pytest.raises(ValueError):
        GroupDemandProfile(gamma=gamma)


def test_invalid_observation_does_not_advance_profile():
    profile = GroupDemandProfile()
    with pytest.raises(ValueError):
        profile.observe(400, 320)
    assert profile.snapshot().arrivals == 0
    with pytest.raises(ValueError):
        posterior_probabilities({(320, 64): -1})


def make_input(snapshot=None, counts=None, limit=448):
    return FamilyPlanInput(
        family=UnifiedFamilyStats("group", 4, counts or {}),
        current_prefix_limit=limit,
        native_history=(),
        effective_sample_size=4,
        exploration_score=0,
        capture_row_available=True,
        demand_snapshot=snapshot,
    )


def test_solver_preserves_conditional_suffix_mean_and_normalized_mass():
    profile = GroupDemandProfile(gamma=1)
    profile.observe(320, 384)
    profile.observe(320, 512)
    profile.observe(448, 512)
    solver = UnifiedValuePlanner(
        restore_table=RESTORE_CURVE, config=UnifiedPlannerConfig(prior_strength=0)
    )
    rows, _ = solver.posterior_demand(make_input(profile.snapshot()))
    assert {r.endpoint: (r.suffix, r.weight) for r in rows} == {
        320: (128, 2 / 3),
        448: (64, 1 / 3),
    }
    assert sum(r.weight * r.total_tokens for r in rows) == pytest.approx(
        (384 + 512 + 512) / 3
    )


@pytest.mark.parametrize("factor_generation", ["prefix", "cross"])
def test_cold_solver_prior_is_normalized_even_for_long_prefixes(factor_generation):
    solver = UnifiedValuePlanner(
        restore_table=RESTORE_CURVE,
        config=UnifiedPlannerConfig(factor_generation=factor_generation),
    )
    for limit in (448, 4096):
        rows, _ = solver.posterior_demand(make_input(limit=limit))
        assert rows
        assert math.fsum(r.weight for r in rows) == pytest.approx(1)
        assert all(0 < r.endpoint <= limit for r in rows)


def test_profile_updates_do_not_iterate_over_bins():
    class NoScanDict(dict):
        def __iter__(self):
            raise AssertionError("observation scanned bins")

        def items(self):
            raise AssertionError("observation scanned bins")

    profile = GroupDemandProfile()
    profile.observe(320, 384)
    profile._bins = NoScanDict(profile._bins)
    profile.observe(448, 512)
    profile.observe(0, 320)


def test_long_miss_streak_stays_finite():
    profile = GroupDemandProfile(gamma=0.5)
    profile.observe(320, 384)
    for _ in range(1200):
        profile.observe(0, 448)
    snap = profile.snapshot()
    assert math.isfinite(snap.effective_sample_size)
    assert snap.probabilities(prior={(320, 64): 1}, prior_strength=4) == {(320, 64): 1}


def test_two_modes_consume_identical_profile_snapshots():
    from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner

    by_mode = []
    for enabled in (False, True):
        planner = ConvReplayOnlinePlanner(
            policy="unified", enable_factors=enabled, min_join_tokens=256
        )
        core = planner._unified_planner
        original = core.posterior_demand
        trace = []

        def record(data):
            result = original(data)
            assert data.demand_snapshot is not None
            trace.append((data.demand_snapshot, result))
            return result

        core.posterior_demand = record
        trunk = list(range(512))
        arrivals = [
            (trunk[:320], PrefixMatchEvidence(0, "tree_end")),
            (trunk[:448], PrefixMatchEvidence(320, "tree_end")),
            (trunk[:336] + [999] * 64, PrefixMatchEvidence(336, "token_divergence")),
            (trunk[:416] + [888] * 64, PrefixMatchEvidence(416, "token_divergence")),
        ]
        for tokens, evidence in arrivals:
            planner.observe(tokens, evidence=evidence)
        assert len(trace) == len(arrivals)
        assert all(
            sum(row.weight for row in result[0]) == pytest.approx(1)
            for _, result in trace
        )
        assert trace[-1][0].hits == 3
        assert trace[-1][0].misses == 1
        by_mode.append(trace)
    assert by_mode[0] == by_mode[1]


def test_each_group_has_an_independent_decay_clock():
    from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner

    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    prompt = list(range(448))
    planner.observe(prompt, evidence=PrefixMatchEvidence(320, "tree_end"))
    family = planner.families[planner.last_event["family_id"]]
    before = family.demand_profile.snapshot()
    planner.observe(
        list(range(1000, 1448)), evidence=PrefixMatchEvidence(0, "tree_end")
    )
    assert family.demand_profile.snapshot() == before
