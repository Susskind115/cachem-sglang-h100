"""Reproducible CPU contracts for shared discounted demand cost quadrature.

Run with PYTHONDONTWRITEBYTECODE=1 to keep writes within the three task files.
"""

import importlib
import math
import os
import pickle
import random
import sys
import unittest
from dataclasses import FrozenInstanceError
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "main_lib/sglang/python/sglang"
# Import only the pure demand modules, bypassing SGLang's heavyweight __init__.
for name, directory in (
    ("sglang", ENGINE),
    ("sglang.srt", ENGINE / "srt"),
    ("sglang.srt.mem_cache", ENGINE / "srt/mem_cache"),
):
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        sys.modules[name] = package
profile_module = importlib.import_module(
    "sglang.srt.mem_cache.convreplay_demand_profile"
)
posterior_module = importlib.import_module(
    "sglang.srt.mem_cache.convreplay_demand_posterior"
)
DemandSnapshot = profile_module.DemandSnapshot
GroupDemandProfile = profile_module.GroupDemandProfile
DemandPosteriorConfig = posterior_module.DemandPosteriorConfig
build_demand_posterior = posterior_module.build_demand_posterior


class DemandPosteriorTests(unittest.TestCase):
    def build(self, snapshot=None, limit=128, **kwargs):
        kwargs.setdefault("config", DemandPosteriorConfig(mode="posterior"))
        return build_demand_posterior(snapshot, limit, **kwargs)

    def assert_mass(self, result):
        positive = math.fsum(w for _, _, w in result.rows)
        if result.concentration:
            self.assertAlmostEqual(positive + result.miss_probability, 1.0)
        self.assertTrue(all(e > 0 and s >= 0 and w > 0 for e, s, w in result.rows))
        self.assertAlmostEqual(
            math.fsum(w for _, _, w in result.weighted_rows),
            positive * result.forecast_mass,
        )

    def test_zero_observations_without_known_lengths_has_no_fabricated_prior(self):
        for snapshot in (None, GroupDemandProfile().snapshot()):
            result = self.build(snapshot)
            self.assertEqual(result.rows, ())
            self.assertEqual(result.weighted_rows, ())
            self.assertEqual(result.concentration, 0)
            self.assertEqual(result.prior_fraction, 0)
            self.assertEqual(result.forecast_mass, 1)
            self.assertEqual(result.miss_probability, 0)

    def test_cold_known_total_gets_one_forecast_not_four_arrivals(self):
        result = self.build(limit=8192, prompt_lengths=(9904,))
        self.assertEqual(result.prior_mass, 4)
        self.assertEqual(result.concentration, 4)
        self.assertEqual(result.prior_fraction, 1)
        self.assertEqual(result.forecast_mass, 1)
        self.assertEqual(len(result.rows), 16)
        self.assertEqual({e + s for e, s, _ in result.rows}, {9904})
        self.assert_mass(result)

    def test_first_arrival_zero_is_only_seed_not_negative_trial(self):
        profile = GroupDemandProfile(gamma=1)
        profile.observe(0, 100)
        snapshot = profile.snapshot()
        self.assertEqual(snapshot.prompt_length_counts, ((100, 1.0),))
        self.assertEqual(snapshot.miss_length_counts, ((100, 1.0),))
        self.assertEqual(snapshot.seed_miss_mass, 1)
        self.assertEqual((snapshot.observed_mass, snapshot.misses), (1, 1))
        result = self.build(snapshot)
        self.assertEqual(result.miss_mass, 0)
        self.assertEqual(result.miss_probability, 0)
        self.assertEqual(result.concentration, 4)
        self.assert_mass(result)

    def test_unavailable_supplies_length_but_no_negative_evidence(self):
        profile = GroupDemandProfile(gamma=0.5)
        profile.observe(0, 100)
        profile.observe(None, 120)
        snapshot = profile.snapshot()
        self.assertEqual(snapshot.prompt_length_counts, ((100, 0.5), (120, 1.0)))
        self.assertEqual(snapshot.miss_length_counts, ((100, 0.5),))
        self.assertEqual(snapshot.seed_miss_mass, 0.5)
        self.assertEqual(snapshot.observed_mass, 0.5)
        result = self.build(snapshot)
        self.assertEqual(result.miss_probability, 0)
        self.assertEqual({e + s for e, s, _ in result.rows}, {100, 120})
        self.assert_mass(result)

    def test_zero_after_unavailable_or_hit_is_a_genuine_later_miss(self):
        for first in (None, 50):
            profile = GroupDemandProfile(gamma=1)
            profile.observe(first, 100)
            profile.observe(0, 100)
            self.assertEqual(profile.snapshot().seed_miss_mass, 0)
            result = self.build(profile.snapshot())
            self.assertEqual(result.miss_mass, 1)
            self.assertGreater(result.miss_probability, 0)
            self.assert_mass(result)

    def test_late_misses_reduce_cold_prior_without_positive_renormalization(self):
        profile = GroupDemandProfile(gamma=1)
        profile.observe(0, 100)
        for misses in range(1, 6):
            profile.observe(0, 100)
            result = self.build(profile.snapshot())
            self.assertEqual(result.concentration, 4 + misses)
            self.assertEqual(result.empirical_mass, 0)
            self.assertEqual(result.forecast_mass, 1)
            self.assertAlmostEqual(result.prior_fraction, 4 / (4 + misses))
            self.assertAlmostEqual(result.miss_probability, misses / (4 + misses))
            self.assertAlmostEqual(
                sum(w for _, _, w in result.weighted_rows), 4 / (4 + misses)
            )
            self.assert_mass(result)

    def test_seed_and_all_histograms_use_current_group_gamma(self):
        profile = GroupDemandProfile(gamma=0.5)
        profile.observe(0, 100)
        profile.observe(40, 100)
        profile.observe(None, 200)
        profile.observe(0, 300)
        snapshot = profile.snapshot()
        self.assertEqual(
            snapshot.prompt_length_counts, ((100, 0.375), (200, 0.5), (300, 1.0))
        )
        self.assertEqual(snapshot.miss_length_counts, ((100, 0.125), (300, 1.0)))
        self.assertEqual(snapshot.seed_miss_mass, 0.125)
        self.assertEqual(snapshot.joint_counts, (((40, 60), 0.25),))
        result = self.build(snapshot)
        self.assertEqual(result.miss_mass, 1)
        self.assertEqual(result.concentration, 5.25)
        self.assert_mass(result)

    def test_lazy_decay_matches_direct_online_updates_and_legacy_fields(self):
        profile = GroupDemandProfile(gamma=0.93)
        rng = random.Random(62)
        joint, lengths, misses = {}, {}, {}
        observed, squared, seed = 0.0, 0.0, 0.0
        for arrival in range(200):
            length = rng.choice((0, 10, 30, 100))
            endpoint = rng.choice((None, 0, length // 2))
            for histogram in (joint, lengths, misses):
                for key in histogram:
                    histogram[key] *= 0.93
            observed *= 0.93
            squared *= 0.93**2
            seed *= 0.93
            lengths[length] = lengths.get(length, 0) + 1
            if endpoint is not None:
                observed += 1
                if endpoint == 0:
                    misses[length] = misses.get(length, 0) + 1
                    if arrival == 0:
                        seed = 1
                else:
                    key = (endpoint, length - endpoint)
                    joint[key] = joint.get(key, 0) + 1
                    squared += 1
            profile.observe(endpoint, length)
            snapshot = profile.snapshot()
            for actual, expected in (
                (dict(snapshot.joint_counts), joint),
                (dict(snapshot.prompt_length_counts), lengths),
                (dict(snapshot.miss_length_counts), misses),
            ):
                self.assertEqual(set(actual), set(expected))
                for key, weight in expected.items():
                    self.assertAlmostEqual(actual[key], weight)
            self.assertAlmostEqual(snapshot.seed_miss_mass, seed)
            self.assertAlmostEqual(snapshot.observed_mass, observed)
            self.assertAlmostEqual(snapshot.squared_hit_mass, squared)
            self.assert_mass(self.build(snapshot))

    def test_uniform_integer_cells_are_disjoint_length_weighted_and_disclosed(self):
        result = self.build(limit=17, prompt_lengths=(30,))
        cells = result.prior_cells
        self.assertEqual(len(cells), 16)
        self.assertEqual(cells[0][1], 1)
        self.assertEqual(cells[-1][2], 17)
        for left, right in pairwise(cells):
            self.assertEqual(left[2] + 1, right[1])
        for total, start, end, endpoint, mass in cells:
            self.assertEqual(endpoint, (start + end) // 2)
            self.assertEqual(total, 30)
            self.assertAlmostEqual(mass, 4 * (end - start + 1) / 17)
        self.assertAlmostEqual(sum(cell[-1] for cell in cells), 4)
        report = result.report()
        self.assertEqual(report["prior_endpoint_counts"], ((30, 17),))
        self.assertIn("approximate", report["discount"])
        self.assertIn("ALL integer endpoints", report["quadrature"])
        self.assertIn("not exact point probabilities", report["quadrature"])
        self.assertEqual(len(report["prior_cells"]), 16)

    def test_prior_strength_is_per_group_not_per_token_or_cell(self):
        for total, bins in ((1, 16), (10, 3), (8192, 16), (8192, 64)):
            result = self.build(
                limit=total,
                prompt_lengths=(total,),
                config=DemandPosteriorConfig(mode="posterior", position_bins=bins),
            )
            self.assertEqual(result.prior_mass, 4)
            self.assertEqual(result.concentration, 4)
            self.assertAlmostEqual(sum(cell[-1] for cell in result.prior_cells), 4)
            self.assert_mass(result)

    def test_length_quantiles_conserve_mass_choose_only_observed_totals(self):
        profile = GroupDemandProfile(gamma=1)
        lengths = (10, 20, 30, 40, 50, 60, 70, 80)
        for length in lengths:
            for _ in range(7 if length == 20 else 1):
                profile.observe(None, length)
        result = self.build(profile.snapshot())
        self.assertLessEqual(len(result.length_representatives), 4)
        self.assertTrue({t for t, _ in result.length_representatives} <= set(lengths))
        self.assertAlmostEqual(sum(w for _, w in result.length_representatives), 1)
        self.assertLessEqual(len(result.rows), 4 * 16)
        self.assertEqual(result, self.build(profile.snapshot()))
        for total, length_weight in result.length_representatives:
            self.assertAlmostEqual(
                sum(w for e, s, w in result.rows if e + s == total), length_weight
            )
        self.assertGreaterEqual(dict(result.length_representatives)[20], 0.5)
        self.assert_mass(result)

    def test_small_length_law_stays_exact_and_future_hint_is_ignored(self):
        profile = GroupDemandProfile(gamma=1)
        for length in (10, 10, 20):
            profile.observe(None, length)
        result = self.build(profile.snapshot(), prompt_lengths=(999999,))
        self.assertEqual(result.length_representatives, ((10, 2 / 3), (20, 1 / 3)))
        self.assertEqual({e + s for e, s, _ in result.rows}, {10, 20})

    def test_empirical_atoms_exact_no_old_suffix_mean_or_fabricated_total(self):
        counts = {(32, 9872): 1, (32, 16): 2, (70, 10): 3}
        result = self.build(limit=9904, counts=counts)
        self.assertEqual({e + s for e, s, _ in result.rows}, {9904, 48, 80})
        prior = {
            (endpoint, total - endpoint): mass
            for total, _, _, endpoint, mass in result.prior_cells
        }
        for e, s, probability in result.rows:
            self.assertAlmostEqual(
                probability * result.concentration,
                counts.get((e, s), 0) + prior.get((e, s), 0),
            )
        self.assertEqual(result.empirical_mass, 6)
        self.assertEqual(result.forecast_mass, 6)

    def test_legacy_snapshot_defaults_and_explicit_cold_lengths(self):
        legacy = DemandSnapshot(1, 1, 1, 1, 0, 0, (((32, 9872), 1),), 1, 1)
        result = self.build(legacy, limit=9904)
        self.assertEqual({e + s for e, s, _ in result.rows}, {9904})
        self.assertEqual(legacy.prompt_length_counts, ())
        self.assertEqual(
            self.build(prompt_lengths=(11, 22)).length_representatives,
            ((11, 0.5), (22, 0.5)),
        )

    def test_hotspot_converges_to_empirical_demand(self):
        profile = GroupDemandProfile(gamma=1)
        for _ in range(10000):
            profile.observe(2, 10)
        result = self.build(profile.snapshot())
        probabilities = {(e, s): w for e, s, w in result.rows}
        self.assertGreater(probabilities[(2, 8)], 0.9996)
        self.assertAlmostEqual(result.prior_fraction, 4 / 10004)
        self.assertEqual(result.forecast_mass, 10000)
        self.assert_mass(result)

    def test_equivalent_whole_interval_and_split_have_same_integrated_mass(self):
        profile = GroupDemandProfile(gamma=1)
        profile.observe(0, 100)
        profile.observe(30, 100)
        profile.observe(0, 100)
        result = self.build(profile.snapshot())

        def value(intervals):
            return math.fsum(
                weight * sum(max(0, min(e, end) - start) for start, end in intervals)
                for e, _, weight in result.weighted_rows
            )

        self.assertAlmostEqual(value(((0, 90),)), value(((0, 20), (20, 50), (50, 90))))
        self.assertEqual(result.prior_mass, 4)
        self.assert_mass(result)

    def test_frequency_exact_old_counts_normalization_and_empty(self):
        config = DemandPosteriorConfig(mode="frequency")
        for counts in (
            {},
            {(32, 16): 0.1, (32, 64): 0.2, (96, 48): 0.3},
            {(0, 10): 5, (30, 10): 0, (200, 10): 8, (10, 20): 0.125},
        ):
            positive = {
                key: float(w)
                for key, w in counts.items()
                if 0 < key[0] <= 128 and w > 0
            }
            mass = sum(positive.values())
            result = self.build(counts=counts, config=config, prompt_lengths=(8192,))
            self.assertEqual(
                result.weighted_rows,
                tuple((e, s, w) for (e, s), w in sorted(positive.items())),
            )
            self.assertEqual(
                result.rows,
                tuple((e, s, w / mass) for (e, s), w in sorted(positive.items())),
            )
            self.assertEqual(result.forecast_mass, mass)
            self.assertEqual(result.prior_mass, 0)
            self.assertEqual(result.miss_probability, 0)

    def test_frequency_snapshot_ignores_seed_miss_and_unavailable(self):
        profile = GroupDemandProfile(gamma=0.5)
        for overlap, total in ((0, 100), (40, 100), (None, 200), (0, 300)):
            profile.observe(overlap, total)
        result = self.build(
            profile.snapshot(), config=DemandPosteriorConfig(mode="frequency")
        )
        self.assertEqual(result.weighted_rows, ((40, 60, 0.25),))
        self.assertEqual(result.rows, ((40, 60, 1.0),))
        self.assertEqual(result.forecast_mass, 0.25)

    def test_strength_zero_still_retains_genuine_miss_probability(self):
        profile = GroupDemandProfile(gamma=1)
        profile.observe(50, 100)
        profile.observe(0, 100)
        result = self.build(
            profile.snapshot(), config=DemandPosteriorConfig(mode="posterior", strength=0)
        )
        self.assertEqual(result.rows, ((50, 50, 0.5),))
        self.assertEqual(result.weighted_rows, result.rows)
        self.assertEqual(result.miss_probability, 0.5)
        self.assert_mass(result)

    def test_prefix_and_zero_total_boundaries(self):
        for limit, lengths in ((0, (10,)), (128, (0,)), (0, ())):
            result = self.build(limit=limit, prompt_lengths=lengths)
            self.assertEqual(result.rows, ())
            self.assertEqual(result.prior_mass, 0)
        result = self.build(limit=1000, prompt_lengths=(3,))
        self.assertEqual(result.rows, ((1, 2, 1 / 3), (2, 1, 1 / 3), (3, 0, 1 / 3)))

    def test_snapshots_results_frozen_and_cache_key_picklable(self):
        profile = GroupDemandProfile()
        profile.observe(0, 100)
        snapshot = profile.snapshot()
        result = self.build(snapshot)
        before = result.report()
        profile.observe(40, 200)
        self.assertEqual(snapshot.prompt_length_counts, ((100, 1.0),))
        self.assertEqual(result.report(), before)
        self.assertEqual(pickle.loads(pickle.dumps(result)), result)
        self.assertEqual(result.cache_key, self.build(snapshot).cache_key)
        hash(result.cache_key)
        with self.assertRaises(FrozenInstanceError):
            result.mode = "frequency"
        with self.assertRaises(FrozenInstanceError):
            snapshot.seed_miss_mass = 0

    def test_length_updates_do_not_scan_histograms(self):
        class NoScan(dict):
            def items(self):
                raise AssertionError("observation scanned histogram")

            def __iter__(self):
                raise AssertionError("observation scanned histogram")

        profile = GroupDemandProfile()
        profile.observe(0, 100)
        for attribute in ("_bins", "_prompt_lengths", "_miss_lengths"):
            setattr(profile, attribute, NoScan(getattr(profile, attribute)))
        profile.observe(30, 100)
        profile.observe(None, 200)
        profile.observe(0, 300)

    def test_environment_defaults_overrides_and_bad_values(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(DemandPosteriorConfig.from_env(), DemandPosteriorConfig())
            self.assertEqual(DemandPosteriorConfig.from_env().mode, "frequency")
            os.environ.update(
                DEFERIX_DEMAND_MODE="posterior",
                DEFERIX_DEMAND_PRIOR_STRENGTH="2.5",
                DEFERIX_DEMAND_POSITION_BINS="7",
                DEFERIX_DEMAND_LENGTH_BINS="3",
            )
            self.assertEqual(
                DemandPosteriorConfig.from_env(),
                DemandPosteriorConfig("posterior", 2.5, 7, 3),
            )
            self.assertEqual(build_demand_posterior(None, 100).mode, "posterior")
        for name, value in (
            ("DEFERIX_DEMAND_MODE", "unknown"),
            ("DEFERIX_DEMAND_PRIOR_STRENGTH", "nan"),
            ("DEFERIX_DEMAND_PRIOR_STRENGTH", "inf"),
            ("DEFERIX_DEMAND_PRIOR_STRENGTH", "-1"),
            ("DEFERIX_DEMAND_POSITION_BINS", "0"),
            ("DEFERIX_DEMAND_POSITION_BINS", "1.5"),
            ("DEFERIX_DEMAND_LENGTH_BINS", "-1"),
            ("DEFERIX_DEMAND_LENGTH_BINS", ""),
        ):
            with (
                self.subTest(name=name, value=value),
                patch.dict(os.environ, {name: value}, clear=True),
                self.assertRaises(ValueError),
            ):
                DemandPosteriorConfig.from_env()

    def test_bad_configs_and_inputs(self):
        for kwargs in (
            {"mode": "unknown"},
            {"strength": -1},
            {"strength": float("nan")},
            {"strength": float("inf")},
            {"strength": "4"},
            {"strength": True},
            {"position_bins": 0},
            {"position_bins": 1.5},
            {"position_bins": True},
            {"length_bins": -1},
            {"length_bins": False},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DemandPosteriorConfig(**kwargs)
        for counts in (
            {(-1, 1): 1},
            {(1, -1): 1},
            {(1, 1): -1},
            {(1, 1): float("nan")},
            {(1.5, 1): 1},
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                self.build(counts=counts)
        for limit in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                self.build(limit=limit)
        for length in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                self.build(prompt_lengths=(length,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
