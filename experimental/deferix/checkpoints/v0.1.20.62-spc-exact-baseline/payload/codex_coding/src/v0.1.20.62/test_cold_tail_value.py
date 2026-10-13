"""Bounded CPU regressions for cold-tail value; no serving/GPU certification.

Run with PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' and
PYTHONPATH=main_lib/sglang/python:codex_coding/src/v0.1.20.62.
"""

from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import math
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from cold_tail_value import ColdTailValueAdapter
from factor_reclaim_value import CostCalibration, FactorReclaimValueAdapter, SnapshotLimits
from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
from test_factor_reclaim_value import ROOT, Store, calibration, family, forbidden, record


HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
CALIBRATION_FILES = {
    "prefill": RESULTS / "chunk_prefill_cost/prefill_cost.json",
    "chain": RESULTS / "chunk_restore_cost/restore_cost.json",
}


def owned_record(group="victim", tokens=tuple(range(128)), start=32, stop=None):
    item = record(group, tokens)
    item.span_start = start
    item.span_stop = len(item.tokens) if stop is None else stop
    return item


def linear_costs():
    # Padded linear bucket costs isolate mass/density from measured noise.
    buckets = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    return CostCalibration(
        tuple((b, b / 8) for b in buckets),
        tuple((b, b / 32) for b in (*buckets, 8192, 16384)), 1.0,
        graph_grid=tuple(tuple(b / 8 for b in buckets) for _ in range(3)),
        eager_grid=tuple((4097 / 8, 6144 / 8, 8192 / 8) for _ in range(3)),
        provenance="synthetic linear B1 CPU fixture",
    )


@lru_cache(maxsize=1)
def measured_costs():
    from chunk_prefill_cost import ChunkPrefillCost
    from chunk_restore_cost import ChunkRestoreCost

    return replace(CostCalibration.from_estimator(
        NS(buckets=()), prefill=ChunkPrefillCost(CALIBRATION_FILES["prefill"]),
        chain=ChunkRestoreCost(CALIBRATION_FILES["chain"])),
        provenance="existing measured chunk prefill + complete restore chain")


def make_case(*, tokens=tuple(range(128)), start=32, stop=None,
              counts=((32, 288, 1),), costs=None, enabled=True, strength=1.0,
              families=None, records=None, **kwargs):
    victim = owned_record(tokens=tokens, start=start, stop=stop)
    store = Store(records if records is not None else [victim],
                  families if families is not None else {"g": family(tokens, counts)})
    adapter = ColdTailValueAdapter(
        store, costs=costs if costs is not None else linear_costs(),
        cold_enabled=enabled, cold_strength=strength,
        demand_config=DemandPosteriorConfig(mode="frequency"), **kwargs)
    adapter.refresh()
    return store, adapter


def i2_case(count=1, **kwargs):
    tokens = tuple(range(5981))
    # The canonical parent survives leaf eviction and serves the observed33.
    kwargs.setdefault("records", [owned_record(tokens=tokens, start=33),
                                   owned_record("parent", tokens=tokens[:33], start=0)])
    return make_case(tokens=tokens, start=33, stop=5981,
                     counts=((33, 6012, count),), costs=measured_costs(), **kwargs)


class ColdTailTests(unittest.TestCase):
    def details(self, store, adapter, keep=0):
        result = adapter.loss_details(store.records["victim"], keep)
        self.assertIsInstance(result, dict)
        for key in ("empirical_ms", "cold_ms", "total_ms", "witnesses"):
            self.assertIn(key, result)
        self.assertIsInstance(result["witnesses"], list)
        self.assertEqual(adapter.loss(store.records["victim"], keep), result["total_ms"])
        return result

    def test_off_is_exact_legacy_for_known_and_unknown_cases(self):
        cases = [
            ([owned_record()], {"g": family()}, calibration(), {}),
            ([owned_record()], {"g": family(counts=((32, 32, 3),))}, calibration(), {}),
            ([owned_record()], {"g": family(counts=())}, calibration(), {}),
            ([owned_record()], {"g": family()}, CostCalibration(calibration().prefill_buckets, ()), {}),
            ([owned_record()], {"g": family()}, calibration(), {"limits": SnapshotLimits(rows=1)}),
        ]
        for records, families, costs, options in cases:
            with self.subTest(counts=families["g"].demand_profile.snapshot().joint_counts,
                              costs=costs.provenance):
                store = Store(records, families)
                legacy = FactorReclaimValueAdapter(store, costs=costs,
                    demand_config=DemandPosteriorConfig(mode="frequency"), **options)
                cold = ColdTailValueAdapter(store, costs=costs, cold_enabled=False,
                    demand_config=DemandPosteriorConfig(mode="frequency"), **options)
                legacy.refresh()
                cold.refresh()
                self.assertEqual(cold.snapshot, legacy.snapshot)
                for keep in (0, 16, 32, 64, 128):
                    expected = legacy.loss(records[0], keep)
                    self.assertEqual(cold.loss(records[0], keep), expected)
                    self.assertEqual(cold.last_reason, legacy.last_reason)
                    detail = cold.loss_details(records[0], keep)
                    self.assertEqual(detail["total_ms"], expected)
                    self.assertEqual(detail["cold_ms"], 0.0 if expected is not None else None)

    def test_env_defaults_and_on_requires_frequency(self):
        store = Store([owned_record()], {"g": family()})
        with patch.dict(os.environ, {"DEFERIX_COLD_TAIL_MODE": "off",
                                     "DEFERIX_COLD_TAIL_STRENGTH": "1.0",
                                     "DEFERIX_DEMAND_MODE": "frequency"}):
            os.environ.pop("DEFERIX_COLD_TAIL_MODE")
            os.environ.pop("DEFERIX_COLD_TAIL_STRENGTH")
            default = ColdTailValueAdapter(store, costs=calibration())
            default.refresh()
            self.assertEqual(default.loss(store.records["victim"], 0), 2.0)
        store.runtime._online_planner.families["g"] = family(counts=((32, 288, 1),))
        with patch.dict(os.environ, {"DEFERIX_COLD_TAIL_MODE": "on",
                                     "DEFERIX_COLD_TAIL_STRENGTH": "2.0",
                                     "DEFERIX_DEMAND_MODE": "frequency"}):
            enabled = ColdTailValueAdapter(store, costs=linear_costs())
            enabled.refresh()
            self.assertGreater(enabled.loss_details(store.records["victim"], 0)["cold_ms"], 0)
            self.assertAlmostEqual(enabled.loss_details(store.records["victim"], 0)
                                   ["witnesses"][0]["weight"], 96 / 128)
        with self.assertRaises(ValueError):
            ColdTailValueAdapter(store, costs=calibration(), cold_enabled=True,
                                 demand_config=DemandPosteriorConfig(mode="posterior"))

    def test_measured_i2_positive_and_costs_cached(self):
        store, adapter = i2_case()
        with patch.object(adapter, "_service", wraps=adapter._service) as service:
            detail = self.details(store, adapter)
            calls = service.call_count
            for _ in range(8):
                self.assertEqual(self.details(store, adapter), detail)
            self.assertEqual(service.call_count, calls)
        self.assertGreater(detail["cold_ms"], 0)
        self.assertEqual(detail["empirical_ms"], 0)
        self.assertEqual(len(detail["witnesses"]), 1)
        witness = detail["witnesses"][0]
        self.assertEqual((witness["start"], witness["stop"], witness["point"]),
                         (33, 5981, 3007))
        self.assertEqual(witness["total"], 6045)
        self.assertEqual(witness["source"], 0)
        self.assertEqual(witness["alternative"], 33)
        self.assertAlmostEqual(witness["weight"], (5981 - 33) / 5981 / 2)
        costs = adapter.snapshot.costs
        before = adapter._service(costs, 6045, 33, 0)
        after = adapter._service(costs, 6045, 3007, 0)
        self.assertAlmostEqual(witness["delta_ms"], max(0, before - after))
        self.assertAlmostEqual(detail["cold_ms"], witness["weight"] * witness["delta_ms"])
        self.assertAlmostEqual(detail["total_ms"], detail["empirical_ms"] + detail["cold_ms"])

    def test_shallow_observations_reduce_absolute_bonus_not_just_ratio(self):
        bonuses = []
        for count in (1, 2, 8, 32):
            store, adapter = i2_case(count=count)
            detail = self.details(store, adapter)
            bonuses.append(detail["cold_ms"])
            self.assertAlmostEqual(detail["witnesses"][0]["weight"],
                                   (5981 - 33) / 5981 / (1 + count))
        self.assertTrue(all(a > b > 0 for a, b in zip(bonuses, bonuses[1:])))

    def test_same_tail_short_group_has_higher_density(self):
        results = []
        for length in (128, 256):
            store, adapter = make_case(tokens=tuple(range(length)), start=32, stop=96)
            results.append(self.details(store, adapter))
        short, long = results
        self.assertEqual(short["witnesses"][0]["point"], long["witnesses"][0]["point"])
        self.assertEqual(short["witnesses"][0]["delta_ms"], long["witnesses"][0]["delta_ms"])
        self.assertAlmostEqual(short["cold_ms"], 2 * long["cold_ms"])

    def test_duplicate_factor_and_ready_at_point_remove_cold_loss(self):
        store, adapter = make_case(records=[owned_record(), record("alternate")])
        self.assertEqual(self.details(store, adapter)["cold_ms"], 0)
        store, adapter = make_case()
        store.runtime.state("g", 80)
        adapter.refresh()
        self.assertEqual(self.details(store, adapter)["cold_ms"], 0)

    def test_deeper_ready_at_stop_does_not_protect_earlier_midpoint(self):
        store, adapter = make_case()
        before = self.details(store, adapter)
        store.runtime.state("g", 128)
        self.assertTrue(adapter.refresh())
        after = self.details(store, adapter)
        self.assertGreater(after["cold_ms"], 0)
        self.assertEqual(after["cold_ms"], before["cold_ms"])
        self.assertEqual(after["witnesses"][0]["source"], 0)

    def test_pending_or_wrong_identity_state_is_not_a_source(self):
        for phase, tokens in (("captured", tuple(range(128))),
                              ("ready", tuple(range(10000, 10128)))):
            store, adapter = make_case()
            before = self.details(store, adapter)["cold_ms"]
            store.runtime.state("g", 80, tokens, phase=phase)
            adapter.refresh()
            self.assertEqual(self.details(store, adapter)["cold_ms"], before)

    def test_ready_source_and_partial_alternative_are_point_local(self):
        store, adapter = make_case(records=[owned_record(), record("alternate", range(48))])
        store.runtime.state("g", 16)
        adapter.refresh()
        detail = self.details(store, adapter, keep=40)
        witness = detail["witnesses"][0]
        self.assertEqual((witness["start"], witness["stop"], witness["point"]), (40, 128, 84))
        self.assertEqual((witness["source"], witness["alternative"]), (16, 48))
        expected = max(0, adapter._service(adapter.snapshot.costs, 320, 48, 16)
                       - adapter._service(adapter.snapshot.costs, 320, 84, 16))
        self.assertAlmostEqual(detail["cold_ms"], witness["weight"] * expected)

    def test_no_invented_total_and_longest_actual_total_is_used(self):
        store, adapter = make_case(counts=((32, 32, 1),))
        detail = self.details(store, adapter)
        self.assertEqual(detail["cold_ms"], 0)
        self.assertTrue(detail.get("reason") or detail.get("cold_reason")
                        or any(w.get("reason") or w.get("status") == "missing_observed_total"
                               for w in detail["witnesses"]))
        store, adapter = make_case(counts=((32, 352, 1), (16, 496, 1)))
        witnesses = self.details(store, adapter)["witnesses"]
        self.assertEqual(len(witnesses), 1)
        self.assertEqual(witnesses[0]["total"], 512)

    def test_empty_known_length_seed_miss_and_unavailable(self):
        cases = []
        for observations in ((0,), (0, 0), (None,), (0, None)):
            observed = family(counts=())
            for endpoint in observations:
                observed.demand_profile.observe(endpoint, 320)
            store, adapter = make_case(families={"g": observed})
            detail = self.details(store, adapter)
            self.assertGreater(detail["cold_ms"], 0)
            demand = observed.demand_profile.snapshot()
            self.assertAlmostEqual(detail["witnesses"][0]["weight"],
                96 / 128 / (1 + max(0, demand.observed_mass - demand.seed_miss_mass)))
            self.assertEqual(adapter.snapshot.demand_rows, 0)
            cases.append(detail["cold_ms"])
        self.assertAlmostEqual(cases[0], 2 * cases[1])
        self.assertEqual(cases[0], cases[2])
        self.assertEqual(cases[0], cases[3])
        store, adapter = make_case(counts=())
        detail = self.details(store, adapter)
        self.assertIsNone(detail["total_ms"])
        self.assertIsNone(detail["cold_ms"])
        self.assertEqual(detail["reason"], "cold_empty_evidence_unavailable")
        self.assertTrue(detail.get("reason") or detail.get("cold_reason")
                        or any(w.get("reason") or w.get("status") == "missing_observed_total"
                               for w in detail["witnesses"]))
        self.assertTrue(all(w["total"] == 0 for w in detail["witnesses"]))

    def test_empty_demand_with_uncalibrated_probe_remains_unknown(self):
        observed = family(counts=())
        observed.demand_profile.observe(None, 320)
        store, adapter = make_case(families={"g": observed},
                                  costs=CostCalibration(((16, 1.0),), ((16, 1.0),)))
        detail = self.details(store, adapter)
        self.assertIsNone(detail["total_ms"])
        self.assertEqual(detail["reason"], "cold_empty_evidence_unavailable")
        queries = adapter.cold_report()["stats"]["service_queries"]
        self.assertIsNone(adapter.loss(store.records["victim"], 0))
        self.assertEqual(adapter.cold_report()["stats"]["service_queries"], queries)

    def test_zero_strength_keeps_legacy_empty_unavailable(self):
        store, adapter = make_case(counts=(), strength=0)
        self.assertIsNone(adapter.loss(store.records["victim"], 0))

    def test_unsupported_cold_calibration_preserves_empirical_and_reason(self):
        for costs in (replace(calibration(), restore_buckets=((16, 1), (32, 2))),
                      replace(calibration(), prefill_buckets=((16, 2), (32, 4), (64, 8)))):
            # An unavailable overlap still supplies a real observed total T.
            observed = family(counts=((32, 32, 1),))
            observed.demand_profile.observe(None, 384)
            store, adapter = make_case(families={"g": observed}, costs=costs)
            detail = self.details(store, adapter)
            self.assertEqual(detail["empirical_ms"], 2.0)
            self.assertEqual(detail["total_ms"], 2.0)
            self.assertEqual(detail["cold_ms"], 0)
            self.assertTrue(detail.get("reason") or detail.get("cold_reason")
                            or any(w.get("reason") or w.get("status") == "uncalibrated_cost"
                                   for w in detail["witnesses"]))

    def test_original_empirical_unknown_stays_none(self):
        store, adapter = make_case(costs=CostCalibration(calibration().prefill_buckets, ()))
        self.assertIsNone(adapter.loss(store.records["victim"], 0))
        store, adapter = make_case()
        store.records["victim"].generation += 1
        self.assertIsNone(adapter.loss(store.records["victim"], 0))
        adapter.refresh()
        self.assertIsNone(adapter.loss(store.records["victim"], 0))

    def test_owned_bounds_and_max_observed_depth_only(self):
        store, adapter = make_case(start=48, stop=112, counts=((64, 320, 1),))
        witness = self.details(store, adapter)["witnesses"][0]
        self.assertEqual((witness["start"], witness["stop"], witness["point"]), (64, 112, 88))
        store, adapter = make_case()
        del store.records["victim"].span_start
        del store.records["victim"].span_stop
        adapter.coverage_changed()
        adapter.refresh()
        self.assertEqual(self.details(store, adapter)["cold_ms"], 0)
        store, adapter = make_case(families={"g": family((*range(96), 999, *range(97, 128)),
                                                        ((32, 352, 1),))})
        self.assertEqual(self.details(store, adapter)["witnesses"][0]["stop"], 96)

    def test_no_planner_or_hist_mutation_and_score_uses_snapshot(self):
        store, adapter = make_case()
        observed = store.runtime._online_planner.families["g"].demand_profile
        before = deepcopy(vars(observed))
        planner_before = deepcopy(vars(store.runtime._online_planner))
        adapter.coverage_changed()
        adapter.refresh()
        expected = self.details(store, adapter)
        self.assertEqual(vars(observed), before)
        planner_after = vars(store.runtime._online_planner)
        self.assertEqual({k: v for k, v in planner_after.items() if k != "families"},
                         {k: v for k, v in planner_before.items() if k != "families"})
        self.assertEqual(set(planner_after["families"]), set(planner_before["families"]))
        for group, current in planner_after["families"].items():
            self.assertEqual({k: v for k, v in vars(current).items() if k != "demand_profile"},
                {k: v for k, v in vars(planner_before["families"][group]).items()
                 if k != "demand_profile"})
        self.assertEqual(adapter._weighted_demand["g"], ((32, 288, 1.0),))
        with patch.object(observed, "snapshot", side_effect=forbidden), \
             patch.object(adapter, "_posterior_builder", side_effect=forbidden):
            store.runtime.planner_inventory = forbidden
            store.records["victim"].tree.match_prefix = forbidden
            for keep in (0, 16, 48, 96, 128):
                adapter.loss_details(store.records["victim"], keep)
            self.assertEqual(self.details(store, adapter), expected)

    def test_cached_details_do_not_score_and_returned_unknown_is_not_sticky(self):
        store, adapter = make_case()
        victim = store.records["victim"]
        self.assertIsNone(adapter.cached_loss_details(victim, 0))
        detail = self.details(store, adapter)
        with patch.object(adapter, "loss", side_effect=forbidden), \
             patch.object(adapter, "_service", side_effect=forbidden):
            for _ in range(8):
                self.assertEqual(adapter.cached_loss_details(victim, 0), detail)
        victim.valid = False
        self.assertIsNone(adapter.loss(victim, 0))
        victim.valid = True
        self.assertEqual(self.details(store, adapter), detail)

    def test_context_matches_snapshot_record_order_and_ready_sorted(self):
        store, adapter = make_case(records=[owned_record(), record("aaa", range(48))])
        store.runtime.state("g", 64)
        store.runtime.state("g", 16)
        adapter.refresh()
        context = adapter._valuation_contexts["g"]
        self.assertIsInstance(context["prefix"], tuple)
        self.assertEqual(context["matches"], (48, 128))
        self.assertEqual(tuple(r.group for r in adapter.snapshot.records), ("aaa", "victim"))
        self.assertEqual(context["ready"], (16, 64))
        self.assertEqual(context["demand"].joint_counts, (((32, 288), 1.0),))

    def test_refresh_invalidates_cached_demand_ready_coverage_and_clear(self):
        store, adapter = make_case()
        first = self.details(store, adapter)
        profile = store.runtime._online_planner.families["g"].demand_profile
        profile.observe(32, 320)
        self.assertTrue(adapter.refresh())
        second = self.details(store, adapter)
        self.assertLess(second["cold_ms"], first["cold_ms"])
        self.assertFalse(adapter.refresh())
        alternate = record("alternate")
        store.records["alternate"] = alternate
        adapter.coverage_changed()
        self.assertIsNone(adapter.loss(store.records["victim"], 0))
        self.assertTrue(adapter.refresh())
        self.assertEqual(self.details(store, adapter)["cold_ms"], 0)
        alternate.valid = False
        self.assertTrue(adapter.refresh())
        self.assertEqual(self.details(store, adapter)["cold_ms"], second["cold_ms"])
        store.runtime.state("g", 80)
        self.assertTrue(adapter.refresh())
        self.assertEqual(self.details(store, adapter)["cold_ms"], 0)
        adapter.clear()
        self.assertIsNone(adapter.loss(store.records["victim"], 0))
        self.assertTrue(adapter.refresh())
        self.assertEqual(self.details(store, adapter)["cold_ms"], 0)

    def test_split_conserves_weight_mass_without_claiming_equal_cost(self):
        details = []
        for start, stop in ((32, 128), (32, 80), (80, 128)):
            store, adapter = make_case(start=start, stop=stop)
            details.append(self.details(store, adapter))
        whole, left, right = details
        weight = lambda d: math.fsum(w["weight"] for w in d["witnesses"])
        self.assertAlmostEqual(weight(whole), weight(left) + weight(right))
        self.assertAlmostEqual(weight(whole), 96 / 128 / 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
