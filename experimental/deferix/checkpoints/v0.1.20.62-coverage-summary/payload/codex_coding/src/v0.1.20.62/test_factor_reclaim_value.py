"""Pure CPU regressions; synthetic measured curves are not E2E evidence.

Run: PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' python
     codex_coding/src/v0.1.20.62/test_factor_reclaim_value.py
"""

from collections import OrderedDict
from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import pickle
import runpy
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from factor_reclaim_value import (
    CostCalibration, FactorReclaimValueAdapter, SnapshotLimits, _identity,
)


ROOT = Path(__file__).resolve().parents[3]
GroupDemandProfile = runpy.run_path(str(ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_demand_profile.py"))["GroupDemandProfile"]
BUCKETS = (16, 32, 64, 128, 256, 512)


def calibration():
    return CostCalibration(tuple((b, b / 8) for b in BUCKETS),
                           tuple((b, b / 16) for b in BUCKETS), 1.0,
                           provenance="synthetic B1 CPU fixture")


def record(group, tokens=tuple(range(128)), namespace=None, generation=1):
    tokens = tuple(tokens)
    return NS(group=group, tokens=tokens, slots=range(len(tokens)),
              generation=generation, valid=True, tree=NS(match_prefix=forbidden),
              _extra_key=namespace, binding=NS(group=group, source=0,
                  stop=len(tokens), generation=generation, source_generation=0))


def forbidden(*args, **kwargs):
    raise AssertionError("tree/GPU path must never run")


def family(tokens=tuple(range(128)), counts=((32, 32, 1),), unavailable=0):
    profile = GroupDemandProfile(gamma=1.0)
    for _ in range(unavailable):
        profile.observe(None, 64)
    for endpoint, suffix, count in counts:
        for _ in range(count):
            profile.observe(endpoint, endpoint + suffix)
    return NS(planning_prefix=list(tokens), common_prefix=list(tokens),
              demand_profile=profile)


class Runtime:
    def __init__(self, families):
        self._online_planner = NS(families=families, _async_epoch=0,
                                 _async_applied=0, refresh_count=0,
                                 refresh_interval=8, refresh_warmup_requests=8)
        self._state_transition = NS(entries={}, counts={})
        self._state_replica_refs = {}
        self._state_prefix_identities = {}
        self._states = {}
        self.inventory_calls = 0

    def planner_inventory(self):
        self.inventory_calls += 1
        result = {}
        for (group, position), ticket in sorted(self._state_transition.entries.items()):
            item = result.setdefault(group, NS(states={}, pending_states=set(),
                                               state_prefix_identities={}))
            if ticket.phase == "ready":
                item.states[position] = 0
                item.state_prefix_identities[position] = ticket.identity
            else:
                item.pending_states.add(position)
        return result

    def state(self, group, position, tokens=tuple(range(128)), phase="ready"):
        self._state_transition.entries[group, position] = NS(
            phase=phase, identity=_identity(tokens[:position]),
            ref=NS(slot_id=len(self._state_transition.entries), generation=1))


class Store:
    def __init__(self, records, families):
        self.records = OrderedDict((r.group, r) for r in records)
        self.runtime = Runtime(families)

    def valid(self, binding, endpoint):
        r = self.records.get(binding.group)
        return bool(r and r.valid and binding.generation == r.generation
                    and 0 < endpoint <= len(r.slots))


class ValueTests(unittest.TestCase):
    def make(self, records=None, families=None, costs=None, **kwargs):
        store = Store(records or [record("victim")], families or {"a": family()})
        adapter = FactorReclaimValueAdapter(store, costs=costs or calibration(), **kwargs)
        self.assertTrue(adapter.refresh())
        return store, adapter

    def test_shallow_fork_is_counted_and_trim_preserves_it(self):
        # 64-token prefill=8; 32 restore=2 plus 32 suffix prefill=4 => loss=2.
        store, adapter = self.make(families={"fork": family(counts=((32, 32, 3),))})
        victim = store.records["victim"]
        self.assertEqual(adapter.loss(victim, 0), 6.0)
        self.assertEqual(adapter.loss(victim, 32), 0.0)
        # Retained16: restore=1, remaining48 rounds to bucket64=8; loss=3.
        self.assertEqual(adapter.loss(victim, 16), 9.0)
        self.assertFalse(adapter.refresh())
        self.assertEqual(store.runtime.inventory_calls, 1)
        self.assertFalse(adapter.report()["runtime_exact"])

    def test_ready_deep_state_changes_only_matching_covered_requests(self):
        store, adapter = self.make(families={
            "deep": family(counts=((128, 32, 1),)),
            "shallow": family(counts=((32, 32, 1),)),
            "other": family(tokens=(999, *range(1, 128)), counts=((128, 32, 1),)),
        })
        victim = store.records["victim"]
        self.assertEqual(adapter.loss(victim, 0), 22.0)
        store.runtime.state("deep", 64, phase="captured")
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.loss(victim, 0), 22.0)
        store.runtime._state_transition.entries["deep", 64].phase = "ready"
        self.assertTrue(adapter.refresh())
        # Deep loss: prefill96+State=17 minus restore64+suffix32=8 =>9.
        self.assertEqual(adapter.loss(victim, 0), 11.0)
        self.assertEqual(adapter.report()["ready_states"], 1)
        self.assertEqual(adapter.report()["identity_hashes"], 3)

    def test_demand_counts_across_groups_are_not_normalized_per_group(self):
        store, adapter = self.make(families={"a": family(counts=((32, 32, 2),)),
                                             "b": family(counts=((32, 32, 5),))})
        self.assertEqual(adapter.loss(store.records["victim"], 0), 14.0)
        self.assertEqual(adapter.report()["empirical_mass"], 7.0)

    def test_shared_coverage_alternatives_and_global_publication(self):
        store, adapter = self.make()
        victim = store.records["victim"]
        self.assertEqual(adapter.loss(victim, 0), 2.0)
        # Another fork shares exactly the requested prefix, despite a distinct
        # allocation ref namespace/group and unrelated tail tokens.
        alternate = record("alternate", (*range(32), 999, *range(33, 128)))
        store.records[alternate.group] = alternate
        adapter.coverage_changed()
        self.assertIsNone(adapter.loss(victim, 0))
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.loss(victim, 0), 0.0)
        alternate.valid = False
        self.assertTrue(adapter.refresh())  # serial need not change on retire.
        self.assertEqual(adapter.loss(victim, 0), 2.0)

    def test_partial_alternative_is_a_known_bucket_surrogate(self):
        store, adapter = self.make(records=[record("victim"), record("short", range(16))])
        self.assertEqual(adapter.loss(store.records["victim"], 0), 3.0)
        self.assertEqual(adapter.report()["known_losses"], 1)
        self.assertNotIn("partial_factor_route_unknown", adapter.report()["unknown_reasons"])

    def test_historic_unavailable_does_not_poison_observed_bins(self):
        store, adapter = self.make(families={"a": family(unavailable=5)})
        self.assertEqual(adapter.loss(store.records["victim"], 0), 2.0)
        self.assertEqual(adapter.report()["unavailable_observations"], 5)
        self.assertEqual(adapter.snapshot.demand_rows, 1)

    def test_demand_first_eight_active_then_eight_batch_and_geometry_fresh(self):
        store, adapter = self.make(families={"a": family(counts=((32, 32, 8),))})
        victim = store.records["victim"]
        profile = store.runtime._online_planner.families["a"].demand_profile
        self.assertEqual(adapter.loss(victim, 0), 16.0)
        for _ in range(7):
            profile.observe(32, 64)
            self.assertFalse(adapter.refresh())
        # A READY change captures new geometry with the frozen eight samples.
        store.runtime.state("a", 64)
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.loss(victim, 0), 16.0)
        self.assertEqual(adapter.report()["demand_captures"], 1)
        profile.observe(32, 64)
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.loss(victim, 0), 32.0)
        self.assertEqual(adapter.report()["demand_captures"], 2)
        # Before warmup each newly observed sample is visible.
        cold, active = self.make()
        cold.runtime._online_planner.families["a"].demand_profile.observe(32, 64)
        self.assertTrue(active.refresh())
        self.assertEqual(active.loss(cold.records["victim"], 0), 4.0)

    def test_committed_planning_refresh_can_advance_demand_before_batch(self):
        store, adapter = self.make(families={"a": family(counts=((32, 32, 8),))})
        planner = store.runtime._online_planner
        planner.families["a"].demand_profile.observe(32, 64)
        planner.refresh_count += 1
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.loss(store.records["victim"], 0), 18.0)

    def test_geometry_and_ready_hash_are_once_per_path_not_per_demand_row(self):
        store, adapter = self.make(records=[record("victim"), record("other", range(64))],
            families={"a": family(counts=tuple((e, 16, 1) for e in (16, 32, 64, 96, 128)))})
        self.assertEqual(adapter.report()["lcp_computations"], 2)
        store.runtime.state("a", 64)
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.report()["lcp_computations"], 2)
        self.assertEqual(adapter.report()["identity_hashes"], 1)
        adapter.coverage_changed()
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.report()["identity_hashes"], 1)
        self.assertEqual(adapter.report()["lcp_computations"], 2)

    def test_scoring_does_not_visit_other_records_or_inventory(self):
        store, adapter = self.make()
        victim = store.records["victim"]
        store.records = NS(values=forbidden, items=forbidden)
        store.runtime.planner_inventory = forbidden
        for _ in range(20):
            self.assertEqual(adapter.loss(victim, 16), 3.0)
        self.assertEqual(adapter.report()["loss_cache_hits"], 19)
        self.assertGreaterEqual(adapter.report()["snapshot_ms"], 0)
        self.assertGreaterEqual(adapter.report()["refresh_ms"], adapter.report()["snapshot_ms"])

    def test_snapshot_is_frozen_and_has_no_mutable_cost_references(self):
        store, adapter = self.make()
        with self.assertRaises(FrozenInstanceError):
            adapter.snapshot.demand_mass = 0
        victim = store.records["victim"]
        frozen = adapter.snapshot
        store.runtime._online_planner.families["a"].planning_prefix[0] = 999
        self.assertEqual(frozen.records[0].tokens[0], 0)
        self.assertEqual(adapter.loss(victim, 0), 2.0)
        # Snapshot contains only dataclasses and scalar/tuple values, including
        # frozen demand costs, not the observer's runpy-defined snapshot type.
        self.assertEqual(pickle.loads(pickle.dumps(frozen)), frozen)

    def test_aba_or_misaligned_binding_is_unknown(self):
        store, adapter = self.make()
        victim = store.records["victim"]
        victim.generation += 1
        self.assertIsNone(adapter.loss(victim, 0))
        self.assertTrue(adapter.refresh())
        self.assertIsNone(adapter.loss(victim, 0))
        self.assertEqual(adapter.report()["last_reason"], "unaligned_record_binding")

    def test_mixed_namespaces_empty_demand_and_bounds_fail_honestly(self):
        cases = [
            ([record("a", namespace="a"), record("b", namespace="b")],
             {"a": family()}, {}, "observer_namespace_ambiguous"),
            ([record("a")], {"a": family(counts=(), unavailable=1)}, {}, "empty_empirical_demand"),
            ([record("a"), record("b")], {"a": family()},
             {"limits": SnapshotLimits(records=1)}, "snapshot_registration_bound"),
        ]
        for records, families, options, reason in cases:
            with self.subTest(reason=reason):
                _, adapter = self.make(records, families, **options)
                self.assertIsNone(adapter.loss(records[0], 0))
                self.assertEqual(adapter.last_reason, reason)

    def test_missing_restore_or_exceeded_prefill_range_is_unknown_not_zero(self):
        for costs in (CostCalibration(calibration().prefill_buckets, ()),
                      replace(calibration(), prefill_buckets=((16, 2),))):
            store, adapter = self.make(costs=costs)
            self.assertIsNone(adapter.loss(store.records["victim"], 0))
            self.assertEqual(adapter.last_reason, "uncalibrated_service_cost")

    def test_nonmonotonic_measured_costs_preserved_and_losses_nonnegative(self):
        costs = replace(calibration(), restore_buckets=((16, 1), (32, 100), (64, 3)))
        store, adapter = self.make(costs=costs)
        self.assertEqual(adapter.loss(store.records["victim"], 0), 0.0)
        self.assertEqual(adapter.snapshot.costs.restore(32), 100.0)

    def test_clear_releases_snapshot_and_refresh_required(self):
        store, adapter = self.make()
        adapter.clear()
        self.assertIsNone(adapter.snapshot)
        self.assertIsNone(adapter.loss(store.records["victim"], 0))
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.loss(store.records["victim"], 0), 2.0)

    def test_default_adapter_loads_launcher_costs_not_ab_restore_increment(self):
        store = Store([record("victim")], {"a": family()})
        store.runtime._online_planner._ab_planner = NS(
            buckets=calibration().prefill_buckets, restore=((16, 99999),))
        with tempfile.TemporaryDirectory() as temporary:
            recovery = Path(temporary) / "recovery.json"
            recovery.write_text(json.dumps({"restore_ms": {
                str(k): v for k, v in calibration().restore_buckets},
                "physical_state_ms": 1.0, "provenance": "synthetic CPU measurement"}))
            with patch.dict(os.environ, {"FACTOR_AWARE_RECOVERY_COST": str(recovery),
                                         "PREFILL_CHUNK_COST": "", "FACTOR_CHAIN_COST": ""}):
                adapter = FactorReclaimValueAdapter(store)
                self.assertTrue(adapter.refresh())
                self.assertEqual(adapter.loss(store.records["victim"], 0), 2.0)
        store.runtime._online_planner._ab_planner = NS(buckets=calibration().prefill_buckets,
                                                      restore=((16, 99999),))
        with patch.dict(os.environ, {"FACTOR_AWARE_RECOVERY_COST": "",
                                     "PREFILL_CHUNK_COST": "", "FACTOR_CHAIN_COST": ""}):
            adapter = FactorReclaimValueAdapter(store)
            self.assertTrue(adapter.refresh())
            self.assertIsNone(adapter.loss(store.records["victim"], 0))

    def test_many_rows_long_paths_reuse_lcp_hash_and_candidate_cost_cache(self):
        # Exercise 8 groups x 64 records x 64 rows on 8192-token paths. This is
        # structural complexity evidence, not a latency threshold or GPU test.
        tokens = tuple(range(8192))
        records = [record(f"r-{i:03}", tokens) for i in range(64)]
        families = {f"g-{i}": family(tokens, tuple((e, 16, 1) for e in range(64, 4160, 64)))
                    for i in range(8)}
        store = Store(records, families)
        for i in range(4):
            store.runtime.state(f"state-{i}", (i + 1) * 64, tokens)
        long_costs = CostCalibration(((16, 1), (8192, 100), (16384, 200)),
                                    ((16, 1), (8192, 20)), 1)
        adapter = FactorReclaimValueAdapter(store, costs=long_costs)
        self.assertTrue(adapter.refresh())
        report = adapter.report()
        self.assertEqual(report["lcp_computations"], 512)
        self.assertEqual(report["identity_hashes"], 32)
        self.assertEqual(report["demand_rows"], 512)
        adapter.coverage_changed()
        self.assertTrue(adapter.refresh())
        self.assertEqual(adapter.report()["lcp_computations"], 512)
        self.assertEqual(adapter.report()["identity_hashes"], 32)
        for victim in records:
            for cut in (0, 16, 64, 128):
                self.assertEqual(adapter.loss(victim, cut), 0.0)
        for victim in records:
            self.assertEqual(adapter.loss(victim, 0), 0.0)
        self.assertEqual(adapter.report()["loss_cache_hits"], 64)
        print("CPU geometry evidence:", {key: adapter.report()[key] for key in
              ("snapshot_ms", "last_snapshot_ms", "refresh_ms", "lcp_computations",
               "identity_hashes", "demand_captures", "known_losses", "loss_cache_hits")})

    def test_chunk_prefill_and_chain_costs_match_existing_cpu_evaluators(self):
        from chunk_prefill_cost import ChunkPrefillCost
        from chunk_restore_cost import ChunkRestoreCost
        from test_chunk_prefill_cost import calibration as prefill_data
        from test_chunk_restore_cost import calibration as chain_data
        prefill = ChunkPrefillCost(prefill_data())
        chain = ChunkRestoreCost(chain_data())
        costs = CostCalibration.from_estimator(NS(buckets=()), prefill=prefill, chain=chain)
        for raw, prefix in ((0, 0), (17, 64), (4096, 500), (4097, 2048),
                            (6144, 8192), (8192, 8192), (14957, 100)):
            with self.subTest(raw=raw, prefix=prefix):
                self.assertAlmostEqual(costs.prefill(raw, prefix), float(prefill.cost(raw, prefix)))
        for distance in (0, 1, 32, 4096, 8192, 8193, 16384):
            self.assertEqual(costs.restore(distance), float(chain.cost(distance)))
        self.assertIsNone(costs.restore(16385))


if __name__ == "__main__":
    unittest.main(verbosity=2)
