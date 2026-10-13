"""CPU lifecycle acceptance for the temporary whole common ablation.

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /home/wuhang/miniconda3/envs/cachem/bin/python -B \
  codex_coding/src/v0.1.20.62/test_whole_common_fastpath.py

Uses real tree splitting, KV allocation, Factor owners, readers and payloads.
Fixed geometry-sensitive losses isolate candidate refresh from model execution.
"""

from contextlib import contextmanager
from functools import partial
import unittest
from unittest.mock import patch

import test_tree_factor_cache as fixtures
import whole_common_fastpath as fastpath


class GeometryValues:
    def __init__(self):
        self.dirty = True
        self.changes = 0
        self.losses = {}

    def coverage_changed(self):
        self.dirty = True
        self.changes += 1
        self.losses.clear()

    def refresh(self):
        changed, self.dirty = self.dirty, False
        return changed

    def loss(self, record, keep):
        assert not self.dirty
        key = record.group, keep
        if key not in self.losses:
            self.losses[key] = (record.span_stop - (keep or record.span_start)) / 16
        return self.losses[key]

    def clear(self):
        self.coverage_changed()

    def report(self):
        return dict(coverage_changes=self.changes)


class WholeCommonFastpathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.TreeFactorCacheTests.setUpClass()
        cls.baseline = fixtures.TreeFactorCacheTests.cache_type

    @contextmanager
    def fixture(self, mode="sequential", tail=False, enabled=True):
        class Experiment(self.baseline):
            pass

        if enabled:
            fastpath.install(Experiment)
        f = fixtures.TreeFactorCacheTests(methodName="runTest")
        f.cache_type = partial(Experiment, reclaim_selection=mode, tail_reclaim=tail,
                               tail_reclaim_headroom_pages=0)
        f.setUp()
        cache = f.cache
        cache.value_adapter = GeometryValues()
        try:
            yield f, cache
        finally:
            for rid in set(cache.pending) | set(cache.leases) | set(cache.continuations):
                cache.finish(rid)
            cache.clear()
            cache.clear()
            f.assert_drained()

    def cold(self, f, length=128, rid="A", first=0):
        req, record, node, kv = f.cold(rid=rid, tokens=tuple(range(first, first + length)))
        f.cache.finish(req.rid)
        return record, node, kv

    def test_ast_only_two_statements_omitted_and_baseline_untouched(self):
        changed, split = self.baseline._changed, self.baseline.on_node_split
        fastpath.validate_source_structure(self.baseline)
        with self.fixture() as (_, cache):
            cls = type(cache)
            installed = cls._changed, cls.on_node_split
            self.assertIs(fastpath.install(cls), cls)
            self.assertEqual((cls._changed, cls.on_node_split), installed)
            self.assertIs(cls._withdraw, self.baseline._withdraw)
            self.assertIs(cls.report, self.baseline.report)
        self.assertIs(self.baseline._changed, changed)
        self.assertIs(self.baseline.on_node_split, split)

    def test_ast_guard_rejects_drift_before_installation(self):
        class Drift(self.baseline):
            def _changed(self):
                self._ownership_version += 1
                self._dirty = False

        changed, split = Drift._changed, Drift.on_node_split
        with self.assertRaisesRegex(ValueError, "copy drift"):
            fastpath.install(Drift)
        self.assertIs(Drift._changed, changed)
        self.assertIs(Drift.on_node_split, split)

    def test_live_candidate_split_select_and_parent_reentry(self):
        for enabled in (False, True):
            for mode in ("sequential", "satisfying"):
                for middle in (32, 17):
                    with self.subTest(enabled=enabled, mode=mode, middle=middle):
                        with self.fixture(mode, enabled=enabled) as (f, cache):
                            record, node, kv = self.cold(f)
                            cache._maintain_candidates()
                            old = cache.candidates._groups[record.group]
                            self.assertEqual(old.actions[0].expected_pages, 8)
                            self.assertEqual(old.actions[0].loss_ms, 8)
                            old_ref = record.ref
                            payload = f.payload(old_ref)
                            version = cache._ownership_version
                            discards = cache.candidates.report()["discards"]
                            changes = cache.value_adapter.changes
                            free = cache.pool.available_pages
                            parent = f.endpoint_node(record.tokens[:middle])
                            shared = f.record_at(parent)
                            self.assertTrue(cache._dirty)
                            self.assertTrue(cache.value_adapter.dirty)
                            self.assertFalse(cache.value_adapter.losses)
                            self.assertEqual(cache.value_adapter.changes, changes + 1)
                            self.assertEqual(cache._ownership_version, version + int(not enabled))
                            self.assertEqual(cache.candidates.report()["discards"],
                                             discards + int(not enabled))
                            if enabled:
                                self.assertIs(cache.candidates._groups[record.group], old)
                            else:
                                self.assertNotIn(record.group, cache.candidates._groups)
                            self.assertFalse(cache.pool.is_live(old_ref))
                            self.assertEqual(cache.pool.available_pages, free)
                            f.assert_only_node_owners()
                            with patch.object(cache, "_reclaim_snapshot",
                                              side_effect=AssertionError("tail snapshot")):
                                self.assertIs(cache.select_reclaim_record(1), record)
                                action = cache._selected_action
                                self.assertEqual(action.expected_pages, 6)
                                self.assertEqual(action.loss_ms, (128 - middle) / 16)
                                self.assertGreater(action.value_version, old.actions[0].value_version)
                                self.assertNotIn(shared.group, cache.candidates._groups)
                                cache.reclaim_record(record, 1)
                            self.assertEqual(cache.pool.available_pages - free, 6)
                            self.assertFalse(cache.valid(record.binding, 128))
                            self.assertTrue(cache.valid(shared.binding, middle))
                            self.assertEqual(len(f.match(record.tokens).device_indices), middle)
                            fixtures.torch.testing.assert_close(
                                f.match(record.tokens, endpoint=128).device_indices, kv, rtol=0, atol=0)
                            self.assertTrue(cache.acquire("kept", shared.group, middle))
                            f.assert_payload(f.payload(cache.leases["kept"].ref),
                                             tuple(part[:middle] for part in payload))
                            cache.release("kept")
                            self.assertIs(cache.select_reclaim_record(1), shared)
                            self.assertEqual(cache._selected_action.expected_pages, 2)
                            cache.reclaim_record(shared, 1)
                            self.assertEqual(cache.pool.available_pages - free, 8)

    def test_pinned_reader_split_excludes_then_release_refreshes(self):
        for mode in ("sequential", "satisfying"):
            for middle in (32, 17):
                with self.subTest(mode=mode, middle=middle):
                    with self.fixture(mode) as (f, cache):
                        record, node, _ = self.cold(f)
                        cache._maintain_candidates()
                        old = cache.candidates._groups[record.group]
                        old_ref = record.ref
                        self.assertTrue(cache.acquire("reader", record.group, 128))
                        lease = cache.leases["reader"]
                        payload = f.payload(lease.ref)
                        free = cache.pool.available_pages
                        f.endpoint_node(record.tokens[:middle])
                        self.assertIs(cache.candidates._groups[record.group], old)
                        self.assertFalse(cache._deferred_refs)
                        self.assertFalse(cache.pool.is_live(old_ref))
                        self.assertTrue(cache.pool.is_live(lease.ref))
                        self.assertIsNone(cache.select_reclaim_record(1))
                        self.assertNotIn(record.group, cache.candidates._groups)
                        self.assertEqual(cache.pool.available_pages, free)
                        f.assert_payload(f.payload(lease.ref), payload)
                        cache.release("reader")
                        cache.release("reader")
                        self.assertFalse(cache._deferred_refs)
                        self.assertFalse(cache.pool.is_live(old_ref))
                        f.assert_only_node_owners()
                        self.assertIs(cache.select_reclaim_record(1), record)
                        self.assertEqual(cache._selected_action.expected_pages, 6)
                        cache.reclaim_record(record, 1)
                        self.assertEqual(cache.pool.available_pages - free, 6)

    def test_direct_owner_reader_defers_old_ref_until_drain(self):
        for mode in ("sequential", "satisfying"):
            for middle in (32, 17):
                with self.subTest(mode=mode, middle=middle):
                    with self.fixture(mode) as (f, cache):
                        record, _, _ = self.cold(f)
                        cache._maintain_candidates()
                        old_ref = record.ref
                        payload = f.payload(old_ref)
                        self.assertTrue(cache.acquire("reader", record.group, 128))
                        cache.pool.acquire(old_ref)
                        try:
                            f.endpoint_node(record.tokens[:middle])
                            self.assertTrue(cache._deferred_refs)
                            self.assertTrue(cache.pool.is_live(old_ref))
                            self.assertIsNone(cache.select_reclaim_record(1))
                            f.assert_payload(f.payload(old_ref), payload)
                        finally:
                            cache.pool.release_reader(old_ref)
                        cache.release("reader")
                        self.assertTrue(cache._dirty)
                        cache.prepare([])
                        self.assertFalse(cache._deferred_refs)
                        self.assertFalse(cache.pool.is_live(old_ref))
                        f.assert_only_node_owners()
                        self.assertIs(cache.select_reclaim_record(1), record)
                        self.assertEqual(cache._selected_action.expected_pages, 6)

    def test_kv_invalidation_discards_live_child_and_parent_groups(self):
        for mode in ("sequential", "satisfying"):
            for middle in (32, 17):
                with self.subTest(mode=mode, middle=middle):
                    with self.fixture(mode) as (f, cache):
                        record, node, _ = self.cold(f)
                        cache._maintain_candidates()
                        parent = f.endpoint_node(record.tokens[:middle])
                        shared = f.record_at(parent)
                        cache._maintain_candidates()
                        self.assertIn(record.group, cache.candidates._groups)
                        self.assertTrue(cache.acquire("reader", record.group, 128))
                        lease = cache.leases["reader"]
                        payload = f.payload(lease.ref)
                        before = cache.pool.available_pages
                        discards = cache.candidates.report()["discards"]
                        f.tree._invalidate_convreplay_logical_span(parent)
                        self.assertEqual(cache.candidates.report()["discards"], discards + 2)
                        for victim in (record, shared):
                            self.assertNotIn(victim.group, cache.records)
                            self.assertNotIn(victim.group, cache.candidates._groups)
                            self.assertFalse(cache.valid(victim.binding, victim.span_stop))
                        self.assertFalse(cache.acquire("late", record.group, 128))
                        self.assertIsNone(cache.select_reclaim_record(1))
                        self.assertEqual(cache.pool.available_pages, before)
                        f.assert_payload(f.payload(lease.ref), payload)
                        cache.release("reader")
                        self.assertEqual(cache.pool.available_pages - before, 8)

    def test_real_kv_eviction_preserves_borrowed_restore_view(self):
        for mode in ("sequential", "satisfying"):
            with self.subTest(mode=mode):
                with self.fixture(mode) as (f, cache):
                    f.test_real_kv_leaf_eviction_preserves_source_zero_borrowed_restore_ref()

    def test_real_value_adapter_invalidates_loss_cache_after_split(self):
        import test_factor_reclaim_value as values
        from factor_reclaim_value import FactorReclaimValueAdapter
        from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig

        with self.fixture() as (f, cache):
            record, _, _ = self.cold(f)
            predictor = values.Runtime({"g": values.family(counts=((32, 32, 3),))})
            for name, value in vars(predictor).items():
                setattr(cache.runtime, name, value)
            cache.runtime.planner_inventory = predictor.planner_inventory
            adapter = FactorReclaimValueAdapter(cache, costs=values.calibration(),
                demand_config=DemandPosteriorConfig(mode="frequency"))
            cache.value_adapter = adapter
            cache._changed()
            cache._maintain_candidates()
            self.assertIsNone(adapter.snapshot.reason)
            self.assertTrue(adapter._loss_cache)
            old_version = cache._cost_version
            f.endpoint_node(record.tokens[:17])
            self.assertTrue(adapter._dirty)
            self.assertFalse(adapter._loss_cache)
            self.assertTrue(cache._dirty)
            self.assertIs(cache.select_reclaim_record(1), record)
            self.assertGreater(cache._cost_version, old_version)
            self.assertIsNone(adapter.snapshot.reason)
            self.assertFalse(adapter._dirty)

    def test_tail_original_split_discards_and_changed_snapshot_rejects(self):
        for mode in ("sequential", "satisfying"):
            with self.subTest(mode=mode):
                with self.fixture(mode, tail=True) as (f, cache):
                    record, node, _ = self.cold(f)
                    cache._maintain_candidates()
                    version = cache._ownership_version
                    discards = cache.candidates.report()["discards"]
                    f.endpoint_node(record.tokens[:32])
                    self.assertEqual(cache._ownership_version, version + 1)
                    self.assertEqual(cache.candidates.report()["discards"], discards + 1)
                    self.assertNotIn(record.group, cache.candidates._groups)
                    self.assertIs(cache.select_reclaim_record(2), record)
                    self.assertGreater(cache._selected_action.keep_tokens, 0)
                    snapshot = cache._selected_snapshot
                    self.cold(f, length=32, rid="unrelated", first=1000)
                    self.assertIs(cache._selected_snapshot, snapshot)
                    before = cache.pool.memory_report()
                    span = record.span_start, record.span_stop, record.ref
                    with self.assertRaisesRegex(RuntimeError, "snapshot changed"):
                        cache.reclaim_record(record, 2)
                    self.assertEqual(cache.pool.memory_report(), before)
                    self.assertEqual((record.span_start, record.span_stop, record.ref), span)
                    self.assertTrue(cache.valid(record.binding, record.span_stop))

    def test_tail_success_and_report_contract_preserved(self):
        for tail in (False, True):
            with self.subTest(tail=tail):
                with self.fixture(tail=tail) as (f, cache):
                    record, node, _ = self.cold(f)
                    self.assertIs(cache.select_reclaim_record(2), record)
                    before = cache.pool.available_pages
                    cache.reclaim_record(record, 2)
                    report = cache.report()
                    self.assertEqual(report["tail_reclaim_enabled"], tail)
                    self.assertEqual(report["tail_reclaim_headroom_pages"], 0)
                    if tail:
                        self.assertEqual(cache.pool.available_pages - before, 2)
                        self.assertEqual(report["tail_reclaim_stats"]["trims"], 1)
                        self.assertEqual(report["tail_reclaim_last_trim"]["keep_tokens"], 96)
                        self.assertTrue(cache.valid(f.record_at(node.parent).binding, 96))
                    else:
                        self.assertEqual(cache.pool.available_pages - before, 8)
                        self.assertTrue(all(value == 0 for value in report["tail_reclaim_stats"].values()))
                        self.assertIsNone(report["tail_reclaim_last_trim"])
                        self.assertIsNone(report["tail_reclaim_reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
