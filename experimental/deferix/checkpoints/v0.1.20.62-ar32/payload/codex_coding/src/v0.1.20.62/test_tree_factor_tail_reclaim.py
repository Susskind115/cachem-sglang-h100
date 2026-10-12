"""CPU geometry, ownership and execution guards for Factor leaf tail reclaim.

Run with CUDA_VISIBLE_DEVICES='' and the cachem Python environment. Real value
model integration lives in test_tail_value_integration.py; these tests use fixed
losses to isolate tree, page, metadata and reader behavior.
"""

from dataclasses import replace
from functools import partial
import importlib
import os
import unittest
from unittest.mock import patch

import test_tree_factor_cache as fixtures
from factor_coverage_view import IncrementalCoverageIndex
from test_full_factor_chunk_capture import request


class FixedLoss:
    def __init__(self, score=None):
        self.score = score or (lambda record, keep: 10.0 if keep == 0 else 3.0)
        self.calls = []
        self.changes = 0
        self.version_changed = False

    def refresh(self):
        changed, self.version_changed = self.version_changed, False
        return changed

    def loss(self, record, keep):
        self.calls.append((record.group, keep))
        return self.score(record, keep)

    def coverage_changed(self):
        self.changes += 1

    def clear(self):
        pass

    def report(self):
        return dict(coverage_changes=self.changes)


class TailReclaimTests(unittest.TestCase):
    def setUp(self):
        fixtures.TreeFactorCacheTests.setUpClass()
        self.f = fixtures.TreeFactorCacheTests(methodName="runTest")
        self.f.cache_type = partial(self.f.cache_type, tail_reclaim=True,
                                    tail_reclaim_headroom_pages=0)
        self.f.setUp()
        self.cache = self.f.cache
        self.install_loss()
        self.external_refs = []

    def tearDown(self):
        cache = self.f.cache
        for ref, reader in self.external_refs:
            if reader:
                cache.pool.release_reader(ref)
            cache.pool.retire_shared(ref)
        for rid in set(cache.pending) | set(cache.leases) | set(cache.continuations):
            cache.finish(rid)
        cache.clear()
        self.f.assert_drained()

    def install_loss(self, score=None):
        self.cache.value_adapter = FixedLoss(score)
        self.cache._changed()

    def cold(self, length=128):
        req, record, node, kv = self.f.cold(tokens=tuple(range(length)))
        self.cache.finish(req.rid)
        return record, node, kv

    def alias(self, record, start, stop, reader=False):
        ref = self.cache._slice_owner(record.ref, record.tokens, start, stop, "test-alias")
        if reader:
            self.cache.pool.acquire(ref)
        self.external_refs.append((ref, reader))
        self.cache._changed()
        return ref

    def select(self, record, shortage):
        self.assertIs(self.cache.select_reclaim_record(shortage), record)
        return self.cache._selected_action

    def reject_without_mutation(self, record, shortage, pattern):
        before = self.cache.pool.memory_report()
        routes = fixtures.deepcopy(fixtures.metadata(record.node))
        span = record.span_start, record.span_stop, record.ref
        with self.assertRaisesRegex(RuntimeError, pattern):
            self.cache.reclaim_record(record, shortage)
        self.assertEqual(self.cache.pool.memory_report(), before)
        self.assertEqual(fixtures.metadata(record.node), routes)
        self.assertEqual((record.span_start, record.span_stop, record.ref), span)
        self.assertTrue(record.valid)

    def test_default_constructor_ignores_environment_and_has_numeric_stats(self):
        runtime = self.cache.runtime
        with patch.dict(os.environ, {"DEFERIX_FACTOR_TAIL_RECLAIM": "1",
                                     "DEFERIX_FACTOR_RECLAIM_SELECTION": "satisfying"}):
            default = fixtures.TreeFactorCacheTests.cache_type(runtime)
        report = default.report()
        self.assertTrue(report["tail_reclaim_enabled"])
        self.assertEqual(report["tail_reclaim_headroom_pages"], 8)
        self.assertEqual(report["reclaim_selection"], "sequential")
        self.assertTrue(all(type(v) in (int, float) for v in report["tail_reclaim_stats"].values()))
        self.assertIsNone(report["tail_reclaim_last_trim"])

    def test_longest_prefix_page_views_payload_and_source_zero_lease(self):
        record, node, kv = self.cold()
        old_binding, old_pages = record.binding, record.ref.pages
        original_payload = self.f.payload(record.ref)
        original_raw = tuple(t.clone() for t in (self.cache.raw, self.cache.g, self.cache.beta))
        self.cache.coverage_index = IncrementalCoverageIndex(self.cache)
        self.cache.coverage_index.published(record)
        depths, _ = self.cache.coverage_index.build({"q": record.tokens}, {"q": 128})
        self.assertEqual(depths["q"], 128)
        action = self.select(record, 3)
        self.assertEqual((action.keep_tokens, action.expected_pages), (80, 3))
        age, tree_age = record.last_used, node.last_access_time
        with patch.object(self.cache.pool, "reserve_prefix", side_effect=AssertionError("payload allocation")):
            self.cache.reclaim_record(record, 3)
        kept = self.f.record_at(node.parent)
        self.f.assert_interval(kept, 0, 80, tuple(range(128)))
        self.assertEqual(kept.ref.pages, old_pages[:5])
        self.assertEqual((kept.last_used, node.last_access_time, node.parent.last_access_time),
                         (age, tree_age, tree_age))
        self.assertNotEqual(kept.generation, old_binding.generation)
        self.assertFalse(self.cache.valid(old_binding, 128))
        self.assertNotIn(record.group, self.cache.candidates._groups)
        self.assertNotIn(fixtures.ROUTE, fixtures.metadata(node))
        self.assertNotIn(fixtures.DEPENDENCIES, fixtures.metadata(node))
        self.assertEqual(len(self.f.match(tuple(range(128))).device_indices), 80)
        self.assertTrue(self.cache.acquire("kept", kept.group, 80))
        view = self.cache.leases["kept"]
        self.assertEqual(view.ref.source.token_length, 0)
        self.f.assert_payload(self.f.payload(view.ref), tuple(p[:80] for p in original_payload))
        self.cache.finish("kept")
        fixtures.torch.testing.assert_close(self.f.match(tuple(range(128)), endpoint=128).device_indices,
                                            kv, rtol=0, atol=0)
        for current, original in zip((self.cache.raw, self.cache.g, self.cache.beta), original_raw):
            fixtures.torch.testing.assert_close(current, original, rtol=0, atol=0)
        depths, witnesses = self.cache.coverage_index.build({"q": tuple(range(128))}, {"q": 128})
        self.assertEqual(depths["q"], 80)
        self.assertEqual(witnesses["q"]["generation"], kept.generation)
        report = self.cache.report()
        self.assertEqual(report["tail_reclaim_stats"]["freed_pages"], 3)
        self.assertEqual(report["tail_reclaim_stats"]["retained_tokens"], 80)
        self.assertEqual(report["tail_reclaim_last_trim"]["trim_start"], 80)
        self.assertEqual(report["tail_reclaim_last_trim"]["trim_stop"], 128)
        self.f.assert_only_node_owners()

    def test_disabled_tail_does_not_run_cut_snapshots_or_extra_value_refresh(self):
        record, _, _ = self.cold()
        self.cache.tail_reclaim_enabled = False
        with (
            patch.object(self.cache, "_reclaim_snapshot", side_effect=AssertionError("cut snapshot")),
            patch.object(self.cache, "_select_tail", side_effect=AssertionError("cut selection")),
        ):
            action = self.select(record, 2)
            self.assertEqual(action.keep_tokens, 0)
            before = self.cache.pool.available_pages
            with patch.object(self.cache.value_adapter, "refresh", side_effect=AssertionError("extra refresh")):
                self.cache.reclaim_record(record, 2)
        self.assertEqual(self.cache.pool.available_pages - before, 8)
        self.assertTrue(all(value == 0 for value in self.cache.tail_stats.values()))

    def test_non_page_start_and_end_trim_only_last_physical_page(self):
        case = self.f.fork(a_length=97, b_length=43, fork=17)
        self.install_loss(lambda r, keep: (10.0 if keep == 0 else 3.0)
                          if r is case.a else 100.0)
        pages, old_binding = case.a.ref.pages, case.a.binding
        action = self.select(case.a, 1)
        self.assertEqual((action.keep_tokens, action.expected_pages), (96, 1))
        before = self.cache.pool.available_pages
        self.cache.reclaim_record(case.a, 1)
        self.assertEqual(self.cache.pool.available_pages - before, 1)
        kept = self.f.record_at(case.a_leaf.parent)
        self.f.assert_interval(kept, 17, 96, case.a_tokens)
        self.assertEqual(kept.ref.pages, pages[:-1])
        self.assertIs(self.cache._node_records[case.parent.id], case.shared)
        self.assertFalse(self.cache.valid(old_binding, 97))
        self.assertEqual(len(self.f.match(case.a_tokens).device_indices), 96)
        self.assertEqual(len(self.f.match(case.b_tokens).device_indices), 43)
        fixtures.torch.testing.assert_close(self.f.match(case.a_tokens, endpoint=97).device_indices,
                                            case.a_kv, rtol=0, atol=0)
        self.f.assert_only_node_owners()

    def test_absolute_cut_aligns_with_real_32_token_kv_pages(self):
        self.cache.clear()
        with patch.dict(fixtures.sys.modules, {
            "sglang.test.test_utils": fixtures.SimpleNamespace(CustomTestCase=unittest.TestCase)
        }):
            tree_fixtures = importlib.import_module("test_unified_radix_cache_unittest")
            config = partial(tree_fixtures.CacheConfig, page_size=32, enable_mamba_extra_buffer=True)
            with patch.object(tree_fixtures, "CacheConfig", config):
                self.f.setUp()
        self.cache = self.f.cache
        self.install_loss()
        record, node, kv = self.cold()
        self.assertEqual(self.f.tree.page_size, 32)
        action = self.select(record, 1)
        self.assertEqual((action.keep_tokens, action.expected_pages), (96, 2))
        before = self.cache.pool.available_pages
        self.cache.reclaim_record(record, 1)
        self.assertEqual(self.cache.pool.available_pages - before, 2)
        self.assertEqual(self.f.record_at(node.parent).span_stop, 96)
        fixtures.torch.testing.assert_close(self.f.match(tuple(range(128)), endpoint=128).device_indices,
                                            kv, rtol=0, atol=0)
        self.f.assert_only_node_owners()

    def test_shared_tail_readers_are_not_counted_and_do_not_make_a_hole(self):
        record, node, _ = self.cold()
        ref = self.alias(record, 80, 128, reader=True)
        payload = self.f.payload(ref)
        action = self.select(record, 2)
        self.assertEqual((action.keep_tokens, action.expected_pages), (48, 2))
        before = self.cache.pool.available_pages
        self.cache.reclaim_record(record, 2)
        self.assertEqual(self.cache.pool.available_pages - before, 2)
        self.assertTrue(self.cache.pool.is_live(ref))
        self.f.assert_payload(self.f.payload(ref), payload)
        self.assertEqual(self.cache.pool.memory_report().reader_refs, 3)
        self.assertEqual(len(self.f.match(tuple(range(128))).device_indices), 48)
        self.assertEqual(self.f.record_at(node.parent).span_stop, 48)

    def test_reader_on_retained_prefix_remains_a_valid_source_zero_view(self):
        record, node, _ = self.cold()
        self.assertTrue(self.cache.acquire("reader", record.group, 32))
        view = self.cache.leases["reader"]
        payload = self.f.payload(view.ref)
        self.assertEqual(self.select(record, 2).keep_tokens, 96)
        self.cache.reclaim_record(record, 2)
        self.f.assert_payload(self.f.payload(view.ref), payload)
        self.assertTrue(self.cache.pool.is_live(view.ref))
        self.assertEqual(self.f.record_at(node.parent).span_stop, 96)
        self.cache.finish("reader")
        self.f.assert_only_node_owners()

    def test_own_reader_blocks_candidate(self):
        record, _, _ = self.cold()
        self.cache.pool.acquire(record.ref)
        try:
            before = self.cache.pool.memory_report()
            self.assertIsNone(self.cache.select_reclaim_record(1))
            self.assertEqual(self.cache.pool.memory_report(), before)
        finally:
            self.cache.pool.release_reader(record.ref)

    def test_state_and_full_kv_survive_tail_trim(self):
        record, node, kv = self.cold()
        state = self.f.req_pool.mamba_allocator.alloc(1)
        self.f.tree.insert(fixtures.InsertParams(key=fixtures.key(record.tokens), value=kv, mamba_value=state))
        state_value = node.component_data[fixtures.ComponentType.MAMBA].value
        allocator_before = self.f.allocator.available_size()
        self.select(record, 2)
        self.cache.reclaim_record(record, 2)
        self.assertIs(node.component_data[fixtures.ComponentType.MAMBA].value, state_value)
        self.assertIsNone(node.parent.component_data[fixtures.ComponentType.MAMBA].value)
        self.assertEqual(self.f.allocator.available_size(), allocator_before)
        fixtures.torch.testing.assert_close(self.f.match(record.tokens, endpoint=128).device_indices,
                                            kv, rtol=0, atol=0)

    def test_missing_capability_falls_back_at_selection(self):
        record, _, _ = self.cold()
        with patch.object(self.f.tree, "split_node_for_maintenance", None):
            action = self.select(record, 2)
            self.assertEqual(action.keep_tokens, 0)
            self.assertEqual(self.cache.report()["tail_reclaim_reason"], "capability")
            self.cache.reclaim_record(record, 2)
        self.assertEqual(self.cache.pool.available_pages, self.cache.pool.page_capacity)

    def test_locked_split_falls_back_whole_without_changing_kv_lock(self):
        record, node, _ = self.cold()
        cd = node.component_data[fixtures.ComponentType.FULL]
        cd.lock_ref = 1
        try:
            action = self.select(record, 2)
            self.assertEqual(action.keep_tokens, 0)
            self.assertEqual(self.cache.tail_reclaim_reason, "split_rejected")
            self.cache.reclaim_record(record, 2)
            self.assertEqual(cd.lock_ref, 1)
            self.assertEqual(len(cd.value), 128)
        finally:
            cd.lock_ref = 0

    def test_unknown_loss_is_preserved_in_whole_fallback(self):
        record, _, _ = self.cold()
        self.install_loss(lambda r, keep: None)
        action = self.select(record, 2)
        self.assertEqual(action.keep_tokens, 0)
        self.assertIsNone(action.loss_ms)
        self.assertEqual(self.cache.tail_reclaim_reason, "unknown_loss")
        self.cache.reclaim_record(record, 2)
        self.assertEqual(self.cache.tail_stats["trims"], 0)

    def test_unknown_tail_loss_does_not_replace_known_whole(self):
        record, _, _ = self.cold()
        self.install_loss(lambda r, keep: 10.0 if keep == 0 else None)
        action = self.select(record, 2)
        self.assertEqual((action.keep_tokens, action.loss_ms), (0, 10))
        self.assertEqual(self.cache.tail_reclaim_reason, "unknown_loss")
        self.cache.reclaim_record(record, 2)

    def test_no_tail_attempt_when_whole_yield_is_not_greater(self):
        record, _, _ = self.cold()
        self.assertEqual(self.select(record, 8).keep_tokens, 0)
        self.cache.reclaim_record(record, 8)
        self.assertEqual(self.cache.tail_stats["attempts"], 0)
        self.assertEqual([keep for _, keep in self.cache.value_adapter.calls], [0])

    def test_changed_lock_rejects_selected_tail_and_requires_reselection(self):
        record, node, _ = self.cold()
        self.select(record, 2)
        cd = node.component_data[fixtures.ComponentType.FULL]
        cd.lock_ref = 1
        try:
            self.reject_without_mutation(record, 2, "no longer legal")
            self.reject_without_mutation(record, 2, "requires a selected action")
        finally:
            cd.lock_ref = 0
        self.select(record, 2)
        self.cache.reclaim_record(record, 2)

    def test_changed_shortage_cannot_choose_a_larger_deletion(self):
        record, _, _ = self.cold()
        self.assertEqual(self.select(record, 2).keep_tokens, 96)
        self.reject_without_mutation(record, 4, "no longer legal")

    def test_changed_reader_refs_reject_even_if_whole_could_free_enough(self):
        record, _, _ = self.cold()
        self.select(record, 2)
        ref = self.alias(record, 112, 128, reader=True)
        self.reject_without_mutation(record, 2, "snapshot changed")
        self.assertTrue(self.cache.pool.is_live(ref))

    def test_changed_generation_recency_or_value_version_reject_execution(self):
        for field in ("generation", "last_used", "value_version"):
            with self.subTest(field=field):
                if self.cache.records:
                    self.cache.clear()
                record, _, _ = self.cold()
                self.select(record, 2)
                if field == "value_version":
                    self.cache.value_adapter.version_changed = True
                else:
                    setattr(record, field, getattr(record, field) + 1)
                self.reject_without_mutation(record, 2, "snapshot changed")

    def test_forged_action_cannot_expand_selected_tail(self):
        record, _, _ = self.cold()
        action = self.select(record, 2)
        self.cache._selected_action = replace(action, keep_tokens=0, expected_pages=8)
        self.reject_without_mutation(record, 2, "plan changed")

    def test_long_interval_cut_search_uses_one_pass_over_pages(self):
        self.cache.clear()
        self.f.make_cache(pages=512)
        self.cache = self.f.cache
        self.install_loss()
        record, _, _ = self.cold(length=8192)
        self.cache._maintain_candidates()
        whole = self.cache.candidates._groups[record.group].actions[0]
        with patch.object(self.cache, "_reclaim_pages", side_effect=AssertionError("repeated page scan")):
            tail = self.cache._select_tail(record, whole, 511)
        self.assertEqual((tail.keep_tokens, tail.expected_pages), (16, 511))

    def test_prepare_uses_exact_selected_tail_to_make_capacity(self):
        self.cache.clear()
        self.f.make_cache(pages=8)
        self.cache = self.f.cache
        self.install_loss()
        record, node, _ = self.cold()
        before = self.cache.stats["reclaim_freed_tokens"]
        self.cache.prepare([request("incoming", 32, origin=tuple(range(9000, 9032)))])
        self.assertIn("incoming", self.cache.pending)
        self.assertEqual(self.f.record_at(node.parent).span_stop, 96)
        self.assertEqual(self.cache.stats["reclaim_freed_tokens"] - before, 32)
        self.assertEqual(self.cache.tail_stats["trims"], 1)
        self.assertFalse(record.valid)
        self.cache.finish("incoming")
        self.f.assert_only_node_owners()


if __name__ == "__main__":
    unittest.main(verbosity=2)
