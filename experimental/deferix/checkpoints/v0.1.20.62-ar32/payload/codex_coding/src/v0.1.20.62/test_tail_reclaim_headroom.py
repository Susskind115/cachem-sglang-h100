"""Fixed tail headroom contracts using the existing real CPU tree/pool fixtures.

Run from the project root with CUDA_VISIBLE_DEVICES='' and the cachem Python
environment. Repeated allocation pressure and serving E2E belong to main.
"""

from dataclasses import replace
from functools import partial
import importlib
import os
import unittest
from unittest.mock import patch

import test_tree_factor_cache as fixtures
import test_tree_factor_tail_reclaim as tail_fixtures
from test_full_factor_chunk_capture import request


class TailHeadroomTests(unittest.TestCase):
    tearDown = tail_fixtures.TailReclaimTests.tearDown
    install_loss = tail_fixtures.TailReclaimTests.install_loss
    cold = tail_fixtures.TailReclaimTests.cold
    alias = tail_fixtures.TailReclaimTests.alias
    select = tail_fixtures.TailReclaimTests.select
    reject_without_mutation = tail_fixtures.TailReclaimTests.reject_without_mutation

    def setUp(self):
        fixtures.TreeFactorCacheTests.setUpClass()
        self.f = fixtures.TreeFactorCacheTests(methodName="runTest")
        self.f.cache_type = partial(fixtures.TreeFactorCacheTests.cache_type,
                                    tail_reclaim=True, tail_reclaim_headroom_pages=8)
        self.f.setUp()
        self.cache = self.f.cache
        self.install_loss()
        self.external_refs = []

    def make_cache(self, pages=384, headroom=8, enabled=True):
        self.cache.clear()
        # Reset KV geometry too: previous maintenance cuts survive Factor clear.
        self.f.tree, self.f.allocator, self.f.req_pool = fixtures.cpu_tree()
        self.f.cache_type = partial(fixtures.TreeFactorCacheTests.cache_type,
                                    tail_reclaim=enabled, tail_reclaim_headroom_pages=headroom)
        self.f.make_cache(pages=pages)
        self.cache = self.f.cache
        self.install_loss()

    def assert_trim(self, *, required, target, actual, requested, spare):
        report = self.cache.report()
        self.assertEqual(report["tail_reclaim_headroom_pages"], requested)
        trim = report["tail_reclaim_last_trim"]
        self.assertEqual(trim["original_required_pages"], required)
        self.assertEqual(trim["target_pages"], target)
        self.assertEqual(trim["actual_pages"], actual)
        self.assertEqual(trim["freed_pages"], actual)
        self.assertEqual(trim["requested_spare_pages"], requested)
        self.assertEqual(trim["actual_spare_pages"], spare)

    def test_constructor_rejects_negative_bool_and_non_int(self):
        before = self.cache.pool.memory_report()
        for value in (-1, True, False, 1.0, "8", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "nonnegative int, not bool"):
                    fixtures.TreeFactorCacheTests.cache_type(
                        self.cache.runtime, tail_reclaim_headroom_pages=value)
                self.assertEqual(self.cache.pool.memory_report(), before)

    def test_default_and_explicit_headroom_ignore_environment(self):
        with patch.dict(os.environ, {
            "DEFERIX_FACTOR_TAIL_RECLAIM": "1",
            "DEFERIX_FACTOR_RECLAIM_SELECTION": "satisfying",
            "DEFERIX_FACTOR_TAIL_RECLAIM_HEADROOM_PAGES": "99",
        }):
            for kwargs, expected in (({}, 8), ({"tail_reclaim_headroom_pages": 0}, 0)):
                with self.subTest(kwargs=kwargs):
                    cache = fixtures.TreeFactorCacheTests.cache_type(self.cache.runtime, **kwargs)
                    report = cache.report()
                    self.assertTrue(report["tail_reclaim_enabled"])
                    self.assertEqual(report["reclaim_selection"], "sequential")
                    self.assertEqual(report["tail_reclaim_headroom_pages"], expected)
                    self.assertIsNone(report["tail_reclaim_last_trim"])

    def test_zero_vs_eight_changes_only_cut_and_preserves_prefix_payload(self):
        for headroom, keep, freed in ((0, 224, 2), (8, 96, 10)):
            with self.subTest(headroom=headroom):
                self.make_cache(headroom=headroom)
                record, node, kv = self.cold(length=256)
                payload = self.f.payload(record.ref)
                pages = record.ref.pages
                action = self.select(record, 2)
                self.assertEqual((action.keep_tokens, action.expected_pages), (keep, freed))
                before = self.cache.pool.available_pages
                with patch.object(self.cache.pool, "reserve_prefix",
                                  side_effect=AssertionError("payload allocation")):
                    self.cache.reclaim_record(record, 2)
                self.assertEqual(self.cache.pool.available_pages - before, freed)
                retained = self.f.record_at(node.parent)
                self.assertEqual(retained.ref.pages, pages[:keep // 16])
                self.f.assert_payload(self.f.payload(retained.ref), tuple(p[:keep] for p in payload))
                fixtures.torch.testing.assert_close(
                    self.f.match(record.tokens, endpoint=256).device_indices, kv, rtol=0, atol=0)
                self.assert_trim(required=2, target=freed, actual=freed,
                                 requested=headroom, spare=headroom)
                self.f.assert_only_node_owners()

    def test_joint_32_token_alignment_rounds_headroom_target_up(self):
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
        record, node, kv = self.cold(length=256)
        self.assertEqual(self.f.tree.page_size, 32)
        self.assertEqual(self.cache.tail_reclaim_headroom_pages, 8)
        action = self.select(record, 1)
        self.assertEqual((action.keep_tokens, action.expected_pages), (96, 10))
        self.assertEqual(action.keep_tokens % 16, 0)
        self.assertEqual(action.keep_tokens % self.f.tree.page_size, 0)
        before = self.cache.pool.available_pages
        self.cache.reclaim_record(record, 1)
        self.assertEqual(self.cache.pool.available_pages - before, 10)
        self.assertEqual(self.f.record_at(node.parent).span_stop, 96)
        self.assert_trim(required=1, target=9, actual=10, requested=8, spare=9)
        fixtures.torch.testing.assert_close(
            self.f.match(record.tokens, endpoint=256).device_indices, kv, rtol=0, atol=0)
        self.f.assert_only_node_owners()

    def test_target_caps_at_physical_whole_yield_with_legal_cut(self):
        record, node, _ = self.cold()
        ref = self.alias(record, 0, 16, reader=True)
        payload = self.f.payload(ref)
        action = self.select(record, 2)
        self.assertEqual(self.cache._selected_whole_action.expected_pages, 7)
        self.assertEqual((action.keep_tokens, action.expected_pages), (16, 7))
        before = self.cache.pool.available_pages
        self.cache.reclaim_record(record, 2)
        self.assertEqual(self.cache.pool.available_pages - before, 7)
        self.assertEqual(self.f.record_at(node.parent).span_stop, 16)
        self.f.assert_payload(self.f.payload(ref), payload)
        self.assert_trim(required=2, target=7, actual=7, requested=8, spare=5)

    def assert_shared_tail(self, reader):
        record, node, _ = self.cold(length=256)
        ref = self.alias(record, 224, 256, reader=reader)
        payload = self.f.payload(ref)
        action = self.select(record, 2)
        self.assertEqual(self.cache._selected_whole_action.expected_pages, 14)
        self.assertEqual((action.keep_tokens, action.expected_pages), (64, 10))
        before = self.cache.pool.available_pages
        self.cache.reclaim_record(record, 2)
        self.assertEqual(self.cache.pool.available_pages - before, 10)
        self.assertEqual(self.f.record_at(node.parent).span_stop, 64)
        self.assertTrue(self.cache.pool.is_live(ref))
        self.f.assert_payload(self.f.payload(ref), payload)
        self.assertEqual(self.cache.pool.memory_report().reader_refs, 2 if reader else 0)
        self.assert_trim(required=2, target=10, actual=10, requested=8, spare=8)

    def test_shared_tail_does_not_inflate_spare(self):
        self.assert_shared_tail(reader=False)

    def test_reader_tail_does_not_inflate_spare(self):
        self.assert_shared_tail(reader=True)

    def test_unknown_or_higher_loss_preserves_scored_whole(self):
        for whole_loss, tail_loss, reason in ((None, None, "unknown_loss"),
                                              (10.0, None, "unknown_loss"),
                                              (10.0, 11.0, "higher_loss")):
            with self.subTest(whole_loss=whole_loss, tail_loss=tail_loss):
                self.make_cache()
                record, _, _ = self.cold(length=256)
                self.install_loss(lambda r, keep: whole_loss if keep == 0 else tail_loss)
                action = self.select(record, 2)
                self.assertIs(action, self.cache._selected_whole_action)
                self.assertEqual((action.keep_tokens, action.expected_pages, action.loss_ms),
                                 (0, 16, whole_loss))
                self.assertEqual(self.cache.tail_reclaim_reason, reason)
                keeps = [keep for _, keep in self.cache.value_adapter.calls]
                self.assertEqual(keeps, [0] if whole_loss is None else [0, 96])
                before = self.cache.pool.available_pages
                self.cache.reclaim_record(record, 2)
                self.assertEqual(self.cache.pool.available_pages - before, 16)
                self.assertIsNone(self.cache.report()["tail_reclaim_last_trim"])

    def test_no_legal_cut_falls_back_whole_and_capture_still_succeeds(self):
        for pages in (1, 8):
            for headroom in (0, 8):
                with self.subTest(pages=pages, headroom=headroom):
                    self.make_cache(pages=pages, headroom=headroom)
                    record, _, _ = self.cold(length=pages * 16)
                    self.cache.prepare([request("incoming", 16,
                                                origin=tuple(range(9000, 9016)))])
                    self.assertIn("incoming", self.cache.pending)
                    self.assertEqual(self.cache.stats["skipped_capacity"], 0)
                    self.assertEqual(self.cache.stats["reclaim_calls"], 1)
                    self.assertFalse(record.valid)
                    if pages == 1:
                        self.assertEqual(self.cache.tail_stats["attempts"], 0)
                    elif headroom:
                        self.assertEqual(self.cache.tail_reclaim_reason, "geometry")
                        self.assertEqual(self.cache.tail_stats["trims"], 0)
                        self.assertEqual(self.cache.stats["reclaim_freed_tokens"], 128)
                    else:
                        self.assertEqual(self.cache.tail_stats["trims"], 1)
                        self.assertEqual(self.cache.stats["reclaim_freed_tokens"], 16)
                    self.cache.finish("incoming")

    def test_no_extra_interval_reclaimed_to_fill_headroom(self):
        self.make_cache(pages=16)
        cheap, _, _ = self.cold(length=64)
        req, valuable, _, _ = self.f.cold(rid="valuable", tokens=tuple(range(1000, 1192)))
        self.cache.finish(req.rid)
        self.install_loss(lambda r, keep: 0.0 if r is cheap else 100.0)
        self.cache.prepare([request("incoming", 32, origin=tuple(range(9000, 9032)))])
        self.assertIn("incoming", self.cache.pending)
        self.assertEqual(self.cache.stats["skipped_capacity"], 0)
        self.assertEqual(self.cache.stats["reclaim_calls"], 1)
        self.assertFalse(cheap.valid)
        self.assertTrue(valuable.valid)
        self.assertEqual(self.cache.pool.available_pages, 2)
        self.cache.finish("incoming")
        self.f.assert_only_node_owners()

    def test_selected_whole_smaller_than_original_shortage_is_unchanged(self):
        record, _, _ = self.cold()
        with patch.object(self.cache, "_select_tail", side_effect=AssertionError("cut selection")):
            action = self.select(record, 10)
            self.assertIs(action, self.cache._selected_whole_action)
            self.assertEqual((action.keep_tokens, action.expected_pages), (0, 8))
            self.cache.reclaim_record(record, 10)
        self.assertEqual(self.cache.pool.available_pages, self.cache.pool.page_capacity)

    def test_disabled_tail_has_no_cut_validation_or_extra_refresh(self):
        self.make_cache(enabled=False)
        record, _, _ = self.cold()
        with (
            patch.object(self.cache, "_reclaim_snapshot", side_effect=AssertionError("cut snapshot")),
            patch.object(self.cache, "_select_tail", side_effect=AssertionError("cut selection")),
        ):
            self.select(record, 2)
            before = self.cache.pool.available_pages
            with patch.object(self.cache.value_adapter, "refresh",
                              side_effect=AssertionError("extra refresh")):
                self.cache.reclaim_record(record, 2)
        self.assertEqual(self.cache.pool.available_pages - before, 8)
        self.assertTrue(all(value == 0 for value in self.cache.tail_stats.values()))

    def test_execution_keeps_selected_cut_and_reports_selection_shortage(self):
        record, node, _ = self.cold(length=256)
        action = self.select(record, 2)
        self.assertEqual((action.keep_tokens, action.expected_pages), (96, 10))
        with patch.object(self.cache, "_select_tail", side_effect=AssertionError("execution reselect")):
            self.cache.reclaim_record(record, 2)
        self.assertEqual(self.f.record_at(node.parent).span_stop, 96)
        self.assert_trim(required=2, target=10, actual=10, requested=8, spare=8)

    def test_changed_shortage_rejects_receipt_before_mutation(self):
        record, _, _ = self.cold(length=256)
        self.select(record, 2)
        self.reject_without_mutation(record, 1, "receipt")

    def test_missing_or_invalid_receipt_rejects_before_mutation(self):
        record, _, _ = self.cold(length=256)
        for receipt in (None, (2,), (2, 11, 8), (2, 17, 8), (2, "10", 8)):
            with self.subTest(receipt=receipt):
                self.select(record, 2)
                self.cache._selected_tail_request = receipt
                self.reject_without_mutation(record, 2, "receipt")

    def test_selection_entry_clears_previous_receipt(self):
        record, _, _ = self.cold(length=256)
        self.select(record, 2)
        self.assertIsNotNone(self.cache._selected_tail_request)
        self.assertIsNone(self.cache.select_reclaim_record(0))
        self.assertIsNone(self.cache._selected_tail_request)

    def test_changed_reader_rejects_execution_without_expanding_cut(self):
        record, _, _ = self.cold(length=256)
        self.select(record, 2)
        self.alias(record, 240, 256, reader=True)
        self.reject_without_mutation(record, 2, "snapshot changed")

    def test_forged_larger_cut_is_rejected(self):
        record, _, _ = self.cold(length=256)
        action = self.select(record, 2)
        self.cache._selected_action = replace(action, keep_tokens=16, expected_pages=15)
        self.reject_without_mutation(record, 2, "plan changed")

    def test_headroom_cut_search_stays_one_pass(self):
        self.make_cache(pages=512)
        record, _, _ = self.cold(length=8192)
        self.cache._maintain_candidates()
        whole = self.cache.candidates._groups[record.group].actions[0]
        with patch.object(self.cache, "_reclaim_pages", side_effect=AssertionError("repeated page scan")):
            action = self.cache._select_tail(record, whole, 503)
        self.assertEqual((action.keep_tokens, action.expected_pages), (16, 511))


if __name__ == "__main__":
    unittest.main(verbosity=2)
