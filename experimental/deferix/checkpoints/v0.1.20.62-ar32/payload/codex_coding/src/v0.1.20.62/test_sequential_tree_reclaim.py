"""CPU integration of sequential selection with real tree ownership and pages.

Run with CUDA_VISIBLE_DEVICES='' and the cachem Python environment. Only value
estimates and model execution are substituted; allocation and retirement are real.
"""

import os
from functools import partial
import unittest
from unittest.mock import patch

import test_tree_factor_cache as fixtures
from test_full_factor_chunk_capture import request


class FixedValues:
    def __init__(self, scores):
        self.scores = scores
        self.changes = 0

    def refresh(self):
        return False

    def coverage_changed(self):
        self.changes += 1

    def loss(self, record, keep_tokens):
        assert keep_tokens == 0
        return self.scores(record)

    def clear(self):
        pass

    def report(self):
        return {"coverage_changes": self.changes}


class SequentialTreeReclaimTests(unittest.TestCase):
    def setUp(self):
        fixtures.TreeFactorCacheTests.setUpClass()
        self.f = fixtures.TreeFactorCacheTests(methodName="runTest")
        self.f.cache_type = partial(self.f.cache_type, tail_reclaim=False,
                                    tail_reclaim_headroom_pages=0)
        self.f.setUp()

    def tearDown(self):
        cache = self.f.cache
        for rid in set(cache.pending) | set(cache.leases) | set(cache.continuations):
            cache.finish(rid)
        cache.clear()
        self.f.assert_drained()

    def install(self, name, pages, first):
        req, record, node, kv = self.f.cold(
            rid=name, tokens=tuple(range(first, first + pages * 16)))
        self.f.cache.finish(req.rid)
        return record

    def capture_with_trace(self, pages):
        cache = self.f.cache
        events = []
        original = cache.reclaim_record

        def reclaim(record, shortage):
            before = cache.pool.available_pages
            selected = cache._selected_action
            event = dict(group=record.group, shortage=shortage,
                         selected_loss=selected.loss_ms if selected else None,
                         candidates=set(cache.candidates._groups))
            original(record, shortage)
            event["freed"] = cache.pool.available_pages - before
            events.append(event)

        tokens = tuple(range(90000, 90000 + pages * 16))
        with patch.object(cache, "reclaim_record", side_effect=reclaim):
            cache.prepare([request("incoming", len(tokens), origin=tokens)])
        self.assertIn("incoming", cache.pending)
        return events

    def install_zero_combo(self, mode):
        with patch.object(self.f, "cache_type", partial(self.f.cache_type, reclaim_selection=mode)):
            self.f.make_cache(pages=14)
        records = [self.install(name, pages, i * 1000)
                   for i, (name, pages) in enumerate((("A", 8), ("B", 2), ("C", 3), ("D", 1)))]
        cache = self.f.cache
        cache.value_adapter = FixedValues(lambda r: 30.0 if r.group == records[0].group else 0.0)
        cache._changed()
        return records

    def test_default_is_sequential_without_an_environment_switch(self):
        self.assertEqual(self.f.cache.report()["reclaim_selection"], "sequential")
        with patch.dict(os.environ, {"DEFERIX_FACTOR_RECLAIM_SELECTION": "satisfying"}):
            self.f.make_cache(pages=8)
        self.assertEqual(self.f.cache.report()["reclaim_selection"], "sequential")

    def test_prepare_accumulates_three_zero_leaves_preserving_valuable_interval(self):
        a, b, c, d = self.install_zero_combo("sequential")
        events = self.capture_with_trace(6)
        self.assertEqual([e["group"] for e in events], [b.group, c.group, d.group])
        self.assertEqual([e["shortage"] for e in events], [6, 4, 1])
        self.assertEqual([e["freed"] for e in events], [2, 3, 1])
        self.assertTrue(self.f.cache.valid(a.binding, a.span_stop))
        self.assertEqual(len(self.f.match(a.tokens).device_indices), len(a.tokens))
        self.assertEqual(self.f.cache.report()["reclaim_selection"], "sequential")
        self.assertEqual(self.f.cache.candidates.report()["satisfying_selections"], 0)
        self.f.cache.finish("incoming")
        self.f.assert_only_node_owners()

    def test_legacy_control_still_selects_one_satisfying_interval(self):
        a, b, c, d = self.install_zero_combo("satisfying")
        events = self.capture_with_trace(6)
        self.assertEqual([e["group"] for e in events], [a.group])
        self.assertEqual(events[0]["freed"], 8)
        self.assertEqual(events[0]["selected_loss"], 30)
        self.assertEqual(self.f.cache.report()["reclaim_selection"], "satisfying")

    def test_parent_joins_only_after_both_factor_children_retire_and_kv_survives(self):
        self.f.make_cache(pages=8)
        case = self.f.fork(a_length=96, b_length=64, fork=32)
        cache = self.f.cache
        cache.value_adapter = FixedValues(lambda r: 5.0 if r.group == case.shared.group else 0.0)
        cache._changed()
        events = self.capture_with_trace(7)
        self.assertEqual([e["group"] for e in events], [case.a.group, case.b.group, case.shared.group])
        self.assertEqual([e["freed"] for e in events], [4, 2, 2])
        self.assertEqual([e["shortage"] for e in events], [7, 3, 1])
        self.assertNotIn(case.shared.group, events[0]["candidates"])
        self.assertNotIn(case.shared.group, events[1]["candidates"])
        self.assertFalse(cache._node_records)
        for tokens, expected in ((case.a_tokens, case.a_kv), (case.b_tokens, case.b_kv)):
            matched = self.f.match(tokens, endpoint=len(tokens))
            fixtures.torch.testing.assert_close(matched.device_indices, expected, rtol=0, atol=0)

    def test_each_retirement_revalues_remaining_candidates(self):
        self.f.make_cache(pages=12)
        a, b, c = [self.install(name, 4, i * 1000) for i, name in enumerate(("A", "B", "C"))]
        cache = self.f.cache

        def score(record):
            if record.group == a.group:
                return 0.0
            if record.group == b.group:
                return 0.0 if a.group in cache.records else 20.0
            return 2.0

        cache.value_adapter = FixedValues(score)
        cache._changed()
        events = self.capture_with_trace(8)
        self.assertEqual([e["group"] for e in events], [a.group, c.group])
        self.assertEqual([e["selected_loss"] for e in events], [0, 2])
        self.assertTrue(cache.valid(b.binding, b.span_stop))

    def test_unaligned_zero_yield_leaf_exposes_parent_without_double_free(self):
        self.f.make_cache(pages=3)
        case = self.f.fork(a_length=29, b_length=29, fork=17)
        cache = self.f.cache
        cache.value_adapter = FixedValues(lambda r: 5.0 if r.group == case.shared.group else 0.0)
        cache._changed()
        events = self.capture_with_trace(3)
        self.assertEqual([e["group"] for e in events], [case.b.group, case.a.group, case.shared.group])
        self.assertEqual([e["freed"] for e in events], [1, 0, 2])
        self.assertEqual([e["shortage"] for e in events], [3, 2, 2])
        self.assertIsNone(events[1]["selected_loss"])
        self.assertEqual(cache.tree_stats["zero_yield_fallbacks"], 1)
        self.assertEqual(cache.stats["reclaim_zero_yield"], 1)
        self.assertEqual(cache.stats["reclaim_freed_tokens"], 48)
        self.assertEqual(cache.pool.memory_report().factor_pages, 3)
        for tokens, expected in ((case.a_tokens, case.a_kv), (case.b_tokens, case.b_kv)):
            matched = self.f.match(tokens, endpoint=len(tokens))
            fixtures.torch.testing.assert_close(matched.device_indices, expected, rtol=0, atol=0)

    def test_all_pages_pinned_skips_capture_without_retiring_or_spinning(self):
        self.f.make_cache(pages=8)
        records = [self.install(name, 4, i * 1000) for i, name in enumerate(("A", "B"))]
        cache = self.f.cache
        for i, record in enumerate(records):
            self.assertTrue(cache.acquire(f"reader{i}", record.group, record.span_stop))
        cache.value_adapter = FixedValues(lambda r: 0.0)
        cache._changed()
        before = cache.pool.memory_report()
        tokens = tuple(range(90000, 90064))
        cache.prepare([request("incoming", len(tokens), origin=tokens)])
        self.assertNotIn("incoming", cache.pending)
        self.assertEqual(cache.stats["skipped_capacity"], 1)
        self.assertEqual(cache.stats["reclaim_calls"], 1)
        self.assertEqual(cache.stats["reclaim_freed_tokens"], 0)
        self.assertEqual(cache.tree_stats["retired_intervals"], 0)
        self.assertEqual(cache.pool.memory_report(), before)
        self.assertTrue(all(cache.valid(r.binding, r.span_stop) for r in records))
        self.assertTrue((cache.slots[:len(tokens)] == -1).all().item())

    def test_active_factor_reader_is_excluded_from_sequential_reclaim(self):
        self.f.make_cache(pages=8)
        a, b = [self.install(name, 4, i * 1000) for i, name in enumerate(("A", "B"))]
        cache = self.f.cache
        self.assertTrue(cache.acquire("reader", b.group, b.span_stop))
        cache.value_adapter = FixedValues(lambda r: 1.0 if r.group == a.group else 0.0)
        cache._changed()
        events = self.capture_with_trace(4)
        self.assertEqual([e["group"] for e in events], [a.group])
        self.assertTrue(cache.valid(b.binding, b.span_stop))
        self.assertGreater(cache.pool.memory_report().reader_refs, 0)
        cache.finish("reader")
        cache.finish("incoming")
        self.f.assert_only_node_owners()


if __name__ == "__main__":
    unittest.main()
