"""Repeated real CPU allocations isolate the frequency effect of tail headroom."""

from functools import partial
import unittest

import test_tree_factor_cache as fixtures
from test_tree_factor_tail_reclaim import FixedLoss


class HeadroomAllocationSequenceTests(unittest.TestCase):
    def run_sequence(self, headroom, requests=10):
        fixtures.TreeFactorCacheTests.setUpClass()
        f = fixtures.TreeFactorCacheTests(methodName="runTest")
        f.cache_type = partial(f.cache_type, tail_reclaim=True,
                               tail_reclaim_headroom_pages=headroom)
        f.setUp()
        f.make_cache(pages=32)
        cache = f.cache
        cache.value_adapter = FixedLoss(lambda record, keep: 0.0 if record.tokens[0] == 0 else 100.0)
        cache._changed()
        try:
            req, initial, node, kv = f.cold(rid="initial", tokens=tuple(range(512)))
            cache.finish(req.rid)
            assert cache.pool.available_pages == 0
            free_after = []
            for i in range(requests):
                first = 10000 + i * 100
                req, record, _, _ = f.cold(rid=f"incoming-{i}", tokens=tuple(range(first, first + 16)))
                cache.finish(req.rid)
                self.assertTrue(cache.valid(record.binding, record.span_stop))
                free_after.append(cache.pool.available_pages)
            f.assert_only_node_owners()
            self.assertEqual(cache.stats["skipped_capacity"], 0)
            self.assertEqual(cache.pool.memory_report().factor_pages + cache.pool.available_pages, 32)
            result = dict(free_after=free_after, reclaim_calls=cache.stats["reclaim_calls"],
                          trims=cache.tail_stats["trims"], freed_pages=cache.tail_stats["freed_pages"],
                          retained_prefix=max(r.span_stop for r in cache.records.values() if r.tokens[0] == 0))
        finally:
            for rid in set(cache.pending) | set(cache.leases) | set(cache.continuations):
                cache.finish(rid)
            cache.clear()
            f.assert_drained()
        return result

    def test_eight_page_headroom_amortizes_ten_one_page_allocations(self):
        exact = self.run_sequence(0)
        reserve = self.run_sequence(8)
        self.assertEqual(exact["reclaim_calls"], 10)
        self.assertEqual(exact["trims"], 10)
        self.assertEqual(exact["free_after"], [0] * 10)
        self.assertEqual(reserve["reclaim_calls"], 2)
        self.assertEqual(reserve["trims"], 2)
        self.assertEqual(reserve["free_after"], [8, 7, 6, 5, 4, 3, 2, 1, 0, 8])
        self.assertEqual(exact["freed_pages"], 10)
        self.assertEqual(reserve["freed_pages"], 18)
        self.assertEqual(exact["retained_prefix"], 352)
        self.assertEqual(reserve["retained_prefix"], 224)


if __name__ == "__main__":
    unittest.main()
