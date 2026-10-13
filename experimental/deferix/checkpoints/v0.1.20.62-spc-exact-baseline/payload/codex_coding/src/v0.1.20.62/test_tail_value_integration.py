"""CPU checks joining real tree/page retirement to the existing value model."""

from functools import partial
import unittest
from unittest.mock import patch

import test_tree_factor_cache as fixtures
import test_factor_reclaim_value as values
from cold_tail_value import ColdTailValueAdapter
from factor_reclaim_value import FactorReclaimValueAdapter
from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
from test_cold_tail_value import linear_costs


class TailValueIntegrationTests(unittest.TestCase):
    def setUp(self):
        fixtures.TreeFactorCacheTests.setUpClass()
        self.f = fixtures.TreeFactorCacheTests(methodName="runTest")
        self.f.setUp()
        with patch.object(self.f, "cache_type", partial(self.f.cache_type, tail_reclaim=True)):
            self.f.make_cache(pages=8)
        req, self.record, self.node, self.kv = self.f.cold(tokens=tuple(range(128)))
        self.f.cache.finish(req.rid)

    def tearDown(self):
        self.f.cache.clear()
        self.f.assert_drained()

    def install_values(self, *, cold=False):
        cache = self.f.cache
        predictor = values.Runtime({"g": values.family(
            counts=((32, 288, 1),) if cold else ((32, 32, 3),))})
        for name, value in vars(predictor).items():
            setattr(cache.runtime, name, value)
        cache.runtime.planner_inventory = predictor.planner_inventory
        config = DemandPosteriorConfig(mode="frequency")
        if cold:
            adapter = ColdTailValueAdapter(cache, costs=linear_costs(),
                demand_config=config, cold_enabled=True, cold_strength=1)
        else:
            adapter = FactorReclaimValueAdapter(cache, costs=values.calibration(), demand_config=config)
        cache.value_adapter = adapter
        cache._changed()
        cache._maintain_candidates()
        self.assertIsNone(adapter.snapshot.reason)
        return adapter

    def test_actual_empirical_value_preserves_shallow_demand_with_two_page_cut(self):
        adapter = self.install_values()
        self.assertEqual(adapter.loss(self.record, 0), 6)
        self.assertEqual(adapter.loss(self.record, 96), 0)
        cache = self.f.cache
        original_binding = self.record.binding
        victim = cache.select_reclaim_record(2)
        self.assertIs(victim, self.record)
        self.assertEqual(cache._selected_action.keep_tokens, 96)
        self.assertEqual(cache._selected_action.loss_ms, 0)
        before = cache.pool.available_pages
        cache.reclaim_record(victim, 2)
        self.assertEqual(cache.pool.available_pages - before, 2)
        self.assertFalse(cache.valid(original_binding, 128))
        kept = self.f.record_at(self.node.parent)
        self.assertEqual((kept.span_start, kept.span_stop), (0, 96))
        self.assertTrue(cache.valid(kept.binding, 96))
        self.assertEqual(len(self.f.match(tuple(range(128))).device_indices), 96)
        fixtures.torch.testing.assert_close(
            self.f.match(tuple(range(128)), endpoint=128).device_indices, self.kv,
            rtol=0, atol=0)
        self.assertTrue(adapter.refresh())
        self.assertIsNone(adapter.snapshot.reason)
        self.f.assert_only_node_owners()

    def test_real_bucket_cost_rejects_more_expensive_tail_cut(self):
        adapter = self.install_values()
        self.assertEqual(adapter.loss(self.record, 0), 6)
        self.assertEqual(adapter.loss(self.record, 16), 9)
        cache = self.f.cache
        victim = cache.select_reclaim_record(7)
        self.assertIs(victim, self.record)
        self.assertEqual(cache._selected_action.keep_tokens, 0)
        self.assertEqual(cache._selected_action.loss_ms, 6)
        before = cache.pool.available_pages
        cache.reclaim_record(victim, 7)
        self.assertEqual(cache.pool.available_pages - before, 8)
        self.assertFalse(cache._node_records)

    def test_real_cold_bonus_is_recomputed_for_retained_prefix(self):
        adapter = self.install_values(cold=True)
        whole = adapter.loss_details(self.record, 0)
        cut = adapter.loss_details(self.record, 96)
        self.assertGreater(whole["cold_ms"], 0)
        self.assertEqual(cut["total_ms"], 0)
        cache = self.f.cache
        victim = cache.select_reclaim_record(2)
        self.assertEqual(cache._selected_action.keep_tokens, 96)
        self.assertEqual(cache._selected_action.loss_ms, cut["total_ms"])
        cache.reclaim_record(victim, 2)
        kept = self.f.record_at(self.node.parent)
        self.assertTrue(cache.valid(kept.binding, 96))
        self.assertTrue(adapter.refresh())
        self.assertIsNone(adapter.snapshot.reason)
        self.assertIsNotNone(adapter.loss(kept, 0))


if __name__ == "__main__":
    unittest.main()
