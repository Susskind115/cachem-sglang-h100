"""CPU pressure-reclaim contracts; real pool, HotArena and binding registry.

CUDA_VISIBLE_DEVICES='' python -B codex_coding/src/v0.1.20.62/test_full_factor_prefix_reclaim.py
Real-tree tests use the runtime's existing CPU fixture, including endpoint splits.
These contracts do not establish GPU restore parity or serving performance.
"""

from array import array
from collections import Counter
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_full_factor_paged_cache as fixtures
from test_full_factor_chunk_capture import PublicationTree, request
from factor_aware_coverage import coverage_still_valid
from factor_coverage_view import IncrementalCoverageIndex
from full_factor_paged_cache import PagedFullFactorCache
from full_factor_prefix_reclaim import PrefixRetainingFactorCache
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayLifecycle as Lifecycle,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

KEY = "convreplay_logical_span"


class BindingTree(PublicationTree):
    """Full-KV fake with the actual UnifiedRadixCache dependency implementation."""

    track_convreplay_logical_binding = UnifiedRadixCache.track_convreplay_logical_binding
    unregister_convreplay_logical_span = UnifiedRadixCache.unregister_convreplay_logical_span

    def __init__(self):
        super().__init__()
        self._convreplay_logical_binding_owners = {}
        self.matches = []
        self.accept = True

    def match_prefix(self, params):
        self.matches.append(params)
        result = super().match_prefix(params)
        result.convreplay_restore_accepted = self.accept
        return result


def store(pages=16, cache_class=PrefixRetainingFactorCache, **kwargs):
    with patch.object(fixtures, "PagedFullFactorCache", cache_class):
        return fixtures.store(pages=pages, **kwargs)


def endpoint(record, stop):
    return ReplaySSMLogicalNodeId(
        record.ref.source.namespace, _token_prefix_identity(record.tokens[:stop]), stop
    )


class PrefixReclaimTests(unittest.TestCase):
    def cold(self, cache, length, rid="old", tree=None, extra_key=None):
        tree = tree or BindingTree()
        req = request(rid, length)
        req.extra_key = extra_key
        cache.prepare([req])
        record = cache.pending[rid]
        fixtures.fill_span(cache, record.slots, 5)
        cache.publish(tree, req, req.origin_input_ids)
        index = getattr(cache, "coverage_index", None)
        if index is not None:
            index.published(record)
        return record, tree

    def assert_inventory(self, cache, external=()):
        refs = [record.ref for record in cache.records.values()] + list(external)
        expected = Counter(page for ref in refs for page in ref.pages)
        self.assertEqual(cache.pool._cache_refs, dict(expected))
        self.assertEqual(cache.pool.available_pages, cache.pool.page_capacity - len(expected))
        self.assertEqual(cache.pool.memory_report().factor_pages, len(expected))
        self.assertEqual(len(set(cache.pool._free_slots)), cache.pool.available_pages)
        self.assertEqual(cache.pool._conv_windows.report().borrowers, 0)

    def assert_drained(self, cache):
        cache.clear()
        self.assert_inventory(cache)
        self.assertFalse(cache.records)
        self.assertEqual(len(cache.free), cache.capacity)

    def test_defaults_fixed_quota_and_distinct_strategy(self):
        cache = store(pages=2048, capacity=32768)
        report = cache.report()
        self.assertEqual(report["capacity_tokens"], 32768)
        self.assertEqual(cache.runtime.hot_arena.protected_state_slots, 16)
        self.assertEqual(report["eviction_policy"], "lru")
        self.assertEqual(report["reclaim_strategy"], "prefix_retaining_lru")
        self.assertEqual(report["prefix_trim_min_tokens"], 16)
        self.assertIn("KV ancestor ages", report["tree_recency_limitation"])
        with self.assertRaises(ValueError):
            store(eviction_policy="cold")

    def test_longest_prefix_boundaries_and_shortage(self):
        for length, need, expected in (
            (17, 1, 16), (31, 1, 16), (32, 1, 16), (33, 1, 32),
            (64, 1, 48), (64, 2, 32), (64, 9, 16), (79, 1, 64),
        ):
            with self.subTest(length=length, need=need):
                cache = store()
                record, tree = self.cold(cache, length)
                old_ref, old_binding = record.ref, record.binding
                old_slots = tuple(record.slots)
                backing = cache.runtime.hot_arena.backing.clone()
                generation = cache.serial
                cache.reclaim_record(record, need)
                self.assertEqual(len(record.tokens), expected)
                self.assertEqual(tuple(record.slots), old_slots[:expected])
                self.assertEqual(record.generation, generation + 1)
                self.assertFalse(cache.valid(old_binding, 1))
                self.assertTrue(cache.valid(record.binding, expected))
                self.assertFalse(cache.valid(record.binding, expected + 1))
                self.assertEqual(cache.pool._lifecycle(old_ref), Lifecycle.RETIRED)
                self.assertEqual(cache.pool._lifecycle(record.ref), Lifecycle.READY)
                self.assertEqual(cache.stats["evicted"], 0)
                self.assertEqual(cache.stats["prefix_trim_success"], 1)
                self.assertEqual(cache.stats["prefix_trim_freed_tokens"],
                                 ((length + 15) // 16 - expected // 16) * 16)
                fixtures.torch.testing.assert_close(cache.runtime.hot_arena.backing, backing)
                self.assertEqual(len(tree._convreplay_logical_binding_owners), 1)
                self.assert_inventory(cache)
                self.assert_drained(cache)

    def test_pressure_uses_actual_shortage_and_preserves_lru(self):
        for cache_class in (PagedFullFactorCache, PrefixRetainingFactorCache):
            cache = store(pages=8, cache_class=cache_class)
            oldest, _ = self.cold(cache, 64)
            second, _ = self.cold(cache, 48, "second")
            order = tuple(cache.records)
            last_used = oldest.last_used
            cache.prepare([request("incoming", 32)])
            self.assertIn("incoming", cache.pending)
            if cache_class is PrefixRetainingFactorCache:
                self.assertEqual(len(oldest.tokens), 48)
                self.assertEqual(tuple(cache.records)[:2], order)
                self.assertEqual(oldest.last_used, last_used)
                self.assertEqual(cache.prefix_trim_events[0]["required_pages"], 1)
                self.assertEqual(cache.stats["evicted"], 0)
            else:
                self.assertNotIn(oldest.group, cache.records)
                self.assertEqual(cache.stats["evicted"], 1)
                self.assertNotIn("prefix_trim_success", cache.report())
            self.assertTrue(second.valid)
            cache.finish("incoming")
            self.assert_drained(cache)

    def test_insufficient_suffix_keeps_longest_equal_yield_prefix(self):
        # Actual refs [2, 2, 2, 1]: need two, only one can be freed. Keeping
        # three pages attains the same yield as keeping one, with no extra loss.
        cache = store()
        record, _ = self.cold(cache, 64)
        prefix = cache.pool.publish_view(record.ref, endpoint(record, 48))
        self.assertEqual([cache.pool._cache_refs[p] for p in record.ref.pages], [2, 2, 2, 1])
        # The optimal retained endpoint already has a live view. Retire that
        # handle, then obtain the same shared-prefix ownership under a distinct
        # endpoint identity so publish_view can create the policy's endpoint.
        cache.pool.retire(prefix)
        shared_endpoint = ReplaySSMLogicalNodeId(record.group, "external-prefix", 48)
        prefix = cache.pool.publish_view(record.ref, shared_endpoint)
        cache.reclaim_record(record, 2)
        self.assertEqual(len(record.tokens), 48)
        self.assertEqual(cache.stats["prefix_trim_freed_tokens"], 16)
        self.assert_inventory(cache, (prefix,))
        cache.pool.retire(prefix)
        self.assert_drained(cache)

    def test_shared_suffix_no_free_falls_back_and_sibling_survives(self):
        cache = store()
        parent, tree = self.cold(cache, 64)
        self.assertTrue(cache.acquire("child", parent.group, 64))
        req = request("child", 16, prefix=64)
        cache.prepare([req])
        child = cache.pending[req.rid]
        cache.publish(tree, req, req.origin_input_ids)
        cache.release(req.rid)
        cache.reclaim_record(parent, 1)
        self.assertFalse(parent.valid)
        self.assertTrue(cache.valid(child.binding, 80))
        self.assertEqual(cache.stats["prefix_trim_freed_tokens"], 0)
        self.assertEqual(cache.stats["prefix_trim_fallbacks"], 1)
        self.assertEqual(cache.stats["evicted"], 1)
        self.assertEqual(cache.prefix_trim_events[0]["freed_tokens"], 0)
        self.assert_inventory(cache)
        self.assert_drained(cache)

    def test_single_page_whole_fallback(self):
        for length in (1, 16):
            cache = store()
            record, _ = self.cold(cache, length)
            cache.reclaim_record(record, 1)
            self.assertEqual(cache.stats["evicted"], 1)
            self.assertEqual(cache.stats["prefix_trim_fallbacks"], 1)
            self.assert_inventory(cache)

    def test_own_reader_and_captured_records_are_not_pressure_victims(self):
        cache = store(pages=4)
        record, _ = self.cold(cache, 64)
        self.assertTrue(cache.acquire("reader", record.group, 64))
        cache.prepare([request("blocked", 16)])
        self.assertTrue(record.valid)
        self.assertEqual(len(record.tokens), 64)
        self.assertEqual(cache.stats["prefix_trim_calls"], 0)
        cache.release("reader")
        self.assert_drained(cache)
        cache.prepare([request("cold", 64)])
        captured = cache.pending["cold"]
        cache.prepare([request("blocked", 16)])
        self.assertIs(cache.pending["cold"], captured)
        self.assertEqual(cache.stats["prefix_trim_calls"], 0)
        cache.finish("cold")
        self.assert_inventory(cache)

    def test_external_shared_reader_defers_whole_retirement(self):
        cache = store()
        record, _ = self.cold(cache, 64)
        ref = record.ref
        shared = cache.pool.publish_view(ref, endpoint(record, 32))
        cache.pool.acquire(shared)
        cache.reclaim_record(record, 1)
        self.assertFalse(record.valid)
        self.assertEqual(len(record.tokens), 64)
        self.assertEqual(cache.stats["prefix_trim_success"], 0)
        self.assertIn(record.group, cache._deferred)
        self.assert_inventory(cache, (shared,))
        cache.pool.release_reader(shared)
        cache.release("unrelated")
        self.assertNotIn(record.group, cache.records)
        cache.pool.retire(shared)
        self.assert_inventory(cache)

    def test_repeated_trim_generation_and_namespace(self):
        cache = store()
        record, tree = self.cold(cache, 80, extra_key="tenant-A")
        order = tuple(cache.records)
        generations = [record.binding]
        for expected in (64, 48, 32, 16):
            cache.reclaim_record(record, 1)
            self.assertEqual(len(record.tokens), expected)
            params = tree.matches[-1]
            self.assertEqual(params.key.extra_key, "tenant-A")
            self.assertEqual(len(params.key), expected)
            self.assertEqual(params.convreplay_restore_endpoint, expected)
            self.assertEqual(record._extra_key, "tenant-A")
            self.assertEqual(tuple(cache.records), order)
            self.assertTrue(all(not cache.valid(b, 1) for b in generations))
            generations.append(record.binding)
            self.assert_inventory(cache)
        cache.invalidate(generations[0])
        self.assertTrue(record.valid)
        cache.reclaim_record(record, 1)
        self.assertEqual(cache.stats["evicted"], 1)
        self.assertEqual(cache.stats["prefix_trim_success"], 4)
        self.assert_inventory(cache)

    def test_retired_duplicate_view_can_be_recreated_live_duplicate_is_not_retired(self):
        for live in (False, True):
            cache = store()
            record, _ = self.cold(cache, 64)
            duplicate = cache.pool.publish_view(record.ref, endpoint(record, 48))
            if not live:
                cache.pool.retire(duplicate)
            cache.reclaim_record(record, 1)
            if live:
                self.assertEqual(cache.stats["prefix_trim_fallbacks"], 1)
                self.assertTrue(cache.pool.is_live(duplicate))
                self.assert_inventory(cache, (duplicate,))
                cache.pool.retire(duplicate)
            else:
                self.assertEqual(len(record.tokens), 48)
                self.assertEqual(cache.stats["prefix_trim_success"], 1)
            self.assert_drained(cache)

    def test_full_kv_rejection_and_bind_failure_roll_back_view(self):
        for failure in ("match", "track"):
            cache = store()
            record, tree = self.cold(cache, 64)
            if failure == "match":
                tree.accept = False
            else:
                original = tree.track_convreplay_logical_binding

                def fail_after_tracking(metadata, binding):
                    original(metadata, binding)
                    raise RuntimeError("injected bind failure")

                tree.track_convreplay_logical_binding = fail_after_tracking
            cache.reclaim_record(record, 1)
            self.assertEqual(cache.stats["prefix_trim_fallbacks"], 1)
            self.assertEqual(cache.stats["evicted"], 1)
            self.assertEqual(tree._convreplay_logical_binding_owners, {})
            self.assertNotIn(KEY, tree.node.component_data[ComponentType.MAMBA].metadata)
            self.assert_inventory(cache)

    def test_trace_is_bounded_counted_deterministic_and_report_is_snapshot(self):
        cache = store()
        cache.TRACE_LIMIT = 2
        record, _ = self.cold(cache, 80)
        for _ in range(4):
            cache.reclaim_record(record, 1)
        report = cache.report()
        self.assertEqual(report["prefix_trim_event_count"], 4)
        self.assertEqual(report["prefix_trim_events_dropped"], 2)
        self.assertEqual([e["old_stop"] for e in report["prefix_trim_events"]], [80, 64])
        self.assertTrue(all(e["tree_recency_refresh_possible"] for e in report["prefix_trim_events"]))
        report["prefix_trim_events"][0]["old_stop"] = -1
        self.assertEqual(cache.prefix_trim_events[0]["old_stop"], 80)
        self.assert_drained(cache)

    def test_real_tree_split_dependencies_coverage_and_namespace(self):
        unit_dir = fixtures.ROOT / "main_lib/sglang/test/registered/unit/mem_cache"
        sys.path.insert(0, str(unit_dir))
        # The upstream test runner indexes CUDA_VISIBLE_DEVICES[0] at import.
        # Only its base test class is needed to load the CPU fixture.
        with patch.dict(sys.modules, {
            "sglang.test.test_utils": SimpleNamespace(CustomTestCase=unittest.TestCase)
        }):
            import test_unified_radix_cache_unittest as tree_fixtures

        original_req_pool = tree_fixtures.HybridReqToTokenPool

        def cpu_req_pool(*args, **kwargs):
            # Spec-verify scratch in the upstream fixture is CUDA-only and
            # unrelated to prefix binding. All other pools stay real and CPU.
            kwargs["speculative_num_draft_tokens"] = None
            return original_req_pool(*args, **kwargs)

        with (
            patch.object(tree_fixtures, "get_device", return_value="cpu"),
            patch.object(tree_fixtures, "HybridReqToTokenPool", side_effect=cpu_req_pool),
        ):
            tree, allocator, req_pool = tree_fixtures.build_fixture(
                tree_fixtures.CacheConfig(
                    components=(ComponentType.FULL, ComponentType.MAMBA),
                    num_layers=2, full_attention_layer_ids=(1,),
                    head_num=1, head_dim=2, mamba_intermediate_size=8,
                    mamba_num_heads=1, mamba_head_dim=2, mamba_state_size=2,
                )
            )
        cache = store()
        cache.coverage_index = IncrementalCoverageIndex(cache)
        for namespace in ("tenant-A", "tenant-B"):
            tree.insert(InsertParams(
                key=RadixKey(array("q", range(64)), namespace),
                value=allocator.alloc(64),
                mamba_value=req_pool.mamba_allocator.alloc(1),
            ))
        req_pool._convreplay_runtime_manager = SimpleNamespace(
            has_logical_span=cache.valid, invalidate_logical_span=cache.invalidate,
            has_source_state=lambda _: False,
        )
        a, _ = self.cold(cache, 64, tree=tree, extra_key="tenant-A")
        b, _ = self.cold(cache, 64, rid="sibling", tree=tree, extra_key="tenant-B")
        old = a.binding
        prefixes, limits = {"query": a.tokens}, {"query": 64}
        _, witness = cache.coverage_index.build(prefixes, limits)
        self.assertEqual(witness["query"]["record_group"], a.group)
        before_order = tuple(cache.records)
        cache.reclaim_record(a, 2)
        self.assertEqual(len(a.tokens), 32)
        self.assertEqual(tuple(cache.records), before_order)
        self.assertFalse(coverage_still_valid(cache, witness, prefixes))
        depth, fresh = cache.coverage_index.build(prefixes, limits)
        # The independent tenant-B record still supplies full token coverage;
        # directly query the trimmed index entry to check its exact new extent.
        self.assertEqual(cache.coverage_index._by_group[a.group][0], a.tokens)
        self.assertEqual(depth["query"], 64)
        self.assertTrue(coverage_still_valid(cache, fresh, prefixes))
        owners = tree._convreplay_logical_binding_owners
        self.assertFalse(any(k[0] == old.group and k[3] == old.generation for k in owners))
        shortened = tree.match_prefix(MatchPrefixParams(
            key=RadixKey(array("q", a.tokens), "tenant-A"),
            convreplay_restore_endpoint=32,
        ))
        parent = tree.tree_core.node_by_id(shortened.last_device_node)
        self.assertEqual(parent.component_data[ComponentType.MAMBA].metadata[KEY], a.binding)
        self.assertTrue(cache.valid(a.binding, 32))
        self.assertFalse(cache.valid(a.binding, 64))
        deep = tree.match_prefix(MatchPrefixParams(
            key=RadixKey(array("q", range(64)), "tenant-A"),
            convreplay_restore_endpoint=64,
        ))
        leaf = tree.tree_core.node_by_id(deep.last_device_node)
        self.assertNotIn(KEY, leaf.component_data[ComponentType.MAMBA].metadata)
        tree._invalidate_convreplay_logical_span(leaf)
        self.assertTrue(a.valid)
        self.assertTrue(b.valid)
        self.assertTrue(all("convreplay_source_states" not in
                            n.component_data[ComponentType.MAMBA].metadata
                            for n in tree.tree_core._node_arena.values()))
        tree._invalidate_convreplay_logical_span(parent)
        self.assertFalse(a.valid)
        self.assertTrue(cache.valid(b.binding, 64))
        self.assertNotIn(a.group, cache.coverage_index._by_group)
        self.assert_drained(cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
