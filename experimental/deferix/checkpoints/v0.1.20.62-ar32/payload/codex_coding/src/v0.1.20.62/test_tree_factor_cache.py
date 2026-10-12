"""CPU integration contracts for canonical, tree-owned Full Factor intervals.

Run from the project root:
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /home/wuhang/miniconda3/envs/cachem/bin/python -B \
  codex_coding/src/v0.1.20.62/test_tree_factor_cache.py

The radix tree, KV allocator, Factor pool, page ownership, and payload bytes are
real CPU objects. Only model execution/restore kernels are replaced. These tests
certify ownership and routing, not GPU kernel arithmetic or serving performance.
"""

from array import array
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "codex_coding/src/v0.1.20.61"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))

import torch
from full_factor_paged_cache import PagedFullFactorCache, PagedTokenSpan
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components.mamba_component import (
    _CONVREPLAY_LOGICAL_SPAN_DEPENDENCIES_KEY as DEPENDENCIES,
    _CONVREPLAY_LOGICAL_SPAN_KEY as ROUTE,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType
from test_full_factor_chunk_capture import request
from test_full_factor_paged_cache import fill_span, store as paged_store


def key(tokens, namespace=None):
    return RadixKey(array("q", tokens), namespace)


def metadata(node):
    return node.component_data[ComponentType.MAMBA].metadata


def cpu_tree():
    # Keep the same real fixture/import isolation as probe_factor_reclaim_route_zero.
    with patch.dict(sys.modules, {
        "sglang.test.test_utils": SimpleNamespace(CustomTestCase=unittest.TestCase)
    }):
        fixtures = importlib.import_module("test_unified_radix_cache_unittest")
    original_req_pool = fixtures.HybridReqToTokenPool

    def cpu_req_pool(*args, **kwargs):
        kwargs["speculative_num_draft_tokens"] = None
        return original_req_pool(*args, **kwargs)

    with (
        patch.object(fixtures, "get_device", return_value="cpu"),
        patch.object(fixtures, "HybridReqToTokenPool", side_effect=cpu_req_pool),
    ):
        return fixtures.build_fixture(fixtures.CacheConfig(
            components=(ComponentType.FULL, ComponentType.MAMBA),
            num_layers=2, full_attention_layer_ids=(1,),
            kv_size=8192, max_context_len=8192,
            head_num=1, head_dim=2, mamba_intermediate_size=8,
            mamba_num_heads=1, mamba_head_dim=2, mamba_state_size=2,
        ))


class CpuFixtureTests(unittest.TestCase):
    def test_real_tree_without_physical_state_keeps_full_kv(self):
        tree, allocator, req_pool = cpu_tree()
        tokens = tuple(range(32))
        values = allocator.alloc(32)
        self.assertIsNotNone(values)
        self.assertEqual(values.device.type, "cpu")
        state = req_pool.mamba_allocator.alloc(1)
        self.assertIsNotNone(state)
        tree.insert(InsertParams(key=key(tokens), value=values, mamba_value=state))
        params = MatchPrefixParams(key=key(tokens), cow_mamba=False, req=None,
                                   convreplay_restore_endpoint=32)
        result = tree.match_prefix(params)
        self.assertTrue(result.convreplay_restore_accepted)
        leaf = tree.tree_core.node_by_id(result.last_device_node)
        tree._evict_component_device_leaf(
            leaf.id, ComponentType.MAMBA, {ct: 0 for ct in ComponentType}
        )
        self.assertIsNone(leaf.component_data[ComponentType.MAMBA].value)
        self.assertEqual(len(tree.match_prefix(MatchPrefixParams(
            key=key(tokens), cow_mamba=False, req=None
        )).device_indices), 0)
        torch.testing.assert_close(tree.match_prefix(params).device_indices,
                                   values, rtol=0, atol=0)


class TreeFactorCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Run these CPU-only tests with CUDA_VISIBLE_DEVICES=''")
        cls.cache_type = importlib.import_module("tree_factor_cache").TreeFullFactorCache

    def setUp(self):
        self.tree, self.allocator, self.req_pool = cpu_tree()
        self.make_cache()

    def make_cache(self, pages=384):
        runtime = paged_store(pages=pages).runtime
        self.cache = self.cache_type(runtime)
        self.assertIsInstance(self.cache, PagedFullFactorCache)
        self.assertEqual(self.cache.raw.device.type, "cpu")
        self.split_callback = Mock(wraps=self.cache.on_node_split)
        self.req_pool._convreplay_runtime_manager = SimpleNamespace(
            on_full_factor_node_split=self.split_callback,
            has_logical_span=self.cache.valid,
            invalidate_logical_span=self.cache.invalidate,
            has_source_state=lambda _: False,
        )

    def match(self, tokens, namespace=None, endpoint=None):
        return self.tree.match_prefix(MatchPrefixParams(
            key=key(tokens, namespace), cow_mamba=False, req=None,
            convreplay_restore_endpoint=endpoint,
        ))

    def endpoint_node(self, tokens, namespace=None):
        result = self.match(tokens, namespace, len(tokens))
        self.assertTrue(result.convreplay_restore_accepted)
        self.assertEqual(len(result.device_indices), len(tokens))
        return self.tree.tree_core.node_by_id(result.last_device_node)

    def insert_kv(self, tokens, namespace=None, prefix_tokens=()):
        if prefix_tokens:
            result = self.match(prefix_tokens, namespace, len(prefix_tokens))
            self.assertTrue(result.convreplay_restore_accepted)
            prefix = result.device_indices
        else:
            prefix = torch.empty(0, dtype=torch.int64)
        suffix = self.allocator.alloc(len(tokens) - len(prefix))
        self.assertIsNotNone(suffix)
        self.assertEqual(suffix.device.type, "cpu")
        values = torch.cat((prefix, suffix))
        state = self.req_pool.mamba_allocator.alloc(1)
        self.assertIsNotNone(state)
        self.tree.insert(InsertParams(
            key=key(tokens, namespace), value=values, mamba_value=state,
        ))
        leaf = self.endpoint_node(tokens, namespace)
        self.assertIsNotNone(leaf.component_data[ComponentType.MAMBA].value)
        # A physical State would mask the Factor route in ordinary matching.
        self.tree._evict_component_device_leaf(
            leaf.id, ComponentType.MAMBA, {ct: 0 for ct in ComponentType}
        )
        self.assertIsNone(leaf.component_data[ComponentType.MAMBA].value)
        return leaf, values

    def record_at(self, node):
        records = [r for r in self.cache.records.values()
                   if r.valid and r.tree is self.tree and r.node_id == node.id]
        self.assertEqual(len(records), 1, "Each tree node has one canonical Factor owner")
        record = records[0]
        self.assertIs(self.cache.records[record.group], record)
        self.assertIs(self.cache._node_records[node.id], record)
        self.assertIs(record.node, node)
        return record

    def cold(self, rid="A", tokens=None, namespace=None, origin=None):
        tokens = tuple(range(64)) if tokens is None else tuple(tokens)
        req = request(rid, len(tokens), origin=tokens if origin is None else origin)
        req.extra_key = namespace
        self.cache.prepare([req])
        pending = self.cache.pending[rid]
        fill_span(self.cache, pending.slots, 5)
        leaf, kv = self.insert_kv(tokens, namespace)
        self.cache.publish(self.tree, req, tokens)
        return req, self.record_at(leaf), leaf, kv

    def assert_interval(self, record, start, stop, tokens):
        self.assertEqual((record.span_start, record.span_stop), (start, stop))
        self.assertEqual(record.tokens, tuple(tokens[:stop]))
        self.assertEqual(len(record.slots), stop, "Planner metadata keeps full-prefix length")
        self.assertEqual(record.slots, range(stop))
        self.assertEqual(record.ref.source.token_length, start // 16 * 16)
        self.assertEqual(record.ref.stop.token_length, stop)
        self.assertEqual(len(record.ref.pages), (stop + 15) // 16 - start // 16)
        self.assertTrue(self.cache.pool.is_live(record.ref))
        self.assertTrue(self.cache.valid(record.binding, stop))

    def assert_only_node_owners(self):
        cache = self.cache
        self.assertFalse(cache.pending)
        self.assertFalse(cache.leases)
        self.assertFalse(cache.continuations)
        records = list(cache.records.values())
        self.assertTrue(all(r.valid and r.node_id is not None for r in records))
        owners = Counter(page for r in records for page in r.ref.pages)
        self.assertEqual(dict(owners), cache.pool._cache_refs,
                         "No completed request may remain a physical prefix owner")
        self.assertEqual(cache.pool.memory_report().factor_pages, len(owners))
        self.assertEqual(cache.pool.memory_report().reader_refs, 0)

    def assert_drained(self):
        cache = self.cache
        self.assertFalse(cache.records)
        self.assertFalse(cache.pending)
        self.assertFalse(cache.leases)
        self.assertFalse(cache.continuations)
        self.assertFalse(cache._deferred)
        self.assertEqual(cache.pool.available_pages, cache.pool.page_capacity)
        self.assertEqual(cache.pool.memory_report().factor_pages, 0)
        self.assertEqual(cache.pool.memory_report().cache_refs, 0)
        self.assertEqual(cache.pool.memory_report().reader_refs, 0)
        self.assertEqual(cache.runtime.hot_arena.report().reserved_hot_frames, 0)
        self.assertEqual(cache.pool._conv_windows.report().borrowers, 0)
        self.assertFalse(self.tree._convreplay_logical_binding_owners)

    def payload(self, ref):
        span = PagedTokenSpan(self.cache.pool, ref)
        return tuple(torch.stack([
            target[slot // 16, :, :, slot % 16].clone()
            for slot in slots
        ]) for target, slots in (
            (self.cache.raw, list(span)),
            (self.cache.g, [span.gate_slot(i) for i in range(len(span))]),
            (self.cache.beta, [span.gate_slot(i) for i in range(len(span))]),
        ))

    def assert_payload(self, actual, expected):
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def fork(self, a_length=64, b_length=43, fork=31):
        a_tokens = tuple(range(a_length))
        b_tokens = a_tokens[:fork] + tuple(range(100000, 100000 + b_length - fork))
        a_req, original, a_leaf, a_kv = self.cold(tokens=a_tokens)
        self.cache.finish(a_req.rid)
        self.assert_only_node_owners()
        a_pages = original.ref.pages
        a_identity = original.group, original.generation, original.binding
        a_payload = self.payload(original.ref)
        with patch.object(self.cache.pool, "publish_page_view",
                          wraps=self.cache.pool.publish_page_view) as views:
            self.assertTrue(self.cache.acquire("B", original.group, fork))
        views.assert_called()
        lease = self.cache.leases["B"]
        self.assertIsNot(lease, original, "Requests borrow a composed prefix ref")
        req = request("B", b_length - fork, prefix=fork, origin=b_tokens)
        self.cache.prepare([req])
        pending = self.cache.pending["B"]
        full_pages = fork // 16
        self.assertEqual(pending.ref.pages[:full_pages], a_pages[:full_pages])
        if fork % 16:
            self.assertNotEqual(pending.ref.pages[full_pages], a_pages[full_pages])
        self.assertEqual(self.cache.slots[:b_length - fork].tolist(),
                         list(pending.slots[fork:]))
        self.assertEqual(self.cache.gate_slots[:b_length - fork].tolist(),
                         [pending.slots.gate_slot(i) for i in range(fork, b_length)])
        # COW must preserve raw and both gate payloads, not merely page addresses.
        self.assert_payload(tuple(part[:fork] for part in self.payload(pending.ref)),
                            tuple(part[:fork] for part in a_payload))
        fill_span(self.cache, pending.slots[fork:], 9)
        self.assert_payload(self.payload(original.ref), a_payload)
        b_pages = pending.ref.pages
        b_leaf, b_kv = self.insert_kv(b_tokens, prefix_tokens=a_tokens[:fork])
        parent = a_leaf.parent
        self.assertIs(b_leaf.parent, parent)
        self.assertIsNot(parent, self.tree.tree_core.root_node)
        self.split_callback.assert_called_once_with(parent, a_leaf)
        shared, a = self.record_at(parent), self.record_at(a_leaf)
        self.assertEqual((a.group, a.generation, a.binding), a_identity)
        self.assert_interval(shared, 0, fork, a_tokens)
        self.assert_interval(a, fork, a_length, a_tokens)
        self.assertEqual(shared.ref.pages, a_pages[:(fork + 15) // 16])
        self.assertEqual(a.ref.pages, a_pages[fork // 16:])
        self.cache.publish(self.tree, req, b_tokens)
        self.cache.finish(req.rid)
        b = self.record_at(b_leaf)
        self.assert_interval(b, fork, b_length, b_tokens)
        self.assertEqual(b.ref.pages, b_pages[fork // 16:])
        self.assertEqual(len(self.cache.records), 3)
        self.assert_only_node_owners()
        self.assertEqual(self.cache.pool.memory_report().factor_pages,
                         (a_length + 15) // 16 + (b_length + 15) // 16 - full_pages)
        self.assertEqual(len(self.match(a_tokens).device_indices), a_length)
        self.assertEqual(len(self.match(b_tokens).device_indices), b_length)
        return SimpleNamespace(a=a, b=b, shared=shared, a_leaf=a_leaf, b_leaf=b_leaf,
                               parent=parent, a_tokens=a_tokens, b_tokens=b_tokens,
                               a_kv=a_kv, b_kv=b_kv, a_payload=a_payload, fork=fork)

    def retire_branch(self, case, *, use_reclaim=False):
        cache = self.cache
        before = cache.pool.available_pages
        shared_ref, shared_binding = case.shared.ref, case.shared.binding
        a_ref, a_binding = case.a.ref, case.a.binding
        if use_reclaim:
            cache.reclaim_record(case.b, required_pages=1)
        else:
            self.assertTrue(cache.retire_node(case.b_leaf.id))
        self.assertEqual(cache.pool.available_pages - before, len(case.b.ref.pages))
        after = cache.pool.memory_report()
        self.assertFalse(cache.retire_node(case.b.group))
        self.assertEqual(cache.pool.memory_report(), after)
        self.assertFalse(cache.valid(case.b.binding, len(case.b_tokens)))
        self.assertNotIn(case.b.group, cache.records)
        self.assertNotIn(ROUTE, metadata(case.b_leaf))
        self.assertNotIn(DEPENDENCIES, metadata(case.b_leaf))
        self.assertIs(self.record_at(case.parent), case.shared)
        self.assertEqual((case.shared.ref, case.shared.binding), (shared_ref, shared_binding))
        self.assertEqual((case.a.ref, case.a.binding), (a_ref, a_binding))
        self.assertEqual(case.shared.span_stop, case.fork)
        self.assertEqual(len(self.match(case.b_tokens).device_indices), case.shared.span_stop)
        self.assertEqual(len(self.match(case.a_tokens).device_indices), len(case.a_tokens))
        # Retiring Factors must not remove KV or detach any existing tree node.
        for tokens, values, leaf in (
            (case.a_tokens, case.a_kv, case.a_leaf),
            (case.b_tokens, case.b_kv, case.b_leaf),
        ):
            full = self.match(tokens, endpoint=len(tokens))
            self.assertTrue(full.convreplay_restore_accepted)
            torch.testing.assert_close(full.device_indices, values, rtol=0, atol=0)
            self.assertIs(self.tree.tree_core.node_by_id(leaf.id), leaf)
        self.assert_only_node_owners()

    def test_request_finish_keeps_canonical_node_and_pending_abort_does_not_evict_it(self):
        req, record, leaf, _ = self.cold()
        binding, pages = record.binding, record.ref.pages
        self.cache.finish(req.rid)
        self.cache.finish(req.rid)
        self.assertIs(self.record_at(leaf), record)
        self.assertEqual((record.binding, record.ref.pages), (binding, pages))
        self.assertEqual(len(self.match(record.tokens).device_indices), 64)
        self.assert_only_node_owners()
        before = self.cache.pool.available_pages
        self.assertTrue(self.cache.acquire("abort", record.group, 31))
        self.cache.prepare([request("abort", 3, prefix=31)])
        self.cache.release("abort")
        self.assertIn("abort", self.cache.pending)
        self.cache.finish("abort")
        self.cache.finish("abort")
        self.assertEqual(self.cache.pool.available_pages, before)
        self.assertTrue(self.cache.valid(binding, 64))
        self.assert_only_node_owners()
        self.cache.clear()
        self.assert_drained()

    def test_small_forks_split_into_exact_interval_owners(self):
        for index, (fork, b_length) in enumerate(((17, 29), (31, 43), (32, 44))):
            with self.subTest(fork=fork):
                if index:
                    self.setUp()
                case = self.fork(fork=fork, b_length=b_length)
                self.retire_branch(case)
                self.cache.clear()
                self.assert_drained()

    def test_a5582_b1547_fork1535_retirement_frees_two_not_shared_95_pages(self):
        self.cache.clear()
        with patch.object(self, "cache_type", partial(self.cache_type,
                          tail_reclaim=False, tail_reclaim_headroom_pages=0)):
            self.make_cache()
        case = self.fork(a_length=5582, b_length=1547, fork=1535)
        self.assertEqual(len(case.shared.ref.pages), 96)
        self.assertEqual(len(case.b.ref.pages), 2)
        self.assertEqual(self.cache.pool.memory_report().factor_pages, 351)
        self.retire_branch(case, use_reclaim=True)
        self.assertEqual(case.shared.span_stop, 1535)
        self.assertEqual(len(self.match(case.b_tokens).device_indices), 1535)
        self.assertEqual(self.cache.pool.memory_report().factor_pages, 349)
        self.cache.clear()
        self.assert_drained()

    def test_duplicate_content_reuses_node_owner_without_route_overwrite(self):
        req, original, leaf, _ = self.cold(tokens=tuple(range(32)))
        self.cache.finish(req.rid)
        binding, ref = original.binding, original.ref
        dependencies = dict(metadata(leaf)[DEPENDENCIES])
        before = self.cache.pool.available_pages
        duplicate = request("B", 32)
        self.cache.prepare([duplicate])
        pending = self.cache.pending["B"]
        fill_span(self.cache, pending.slots, 9)
        self.assertTrue(set(ref.pages).isdisjoint(pending.ref.pages))
        with patch.object(self.tree, "track_convreplay_logical_binding",
                          wraps=self.tree.track_convreplay_logical_binding) as track:
            self.cache.publish(self.tree, duplicate, duplicate.origin_input_ids)
        for call in track.call_args_list:
            self.assertEqual(call.args[1], binding,
                             "Duplicate publication must not install a request-owned route")
        self.cache.finish("B")
        self.assertIs(self.record_at(leaf), original)
        self.assertEqual(len(self.cache.records), 1)
        self.assertEqual((original.binding, original.ref), (binding, ref))
        self.assertEqual(metadata(leaf)[ROUTE], binding)
        self.assertEqual(metadata(leaf)[DEPENDENCIES], dependencies)
        self.assertEqual(self.cache.pool.available_pages, before)
        self.assertTrue(all(bool((part == 5 + i).all())
                            for i, part in enumerate(self.payload(original.ref))))
        self.assert_only_node_owners()
        self.cache.retire_node(original.group)
        self.assertEqual(len(self.match(original.tokens).device_indices), 0)
        self.cache.retire_node(original.group)
        self.cache.clear()
        self.assert_drained()

    def test_tree_namespaces_have_distinct_factor_owners(self):
        tokens = tuple(range(32))
        req_a, a, leaf_a, kv_a = self.cold("A", tokens, "tenant-a")
        req_b, b, leaf_b, kv_b = self.cold("B", tokens, "tenant-b")
        self.cache.finish(req_a.rid)
        self.cache.finish(req_b.rid)
        self.assertNotEqual(leaf_a.id, leaf_b.id)
        self.assertNotEqual(a.group, b.group)
        self.assertTrue(set(a.ref.pages).isdisjoint(b.ref.pages))
        self.assertEqual(len(self.match(tokens).device_indices), 0)
        self.assertTrue(self.cache.retire_node(leaf_b.id))
        self.assertEqual(len(self.match(tokens, "tenant-b").device_indices), 0)
        self.assertEqual(len(self.match(tokens, "tenant-a").device_indices), 32)
        self.assertTrue(self.cache.valid(a.binding, 32))
        self.assertEqual(metadata(leaf_a)[ROUTE], a.binding)
        for namespace, values in (("tenant-a", kv_a), ("tenant-b", kv_b)):
            result = self.match(tokens, namespace, 32)
            torch.testing.assert_close(result.device_indices, values, rtol=0, atol=0)
        self.assert_only_node_owners()
        self.cache.clear()
        self.assert_drained()

    def test_retired_shared_span_keeps_borrowed_prefix_alive_until_reader_release(self):
        case = self.fork()
        cache = self.cache
        self.assertTrue(cache.acquire("reader-a", case.a.group, 64))
        self.assertTrue(cache.acquire("reader-b", case.b.group, 43))
        a_lease, b_lease = cache.leases["reader-a"], cache.leases["reader-b"]
        self.assertTrue(cache.pool.has_readers(a_lease.ref))
        self.assertTrue(cache.pool.has_readers(b_lease.ref))
        self.assertTrue(all(r.readers == 0 for r in cache._node_records.values()),
                        "Reader pins belong to request refs, not canonical node records")
        self.assertIsNot(a_lease, case.a)
        self.assertIsNot(b_lease, case.b)
        self.assertEqual(a_lease.ref.token_length, 64)
        self.assertEqual(b_lease.ref.token_length, 43)
        self.assertEqual(a_lease.ref.pages[:1], b_lease.ref.pages[:1])
        self.assertNotEqual(a_lease.ref.pages[1], b_lease.ref.pages[1])
        before_a, before_b = self.payload(a_lease.ref), self.payload(b_lease.ref)
        free = cache.pool.available_pages
        self.assertFalse(cache.retire_node(case.parent.id),
                         "Ordinary reclaim cannot retire a non-leaf Factor interval")
        self.assertTrue(cache.valid(case.shared.binding, 31))
        # This is an external KV lifecycle invalidation, which is allowed to
        # cascade through descendants even though ordinary pressure reclaim is not.
        self.tree._invalidate_convreplay_logical_span(case.parent)
        self.assertFalse(cache.valid(case.shared.binding, 31))
        self.assertFalse(cache.valid(case.a.binding, 64))
        self.assertFalse(cache.valid(case.b.binding, 43))
        self.assertFalse(cache.acquire("late-reader", case.a.group, 64))
        self.assertEqual(len(self.match(case.a_tokens).device_indices), 0)
        self.assertEqual(len(self.match(case.b_tokens).device_indices), 0)
        self.assertEqual(cache.pool.available_pages, free)
        self.assertTrue(cache.pool.is_live(a_lease.ref))
        self.assertTrue(cache.pool.is_live(b_lease.ref))
        self.assert_payload(self.payload(a_lease.ref), before_a)
        self.assert_payload(self.payload(b_lease.ref), before_b)
        cache.release("reader-a")
        cache.release("reader-a")
        self.assertTrue(cache.pool.is_live(b_lease.ref))
        self.assert_payload(self.payload(b_lease.ref), before_b)
        cache.release("reader-b")
        cache.release("reader-b")
        cache.clear()
        self.assert_drained()

    def test_split_while_reader_is_pinned_preserves_prefix_and_payload(self):
        req, record, leaf, _ = self.cold()
        self.cache.finish(req.rid)
        self.assertTrue(self.cache.acquire("reader", record.group, 64))
        lease = self.cache.leases["reader"]
        before = self.payload(lease.ref)
        parent = self.endpoint_node(record.tokens[:17])
        self.split_callback.assert_called_once_with(parent, leaf)
        shared, suffix = self.record_at(parent), self.record_at(leaf)
        self.assert_interval(shared, 0, 17, record.tokens)
        self.assert_interval(suffix, 17, 64, record.tokens)
        self.assertTrue(self.cache.pool.is_live(lease.ref))
        self.assert_payload(self.payload(lease.ref), before)
        self.cache.release("reader")
        self.assert_only_node_owners()
        self.cache.clear()
        self.assert_drained()

    def test_tree_invalidation_of_leaf_retires_only_its_interval(self):
        case = self.fork()
        before = self.cache.pool.available_pages
        self.tree._invalidate_convreplay_logical_span(case.b_leaf)
        self.assertNotIn(case.b.group, self.cache.records)
        self.assertEqual(self.cache.pool.available_pages - before, 2)
        self.assertTrue(self.cache.valid(case.shared.binding, 31))
        self.assertTrue(self.cache.valid(case.a.binding, 64))
        self.assertEqual(len(self.match(case.b_tokens).device_indices), 31)
        self.assertEqual(len(self.match(case.a_tokens).device_indices), 64)
        self.assert_only_node_owners()
        self.cache.clear()
        self.assert_drained()

    def test_real_kv_leaf_eviction_preserves_source_zero_borrowed_restore_ref(self):
        case = self.fork()
        cache = self.cache
        self.assertEqual(case.b.ref.source.token_length, 16)
        self.assertTrue(cache.acquire("reader", case.b.group, 43))
        lease = cache.leases["reader"]
        self.assertEqual(lease.ref.source.token_length, 0)
        self.assertIsNot(lease.ref, case.b.ref)
        payload = self.payload(lease.ref)
        _, transfer = self.install_cpu_restore()

        def restore_prefix(temporal, conv, ref, offset, length):
            self.assertEqual(ref.source.token_length, 0,
                             "Aligned nonzero-source node refs must never reach restore")
            self.assertIs(ref, lease.ref)
            self.assertEqual((offset, length), (0, 43))
            self.assertTrue(cache.pool.is_live(ref))
            self.assert_payload(self.payload(ref), payload)
            return temporal, conv

        cache.direct_library.restore_span.side_effect = restore_prefix
        before_kv = self.allocator.available_size()
        before_pages = cache.pool.available_pages
        self.tree.inc_lock_ref(case.a_leaf.id)
        try:
            # A's real tree lock leaves only B eligible, making public eviction
            # deterministic without replacing the eviction walk or its callbacks.
            result = self.tree.evict(EvictParams(num_tokens=12))
            self.assertEqual(result.num_tokens_evicted, 12)
            self.assertEqual(self.allocator.available_size() - before_kv, 12)
            self.assertNotIn(case.b_leaf.id,
                             [node.id for node in case.parent.children.values()])
            self.assertNotIn(case.b_leaf.id, cache._node_records)
            self.assertNotIn(case.b.group, cache.records)
            self.assertFalse(cache.valid(case.b.binding, 43))
            self.assertFalse(cache.acquire("late-reader", case.b.group, 43))
            self.assertNotIn(ROUTE, metadata(case.b_leaf))
            self.assertNotIn(DEPENDENCIES, metadata(case.b_leaf))
            self.assertTrue(cache.valid(case.shared.binding, 31))
            self.assertTrue(cache.valid(case.a.binding, 64))
            self.assertEqual(len(self.match(case.b_tokens).device_indices), 31)
            torch.testing.assert_close(self.match(case.a_tokens).device_indices,
                                       case.a_kv, rtol=0, atol=0)
            self.assertEqual(cache.pool.available_pages, before_pages)
            self.restore("reader", case.b.group, 43)
            cache.direct_library.restore_span.assert_called_once()
            transfer.assert_called_once()
            cache.release("reader")
            cache.release("reader")
            self.assertFalse(cache.pool.is_live(lease.ref))
            self.assertEqual(cache.pool.available_pages - before_pages, 2)
            self.assert_only_node_owners()
        finally:
            self.tree.dec_lock_ref(case.a_leaf.id)
        cache.clear()
        self.assert_drained()

    def test_flush_rejects_pending_capture_without_discarding_node_owners(self):
        req, record, _, _ = self.cold()
        self.cache.finish(req.rid)
        self.cache.prepare([request("pending", 17, origin=tuple(range(500, 517)))])
        pending = self.cache.pending["pending"]
        before = self.cache.pool.memory_report()
        with self.assertRaises(RuntimeError):
            self.cache.clear()
        self.assertTrue(self.cache.valid(record.binding, 64))
        self.assertIs(self.cache.pending["pending"], pending)
        self.assertEqual(self.cache.pool.memory_report(), before)
        self.cache.finish("pending")
        self.assert_only_node_owners()
        self.cache.clear()
        self.cache.clear()
        self.assert_drained()

    def test_flush_rejects_external_pool_reader_before_changing_routes(self):
        req, record, leaf, _ = self.cold()
        cache = self.cache
        cache.finish(req.rid)
        cache.pool.acquire(record.ref)
        before = cache.pool.memory_report()
        routes = deepcopy(metadata(leaf))
        with self.assertRaises(RuntimeError):
            cache.clear()
        self.assertTrue(cache.valid(record.binding, 64))
        self.assertEqual(metadata(leaf), routes)
        self.assertEqual(cache.pool.memory_report(), before)
        cache.pool.release_reader(record.ref)
        cache.clear()
        cache.clear()
        self.assert_drained()

    def install_cpu_restore(self):
        cache = self.cache
        temporal, conv = torch.ones_like(cache.zero_state), torch.ones_like(cache.zero_conv)
        destination = SimpleNamespace(temporal=temporal.clone(), conv=[conv.clone()])
        cache.runtime.model_runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(
            mamba_pool=SimpleNamespace(mamba_cache=destination)
        ))
        transfer = Mock()
        cache.runtime.materialized_state_pool = SimpleNamespace(
            transfer_graph=SimpleNamespace(copy=transfer)
        )
        cache.runtime._restore_slots = lambda _: None
        cache.direct_library = SimpleNamespace(
            restore_span=Mock(return_value=(temporal, conv))
        )
        return destination, transfer

    def restore(self, rid, group, endpoint):
        batch = SimpleNamespace(rids=[rid], convreplay_restore_groups=[group],
                                convreplay_restore_endpoints=[endpoint])
        with ExitStack() as readers:
            self.cache.restore(batch, readers)

    def test_chunk_capture_continuation_keeps_working_state_without_second_restore(self):
        case = self.fork()
        cache = self.cache
        destination, transfer = self.install_cpu_restore()
        origin = case.b_tokens + tuple(range(200000, 200037))
        self.assertTrue(cache.acquire("chunk", case.b.group, 43))
        first = request("chunk", 7, prefix=43, origin=origin)
        cache.prepare([first])
        first_pending = cache.pending["chunk"]
        self.restore("chunk", case.b.group, 43)
        cache.direct_library.restore_span.assert_called_once()
        args = cache.direct_library.restore_span.call_args.args
        self.assertEqual(args[-2:], (0, 43))
        self.assertEqual(args[-3].token_length, 43)
        self.assertEqual(len(args[-3].pages), 3)
        fill_span(cache, first_pending.slots[43:], 9)
        cache.release("chunk")
        self.insert_kv(origin[:50], prefix_tokens=case.b_tokens)
        cache.publish(self.tree, first, origin[:50])
        self.assertIn("chunk", cache.continuations)
        continuation = cache.continuations["chunk"]
        old_payload = self.payload(continuation.ref)
        # Simulate the state produced by the first prefill chunk. The next chunk
        # resumes that state; its prefix Factor is used only for capture ownership.
        destination.temporal.fill_(71)
        destination.conv[0].fill_(72)
        second = request("chunk", len(origin) - 50, prefix=50, origin=origin)
        cache.prepare([second])
        pending = cache.pending["chunk"]
        self.assertEqual(pending.ref.pages[:3], continuation.ref.pages[:3])
        self.assertNotEqual(pending.ref.pages[3], continuation.ref.pages[3])
        self.assert_payload(tuple(part[:50] for part in self.payload(pending.ref)), old_payload)
        self.restore("chunk", None, None)
        cache.direct_library.restore_span.assert_called_once()
        transfer.assert_called_once()
        self.assertTrue(bool((destination.temporal == 71).all()))
        self.assertTrue(bool((destination.conv[0] == 72).all()))
        fill_span(cache, pending.slots[50:], 13)
        self.insert_kv(origin, prefix_tokens=origin[:50])
        cache.publish(self.tree, second, origin)
        cache.finish("chunk")
        cache.finish("chunk")
        self.assertFalse(cache.continuations)
        self.assertEqual(cache.stats["skipped_unbacked_prefix"], 0)
        self.assertEqual(len(self.match(origin).device_indices), len(origin))
        self.assert_only_node_owners()
        cache.clear()
        self.assert_drained()

    def test_same_rid_larger_endpoint_replaces_short_lease_for_capture_and_restore(self):
        req, record, _, _ = self.cold()
        cache = self.cache
        cache.finish(req.rid)
        expected = self.payload(record.ref)
        self.assertTrue(cache.acquire("reuse", record.group, 17))
        old = cache.leases["reuse"]
        self.assertEqual(old.ref.token_length, 17)
        self.assertTrue(cache.acquire("reuse", record.group, 64))
        lease = cache.leases["reuse"]
        self.assertEqual(lease.ref.token_length, 64)
        self.assertIsNot(lease, old)
        self.assertEqual(old.readers, 0)
        self.assertFalse(cache.pool.is_live(old.ref))
        self.assertEqual(cache.pool.memory_report().reader_refs, 4)
        self.assertEqual(lease.ref.source.token_length, 0)
        self.assert_payload(self.payload(lease.ref), expected)
        destination, transfer = self.install_cpu_restore()

        def restore_prefix(temporal, conv, ref, offset, length):
            self.assertIs(ref, lease.ref)
            self.assertEqual((offset, length), (0, 64))
            self.assert_payload(self.payload(ref), expected)
            return temporal + 64, conv + 65

        cache.direct_library.restore_span.side_effect = restore_prefix

        def copy_state(temporal, conv, target, target_conv, rows, slots):
            target.copy_(temporal)
            target_conv.copy_(conv)

        transfer.side_effect = copy_state
        origin = tuple(range(80))
        extension = request("reuse", 16, prefix=64, origin=origin)
        cache.prepare([extension])
        pending = cache.pending["reuse"]
        self.assertEqual(pending.ref.pages[:4], lease.ref.pages)
        self.assert_payload(tuple(part[:64] for part in self.payload(pending.ref)), expected)
        self.assertEqual(cache.slots[:16].tolist(), list(pending.slots[64:]))
        self.restore("reuse", record.group, 64)
        cache.direct_library.restore_span.assert_called_once()
        transfer.assert_called_once()
        self.assertTrue(bool((destination.temporal == 64).all()))
        self.assertTrue(bool((destination.conv[0] == 65).all()))
        fill_span(cache, pending.slots[64:], 9)
        cache.release("reuse")
        self.assertFalse(cache.pool.is_live(lease.ref))
        self.insert_kv(origin, prefix_tokens=origin[:64])
        cache.publish(self.tree, extension, origin)
        cache.finish("reuse")
        self.assertEqual(len(self.match(origin).device_indices), 80)
        self.assert_only_node_owners()
        cache.clear()
        self.assert_drained()

    def test_capacity_skipped_chunk_publication_releases_stale_continuation_and_lease(self):
        self.make_cache(pages=2)
        cache = self.cache
        origin = tuple(range(60))
        first, record, _, _ = self.cold("chunk", origin[:17], origin=origin)
        continuation = cache.continuations[first.rid]
        self.assertTrue(cache.acquire(first.rid, record.group, 17))
        lease = cache.leases[first.rid]
        self.assertEqual(cache.pool.available_pages, 0)
        destination, transfer = self.install_cpu_restore()
        destination.temporal.fill_(71)
        destination.conv[0].fill_(72)
        second = request("chunk", 16, prefix=17, origin=origin)
        cache.prepare([second])
        self.assertEqual(cache.stats["skipped_capacity"], 1)
        self.assertNotIn("chunk", cache.pending)
        self.assertTrue(bool((cache.slots == -1).all()))
        self.assertTrue(bool((cache.gate_slots == -1).all()))
        self.insert_kv(origin[:33], prefix_tokens=origin[:17])
        cache.publish(self.tree, second, origin[:33])
        self.assertNotIn("chunk", cache.continuations)
        self.assertNotIn("chunk", cache.leases)
        self.assertEqual((continuation.readers, lease.readers), (0, 0))
        self.assertFalse(cache.pool.is_live(continuation.ref))
        self.assertFalse(cache.pool.is_live(lease.ref))
        self.assertEqual(cache.pool.memory_report().reader_refs, 0)
        self.assert_only_node_owners()
        self.assertEqual(len(cache.records), 1)
        self.assertTrue(cache.valid(record.binding, 17))
        self.assertEqual(len(self.match(origin[:33]).device_indices), 17)
        before = cache.pool.memory_report()
        third = request("chunk", 16, prefix=33, origin=origin)
        cache.prepare([third])
        self.assertNotIn("chunk", cache.pending)
        self.assertEqual(cache.stats["skipped_unbacked_prefix"], 1)
        self.assertEqual(cache.pool.memory_report(), before)
        self.assertTrue(bool((cache.slots == -1).all()))
        self.assertTrue(bool((cache.gate_slots == -1).all()))
        self.restore("chunk", None, None)
        cache.direct_library.restore_span.assert_not_called()
        transfer.assert_not_called()
        self.assertTrue(bool((destination.temporal == 71).all()))
        self.assertTrue(bool((destination.conv[0] == 72).all()))
        self.insert_kv(origin[:49], prefix_tokens=origin[:33])
        cache.publish(self.tree, third, origin[:49])
        self.assertEqual(len(self.match(origin[:49]).device_indices), 17)
        cache.finish("chunk")
        cache.finish("chunk")
        self.assert_only_node_owners()
        cache.clear()
        self.assertFalse(cache._deferred_refs)
        self.assert_drained()

    def test_flush_is_atomic_with_borrowed_requests_then_idempotent(self):
        case = self.fork()
        cache = self.cache
        self.assertTrue(cache.acquire("reader", case.a.group, 64))
        records = tuple(cache.records.items())
        routes = [deepcopy(metadata(n)) for n in (case.parent, case.a_leaf, case.b_leaf)]
        report = cache.pool.memory_report()
        with self.assertRaises(RuntimeError):
            cache.clear()
        self.assertEqual(tuple(cache.records.items()), records)
        self.assertTrue(all(r.valid for _, r in records))
        self.assertEqual(cache.pool.memory_report(), report)
        self.assertEqual([metadata(n) for n in (case.parent, case.a_leaf, case.b_leaf)], routes)
        cache.finish("reader")
        pointers = cache.slots.data_ptr(), cache.gate_slots.data_ptr()
        cache.clear()
        cache.clear()
        self.assert_drained()
        self.assertEqual((cache.slots.data_ptr(), cache.gate_slots.data_ptr()), pointers)
        self.assertTrue(bool((cache.slots == -1).all()))
        self.assertTrue(bool((cache.gate_slots == -1).all()))
        for tokens, kv in ((case.a_tokens, case.a_kv), (case.b_tokens, case.b_kv)):
            self.assertEqual(len(self.match(tokens).device_indices), 0)
            torch.testing.assert_close(self.match(tokens, endpoint=len(tokens)).device_indices,
                                       kv, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
