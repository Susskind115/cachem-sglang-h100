"""Focused FullFactorCache mapping, continuation, and optional graph contracts.

CPU mode uses real cache bookkeeping and a fake Full-KV publication tree. It
does not validate radix-tree eviction propagation, scheduler callback ordering,
or model restore parity; the coverage integration tests cover the real tree.
Only --gpu enables CUDA work. Run that mode after main-agent authorization.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v0.1.20.61"))

import torch

import full_factor_cache as engine
from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayTensorSpec
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

GPU_ENABLED = "--gpu" in sys.argv
if GPU_ENABLED:
    sys.argv.remove("--gpu")

MAPPING_CAPACITY = 8192
BOUNDARIES = (4095, 4096, 4097, 7101, 8192)


def store(device="cpu", capacity=16384):
    spec = ReplaySSMConvReplayTensorSpec(
        2, 3, 2, head_dim=2, beta_dtype=torch.float32
    )
    runtime = SimpleNamespace(shared_factor_pool=SimpleNamespace(spec=spec, device=device))
    return engine.FullFactorCache(
        runtime, capacity=capacity, max_batch_tokens=MAPPING_CAPACITY
    )


def request(rid, length, *, prefix=0, origin=None, disabled=False):
    # Ordinary requests have origin length == prefix + extend. Only continuation
    # cases supply the entire, longer origin explicitly.
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=list(range(prefix + length)) if origin is None else list(origin),
        prefix_indices=list(range(prefix)),
        extend_range=SimpleNamespace(length=length),
        sampling_params=SimpleNamespace(custom_params={
            "convreplay_disable_online_observation": True
        } if disabled else {}),
        extra_key=None,
    )


class PublicationTree:
    """Full-KV acceptance fake; tracks exact bindings without simulating eviction."""

    def __init__(self):
        root = SimpleNamespace()
        self.node = SimpleNamespace(parent=root, component_data={
            ComponentType.MAMBA: SimpleNamespace(metadata={})
        })
        self.tree_core = SimpleNamespace(root_node=root, node_by_id=lambda _: self.node)
        self.bindings = {}

    def match_prefix(self, params):
        return SimpleNamespace(convreplay_restore_accepted=True, last_device_node=1)

    def track_convreplay_logical_binding(self, metadata, binding):
        self.bindings[(binding.group, binding.generation)] = binding

    def unregister_convreplay_logical_span(self, binding):
        self.bindings.pop((binding.group, binding.generation), None)


def publish(cache, tree, req):
    record = cache.pending[req.rid]
    cache.publish(tree, req, req.origin_input_ids)
    return record


class CacheAssertions(unittest.TestCase):
    def assert_inventory(self, cache):
        # pending/leases/continuations alias records; each record owns its slots
        # once, independently of the number of reader pins.
        expected = Counter(slot for rec in cache.records.values() for slot in rec.slots)
        self.assertEqual(cache.refs, [expected[i] for i in range(cache.capacity)])
        self.assertEqual(len(cache.free), len(set(cache.free)))
        self.assertEqual(set(cache.free), {i for i, count in enumerate(cache.refs) if count == 0})
        for owners in (cache.pending, cache.leases, cache.continuations):
            for rec in owners.values():
                self.assertIs(cache.records.get(rec.group), rec)

    def assert_drained(self, cache):
        self.assert_inventory(cache)
        self.assertFalse(cache.pending)
        self.assertFalse(cache.leases)
        self.assertFalse(cache.continuations)
        self.assertFalse(cache.records)
        self.assertEqual(cache.refs, [0] * cache.capacity)
        self.assertEqual(len(cache.free), cache.capacity)

    def assert_mapping(self, cache, records, length):
        wanted = tuple(slot for rec in records for slot in rec.slots)
        self.assertEqual(len(wanted), length)
        self.assertEqual(tuple(cache.slots[:length].cpu().tolist()), wanted)
        self.assertTrue(bool((cache.slots[length:] == -1).all()))
        self.assert_inventory(cache)


class MappingTests(CacheAssertions):
    def test_boundaries_and_stable_mapping_pointer(self):
        cache, tree = store(), PublicationTree()
        pointer = cache.slots.data_ptr()
        self.assertEqual(cache.slots.numel(), MAPPING_CAPACITY)
        for length in BOUNDARIES:
            with self.subTest(length=length):
                req = request("boundary", length)
                cache.prepare([req])
                rec = cache.pending[req.rid]
                self.assert_mapping(cache, [rec], length)
                self.assertEqual(rec.tokens, tuple(req.origin_input_ids))
                self.assertEqual(cache.slots.data_ptr(), pointer)
                publish(cache, tree, req)
                cache.release(req.rid)
                cache.clear()
                self.assert_drained(cache)
                self.assertEqual(cache.slots.data_ptr(), pointer)

    def test_multiple_requests_use_summed_mapping_and_disabled_rows(self):
        for lengths in ((4096, 4096), (4095, 3006)):
            with self.subTest(lengths=lengths):
                cache = store()
                reqs = [request(str(i), length) for i, length in enumerate(lengths)]
                cache.prepare(reqs)
                self.assert_mapping(cache, [cache.pending[r.rid] for r in reqs], sum(lengths))
        cache = store()
        active, disabled = request("active", 4097), request("disabled", 3004, disabled=True)
        cache.prepare([active, disabled])
        self.assert_mapping(cache, [cache.pending[active.rid]], 4097)
        self.assertNotIn(disabled.rid, cache.pending)

    def test_overflow_preflight_has_no_allocation_or_bookkeeping_mutation(self):
        for lengths, disabled in (((8193,), False), ((4096, 4097), False), ((8192, 1), True)):
            with self.subTest(lengths=lengths, disabled=disabled):
                cache = store(capacity=8192)
                seed = request("existing", 16)
                cache.prepare([seed])
                reqs = [request(str(i), n, disabled=disabled and i == 1)
                        for i, n in enumerate(lengths)]
                before = (list(cache.free), list(cache.refs), list(cache.records.items()),
                          dict(cache.pending), dict(cache.leases), dict(cache.continuations),
                          cache.serial, deepcopy(cache.stats))
                mapping, pointer = cache.slots.clone(), cache.slots.data_ptr()
                customs = [deepcopy(r.sampling_params.custom_params) for r in reqs]
                # Preflight must precede both token allocation and tensor creation.
                with patch.object(engine.torch, "tensor", wraps=torch.tensor) as allocation:
                    with self.assertRaisesRegex(RuntimeError, "capacity"):
                        cache.prepare(reqs)
                    allocation.assert_not_called()
                after = (list(cache.free), list(cache.refs), list(cache.records.items()),
                         dict(cache.pending), dict(cache.leases), dict(cache.continuations),
                         cache.serial, deepcopy(cache.stats))
                self.assertEqual(before, after)
                self.assertEqual(customs, [r.sampling_params.custom_params for r in reqs])
                torch.testing.assert_close(cache.slots, mapping, rtol=0, atol=0)
                self.assertEqual(cache.slots.data_ptr(), pointer)
                self.assert_inventory(cache)

    def test_padded_capture_overflow_rejected_before_kernel_launch(self):
        cache = store()
        raw = torch.empty(8193, cache.spec.conv_dim)
        gates = torch.empty(8193, cache.spec.heads_v)
        heads = torch.empty(cache.spec.heads_v)
        with patch.object(engine, "capture_raw") as raw_kernel, \
             patch.object(engine, "capture_gates") as gate_kernel:
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                cache.capture_layer(raw, gates, gates, heads, heads, 0)
            raw_kernel.__getitem__.assert_not_called()
            gate_kernel.__getitem__.assert_not_called()


class ContinuationTests(CacheAssertions):
    def continuation(self, pinned=False):
        cache, tree = store(), PublicationTree()
        origin = list(range(100000, 100000 + 14957))
        first = request("chunked", 8192, origin=origin)
        cache.prepare([first])
        parent = publish(cache, tree, first)
        old_slots, old_tokens, old_binding = parent.slots, parent.tokens, parent.binding
        self.assertEqual(old_tokens, tuple(origin[:8192]))
        self.assertTrue(cache.valid(old_binding, 8192))
        self.assert_inventory(cache)
        if pinned:
            self.assertTrue(cache.acquire("independent-reader", parent.group, 8192))
        with self.assertRaises(RuntimeError):
            cache.clear()
        pointer = cache.slots.data_ptr()
        second = request("chunked", 6765, prefix=8192, origin=origin)
        cache.prepare([second])
        child = cache.pending[second.rid]
        self.assertEqual(child.tokens, tuple(origin))
        self.assertEqual(child.slots[:8192], old_slots)
        self.assertEqual(len(child.slots), 14957)
        self.assertEqual(len(set(child.slots)), 14957)
        self.assertEqual(parent.slots, old_slots)
        self.assertEqual(parent.tokens, old_tokens)
        self.assertEqual(tuple(cache.slots[:6765].tolist()), child.slots[8192:])
        self.assertTrue(bool((cache.slots[6765:] == -1).all()))
        self.assertEqual(cache.slots.data_ptr(), pointer)
        self.assertEqual(cache.stats["skipped_unbacked_prefix"], 0)
        self.assertEqual(cache.stats["captured_tokens"], 14957)
        self.assert_inventory(cache)
        # This follows runtime.restore: release after the next prepare, while
        # pending still owns the shared prefix, then publish the completed span.
        cache.release(second.rid)
        self.assert_inventory(cache)
        publish(cache, tree, second)
        self.assertTrue(cache.valid(child.binding, 14957))
        self.assertFalse(cache.pending)
        self.assertFalse(cache.continuations)
        if pinned:
            self.assertIs(cache.records.get(parent.group), parent)
            self.assertNotEqual(parent.group, child.group)
            cache.invalidate(old_binding)
            self.assertFalse(cache.valid(old_binding, 8192))
            self.assertTrue(all(cache.refs[s] == 2 for s in old_slots))
            cache.release("independent-reader")
            self.assertTrue(all(cache.refs[s] == 1 for s in child.slots))
        else:
            cache.invalidate(old_binding)
        self.assert_inventory(cache)
        self.assertTrue(cache.valid(child.binding, 14957))
        cache.invalidate(child.binding)
        cache.invalidate(child.binding)
        cache.release(second.rid)
        self.assert_drained(cache)
        cache.clear()
        self.assert_drained(cache)

    def test_14957_source_ids_continue_without_reader(self):
        self.continuation()

    def test_14957_source_ids_preserve_pinned_old_record(self):
        self.continuation(pinned=True)

    def test_release_partial_continuation_then_clear(self):
        cache, tree = store(), PublicationTree()
        req = request("partial", 8192, origin=list(range(14957)))
        cache.prepare([req])
        rec = publish(cache, tree, req)
        with self.assertRaises(RuntimeError):
            cache.clear()
        cache.invalidate(rec.binding)
        self.assert_inventory(cache)
        cache.release(req.rid)
        cache.release(req.rid)
        self.assert_drained(cache)
        cache.clear()
        self.assert_drained(cache)


@unittest.skipUnless(GPU_ENABLED, "CUDA capture requires explicit --gpu authorization")
class CudaCaptureTests(CacheAssertions):
    def test_reused_graph_updates_raw_gates_and_masks_padded_tail(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        cache, tree = store("cuda"), PublicationTree()
        pointer = cache.slots.data_ptr()
        # Padded graph inputs stay fixed at 8192; replay changes values and valid
        # length only. Layer 0 and all unmapped destinations remain sentinels.
        raw = torch.zeros(8192, cache.spec.conv_dim, device="cuda", dtype=torch.bfloat16)
        a = torch.zeros(8192, cache.spec.heads_v, device="cuda")
        b = torch.zeros_like(a)
        al = torch.tensor([-0.5, 0.5], device="cuda")
        dt = torch.tensor([-0.25, 0.25], device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            cache.capture_layer(raw, a, b, al, dt, 1)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            cache.capture_layer(raw, a, b, al, dt, 1)
        for iteration, length in enumerate((8192, 4095, 4096, 4097, 7101)):
            with self.subTest(length=length):
                req = request("graph", length)
                cache.prepare([req])
                rec = cache.pending[req.rid]
                raw.copy_((torch.arange(8192, device="cuda") % 97)[:, None] + iteration)
                a.fill_(iteration * 0.25 - 0.5)
                b.fill_(iteration * 0.5 - 1.0)
                for target in (cache.raw, cache.g, cache.beta):
                    target.fill_(-123)
                graph.replay()
                indices = torch.tensor(rec.slots, device="cuda", dtype=torch.long)
                expected_g = -torch.exp(al) * torch.nn.functional.softplus(a[:length] + dt)
                expected_beta = torch.sigmoid(b[:length])
                for target, values, tolerance in (
                    (cache.raw, raw[:length], 0),
                    (cache.g, expected_g, 2e-5),
                    (cache.beta, expected_beta, 2e-6),
                ):
                    expected = torch.full_like(target, -123)
                    expected[1].index_copy_(1, indices, values.T.to(target.dtype))
                    torch.testing.assert_close(target, expected, rtol=tolerance, atol=tolerance)
                self.assertEqual(cache.slots.data_ptr(), pointer)
                self.assertTrue(bool((cache.slots[length:] == -1).all()))
                # An all-disabled replay must preserve every destination.
                before = [t.clone() for t in (cache.raw, cache.g, cache.beta)]
                cache.slots.fill_(-1)
                raw.add_(1)
                a.add_(1)
                b.add_(1)
                graph.replay()
                for target, expected in zip((cache.raw, cache.g, cache.beta), before):
                    torch.testing.assert_close(target, expected, rtol=0, atol=0)
                publish(cache, tree, req)
                cache.release(req.rid)
                cache.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
