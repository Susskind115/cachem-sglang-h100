"""CPU contracts for the paged adapter using the actual typed pool/HotArena.

Run with CUDA_VISIBLE_DEVICES='' and the cachem Python environment. GPU capture
and numeric restore parity remain the main launcher's integration checks.
"""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v0.1.20.61"))

import torch
from full_factor_cache import FullFactorCache
from full_factor_paged_cache import PagedFullFactorCache, PagedTokenSpan
from sglang.srt.mem_cache.replayssm_convreplay_conv_window import (
    ReplaySSMConvReplayConvWindowPool,
)
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayLifecycle as Lifecycle,
)
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayPhysicalFactorPool,
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ReplaySSMConvReplayHotArena,
    state_hot_frame_count,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from test_full_factor_chunk_capture import PublicationTree, publish, request


def store(pages=16, **kwargs):
    spec = ReplaySSMConvReplayTensorSpec(2, 8, 2, head_dim=2, beta_dtype=torch.float32)
    arena = ReplaySSMConvReplayHotArena(
        frame_capacity=pages + 16 * state_hot_frame_count(spec),
        spec=spec,
        device="cpu",
        protected_state_slots=16,
    )
    # Parent-page preservation includes unused tails; make their bytes defined.
    arena.backing.zero_()
    windows = ReplaySSMConvReplayConvWindowPool(
        capacity=16,
        layers=spec.layers,
        conv_dim=spec.conv_dim,
        conv_window=spec.conv_window,
        dtype=spec.conv_dtype,
        device="cpu",
    )
    pool = ReplaySSMConvReplayPhysicalFactorPool(
        page_capacity=pages,
        spec=spec,
        device="cpu",
        hot_arena=arena,
        conv_window_pool=windows,
    )
    runtime = SimpleNamespace(
        shared_factor_pool=pool,
        hot_arena=arena,
        _get_state_transition=lambda: SimpleNamespace(entries={}, desired={}),
    )
    with patch.object(
        FullFactorCache, "__init__", side_effect=AssertionError("old allocator")
    ):
        return PagedFullFactorCache(runtime, **kwargs)


def fill_span(cache, span, value):
    for i, raw_slot in enumerate(span):
        gate_slot = span.gate_slot(i)
        cache.raw[raw_slot // 16, :, :, raw_slot % 16].fill_(value)
        cache.g[gate_slot // 16, :, :, gate_slot % 16].fill_(value + 1)
        cache.beta[gate_slot // 16, :, :, gate_slot % 16].fill_(value + 2)


class PagedPolicyTests(unittest.TestCase):
    def test_terminal_cleanup_cancels_pending_but_restore_release_does_not(self):
        cache = store()
        parent, tree = self.cold(cache, 19)
        req, child = self.child(cache, parent, 17, 4)
        cache.release(req.rid)
        self.assertIs(cache.pending[req.rid], child)
        cache.finish(req.rid)
        cache.finish(req.rid)
        self.assertNotIn(req.rid, cache.pending)
        self.assertNotIn(child.group, cache.records)
        self.assertTrue(cache.valid(parent.binding, 19))
        cache.finish("root")
        self.assertTrue(cache.valid(parent.binding, 19))
        cache.clear()
        self.assertEqual(len(cache.free), cache.capacity)

    def cold(self, cache, length, rid="root", origin=None, tree=None):
        req = request(rid, length, origin=origin)
        tree = tree or PublicationTree()
        cache.prepare([req])
        rec = cache.pending[rid]
        fill_span(cache, rec.slots, 5)
        publish(cache, tree, req)
        return rec, tree

    def child(self, cache, parent, prefix, extend, rid="child"):
        self.assertTrue(cache.acquire(rid, parent.group, prefix))
        req = request(rid, extend, prefix=prefix)
        cache.prepare([req])
        return req, cache.pending[rid]

    def test_first_cold_publication_aliases_quota_and_ready_order_without_desired(self):
        cache, tree = store(), PublicationTree()
        self.assertIs(cache.raw, cache.pool.conv_inputs)
        self.assertIs(cache.g, cache.pool.factor_g)
        self.assertIs(cache.beta, cache.pool.factor_beta)
        self.assertEqual(cache.raw.shape[0], 32)
        self.assertEqual(cache.capacity, 256)
        self.assertFalse(hasattr(cache, "refs"))
        self.assertFalse(hasattr(cache, "coverage_index"))
        self.assertEqual(
            cache.raw.untyped_storage().data_ptr(),
            cache.runtime.hot_arena.state_temporal.untyped_storage().data_ptr(),
        )
        req = request("first", 19)
        cache.prepare([req])
        record = cache.pending[req.rid]
        self.assertFalse(record.valid)
        self.assertEqual(record.ref.lifecycle, Lifecycle.CAPTURED)
        self.assertIsNone(record.ref.source_window)
        original = tree.track_convreplay_logical_binding

        def track(metadata, binding):
            self.assertEqual(cache.pool._lifecycle(record.ref), Lifecycle.READY)
            self.assertFalse(record.valid)
            original(metadata, binding)

        tree.track_convreplay_logical_binding = track
        publish(cache, tree, req)
        self.assertTrue(cache.valid(record.binding, 19))
        self.assertEqual(cache.pool._conv_windows.report().borrowers, 0)
        self.assertEqual(cache.report()["used_tokens"], 32)
        self.assertEqual(cache.report()["unused_tail_tokens"], 13)
        self.assertEqual(len(cache.free), 224)
        self.assertEqual(record.ref.source.namespace, record.group)
        self.assertEqual(record.ref.source.token_length, 0)
        self.assertEqual(record.ref.stop.token_length, 19)
        for slot in range(16):
            self.assertTrue(cache.runtime.hot_arena.reserve_state(slot))
        cache.clear()
        self.assertFalse(tree.bindings)
        self.assertEqual(len(cache.free), cache.capacity)
        self.assertEqual(cache.runtime.hot_arena.report().reserved_state_slots, 16)

    def test_full_prefix_shares_and_partial_tail_is_copied_before_suffix_capture(self):
        cache = store()
        parent, tree = self.cold(cache, 29)
        original_raw = cache.raw.clone()
        req, child = self.child(cache, parent, 19, 14)
        self.assertEqual(child.ref.pages[0], parent.ref.pages[0])
        self.assertNotEqual(child.ref.pages[1], parent.ref.pages[1])
        self.assertEqual(cache.pool.memory_report().factor_pages, 4)
        for i in range(19):
            slot, gate = child.slots[i], child.slots.gate_slot(i)
            self.assertTrue(bool((cache.raw[slot // 16, :, :, slot % 16] == 5).all()))
            self.assertTrue(bool((cache.g[gate // 16, :, :, gate % 16] == 6).all()))
            self.assertTrue(bool((cache.beta[gate // 16, :, :, gate % 16] == 7).all()))
        self.assertEqual(cache.slots[:14].tolist(), list(child.slots[19:]))
        self.assertEqual(
            cache.gate_slots[:14].tolist(),
            [child.slots.gate_slot(i) for i in range(19, 33)],
        )
        self.assertNotEqual(cache.slots[:14].tolist(), cache.gate_slots[:14].tolist())
        fill_span(cache, child.slots[19:], 9)
        for page in parent.ref.pages:
            slot = cache.pool.page_slot(page)
            torch.testing.assert_close(
                cache.raw[slot], original_raw[slot], rtol=0, atol=0
            )
        publish(cache, tree, req)
        cache.release(req.rid)
        cache.invalidate(parent.binding)
        self.assertTrue(cache.valid(child.binding, 33))
        self.assertEqual(cache.report()["used_tokens"], 48)
        self.assertEqual(cache.report()["unused_tail_tokens"], 15)
        cache.clear()
        self.assertEqual(cache.pool.memory_report().factor_pages, 0)

    def test_invalid_shared_record_defers_retirement_until_other_reader_drains(self):
        cache = store()
        parent, tree = self.cold(cache, 32)
        req, child = self.child(cache, parent, 32, 1)
        publish(cache, tree, req)
        cache.release(req.rid)
        self.assertTrue(cache.acquire("reader", child.group, 33))
        self.assertTrue(cache.acquire("reader", child.group, 33))
        self.assertEqual(child.readers, 1)
        cache.invalidate(parent.binding)
        self.assertFalse(parent.valid)
        self.assertNotIn((parent.group, parent.generation), tree.bindings)
        self.assertIn(parent.group, cache._deferred)
        self.assertFalse(cache.acquire("new-reader", parent.group, 32))
        cache.invalidate(child.binding)
        self.assertEqual(cache.pool.memory_report().factor_pages, 3)
        cache.release("reader")
        cache.release("reader")
        self.assertFalse(cache.records)
        self.assertFalse(cache._deferred)
        self.assertEqual(cache.pool.memory_report().reader_refs, 0)
        self.assertEqual(len(cache.free), cache.capacity)

    def test_continuation_replacement_and_double_lease_pin(self):
        for release_before_publish in (False, True):
            with self.subTest(release_before_publish=release_before_publish):
                cache = store()
                parent, tree = self.cold(cache, 19, rid="chunk", origin=list(range(41)))
                self.assertEqual(parent.readers, 1)
                self.assertTrue(cache.acquire("chunk", parent.group, 19))
                self.assertEqual(parent.readers, 2)
                cache.invalidate(parent.binding)
                req = request("chunk", 22, prefix=19, origin=list(range(41)))
                cache.prepare([req])
                child = cache.pending[req.rid]
                if release_before_publish:
                    cache.release(req.rid)
                publish(cache, tree, req)
                cache.release(req.rid)
                self.assertNotIn(parent.group, cache.records)
                self.assertFalse(cache.continuations)
                self.assertEqual(child.readers, 0)
                self.assertTrue(child.valid)
                self.assertEqual(cache.pool.memory_report().reader_refs, 0)
                cache.clear()

    def test_lru_reclaims_rounded_pages_and_cow_tail_budget(self):
        cache = store(pages=2)
        old, tree = self.cold(cache, 17)
        req = request("replacement", 1)
        cache.prepare([req])
        self.assertFalse(old.valid)
        self.assertEqual(cache.stats["reclaim_freed_tokens"], 32)
        publish(cache, tree, req)
        root = cache.records[next(iter(cache.records))]
        # A 15-token suffix needs one COW page even though the parent tail has
        # enough unused positions: its immutable captured page cannot be reused.
        req, _child = self.child(cache, root, 1, 15)
        self.assertEqual(len(cache.free), 0)
        publish(cache, tree, req)
        cache.release(req.rid)
        cache.clear()

        cache = store(pages=1)
        root, _ = self.cold(cache, 1)
        self.assertTrue(cache.acquire("blocked", root.group, 1))
        cache.prepare([request("blocked", 1, prefix=1)])
        self.assertNotIn("blocked", cache.pending)
        self.assertEqual(cache.stats["skipped_capacity"], 1)
        self.assertTrue(bool((cache.slots == -1).all()))
        self.assertTrue(bool((cache.gate_slots == -1).all()))
        cache.release("blocked")
        cache.clear()

    def test_unbacked_prefix_disabled_rows_overflow_and_stable_mappings(self):
        cache = store()
        root, _ = self.cold(cache, 32)
        pointers = cache.slots.data_ptr(), cache.gate_slots.data_ptr()
        cache.prepare(
            [
                request("unbacked", 2, prefix=16),
                request("disabled", 3, disabled=True),
                request("cold", 5),
            ]
        )
        child = cache.pending["cold"]
        self.assertEqual(cache.stats["skipped_unbacked_prefix"], 1)
        self.assertEqual(cache.slots[:5].tolist(), [-1] * 5)
        self.assertEqual(cache.slots[5:10].tolist(), list(child.slots))
        self.assertTrue(bool((cache.slots[10:] == -1).all()))
        self.assertEqual(cache.slots.dtype, torch.int64)
        self.assertEqual(cache.gate_slots.dtype, torch.int64)
        before = cache.pool.memory_report()
        with self.assertRaises(RuntimeError):
            cache.prepare([request("overflow", 8193)])
        self.assertEqual(cache.pool.memory_report(), before)
        self.assertEqual(
            (cache.slots.data_ptr(), cache.gate_slots.data_ptr()), pointers
        )
        with self.assertRaises(RuntimeError):
            cache.clear()
        publish(cache, PublicationTree(), request("cold", 5))
        cache.clear()
        self.assertFalse(root.valid)

    def test_publication_failure_keeps_captured_pending_unadvertised(self):
        cache, req = store(), request("bad", 3)
        cache.prepare([req])
        record = cache.pending[req.rid]
        with self.assertRaises(RuntimeError):
            cache.publish(PublicationTree(), req, [99] * 3)
        tree = PublicationTree()
        tree.match_prefix = lambda _: SimpleNamespace(convreplay_restore_accepted=False)
        with self.assertRaises(RuntimeError):
            cache.publish(tree, req, req.origin_input_ids)
        self.assertFalse(record.valid)
        self.assertEqual(cache.pool._lifecycle(record.ref), Lifecycle.CAPTURED)
        self.assertIs(cache.pending[req.rid], record)
        publish(cache, PublicationTree(), req)
        cache.clear()

    def test_runtime_reset_before_flush_preserves_pending_and_reader_factor_frames(
        self,
    ):
        cache, req = store(pages=3), request("pending", 17)
        arena = cache.runtime.hot_arena
        for slot in range(16):
            self.assertTrue(arena.reserve_state(slot))
        cache.prepare([req])
        record = cache.pending[req.rid]
        with self.assertRaises(RuntimeError):
            cache.clear()
        self.assertEqual(len(cache.free), 16)
        self.assertEqual(arena.report().reserved_state_slots, 16)
        self.assertTrue(all(cache.pool.page_slot(p) >= 16 for p in record.ref.pages))
        publish(cache, PublicationTree(), req)
        cache.acquire("reader", record.group, 17)
        # Mirror launch_full_factor.clear: runtime reset releases State frames
        # first. Factor owners and reader pins must remain intact.
        arena.clear_states()
        self.assertEqual(arena.report().reserved_hot_frames, 2)
        with self.assertRaises(RuntimeError):
            cache.clear()
        cache.invalidate(record.binding)
        self.assertEqual(cache.pool.memory_report().factor_pages, 2)
        cache.release("reader")
        cache.clear()
        self.assertEqual(len(cache.free), 48)
        self.assertEqual(arena.report().reserved_hot_frames, 0)
        for slot in range(16):
            self.assertTrue(arena.reserve_state(slot))
        cache.clear()
        self.assertEqual(arena.report().reserved_state_slots, 16)

    def test_flush_rejects_external_shared_page_reader_without_partial_retirement(self):
        cache = store()
        record, tree = self.cold(cache, 17)
        cache.pool.acquire(record.ref)
        before = cache.pool.memory_report()
        with self.assertRaises(RuntimeError):
            cache.clear()
        self.assertTrue(record.valid)
        self.assertTrue(tree.bindings)
        self.assertEqual(cache.pool.memory_report(), before)
        cache.pool.release_reader(record.ref)
        cache.clear()
        self.assertFalse(cache.records)

    def test_continuation_mismatch_does_not_reserve_pages(self):
        cache = store()
        parent, _ = self.cold(cache, 19, rid="chunk", origin=list(range(40)))
        before = cache.pool.memory_report()
        with self.assertRaises(RuntimeError):
            cache.prepare([request("chunk", 2, prefix=18, origin=list(range(40)))])
        self.assertEqual(cache.pool.memory_report(), before)
        self.assertFalse(cache.pending)
        cache.release("chunk")
        cache.clear()
        self.assertFalse(parent.valid)

    def test_direct_span_preserves_offset_and_long_segment_without_gather(self):
        cache = store(pages=600)
        _first, tree = self.cold(cache, 8192, rid="long", origin=list(range(9000)))
        req = request("long", 808, prefix=8192, origin=list(range(9000)))
        cache.prepare([req])
        record = publish(cache, tree, req)
        cache.release(req.rid)
        span = record.slots[31:][2:8990]
        self.assertIsInstance(span, PagedTokenSpan)
        self.assertEqual(span.offset, 33)
        self.assertEqual(len(span), 8967)
        cache.direct_library = SimpleNamespace(
            restore_span=Mock(return_value=("state", "conv"))
        )
        self.assertEqual(cache.recover("source", "window", span), ("state", "conv"))
        cache.direct_library.restore_span.assert_called_once_with(
            "source", "window", record.ref, 33, 8967
        )
        cache.clear()

    def test_inherited_restore_uses_ready_state_source_and_promotion_slices(self):
        cache = store()
        record, _ = self.cold(cache, 63)
        cache.acquire("restore", record.group, 63)
        transition = SimpleNamespace(
            entries={
                ("state", 17): SimpleNamespace(
                    phase="ready",
                    identity=_token_prefix_identity(record.tokens[:17]),
                    ref="state-ref",
                )
            },
            desired={("promote", 35): _token_prefix_identity(record.tokens[:35])},
        )
        state_pool = SimpleNamespace(
            transfer_graph=SimpleNamespace(copy=Mock()),
            acquire=Mock(),
            release_reader=Mock(),
        )
        runtime = cache.runtime
        runtime.materialized_state_pool = state_pool
        runtime._get_state_transition = lambda: transition
        runtime._states = {("state", 17): ("temporal17", "conv17")}
        runtime._wait_state_ready = Mock()
        runtime._restore_slots = lambda _: None
        runtime.model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                mamba_pool=SimpleNamespace(
                    mamba_cache=SimpleNamespace(temporal="dst", conv=["dstconv"])
                )
            )
        )
        cache.direct_library = SimpleNamespace(
            restore_span=Mock(
                side_effect=[("temporal35", "conv35"), ("temporal63", "conv63")]
            )
        )
        cache._promote = Mock()
        batch = SimpleNamespace(
            rids=["restore"],
            convreplay_restore_endpoints=[63],
            convreplay_restore_groups=[record.group],
        )
        self.assertIs(PagedFullFactorCache.restore, FullFactorCache.restore)
        self.assertIs(PagedFullFactorCache._promote, FullFactorCache._promote)
        with ExitStack() as readers:
            cache.restore(batch, readers)
        calls = cache.direct_library.restore_span.call_args_list
        self.assertEqual(calls[0].args, ("temporal17", "conv17", record.ref, 17, 18))
        self.assertEqual(calls[1].args, ("temporal35", "conv35", record.ref, 35, 28))
        self.assertEqual(cache.stats["replay_tokens"], 46)
        state_pool.acquire.assert_called_once_with("state-ref")
        state_pool.release_reader.assert_called_once_with("state-ref")
        cache._promote.assert_called_once_with(
            ("promote", 35),
            transition.desired[("promote", 35)],
            "restore",
            "temporal35",
            "conv35",
        )
        cache.release("restore")
        cache.clear()

    def test_legacy_gather_uses_gate_addresses_and_advances_source_window(self):
        cache = store(pages=40, restore_mode="legacy")
        record, _ = self.cold(cache, 600)
        observed = []

        def restore(*, source_state, payload):
            observed.append((source_state, payload))
            return f"s{len(observed)}", f"w{len(observed)}"

        cache.runtime._restore_library = lambda pool: SimpleNamespace(restore=restore)
        cache.recover("initial", "window", record.slots[17:])
        self.assertEqual([p.token_length for _, p in observed], [256, 256, 71])
        self.assertEqual([p.base_conv for _, p in observed], ["window", "w1", "w2"])
        self.assertEqual([s for s, _ in observed], ["initial", "s1", "s2"])
        for _, payload in observed:
            self.assertEqual(payload.conv_inputs.shape[:2], (2, 8))
            self.assertTrue(bool((payload.conv_inputs == 5).all()))
            self.assertTrue(bool((payload.factor_g == 6).all()))
            self.assertTrue(bool((payload.factor_beta == 7).all()))
        cache.clear()

    def test_capture_calls_shared_pool_with_both_mapping_tensors(self):
        cache = store()
        capture = Mock()
        name = "sglang.kernels.ops.mamba.convreplay_paged_capture"
        with patch.dict(
            sys.modules, {name: SimpleNamespace(capture_paged_layer=capture)}
        ):
            raw = torch.zeros(3, 8)
            args = (raw, "a", "b", "al", "dt", 1)
            cache.capture_layer(*args)
            capture.assert_called_once_with(
                cache.pool, *args, cache.slots, cache.gate_slots
            )
            with self.assertRaises(RuntimeError):
                cache.capture_layer(torch.zeros(8193, 8), *args[1:])
        self.assertEqual(capture.call_count, 1)

    def test_warm_interface_fixed_8192_and_install_guard(self):
        cache = store()
        cache.runtime.install_weights_complete = False
        cache.warm_direct()
        self.assertIsNone(cache.direct_library)
        cache.runtime.install_weights_complete = True
        cache.runtime._grouped_install_weights = lambda: ("weights", "bias")
        library = SimpleNamespace(warm=Mock(), graphs={})
        constructor = Mock(return_value=library)
        name = "sglang.srt.model_executor.gdn_convreplay_paged_restore"
        with (
            patch.dict(
                sys.modules,
                {name: SimpleNamespace(PagedConvReplayRestoreLibrary=constructor)},
            ),
            patch.object(torch.cuda, "memory_allocated", side_effect=[100, 140]),
        ):
            cache.warm_direct()
            cache.warm_direct()
        constructor.assert_called_once_with(
            cache.pool, "weights", "bias", max_tokens=8192
        )
        library.warm.assert_called_once_with(8192)
        self.assertEqual(cache.stats["direct_graph_torch_bytes"], 40)

    def test_rejects_cold_or_mismatched_quota(self):
        with self.assertRaises(ValueError):
            store(eviction_policy="cold")
        with self.assertRaises(ValueError):
            store(capacity=16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
