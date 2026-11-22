"""Full Factor policy backed by the runtime's typed, shared paged pool."""

import time
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager, nullcontext

import torch
from sglang.srt.mem_cache.full_factor.full_factor_cache import KEY, FullFactorCache, Record
from sglang.srt.mem_cache.base_prefix_cache import (
    ConvReplayLogicalSpanBinding,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayGatheredPayload,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import ConvReplayCapacityError
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType


class PagedTokenSpan(Sequence):
    """Raw token addresses whose slices retain a Factor ref and logical offset."""

    def __init__(self, pool, ref, offset=0, length=None):
        self.pool, self.ref, self.offset = pool, ref, offset
        self.length = ref.token_length - offset if length is None else length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.length)
            if step != 1:
                raise ValueError("Paged Factor slices must be contiguous")
            return type(self)(
                self.pool, self.ref, self.offset + start, max(0, stop - start)
            )
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        position = self.offset + index
        return self.pool.page_slot(self.ref.pages[position // 16]) * 16 + position % 16

    def gate_slot(self, index):
        position = self.offset + index
        return self.pool.gate_slot(self.ref.pages[position // 16]) * 16 + position % 16

    def append_addresses(self, raw_slots, gate_slots):
        """Append both maps for a live capture span in one synchronous call.

        Capture preparation owns the ref throughout this call. Resolve each
        page once per address space, preserving partial first/last pages and
        distinct shared-arena raw versus gate locations. General iteration
        and scalar access keep their existing per-access validation behavior.
        """
        position = self.offset
        end = position + self.length
        while position < end:
            page_index, offset = divmod(position, 16)
            width = min(16 - offset, end - position)
            page = self.ref.pages[page_index]
            raw = self.pool.page_slot(page) * 16 + offset
            gate = self.pool.gate_slot(page) * 16 + offset
            raw_slots.extend(range(raw, raw + width))
            gate_slots.extend(range(gate, gate + width))
            position += width


class _FreeTokens(Sequence):
    """Compatibility count, not a second allocator or a physical address list."""

    def __init__(self, pool):
        self.pool = pool

    def __len__(self):
        return self.pool.available_pages * 16

    def __getitem__(self, index):
        return range(len(self))[index]


class PagedFullFactorCache(FullFactorCache):
    use_native_prefix_invariants = False

    def __init__(
        self,
        runtime,
        capacity=None,
        max_batch_tokens=8192,
        restore_mode="direct",
        reuse_batch_restore=False,
        eviction_policy="lru",
        max_restore_tokens=8192,
    ):
        if eviction_policy != "lru":
            raise ValueError("Paged Full Factor supports only LRU eviction")
        if restore_mode not in ("legacy", "direct"):
            raise ValueError("Full Factor restore mode must be legacy or direct")
        if not 0 < max_batch_tokens <= 8192 or not 0 < max_restore_tokens <= 8192:
            raise ValueError("Paged Full Factor metadata capacities must be in 1..8192")
        self.runtime = runtime
        self.pool = runtime.shared_factor_pool
        self.shared_storage = (
            runtime.shared_storage
            if getattr(runtime, "_full_factor_shared_budget", 0) > 0
            else None
        )
        self.spec = self.pool.spec
        self.capacity = self.pool.page_capacity * 16
        if capacity is not None and capacity != self.capacity:
            raise ValueError("Full Factor capacity must match the runtime page quota")
        if self.pool._hot_arena is not runtime.hot_arena:
            raise ValueError("Paged Full Factor must share the runtime HotArena")
        self.raw = self.pool.conv_inputs
        self.g, self.beta = self.pool.factor_g, self.pool.factor_beta
        self.slots = torch.full((8192,), -1, device=self.pool.device, dtype=torch.int64)
        self.gate_slots = torch.full_like(self.slots, -1)
        self.raw_token_slots, self.gate_token_slots = self.slots, self.gate_slots
        spec = self.spec
        self.zero_state = torch.zeros(
            (spec.layers, spec.heads_v, spec.head_dim, spec.head_dim),
            device=self.pool.device,
            dtype=torch.float32,
        )
        self.zero_conv = torch.zeros(
            (spec.layers, spec.conv_dim, spec.conv_window),
            device=self.pool.device,
            dtype=spec.conv_dtype,
        )
        self.free = _FreeTokens(self.pool)
        self.records, self.pending = OrderedDict(), {}
        self.leases, self.continuations = {}, {}
        self._deferred = {}
        self.serial = 0
        self.eviction_policy, self.restore_mode = eviction_policy, restore_mode
        self.max_restore_tokens = 8192
        self.reuse_batch_restore = reuse_batch_restore
        self.trace_restore = self.direct_library = None
        self.stats = dict.fromkeys(
            (
                "captured_tokens",
                "restored_requests",
                "replay_tokens",
                "promotions",
                "restore_groups",
                "reused_restore_requests",
                "peak_tokens",
                "published",
                "evicted",
                "skipped_unbacked_prefix",
                "skipped_capacity",
                "prepare_ms",
                "restore_ms",
                "publish_ms",
                "direct_warm_ms",
                "direct_graph_torch_bytes",
                "reclaim_calls",
                "reclaim_scopes",
                "reclaim_inspected",
                "reclaim_fallbacks",
                "reclaim_freed_tokens",
                "reclaim_zero_yield",
                "reclaim_ms",
                "shared_state_reclaim_calls",
                "shared_state_reclaim_success",
                "shared_state_reclaim_freed_pages",
                "value_state_yields",
            ),
            0,
        )
        if self.shared_storage is not None:
            runtime._full_factor_space_reclaimer = self.reclaim_for_state

    def acquire(self, rid, group, endpoint):
        if rid in self.leases:
            return True
        record = self.records.get(group)
        if not record or not record.valid or not 0 < endpoint <= len(record.slots):
            return False
        self.pool.acquire(record.ref)
        record.readers += 1
        self.records.move_to_end(group)
        self.leases[rid] = record
        return True

    def _drop(self, record):
        if record.group not in self.records or record.readers:
            return
        # A different record can pin the same prefix pages. Pool retirement
        # forbids that too, so retry these records after any reader release.
        if self.pool.has_readers(record.ref):
            self._deferred[record.group] = record
            return
        self.pool.retire(record.ref)
        self.records.pop(record.group)
        self._deferred.pop(record.group, None)

    def _drain(self):
        for record in tuple(self._deferred.values()):
            self._drop(record)

    def _release_record(self, record):
        self.pool.release_reader(record.ref)
        record.readers -= 1
        if not record.valid and not record.readers:
            self._drop(record)

    def release(self, rid):
        for owners in (self.leases, self.continuations):
            record = owners.pop(rid, None)
            if record is not None:
                self._release_record(record)
        self._drain()

    def finish(self, rid):
        """Cancel unpublished capture after completion, abortion or retraction."""
        pending = self.pending.pop(rid, None)
        self.release(rid)
        if pending is not None:
            if pending.valid:
                raise RuntimeError("Published Full Factor remained pending")
            self._drop(pending)
        self._drain()

    def invalidate(self, binding):
        super().invalidate(binding)

    def reclaim_record(self, record, required_pages):
        self.invalidate(record.binding)

    def select_reclaim_record(self, required_pages):
        return next((r for r in self.records.values()
                     if r.valid and not r.readers and r.binding), None)

    def select_reclaim_records(self, required_pages):
        victim = self.select_reclaim_record(required_pages)
        return ((victim, required_pages),) if victim is not None else ()

    def record_reserved(self, record):
        """Notify policy indexes after the physical ownership has changed."""

    def reclaim_scope(self):
        """Policy context for one allocation's capacity-shortage loop."""
        return nullcontext()

    @contextmanager
    def state_reclaim_scope(self):
        """Isolate State observations for policies without their own scope."""
        with ExitStack() as scope:
            adapter = getattr(self, "value_adapter", None)
            if getattr(adapter, "_reclaim_reuse", None) is not None:
                scope.enter_context(adapter.reclaim_reuse_scope())
                scope.enter_context(adapter.record_reuse_scope())
            scope.enter_context(self.reclaim_scope())
            yield

    def _available_capture_pages(self):
        if self.shared_storage is not None:
            return self.shared_storage.factor_available_pages()
        return self.pool.available_pages

    def reclaim_for_state(self):
        """Try the existing policy until one addressable State slot is free.

        Page yield alone does not guarantee an aligned State group. Ownership
        withdrawals can make progress without freeing pages, but a no-op or
        pinned reader must not cause an unbounded retry or forced retirement.
        """
        storage = self.shared_storage
        if storage is None:
            return False
        self.stats["shared_state_reclaim_calls"] += 1
        if self.runtime.materialized_state_pool.available_size() == 0:
            return False
        before_drain = len(self.free)
        self._drain()
        self.stats["shared_state_reclaim_freed_pages"] += (
            len(self.free) - before_drain
        ) // 16
        if storage.state_available_slots() > 0:
            self.stats["shared_state_reclaim_success"] += 1
            return True
        required_pages = storage.arena.state_frames
        attempts = self.pool.page_capacity + len(self.records)
        with self.state_reclaim_scope():
            self.stats["reclaim_scopes"] += 1
            for _ in range(attempts):
                selection_started = time.perf_counter()
                log_shared_lru = getattr(
                    self.runtime, "_log_shared_lru_reclaim_shadow", None)
                if callable(log_shared_lru):
                    log_shared_lru(self, required_pages)
                selected = self.select_reclaim_records(required_pages)
                if self._value_state_yields(selected):
                    self.stats["reclaim_ms"] += (
                        time.perf_counter() - selection_started) * 1000
                    if storage.state_available_slots() > 0:
                        self.stats["shared_state_reclaim_success"] += 1
                        return True
                    continue
                if not selected:
                    self.stats["reclaim_ms"] += (
                        time.perf_counter() - selection_started) * 1000
                    break
                completed = []
                for index, (victim, action_required) in enumerate(selected):
                    reclaim_started = selection_started if index == 0 else time.perf_counter()
                    self.stats["reclaim_calls"] += 1
                    before = len(self.free)
                    ownership = (victim.valid, victim.generation, victim.ref)
                    self.reclaim_record(victim, action_required)
                    freed = len(self.free) - before
                    self.stats["reclaim_freed_tokens"] += freed
                    self.stats["shared_state_reclaim_freed_pages"] += freed // 16
                    self.stats["reclaim_zero_yield"] += int(freed == 0)
                    self.stats["reclaim_ms"] += (
                        time.perf_counter() - reclaim_started
                    ) * 1000
                    completed.append((victim, freed, ownership))
                victim, freed, ownership = completed[-1]
                if storage.state_available_slots() > 0:
                    self.stats["shared_state_reclaim_success"] += 1
                    return True
                if freed <= 0 and ownership == (
                    victim.valid, victim.generation, victim.ref
                ):
                    break
        return False

    def _value_state_yields(self, selected):
        """Shared-pool value eviction hook; the tree cache retires a cheaper State."""
        return False

    def _reclaim_for_pages(self, new_pages):
        if self._available_capture_pages() >= new_pages:
            return
        with self.reclaim_scope():
            self.stats["reclaim_scopes"] += 1
            while self._available_capture_pages() < new_pages:
                selection_started = time.perf_counter()
                selected = self.select_reclaim_records(
                    new_pages - self._available_capture_pages())
                if self._value_state_yields(selected):
                    self.stats["reclaim_ms"] += (
                        time.perf_counter() - selection_started) * 1000
                    continue
                if not selected:
                    self.stats["reclaim_ms"] += (
                        time.perf_counter() - selection_started) * 1000
                    break
                for index, (victim, action_required) in enumerate(selected):
                    reclaim_started = selection_started if index == 0 else time.perf_counter()
                    self.stats["reclaim_calls"] += 1
                    before = len(self.free)
                    self.reclaim_record(victim, action_required)
                    freed = len(self.free) - before
                    self.stats["reclaim_freed_tokens"] += freed
                    self.stats["reclaim_zero_yield"] += int(freed == 0)
                    self.stats["reclaim_ms"] += (
                        time.perf_counter() - reclaim_started
                    ) * 1000

    def prepare(self, requests):
        needed = sum(req.extend_range.length for req in requests)
        if needed > self.slots.numel():
            raise RuntimeError(
                f"Full Factor graph metadata capacity exceeded: {needed} > 8192"
            )
        started = time.perf_counter()
        mapping, gates = [], []
        self._drain()
        for req in requests:
            custom = req.sampling_params.custom_params or {}
            prefix, extend = len(req.prefix_indices), req.extend_range.length
            if custom.get("convreplay_disable_online_observation") or extend == 0:
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            parent = self.leases.get(req.rid)
            continuation = self.continuations.get(req.rid)
            if continuation is not None and prefix:
                if len(continuation.slots) != prefix or continuation.tokens != tuple(
                    req.origin_input_ids[:prefix]
                ):
                    raise RuntimeError("Full Factor chunk continuation prefix mismatch")
                parent = continuation
            if prefix and parent is None:
                self.stats["skipped_unbacked_prefix"] += 1
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            input_ids = req.origin_input_ids
            native_input = (self.use_native_prefix_invariants
                            and type(input_ids) is array and input_ids.typecode == "q")
            tokens = tuple(input_ids[: prefix + extend])
            if parent and (
                prefix > len(parent.slots) or parent.tokens[:prefix] != tokens[:prefix]
            ):
                raise RuntimeError("Full Factor prefix content mismatch")
            new_pages = (prefix + extend + 15) // 16 - prefix // 16
            self._reclaim_for_pages(new_pages)
            if self._available_capture_pages() < new_pages:
                self.stats["skipped_capacity"] += 1
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            self.serial += 1
            group = f"fullfactor-{req.rid}-{self.serial}"
            descriptor = ReplaySSMConvReplayFactorDescriptor(
                ReplaySSMLogicalNodeId(group, _token_prefix_identity(()), 0),
                ReplaySSMLogicalNodeId(
                    group, _token_prefix_identity(tokens), len(tokens)
                ),
            )
            try:
                ref = self.pool.reserve_prefix(
                    descriptor,
                    parent=parent.ref if parent and prefix else None,
                    prefix_tokens=prefix,
                )
            except ConvReplayCapacityError:
                if self.shared_storage is None:
                    raise
                self.stats["skipped_capacity"] += 1
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            span = PagedTokenSpan(self.pool, ref)
            record = Record(group, tokens, span, self.serial)
            if (self.use_native_prefix_invariants and native_input
                    and prefix_identity_mode() == "sglang_uint32"):
                # Reuse the successful full-prefix hash range check without another scan.
                record._validated_tokens = tokens
            record.ref = ref
            record.last_used = self.serial
            self.records[group], self.pending[req.rid] = record, record
            self.record_reserved(record)
            fresh = span[prefix:]
            fresh.append_addresses(mapping, gates)
            custom["convreplay_kv_keep_end"] = len(tokens)
            req.sampling_params.custom_params = custom
            self.stats["captured_tokens"] += extend
        self.slots.fill_(-1)
        self.gate_slots.fill_(-1)
        if mapping:
            self.slots[: len(mapping)].copy_(torch.tensor(mapping, dtype=torch.int64))
            self.gate_slots[: len(gates)].copy_(torch.tensor(gates, dtype=torch.int64))
        self.stats["peak_tokens"] = max(
            self.stats["peak_tokens"], self.capacity - len(self.free)
        )
        self.stats["prepare_ms"] += (time.perf_counter() - started) * 1000

    def capture_layer(self, raw, a, b, al, dt, layer):
        if raw.shape[0] > self.slots.numel():
            raise RuntimeError("Full Factor padded capture exceeds metadata capacity")
        from sglang.kernels.ops.mamba.convreplay_paged_capture import (
            capture_paged_layer,
        )

        return capture_paged_layer(
            self.pool,
            raw,
            a,
            b,
            al,
            dt,
            layer,
            self.slots,
            self.gate_slots,
        )

    def publish(self, tree, req, tokens):
        started = time.perf_counter()
        record = self.pending.get(req.rid)
        if record is None:
            return
        stop = len(record.tokens)
        if tuple(tokens[:stop]) != record.tokens:
            raise RuntimeError("Full Factor publication content mismatch")
        match = tree.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", record.tokens), req.extra_key),
                convreplay_restore_endpoint=stop,
            )
        )
        if not match.convreplay_restore_accepted:
            raise RuntimeError("Full Factor publication lacks Full-KV")
        # Called after batch capture on the same stream. READY precedes any
        # tree binding becoming visible to policy readers.
        record.ref = self.pool.mark_ready(record.ref)
        record.slots.ref = record.ref
        binding = ConvReplayLogicalSpanBinding(
            record.group, 0, stop, record.generation, 0
        )
        record.tree, record.binding = tree, binding
        record._extra_key = req.extra_key
        node = tree.tree_core.node_by_id(match.last_device_node)
        while node is not tree.tree_core.root_node:
            metadata = node.component_data[ComponentType.MAMBA].metadata
            metadata[KEY] = binding
            tree.track_convreplay_logical_binding(metadata, binding)
            node = node.parent
        record.valid = True
        self.pending.pop(req.rid)
        previous = self.continuations.pop(req.rid, None)
        if previous is not None:
            self._release_record(previous)
        if stop < len(req.origin_input_ids):
            self.pool.acquire(record.ref)
            record.readers += 1
            self.continuations[req.rid] = record
        self._drain()
        self.stats["published"] += 1
        self.stats["publish_ms"] += (time.perf_counter() - started) * 1000

    def warm_direct(self):
        if self.restore_mode != "direct" or self.direct_library is not None:
            return
        if not self.runtime.install_weights_complete:
            return
        started = time.perf_counter()
        before = torch.cuda.memory_allocated(self.raw.device)
        if getattr(self.runtime, "is_kda", False):
            from .kimi_backend import KimiPagedRestoreLibrary

            self.direct_library = KimiPagedRestoreLibrary(self.pool, self.runtime.kimi_backend)
        else:
            from sglang.srt.model_executor.gdn_convreplay_paged_restore import (
                PagedConvReplayRestoreLibrary,
            )
            weights, bias = self.runtime._grouped_install_weights()
            self.direct_library = PagedConvReplayRestoreLibrary(
                self.pool, weights, bias, max_tokens=8192,
            )
        self.direct_library.warm(8192)
        self.stats["direct_warm_ms"] = (time.perf_counter() - started) * 1000
        self.stats["direct_graph_torch_bytes"] = (
            torch.cuda.memory_allocated(self.raw.device) - before
        )

    def recover(self, temporal, conv, token_slots):
        if (
            not isinstance(token_slots, PagedTokenSpan)
            or token_slots.pool is not self.pool
        ):
            raise TypeError("Paged recovery requires a span from this pool")
        if not len(token_slots):
            return temporal, conv
        if self.restore_mode == "direct":
            if self.direct_library is None:
                raise RuntimeError(
                    "Direct restore graphs must be warmed before serving"
                )
            return self.direct_library.restore_span(
                temporal,
                conv,
                token_slots.ref,
                token_slots.offset,
                len(token_slots),
            )
        # Keep the old legacy restore's 256-token arithmetic and source slicing
        # while gathering from existing pages rather than a second token pool.
        library = self.runtime._restore_library(self.pool)
        for start in range(0, len(token_slots), 256):
            span = token_slots[start : start + 256]
            raw_indices = torch.tensor(
                list(span), device=self.raw.device, dtype=torch.int64
            )
            gate_indices = torch.tensor(
                [span.gate_slot(i) for i in range(len(span))],
                device=self.raw.device,
                dtype=torch.int64,
            )
            payload = ReplaySSMConvReplayGatheredPayload(
                self.raw[raw_indices // 16, :, :, raw_indices % 16]
                .permute(1, 2, 0)
                .contiguous(),
                conv,
                self.g[gate_indices // 16, :, :, gate_indices % 16]
                .permute(1, 2, 0)
                .contiguous(),
                self.beta[gate_indices // 16, :, :, gate_indices % 16]
                .permute(1, 2, 0)
                .contiguous(),
                len(span),
            )
            temporal, conv = library.restore(source_state=temporal, payload=payload)
        return temporal, conv

    def clear(self):
        if self.leases or self.pending or self.continuations:
            raise RuntimeError("Full Factor flush requires drained requests")
        if any(self.pool.has_readers(r.ref) for r in self.records.values()):
            raise RuntimeError("Full Factor flush requires drained page readers")
        for record in tuple(self.records.values()):
            if record.binding is not None:
                self.invalidate(record.binding)
            else:
                self._drop(record)
        self._drain()
        if hasattr(self, "_restore_identity_cache"):
            self._restore_identity_cache.clear()
        self.slots.fill_(-1)
        self.gate_slots.fill_(-1)

    def report(self):
        used = self.capacity - len(self.free)
        token_bytes = self.spec.layers * (
            self.spec.conv_dim * self.spec.conv_dtype.itemsize
            + self.spec.heads_v
            * (self.spec.gate_dtype.itemsize + self.spec.beta_dtype.itemsize)
        )
        # Full prefix pages can be shared. Count each physical tail page once.
        widths = {}
        for record in self.records.values():
            for i, page in enumerate(record.ref.pages):
                widths[page] = max(
                    widths.get(page, 0), min(16, len(record.slots) - i * 16)
                )
        unused = used - sum(widths.values())
        return dict(
            self.stats,
            restore_mode=self.restore_mode,
            eviction_policy=self.eviction_policy,
            reuse_batch_restore=self.reuse_batch_restore,
            direct_graphs=len(self.direct_library.graphs)
            if self.direct_library is not None
            else 0,
            used_tokens=used,
            capacity_tokens=self.capacity,
            allocated_pages=used // 16,
            capture_mapping_capacity=self.slots.numel(),
            chunk_continuations=len(self.continuations),
            resident_payload_bytes=used * token_bytes,
            peak_payload_bytes=self.stats["peak_tokens"] * token_bytes,
            allocated_payload_bytes=self.capacity * token_bytes,
            unused_tail_tokens=unused,
            unused_tail_payload_bytes=unused * token_bytes,
            live_records=sum(r.valid for r in self.records.values()),
            deferred_retire_records=len(self._deferred),
        )
