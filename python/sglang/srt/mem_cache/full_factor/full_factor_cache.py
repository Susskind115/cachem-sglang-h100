"""Experimental tree-owned, token-addressed Factor cache with State promotion."""

from array import array
from collections import OrderedDict
from dataclasses import dataclass
import logging
import time
from types import SimpleNamespace

from sglang.srt.mem_cache.full_factor.factor_reclaim_policy import select_cold_record

import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.base_prefix_cache import (
    ConvReplayLogicalSpanBinding,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayGatheredPayload,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

LOG = logging.getLogger("full_factor")
KEY = "convreplay_logical_span"


@triton.jit(do_not_specialize=["layer"])
def capture_raw(
    raw,
    slots,
    storage,
    R: tl.constexpr,
    C: tl.constexpr,
    CAP: tl.constexpr,
    layer,
    S0: tl.constexpr,
    S1: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    c = i // R
    t = i % R
    slot = tl.load(slots + t)
    mask = (c < C) & (slot >= 0)
    value = tl.load(raw + t * S0 + c * S1, mask=mask, other=0)
    tl.store(storage + (layer * C + c) * CAP + slot, value, mask=mask)


@triton.jit(do_not_specialize=["layer"])
def capture_gates(
    a,
    b,
    al,
    dt,
    slots,
    g,
    beta,
    R: tl.constexpr,
    H: tl.constexpr,
    CAP: tl.constexpr,
    layer,
    A0: tl.constexpr,
    A1: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = i // R
    t = i % R
    slot = tl.load(slots + t)
    mask = (h < H) & (slot >= 0)
    av = tl.load(a + t * A0 + h * A1, mask=mask, other=0).to(tl.float32)
    bv = tl.load(b + t * B0 + h * B1, mask=mask, other=0).to(tl.float32)
    lv = tl.load(al + h, mask=mask, other=0)
    bias = tl.load(dt + h, mask=mask, other=0)
    x = av + bias
    gv = -tl.exp(lv.to(tl.float32)) * tl.where(x <= 20, tl.log(1 + tl.exp(x)), x)
    betav = tl.sigmoid(bv)
    tl.store(g + (layer * H + h) * CAP + slot, gv, mask=mask)
    tl.store(beta + (layer * H + h) * CAP + slot, betav, mask=mask)


@dataclass
class Record:
    group: str
    tokens: tuple
    slots: tuple
    generation: int
    valid: bool = False
    readers: int = 0
    tree: object = None
    binding: object = None
    use_count: int = 0
    last_used: int = 0


class FullFactorCache:
    use_restore_identity_reuse = False
    use_native_sequence_identity = False
    _restore_identity_token_limit = 64
    _restore_identity_position_limit = 128

    def __init__(
        self, runtime, capacity=32768, max_batch_tokens=4096, restore_mode="legacy",
        reuse_batch_restore=False, eviction_policy="lru", max_restore_tokens=4096,
    ):
        if restore_mode not in ("legacy", "direct"):
            raise ValueError("Full Factor restore mode must be legacy or direct")
        if eviction_policy not in ("lru", "cold"):
            raise ValueError("Unknown full Factor eviction policy")
        self.eviction_policy = eviction_policy
        self.restore_mode = restore_mode
        self.trace_restore = None
        if max_batch_tokens <= 0 or max_restore_tokens <= 0:
            raise ValueError("Capture and restore capacities must be positive")
        self.max_restore_tokens = max_restore_tokens
        self.reuse_batch_restore = reuse_batch_restore
        self.direct_library = None
        self.runtime = runtime
        spec = runtime.shared_factor_pool.spec
        self.spec = spec
        device = runtime.shared_factor_pool.device
        self.capacity = capacity
        self.raw = torch.empty(
            (spec.layers, spec.conv_dim, capacity), device=device, dtype=spec.conv_dtype
        )
        self.g = torch.empty(
            (spec.layers, spec.heads_v, capacity), device=device, dtype=spec.gate_dtype
        )
        self.beta = torch.empty(
            (spec.layers, spec.heads_v, capacity), device=device, dtype=spec.beta_dtype
        )
        self.slots = torch.full(
            (max_batch_tokens,), -1, device=device, dtype=torch.int32
        )
        self.zero_state = torch.zeros(
            (spec.layers, spec.heads_v, spec.head_dim, spec.head_dim),
            device=device,
            dtype=torch.float32,
        )
        self.zero_conv = torch.zeros(
            (spec.layers, spec.conv_dim, spec.conv_window),
            device=device,
            dtype=spec.conv_dtype,
        )
        self.refs = [0] * capacity
        self.free = list(reversed(range(capacity)))
        self.records = OrderedDict()
        self.pending = {}
        self.leases = {}
        self.continuations = {}
        self.serial = 0
        self.stats = dict(
            captured_tokens=0,
            restored_requests=0,
            replay_tokens=0,
            promotions=0,
            restore_groups=0,
            reused_restore_requests=0,
            peak_tokens=0,
            published=0,
            evicted=0,
            skipped_unbacked_prefix=0,
            skipped_capacity=0,
            prepare_ms=0.0,
            restore_ms=0.0,
            publish_ms=0.0,
            direct_warm_ms=0.0,
            direct_graph_torch_bytes=0,
            reclaim_calls=0,
            reclaim_inspected=0,
            reclaim_fallbacks=0,
            reclaim_freed_tokens=0,
            reclaim_zero_yield=0,
            reclaim_ms=0.0,
        )

    def report(self):
        token_bytes = self.spec.layers * (
            self.spec.conv_dim * 2 + self.spec.heads_v * 8
        )
        return dict(
            self.stats,
            restore_mode=self.restore_mode,
            eviction_policy=self.eviction_policy,
            reuse_batch_restore=self.reuse_batch_restore,
            direct_graphs=len(self.direct_library.graphs)
            if self.direct_library is not None
            else 0,
            used_tokens=self.capacity - len(self.free),
            capacity_tokens=self.capacity,
            capture_mapping_capacity=self.slots.numel(),
            chunk_continuations=len(self.continuations),
            resident_payload_bytes=(self.capacity - len(self.free)) * token_bytes,
            peak_payload_bytes=self.stats["peak_tokens"] * token_bytes,
            allocated_payload_bytes=sum(
                x.numel() * x.element_size() for x in (self.raw, self.g, self.beta)
            ),
            live_records=sum(r.valid for r in self.records.values()),
        )

    def warm_direct(self):
        if self.restore_mode != "direct" or self.direct_library is not None:
            return
        if not self.runtime.install_weights_complete:
            return
        from sglang.srt.mem_cache.full_factor.token_restore_probe import TokenRestoreLibrary

        started = time.perf_counter()
        before = torch.cuda.memory_allocated(self.raw.device)
        weights, bias = self.runtime._grouped_install_weights()
        pool = SimpleNamespace(
            spec=self.spec,
            device=self.raw.device,
            conv_inputs=self.raw,
            factor_g=self.g,
            factor_beta=self.beta,
        )
        self.direct_library = TokenRestoreLibrary(
            pool, weights, bias, self.max_restore_tokens
        )
        self.direct_library.warm()
        self.stats["direct_warm_ms"] = (time.perf_counter() - started) * 1000
        self.stats["direct_graph_torch_bytes"] = (
            torch.cuda.memory_allocated(self.raw.device) - before
        )

    def recover(self, temporal, conv, token_slots):
        if self.restore_mode == "direct":
            if self.direct_library is None:
                raise RuntimeError(
                    "Direct restore graphs must be warmed before serving"
                )
            return self.direct_library.restore(temporal, conv, token_slots)
        indices = torch.tensor(token_slots, device=self.raw.device, dtype=torch.int64)
        payload = ReplaySSMConvReplayGatheredPayload(
            torch.index_select(self.raw, 2, indices),
            conv,
            torch.index_select(self.g, 2, indices),
            torch.index_select(self.beta, 2, indices),
            len(token_slots),
        )
        library = self.runtime._restore_library(self.runtime.shared_factor_pool)
        cursor = 0
        while cursor < payload.token_length:
            end = min(cursor + 256, payload.token_length)
            base = (
                conv
                if cursor == 0
                else payload.conv_inputs[:, :, cursor - self.spec.conv_window : cursor]
            )
            part = ReplaySSMConvReplayGatheredPayload(
                payload.conv_inputs[:, :, cursor:end],
                base,
                payload.factor_g[:, :, cursor:end],
                payload.factor_beta[:, :, cursor:end],
                end - cursor,
            )
            temporal, conv = library.restore(source_state=temporal, payload=part)
            cursor = end
        return temporal, conv

    def owns(self, group):
        return bool(group and group.startswith("fullfactor-"))

    def valid(self, binding, endpoint):
        record = self.records.get(binding.group)
        return bool(
            record
            and record.valid
            and record.generation == binding.generation
            and 0 < endpoint <= len(record.slots)
        )

    def acquire(self, rid, group, endpoint):
        if rid in self.leases:
            return True
        record = self.records.get(group)
        if not record or not record.valid or not 0 < endpoint <= len(record.slots):
            return False
        record.readers += 1
        if self.eviction_policy == "cold":
            record.use_count += 1
            record.last_used = self.serial
        self.records.move_to_end(group)
        self.leases[rid] = record
        return True

    def release(self, rid):
        record = self.leases.pop(rid, None)
        if record:
            record.readers -= 1
            if not record.valid and not record.readers:
                self._drop(record)
        record = getattr(self, "continuations", {}).pop(rid, None)
        if record:
            record.readers -= 1
            if not record.valid and not record.readers:
                self._drop(record)

    def _drop(self, record):
        if self.records.pop(record.group, None) is None:
            return
        for slot in record.slots:
            self.refs[slot] -= 1
            if self.refs[slot] == 0:
                self.free.append(slot)

    def invalidate(self, binding):
        record = self.records.get(binding.group)
        if not record or record.generation != binding.generation:
            return
        if record.valid:
            record.valid = False
            self.stats["evicted"] += 1
        if record.tree is not None:
            record.tree.unregister_convreplay_logical_span(binding)
        if not record.readers:
            self._drop(record)

    def prepare(self, requests):
        needed = sum(req.extend_range.length for req in requests)
        if needed > self.slots.numel():
            raise RuntimeError(
                f"Full Factor graph metadata capacity exceeded: {needed} > {self.slots.numel()}"
            )
        started = time.perf_counter()
        mapping = []
        for req in requests:
            custom = req.sampling_params.custom_params or {}
            prefix = len(req.prefix_indices)
            extend = req.extend_range.length
            if custom.get("convreplay_disable_online_observation"):
                mapping.extend([-1] * extend)
                continue
            parent = self.leases.get(req.rid)
            continuation = self.continuations.get(req.rid)
            if continuation is not None and prefix:
                if (len(continuation.slots) != prefix
                    or continuation.tokens != tuple(req.origin_input_ids[:prefix])):
                    raise RuntimeError("Full Factor chunk continuation prefix mismatch")
                parent = continuation
            if prefix and parent is None:
                # A physical State may survive Factor eviction. Keep serving it,
                # but do not advertise an unrecorded prefix as a continuous span.
                self.stats["skipped_unbacked_prefix"] += 1
                mapping.extend([-1] * extend)
                continue
            while len(self.free) < extend:
                reclaim_started = time.perf_counter()
                if self.eviction_policy == "cold":
                    victim, decision = select_cold_record(self.records, self.refs, self.serial)
                    self.stats["reclaim_inspected"] += decision["inspected"]
                    self.stats["reclaim_fallbacks"] += int(decision["fallback"])
                else:
                    victim = next(
                        (r for r in self.records.values()
                         if r.valid and not r.readers and r.binding),
                        None,
                    )
                self.stats["reclaim_calls"] += 1
                if victim is None:
                    self.stats["reclaim_ms"] += (time.perf_counter() - reclaim_started) * 1000
                    break
                before = len(self.free)
                self.invalidate(victim.binding)
                freed = len(self.free) - before
                self.stats["reclaim_freed_tokens"] += freed
                self.stats["reclaim_zero_yield"] += int(freed == 0)
                self.stats["reclaim_ms"] += (time.perf_counter() - reclaim_started) * 1000
            if len(self.free) < extend:
                self.stats["skipped_capacity"] += 1
                mapping.extend([-1] * extend)
                continue
            fresh = tuple(self.free.pop() for _ in range(extend))
            old = parent.slots[:prefix] if parent else ()
            tokens = tuple(req.origin_input_ids[: prefix + extend])
            if parent and parent.tokens[:prefix] != tokens[:prefix]:
                raise RuntimeError("Full Factor prefix content mismatch")
            slots = old + fresh
            for slot in slots:
                self.refs[slot] += 1
            self.serial += 1
            record = Record(f"fullfactor-{req.rid}-{self.serial}", tokens, slots, self.serial)
            record.last_used = self.serial
            self.records[record.group] = record
            self.pending[req.rid] = record
            mapping.extend(fresh)
            custom["convreplay_kv_keep_end"] = len(tokens)
            req.sampling_params.custom_params = custom
            self.stats["captured_tokens"] += extend
        self.slots.fill_(-1)
        if mapping:
            self.slots[: len(mapping)].copy_(torch.tensor(mapping, dtype=torch.int32))
        self.stats["peak_tokens"] = max(
            self.stats["peak_tokens"], self.capacity - len(self.free)
        )
        self.stats["prepare_ms"] += (time.perf_counter() - started) * 1000

    def capture_layer(self, raw, a, b, al, dt, layer):
        length, width = raw.shape
        if length > self.slots.numel():
            raise RuntimeError(
                f"Full Factor padded capture exceeds metadata capacity: {length} > {self.slots.numel()}"
            )
        capture_raw[(triton.cdiv(length * width, 256),)](
            raw,
            self.slots,
            self.raw,
            length,
            width,
            self.capacity,
            layer,
            *raw.stride(),
            256,
        )
        capture_gates[(triton.cdiv(length * self.spec.heads_v, 256),)](
            a,
            b,
            al,
            dt,
            self.slots,
            self.g,
            self.beta,
            length,
            self.spec.heads_v,
            self.capacity,
            layer,
            *a.stride(),
            *b.stride(),
            256,
        )

    def publish(self, tree, req, tokens):
        started = time.perf_counter()
        record = self.pending.pop(req.rid, None)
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
        binding = ConvReplayLogicalSpanBinding(
            record.group, 0, stop, record.generation, 0
        )
        record.tree, record.binding = tree, binding
        node = tree.tree_core.node_by_id(match.last_device_node)
        while node is not tree.tree_core.root_node:
            metadata = node.component_data[ComponentType.MAMBA].metadata
            metadata[KEY] = binding
            tree.track_convreplay_logical_binding(metadata, binding)
            node = node.parent
        record.valid = True
        previous = self.continuations.pop(req.rid, None)
        if previous is not None:
            previous.readers -= 1
            if not previous.valid and not previous.readers:
                self._drop(previous)
        if stop < len(req.origin_input_ids):
            record.readers += 1
            self.continuations[req.rid] = record
        self.stats["published"] += 1
        self.stats["publish_ms"] += (time.perf_counter() - started) * 1000

    def _state_is_ready(self, ticket):
        return ticket.phase == "ready"

    def _promote(self, route, identity, rid, temporal, conv):
        runtime = self.runtime
        events = getattr(runtime, "_tree_state_events", None)
        if events is not None:
            return events.promote(self, route, identity, rid, temporal, conv)
        transition = runtime._get_state_transition()
        ticket = transition.reserve(route, identity, rid)
        if ticket is None:
            return
        pool = runtime.materialized_state_pool
        runtime._state_replica_refs[route] = ticket.ref
        runtime._state_prefix_identities[route] = identity
        pool.copy_into_reserved(
            ticket.ref,
            temporal=temporal.unsqueeze(1),
            conv=[conv.unsqueeze(1)],
            source_slot=0,
        )
        pool.publish_reserved(ticket.ref)
        storage = pool.storage_index(ticket.ref)
        runtime._states[route] = (
            pool.temporal[:, storage].detach(),
            pool.conv[0][:, storage].detach(),
        )
        event = torch.cuda.Event()
        event.record()
        runtime._state_ready_events[route] = event
        transition.captured(ticket)
        runtime.capture_count += 1
        self.stats["promotions"] += 1

    def _hash_prefix(self, tokens, position, *, integer_tokens=False, source="other"):
        prefix = tokens[:position]
        if self.use_native_sequence_identity:
            if integer_tokens and type(tokens) is tuple:
                from sglang.srt.mem_cache.full_factor.native_information_identity import canonical_integer_sequence_identity

                self.stats["native_integer_hash_calls"] = self.stats.get("native_integer_hash_calls", 0) + 1
                self.stats["native_integer_hash_tokens"] = self.stats.get("native_integer_hash_tokens", 0) + len(prefix)
                key = "native_integer_hash_" + source + "_calls"
                self.stats[key] = self.stats.get(key, 0) + 1
                return canonical_integer_sequence_identity(prefix)
            self.stats["native_integer_hash_fallbacks"] = self.stats.get("native_integer_hash_fallbacks", 0) + 1
        return _token_prefix_identity(prefix)

    def _restore_identity(self, record, position, *, source="restore"):
        if getattr(self.runtime, "_tree_state_events", None) is not None:
            from sglang.srt.mem_cache.convreplay_native_prefix import NativePrefix

            return NativePrefix.from_tokens(record.tokens, position, record._extra_key)
        tokens = record.tokens
        if type(tokens) is not tuple:
            return _token_prefix_identity(tokens[:position])
        entries = getattr(self, "_restore_identity_cache", None)
        if entries is None:
            entries = self._restore_identity_cache = OrderedDict()
        key = id(tokens)
        entry = entries.get(key)
        if entry is None:
            # Hold tokens to prevent ID reuse, but never retain the Record/tree/ref.
            entry = (tokens, OrderedDict())
            entries[key] = entry
            if len(entries) > self._restore_identity_token_limit:
                entries.popitem(last=False)
        entries.move_to_end(key)
        identities = entry[1]
        if position not in identities:
            identities[position] = self._hash_prefix(
                tokens, position, integer_tokens=getattr(record, "_validated_tokens", None) is tokens,
                source=source)
            if source == "ready":
                self.stats["ready_identity_cache_misses"] = self.stats.get("ready_identity_cache_misses", 0) + 1
            if len(identities) > self._restore_identity_position_limit:
                identities.popitem(last=False)
        elif source == "ready":
            self.stats["ready_identity_cache_hits"] = self.stats.get("ready_identity_cache_hits", 0) + 1
        identities.move_to_end(position)
        return identities[position]

    def restore(self, batch, readers):
        started = time.perf_counter()
        runtime = self.runtime
        endpoints = batch.convreplay_restore_endpoints or []
        groups = batch.convreplay_restore_groups or [None] * len(endpoints)
        cache = runtime.model_runner.req_to_token_pool.mamba_pool.mamba_cache
        transfer = runtime.materialized_state_pool.transfer_graph
        assert transfer is not None
        config = getattr(runtime, "_deferix_config", None)
        # Tree-node States come only from forward capture unless P1 or spacing
        # lets the restore replay materialize this batch's candidates.
        promotion_enabled = not (
            config is not None and config.state_planner == "tree_node"
            and not config.tree_node_restore_promotion
        )
        work = {}
        for row, (group, endpoint) in enumerate(zip(groups, endpoints)):
            if not self.owns(group) or endpoint is None:
                continue
            record = self.leases[batch.rids[row]]
            key = (record.group, record.generation, int(endpoint)) if self.reuse_batch_restore else row
            work.setdefault(key, []).append(row)
        transition = runtime._get_state_transition()
        scheduled = []
        for rows in work.values():
            record = self.leases[batch.rids[rows[0]]]
            endpoint = int(endpoints[rows[0]])
            # Promotion changes the segmented restore path for later rows.
            # Preserve the original per-request rounding/order in that case.
            promoting = promotion_enabled and len(rows) > 1 and any(
                route not in transition.entries and 0 < route[1] <= endpoint
                and wanted == (
                    self._restore_identity(record, route[1])
                    if self.use_restore_identity_reuse
                    else _token_prefix_identity(record.tokens[:route[1]])
                )
                for route, wanted in transition.desired.items()
            )
            scheduled.extend([[row] for row in rows] if promoting else [rows])
        for rows in scheduled:
            row = rows[0]
            record = self.leases[batch.rids[row]]
            endpoint = endpoints[row]
            endpoint = int(endpoint)
            source = 0
            source_ref = None
            source_route = None
            temporal, conv = self.zero_state, self.zero_conv
            identities = {}

            def identity(position):
                if self.use_restore_identity_reuse:
                    return self._restore_identity(record, position)
                if position not in identities:
                    identities[position] = _token_prefix_identity(
                        record.tokens[:position]
                    )
                return identities[position]

            transition = runtime._get_state_transition()
            tree_events = getattr(runtime, "_tree_state_events", None)
            entries = (tree_events.restore_entries(self, record, endpoint) if tree_events is not None
                       else transition.entries.items())
            for route, ticket in entries:
                position = route[1]
                if (
                    source < position <= endpoint
                    and self._state_is_ready(ticket)
                    and (tree_events is not None or ticket.identity == identity(position))
                ):
                    runtime._wait_state_ready(*route)
                    source = position
                    temporal, conv = runtime._states[route]
                    source_ref = ticket.ref
                    source_route = route
            if source_route is not None:
                touch = getattr(runtime, "_touch_natural_tree_state", None)
                if touch is not None:
                    touch(source_route)
            if source_ref is not None:
                runtime.materialized_state_pool.acquire(source_ref)
                readers.callback(
                    runtime.materialized_state_pool.release_reader, source_ref
                )
            promote = {}
            for route, wanted in (transition.desired.items() if promotion_enabled else ()):
                position = route[1]
                if (
                    source < position <= endpoint
                    and route not in transition.entries
                    and wanted == identity(position)
                ):
                    promote.setdefault(position, []).append((route, wanted))
            if self.trace_restore is not None:
                for index, target_row in enumerate(rows):
                    self.trace_restore(batch.rids[target_row], record, endpoint, source,
                                       source_route, promote if index == 0 else {},
                                       batch.rids[row] if index else None)
            for stop in sorted(set(promote) | {endpoint}):
                if stop > source:
                    temporal, conv = self.recover(
                        temporal, conv, record.slots[source:stop]
                    )
                    self.stats["replay_tokens"] += stop - source
                    source = stop
                for route, wanted in promote.get(stop, ()):
                    self._promote(route, wanted, batch.rids[row], temporal, conv)
            transfer.copy(
                temporal,
                conv,
                cache.temporal,
                cache.conv[0],
                rows,
                runtime._restore_slots(batch),
            )
            self.stats["restored_requests"] += len(rows)
            self.stats["restore_groups"] += 1
            self.stats["reused_restore_requests"] += len(rows) - 1
        self.stats["restore_ms"] += (time.perf_counter() - started) * 1000

    def clear(self):
        if self.leases or self.pending or self.continuations:
            raise RuntimeError("Full Factor flush requires drained requests")
        self.records.clear()
        if hasattr(self, "_restore_identity_cache"):
            self._restore_identity_cache.clear()
        self.refs = [0] * self.capacity
        self.free = list(reversed(range(self.capacity)))
        self.slots.fill_(-1)
