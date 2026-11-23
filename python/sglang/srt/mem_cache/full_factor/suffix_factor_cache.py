"""State-anchored Factor intervals on the existing tree and leaf reclaim policy.

Owners are native tree edges, never fixed-size blocks. A request restores one
contiguous suffix, then prefills normally and captures only missing intervals.
State retirement changes reachability, not ownership of retained suffixes.
"""

from array import array
from contextlib import contextmanager
from dataclasses import dataclass, replace
import math
import time

import torch

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ConvReplayCapacityError, state_hot_frame_count,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from .full_factor_paged_cache import PagedTokenSpan
from .full_factor_cache import Record
from .native_information_full_factor import NativeInformationFullFactorCache
from .suffix_capture_policy import AdaptiveSuffixTail, aligned_anchor, missing_intervals, suffix_anchor


@dataclass
class IntervalCapture:
    tokens: object
    snapshot: tuple
    namespace: object
    stop: int
    refs: tuple
    retained: tuple


@dataclass
class IntervalLease:
    group: str
    generation: int
    source: int
    stop: int
    ref: object
    state_route: object
    state_ref: object
    tree: object
    tokens: object
    namespace: object


class SuffixFactorCache(NativeInformationFullFactorCache):
    sparse_factor_routes = True

    def __init__(self, runtime, *args, **kwargs):
        super().__init__(runtime, *args, **kwargs)
        config = getattr(runtime, "_deferix_config", None)
        self.use_capture_anchor = getattr(config, "suffix_capture_lookup", "baseline") == "admission"
        mode = getattr(config, "factor_suffix_estimator", "static")
        self.tail_estimator = None if mode == "static" else AdaptiveSuffixTail(mode, config.factor_suffix_ratio)

    def clear(self):
        result = super().clear()
        if self.tail_estimator is not None:
            self.tail_estimator = AdaptiveSuffixTail(self.tail_estimator.mode, self.tail_estimator.initial_ratio)
        return result

    def _bind(self, record):
        # Keep ownership dependencies for split/Full-KV invalidation, without
        # advertising a zero-source route that valid() deliberately rejects.
        # State-anchored coverage is resolved only by match_request/_plan.
        metadata = record.node.component_data[ComponentType.MAMBA].metadata
        record.tree.track_convreplay_logical_binding(metadata, record.binding)

    @staticmethod
    def _key(tokens, namespace, limit):
        return RadixKey(tokens if isinstance(tokens, array) else array("q", tokens),
                        namespace, limit=limit)

    @contextmanager
    def reclaim_scope(self):
        # Within this synchronous shortage loop, withdrawing Factor owners
        # cannot change State prices or release a State reader. A rejected
        # bid bounds subsequent bids until a State is retired.
        self._rejected_state_bid = None
        self._in_suffix_reclaim = True
        try:
            with super().reclaim_scope():
                yield
        finally:
            self._in_suffix_reclaim = False
            self._rejected_state_bid = None

    def _value_state_yields(self, selected):
        if (not getattr(self, "_in_suffix_reclaim", False) or self._value_config() is None
                or getattr(self.runtime, "_factor_transition", None) is not None):
            return super()._value_state_yields(selected)
        record = selected[0][0] if selected else None
        bid = self._factor_value(record) if record is not None else math.inf
        if self._rejected_state_bid is not None and bid <= self._rejected_state_bid:
            if record is not None:
                self.runtime.raise_value_level(bid)
            return False
        yielded = super()._value_state_yields(selected)
        self._rejected_state_bid = None if yielded else bid
        return yielded

    def adaptive_anchor(self, request, endpoint, kind):
        if not hasattr(request, "_factor_suffix_anchor"):
            evidence = getattr(request, "_suffix_fork_evidence", None)
            alignment = math.lcm(64, self.runtime.model_runner.server_args.mamba_cache_chunk_size)
            length = len(request.origin_input_ids)
            state_tokens = state_hot_frame_count(self.spec) * 16
            anchor = 0
            if len(request.prefix_indices) == 0:
                if (kind == "fork_mid" and evidence is not None and evidence.exact
                        and endpoint == evidence.matched_tokens // alignment * alignment):
                    anchor = endpoint
                else:
                    anchor = aligned_anchor(length, length - self.tail_estimator.predict(length),
                                            state_tokens, alignment)
            request._factor_suffix_anchor = anchor
            self.tail_estimator.observe(length, evidence, state_tokens, alignment)
        return request._factor_suffix_anchor

    def capture_anchor(self, request):
        if not hasattr(request, "_factor_suffix_anchor"):
            chunk = self.runtime.model_runner.server_args.mamba_cache_chunk_size
            request._factor_suffix_anchor = (
                suffix_anchor(len(request.origin_input_ids),
                              self.runtime._deferix_config.factor_suffix_ratio,
                              state_hot_frame_count(self.spec) * 16,
                              math.lcm(64, chunk),
                              max_tokens=self.runtime._deferix_config.factor_suffix_max_tokens)
                if len(request.prefix_indices) == 0 else 0)
        return request._factor_suffix_anchor

    def valid(self, binding, endpoint):
        # Native dependencies still invalidate owners. They do not promise a
        # source-zero route; match_request validates the complete State suffix.
        return False

    def owns(self, group):
        return bool(group and (str(group).startswith("suffix-route-") or group in self.records))

    def observe_match(self, tree, request, result):
        request._convreplay_tree_cache = tree
        if self.tail_estimator is not None and not hasattr(request, "_factor_suffix_anchor"):
            request._suffix_fork_evidence = result.prefix_match_evidence

    def _walk(self, tree, key, *, node=None, start=0):
        node = tree.tree_core.root_node if node is None else node
        path = []
        while len(key):
            child = node.children.get(key.child_key(tree.page_size))
            if child is None or child.component_data[ComponentType.FULL].value is None:
                break
            matched = child.key.match(key, page_size=tree.page_size)
            if matched <= 0:
                break
            path.append((child, start, start + len(child.key)))
            start += matched
            if matched != len(child.key):
                break
            node, key = child, key[matched:]
        return path, start

    def _plan(self, path, limit, exclude=None):
        source, state = 0, None
        for node, _, end in reversed(path):
            if end > limit:
                continue
            for binding in node.component_data[ComponentType.MAMBA].metadata.get(
                    "convreplay_source_states", {}).values():
                route = binding.group, binding.endpoint
                if (binding.endpoint == end and end % 64 == 0 and route != exclude
                        and self.runtime.has_source_state(binding)):
                    source, state = end, route
            if state is not None:
                break
        cursor, records = source, []
        for node, start, end in path:
            if end <= cursor:
                continue
            record = self._node_records.get(node.id)
            if (start > cursor or record is None or not record.valid
                    or record.span_start > cursor or record.span_stop <= cursor):
                break
            records.append(record)
            cursor = min(end, limit)
            if cursor == limit:
                break
        stop = cursor // 64 * 64
        if stop <= source:
            return source, source, state, ()
        return source, stop, state, tuple(r for r in records if r.span_start < stop)

    def peek_waiting_coverage(self, tree, key, *, hot_above=None):
        """Device-only Full/Mamba coverage, optionally stopping at a hot witness.

        In the suffix store, split copies Factor ownership to the matching
        left edge. Physical and source States stay at their original endpoint.
        """
        core = tree.tree_core
        node = core.root_node
        mamba_valid = core.components_by_type[ComponentType.MAMBA].create_match_validator(
            match_device_only=True)
        start = coverage = cursor = 0
        while len(key):
            child = node.children.get(key.child_key(1))
            if child is None or child.component_data[ComponentType.FULL].value is None:
                break
            matched = child.key.match(key)
            end = start + matched
            complete = matched == len(child.key)
            record = self._node_records.get(child.id)
            if (cursor == start and record is not None and record.valid
                    and record.span_start <= start < record.span_stop):
                cursor = end
                coverage = max(coverage, cursor // 64 * 64)
            if complete and mamba_valid(child):
                coverage = end
                # Only a physical, aligned Deferix source can restart a suffix
                # beyond a Factor gap. A native Mamba hit is independently hot.
                if end % 64 == 0 and cursor < end and any(
                    b.endpoint == end and self.runtime.has_source_state(b)
                    for b in child.component_data[ComponentType.MAMBA].metadata.get(
                        "convreplay_source_states", {}).values()
                ):
                    cursor = end
            if (hot_above is not None and coverage > hot_above) or not complete:
                break
            start, node, key = end, child, key[matched:]
        return coverage

    def coverage_to(self, tree, node, endpoint, *, exclude=None):
        path, end = [], self._depth(node)
        while node.parent is not None:
            start = end - len(node.key)
            path.append((node, start, end))
            end, node = start, node.parent
        path.reverse()
        full_path = []
        for item in path:
            if item[0].component_data[ComponentType.FULL].value is None:
                break
            full_path.append(item)
        return self._plan(full_path, min(endpoint, full_path[-1][2]) if full_path else 0,
                          exclude=exclude)[1]

    def match_request(self, tree, params):
        request = params.req
        if tree.tree_core.enable_hicache or tree.tree_core.is_eagle or params.key.is_bigram:
            raise ValueError("Suffix Factors require regular device-only radix keys")
        if params.cow_mamba:
            request._suffix_capture_path = None
            self.release(request.rid)
            custom = request.sampling_params.custom_params
            if isinstance(custom, dict):
                custom.pop("convreplay_restore_group", None)
                custom.pop("convreplay_restore_endpoint", None)
        normal = replace(params, convreplay_restore_endpoint=None)
        key = params.key.page_aligned(tree.page_size)
        if not len(key):
            return tree._match_prefix_runtime(normal)
        core = tree.tree_core
        path = []
        values, best, device, count, full, action, _, evidence = core._match_prefix_helper(
            key, matched_path=path)
        # The supported device-only Full/Mamba tree has one KV chunk per edge.
        source, stop, state, records = self._plan(path, full)
        hybrid_end = path[count - 1][2] if count else 0
        accepted = stop > max(source, hybrid_end)
        effective = replace(params, convreplay_restore_endpoint=stop) if accepted else normal
        if accepted:
            best = device = path[-1][0]
            count = len(values)
        generation = self._ownership_version
        if accepted and params.cow_mamba:
            self._lease(request, tree, source, stop, state, records)
        try:
            chosen = core._match_post_processor(effective, values, best, device, count,
                                                full, action, accepted, evidence)
            chosen = tree._finalize_native_match(effective, chosen)
        except BaseException:
            if accepted and params.cow_mamba:
                self.release(request.rid)
            raise
        if (params.cow_mamba and self._information_standard_input(request)
                and (key.token_ids is request.origin_input_ids
                     or key.token_ids is request.full_untruncated_fill_ids)):
            if self.use_capture_anchor:
                # The adder pins the returned device node. Its absolute depth
                # survives edge splits, even when the replay stop is shallower.
                depth = full if accepted else hybrid_end
                if chosen.last_device_node == device.id:
                    request._suffix_capture_path = (
                        request.origin_input_ids, request.extra_key, device.id, depth)
            elif generation == self._ownership_version:
                limit = len(request.origin_input_ids) if full < len(key) else full
                request._suffix_capture_path = (request.origin_input_ids, request.extra_key,
                                                generation, limit, full, path)
        if not accepted or not params.cow_mamba:
            return chosen
        custom = request.sampling_params.custom_params or {}
        custom["convreplay_restore_group"] = self.leases[request.rid].group
        custom["convreplay_restore_endpoint"] = stop
        request.sampling_params.custom_params = custom
        request.mamba_needs_clear = False
        request.mamba_cow_src_index = None
        return chosen

    def _lease(self, request, tree, source, stop, state, records):
        pages = [None] * ((stop - source) // 16)
        for record in records:
            for page in range(max(source, record.span_start) // 16,
                              (min(stop, record.span_stop) + 15) // 16):
                pages[page - source // 16] = record.ref.pages[
                    page - record.ref.source.token_length // 16]
        if any(page is None for page in pages):
            raise RuntimeError("Suffix lease contains a Factor page gap")
        # The completed native walk established this request's exact branch.
        # Reuse immutable owner identities at matching interval boundaries.
        tokens = records[-1].tokens[:stop]
        identities = {}
        for record in (records[0], records[-1]):
            for endpoint in (record.ref.source, record.ref.stop):
                if endpoint.token_length in (source, stop):
                    identities[endpoint.token_length] = endpoint.prefix_hash
        ref = self.pool.publish_page_view(
            self._descriptor(tokens, source, stop, "suffix-lease",
                             boundary_memo=(tokens, identities), integer_tokens=True), pages)
        state_ref = None
        acquired = False
        try:
            self.pool.acquire(ref)
            acquired = True
            if state is not None:
                state_ref = self.runtime._state_transition.entries[state].ref
                self.runtime.materialized_state_pool.acquire(state_ref)
        except BaseException:
            if acquired:
                self.pool.release_reader(ref)
            self._release_owner(ref)
            raise
        group = f"suffix-route-{self.serial}-{request.rid}"
        self.leases[request.rid] = IntervalLease(
            group, self.serial, source, stop, ref, state, state_ref, tree,
            request.origin_input_ids, request.extra_key)
        # Preserve the existing per-interval LFU/Value semantics and aging.
        self._touch_chain(records)

    def acquire(self, rid, group, endpoint):
        lease = self.leases.get(rid)
        if lease is None or lease.group != group or lease.stop != endpoint:
            raise RuntimeError("Suffix route changed before acquisition")
        return True

    def release(self, rid):
        lease = self.leases.pop(rid, None)
        if lease is not None:
            self.pool.release_reader(lease.ref)
            self._release_owner(lease.ref)
            if lease.state_ref is not None:
                self.runtime.materialized_state_pool.release_reader(lease.state_ref)
        self._drain()

    def restore(self, batch, readers):
        started = time.perf_counter()
        runtime = self.runtime
        for row, (group, endpoint) in enumerate(zip(
                batch.convreplay_restore_groups or (), batch.convreplay_restore_endpoints or ())):
            if not self.owns(group):
                continue
            lease = self.leases[batch.rids[row]]
            self.acquire(batch.rids[row], group, endpoint)
            temporal, conv = self.zero_state, self.zero_conv
            if lease.state_route is not None:
                runtime._wait_state_ready(*lease.state_route)
                temporal, conv = runtime._states[lease.state_route]
                runtime._touch_natural_tree_state(lease.state_route)
            temporal, conv = self.recover(temporal, conv, PagedTokenSpan(self.pool, lease.ref))
            runtime.materialized_state_pool.transfer_graph.copy(
                temporal, conv, runtime.active_cache.temporal, runtime.active_cache.conv[0],
                [row], runtime._restore_slots(batch))
            if self.trace_restore is not None:
                self.trace_restore(batch.rids[row], lease, endpoint, lease.source,
                                   lease.state_route, {}, None)
            self.stats["replay_tokens"] += endpoint - lease.source
            self.stats["restored_requests"] += 1
            self.stats["restore_groups"] += 1
        self.stats["restore_ms"] += (time.perf_counter() - started) * 1000

    def _capture_from_admission(self, tree, req, saved, start, stop):
        if (saved is None or saved[0] is not req.origin_input_ids
                or saved[1] != req.extra_key or saved[2] != req.last_node):
            return self._walk(tree, self._key(req.origin_input_ids, req.extra_key, stop))

        depth = saved[3]
        anchor = tree.tree_core.node_by_id(req.last_node)
        # A subsequent match can split an edge. Read the current parent links
        # only for the portion overlapping capture; owners are read in prepare.
        path = []
        end, node = depth, anchor
        while end > start:
            begin = end - len(node.key)
            if begin < stop:
                path.append((node, begin, end))
            node, end = node.parent, begin
        path.reverse()
        if stop <= depth:
            return path, stop
        rest = self._key(req.origin_input_ids, req.extra_key, stop)[depth:]
        tail, matched = self._walk(tree, rest, node=anchor, start=depth)
        path.extend(tail)
        return path, matched

    def _legacy_capture_path(self, tree, req, saved, stop):
        if (saved is not None and saved[0] is req.origin_input_ids and saved[1] == req.extra_key
                and saved[2] == self._ownership_version):
            matched, path = saved[4:]
            if stop > saved[3]:
                # Admission can cap a key one token before the prompt end.
                # Continue at the last matched native edge when still live.
                node = path[-1][0] if path else tree.tree_core.root_node
                owner = self._node_records.get(node.id)
                if node is tree.tree_core.root_node or (
                        owner is not None and owner.node is node and owner.span_stop == matched):
                    rest = self._key(req.origin_input_ids, req.extra_key, stop)[matched:]
                    tail, matched = self._walk(tree, rest, node=node, start=matched)
                    path = [*path, *tail]
                else:
                    path, matched = self._walk(tree, self._key(req.origin_input_ids, req.extra_key, stop))
        else:
            path, matched = self._walk(tree, self._key(req.origin_input_ids, req.extra_key, stop))
        return path, matched

    def prepare(self, requests):
        started = time.perf_counter()
        mapping, gates = [], []
        self._drain()
        if sum(req.extend_range.length for req in requests) > self.slots.numel():
            raise RuntimeError("Suffix capture mapping capacity exceeded")
        for req in requests:
            prefix, extend = len(req.prefix_indices), req.extend_range.length
            stop = prefix + extend
            raw, gate = [-1] * extend, [-1] * extend
            custom = req.sampling_params.custom_params or {}
            if not extend or custom.get("convreplay_disable_online_observation"):
                mapping.extend(raw)
                gates.extend(gate)
                continue
            if req.rid in self.pending:
                raise RuntimeError("Previous interval capture is unpublished")
            tree = req._convreplay_tree_cache
            start = max((prefix + 15) // 16 * 16, self.capture_anchor(req))
            saved = getattr(req, "_suffix_capture_path", None)
            req._suffix_capture_path = None
            if start >= stop:
                mapping.extend(raw)
                gates.extend(gate)
                continue
            if self.use_capture_anchor:
                path, matched = self._capture_from_admission(tree, req, saved, start, stop)
            else:
                path, matched = self._legacy_capture_path(tree, req, saved, stop)
            existing = [self._node_records[node.id] for node, lo, hi in path
                        if node.id in self._node_records and lo < min(stop, matched) and start < hi]
            retained, refs = [], []
            try:
                missing = missing_intervals(start, stop, [
                    (r.span_start, min(r.span_stop, matched)) for r in existing])
                if not missing:
                    mapping.extend(raw)
                    gates.extend(gate)
                    continue
                snapshot = tuple(req.origin_input_ids[:stop])
                for record in existing:
                    self.pool.acquire(record.ref)
                    retained.append(record.ref)
                ranges = []
                for lo, hi in missing:
                    lo = max(start, lo // 16 * 16)
                    hi = min(stop, (hi + 15) // 16 * 16)
                    if ranges and lo <= ranges[-1][1]:
                        ranges[-1] = ranges[-1][0], max(ranges[-1][1], hi)
                    elif lo < hi:
                        ranges.append((lo, hi))
                for lo, hi in ranges:
                    needed = (hi - lo + 15) // 16
                    # The matched Full-KV depth is evidence from this request.
                    # A wholly new range may consume free frames immediately.
                    # Repair of a previously matched range retains normal Value competition.
                    if (not self.runtime._deferix_config.factor_suffix_reclaim_for_novel
                            and lo >= matched and self._available_capture_pages() < needed):
                        self.stats["novel_deferred_tokens"] = self.stats.get(
                            "novel_deferred_tokens", 0) + hi - lo
                        continue
                    self._reclaim_for_pages(needed)
                    if self._available_capture_pages() < needed:
                        self.stats["skipped_capacity"] += 1
                        continue
                    try:
                        ref = self.pool.reserve_interval(self._descriptor(
                            snapshot, lo, hi, "suffix-capture", integer_tokens=True))
                    except ConvReplayCapacityError:
                        self.stats["skipped_capacity"] += 1
                        continue
                    refs.append(ref)
                    addresses, gate_addresses = [], []
                    PagedTokenSpan(self.pool, ref).append_addresses(addresses, gate_addresses)
                    raw[lo-prefix:hi-prefix] = addresses
                    gate[lo-prefix:hi-prefix] = gate_addresses
                    self.stats["captured_tokens"] += hi - lo
                if refs:
                    self.pending[req.rid] = IntervalCapture(
                        req.origin_input_ids, snapshot, req.extra_key, stop, tuple(refs), tuple(retained))
                    custom["convreplay_kv_keep_end"] = stop
                else:
                    for ref in retained:
                        self.pool.release_reader(ref)
            except BaseException:
                for ref in retained:
                    self.pool.release_reader(ref)
                for ref in refs:
                    self._release_owner(ref)
                raise
            req.sampling_params.custom_params = custom
            mapping.extend(raw)
            gates.extend(gate)
        self.slots.fill_(-1)
        self.gate_slots.fill_(-1)
        if mapping:
            self.slots[:len(mapping)].copy_(torch.tensor(mapping, dtype=torch.int64))
            self.gate_slots[:len(gates)].copy_(torch.tensor(gates, dtype=torch.int64))
        self.stats["peak_tokens"] = max(self.stats["peak_tokens"], self.capacity - len(self.free))
        self.stats["prepare_ms"] += (time.perf_counter() - started) * 1000

    def publish_from_insert(self, tree, req, tokens, result):
        capture = self.pending.get(req.rid)
        if capture is None:
            return
        if (capture.tokens is not req.origin_input_ids or capture.namespace != req.extra_key
                or tuple(tokens[:capture.stop]) != capture.snapshot):
            raise RuntimeError("Suffix producer changed before publication")
        if result is None or result.last_device_node is None:
            raise RuntimeError("Suffix capture requires the native insertion result")
        started = time.perf_counter()
        installed = []
        try:
            nodes = self._information_insert_path(tree, req, result)
            if sum(len(node.key) for node in nodes) != capture.stop:
                raise RuntimeError("Full KV insertion does not cover suffix capture")
            boundaries = sorted({point for ref in capture.refs
                                 for point in (ref.source.token_length, ref.stop.token_length)})
            path, cursor = [], 0
            cuts = iter(boundaries)
            boundary = next(cuts, None)
            for node in nodes:
                end = cursor + len(node.key)
                while boundary is not None and boundary < end:
                    if cursor < boundary:
                        parent_id = tree._materialize_convreplay_boundary(node.id, boundary - cursor)
                        path.append((tree.tree_core.node_by_id(parent_id), cursor, boundary))
                        cursor = boundary
                    boundary = next(cuts, None)
                path.append((node, cursor, end))
                cursor = end
            # Preserve the original native postprocessor/finalizers, once,
            # without rewalking token keys or rebuilding boundary identities.
            self._information_finalize_insert_match(
                tree, replace(capture, tokens=capture.snapshot), req,
                [node for node, _, _ in path], capture.stop)
            edge_index = 0
            for ref in capture.refs:
                ready = self.pool.mark_ready(ref)
                memo = self._boundary_memo(capture.snapshot, ready)
                provenance = Record("suffix-capture", capture.snapshot, range(capture.stop), 0)
                provenance.ref = ready
                provenance._validated_tokens = capture.snapshot
                while edge_index < len(path):
                    node, lo, hi = path[edge_index]
                    if hi > ready.stop.token_length:
                        break
                    edge_index += 1
                    if lo < ready.source.token_length:
                        continue
                    if node.id in self._node_records:
                        continue
                    view = self._slice_owner(ready, capture.snapshot, lo, hi, "suffix-edge",
                                             boundary_memo=memo, integer_tokens=True)
                    try:
                        record = self._new_interval(tree, node, capture.snapshot, lo, hi, view,
                                                    req.extra_key, source_record=provenance)
                    except BaseException:
                        owner = self._node_records.get(node.id)
                        if owner is not None and owner.ref is view:
                            self._withdraw(owner)
                        else:
                            self._release_owner(view)
                        raise
                    installed.append(record)
            self._changed()
            self._frontier_event("settled")
            self.stats["published"] += 1
        except BaseException:
            for record in reversed(installed):
                self._withdraw(record)
            raise
        finally:
            self.pending.pop(req.rid, None)
            for ref in capture.retained:
                self.pool.release_reader(ref)
            for ref in capture.refs:
                self._release_owner(ref)
            self._drain()
            self.stats["publish_ms"] += (time.perf_counter() - started) * 1000

    def finish(self, rid):
        capture = self.pending.pop(rid, None)
        if capture is not None:
            for ref in capture.retained:
                self.pool.release_reader(ref)
            for ref in capture.refs:
                self._release_owner(ref)
        self.release(rid)
