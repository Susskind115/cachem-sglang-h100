"""Canonical Factor ownership on UnifiedTree intervals, with request-only views.

Nodes own aligned page views of their edge, including partial boundary pages.
Request leases assemble source-zero prefix refs; existing restore/capture kernels
consume them without one launch per tree edge. The first policy reclaims Factor
leaves only; State-backed interior holes are deliberately not enabled here.
"""

from array import array
from collections import OrderedDict
from dataclasses import replace
import math
import time

from factor_reclaim_candidates import CandidateTable, ReclaimAction
from factor_reclaim_value import FactorReclaimValueAdapter
from full_factor_cache import Record
from full_factor_paged_cache import PagedFullFactorCache, PagedTokenSpan
from sglang.srt.mem_cache.base_prefix_cache import ConvReplayLogicalSpanBinding, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayFactorDescriptor
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType


KEY = "convreplay_logical_span"


class TreeFullFactorCache(PagedFullFactorCache):
    def __init__(self, *args, value_adapter=None, reclaim_selection="sequential",
                 tail_reclaim=True, tail_reclaim_headroom_pages=8, **kwargs):
        if (not isinstance(tail_reclaim_headroom_pages, int)
                or isinstance(tail_reclaim_headroom_pages, bool)
                or tail_reclaim_headroom_pages < 0):
            raise ValueError("tail_reclaim_headroom_pages must be a nonnegative int, not bool")
        super().__init__(*args, **kwargs)
        self._node_records = {}
        self._deferred_refs = OrderedDict()
        self._clock = 0
        self._cost_version = 0
        self._selected_action = None
        self._selected_snapshot = None
        self._selected_plan = None
        self._selected_whole_action = None
        self._selected_tail_request = None
        self._ownership_version = 0
        self.tail_reclaim_enabled = bool(tail_reclaim)
        self.tail_reclaim_headroom_pages = tail_reclaim_headroom_pages
        self.tail_reclaim_reason = None
        self.tail_reclaim_last_trim = None
        self.tail_stats = dict.fromkeys((
            "attempts", "selected", "trims", "expected_pages", "freed_pages",
            "retained_tokens", "trimmed_tokens", "whole_expected_pages",
            "whole_loss_ms", "tail_loss_ms", "fallbacks",
            "fallback_capability", "fallback_split_rejected", "fallback_geometry",
            "fallback_unknown_loss", "fallback_invalid_loss", "fallback_higher_loss",
            "execution_rejections", "page_count_mismatches",
        ), 0)
        self._dirty = True
        self.candidates = CandidateTable(selection_mode=reclaim_selection)
        self.value_adapter = value_adapter or FactorReclaimValueAdapter(self)
        self.tree_stats = dict.fromkeys((
            "installed_intervals", "split_intervals", "retired_intervals",
            "composed_views", "released_views", "candidate_updates",
            "candidate_maintenance_ms", "owned_pages_freed", "zero_yield_fallbacks",
            "capture_refs_retired", "publication_duplicate_tokens",
        ), 0)

    @staticmethod
    def _depth(node):
        depth = 0
        while node.parent is not None:
            depth += len(node.key)
            node = node.parent
        return depth

    def _changed(self):
        self._ownership_version += 1
        self._dirty = True
        callback = getattr(self.value_adapter, "coverage_changed", None)
        if callback is not None:
            callback()

    def _descriptor(self, tokens, start, stop, label):
        self.serial += 1
        namespace = f"fullfactor-{label}-{self.serial}"
        return ReplaySSMConvReplayFactorDescriptor(
            ReplaySSMLogicalNodeId(namespace, _token_prefix_identity(tokens[:start]), start),
            ReplaySSMLogicalNodeId(namespace, _token_prefix_identity(tokens[:stop]), stop),
        )

    def _slice_owner(self, ref, tokens, start, stop, label):
        aligned = start // 16 * 16
        if not ref.source.token_length <= aligned < stop <= ref.stop.token_length:
            raise ValueError("Tree interval is outside its immutable Factor source")
        first = (aligned - ref.source.token_length) // 16
        last = (stop - ref.source.token_length + 15) // 16
        return self.pool.publish_page_view(
            self._descriptor(tokens, aligned, stop, label), ref.pages[first:last])

    def _release_owner(self, ref):
        if self.pool.can_retire_shared(ref):
            before = self.pool.available_pages
            self.pool.retire_shared(ref)
            self.tree_stats["owned_pages_freed"] += self.pool.available_pages - before
            return True
        self._deferred_refs[(ref.source, ref.stop)] = ref
        return False

    def _drain(self):
        for key, ref in tuple(self._deferred_refs.items()):
            if self.pool.can_retire_shared(ref):
                self.pool.retire_shared(ref)
                self._deferred_refs.pop(key)

    def _bind(self, record):
        metadata = record.node.component_data[ComponentType.MAMBA].metadata
        metadata[KEY] = record.binding
        record.tree.track_convreplay_logical_binding(metadata, record.binding)

    def _index_record(self, record):
        index = getattr(self, "coverage_index", None)
        if index is not None:
            index.published(record)

    def _new_interval(self, tree, node, tokens, start, stop, ref, extra_key, age=None):
        self.serial += 1
        group = f"fullfactor-node-{node.id}-{self.serial}"
        record = Record(group, tuple(tokens[:stop]), range(stop), self.serial, valid=True)
        # Publication/split established this immutable prefix at the tree endpoint.
        record._tree_prefix_tokens = record.tokens
        record._tree_edge_key = node.key
        record.node, record.node_id, record.tree = node, node.id, tree
        record.span_start, record.span_stop, record.ref = start, stop, ref
        record._extra_key = extra_key
        record.binding = ConvReplayLogicalSpanBinding(group, 0, stop, record.generation, 0)
        self._clock += 1
        record.last_used = self._clock if age is None else age
        self.records[group] = record
        self._node_records[node.id] = record
        self._bind(record)
        self._index_record(record)
        self.tree_stats["installed_intervals"] += 1
        return record

    def valuation_facts(self):
        from tree_factor_facts import build_tree_factor_facts

        return build_tree_factor_facts(self)

    def on_node_split(self, new_parent, child):
        record = self._node_records.get(child.id)
        if record is None:
            return
        start, stop, middle = record.span_start, record.span_stop, self._depth(new_parent)
        if not start < middle < stop or len(child.key) != stop-middle:
            raise RuntimeError("Factor/tree split interval mismatch")
        old_ref = record.ref
        left = self._slice_owner(old_ref, record.tokens, start, middle, f"edge-{new_parent.id}")
        try:
            right = self._slice_owner(old_ref, record.tokens, middle, stop, f"edge-{child.id}")
        except Exception:
            self.pool.retire_shared(left)
            raise
        # Core split copied the child's old binding into the new parent. Remove
        # those owners together, then publish two canonical edge bindings.
        record.tree.unregister_convreplay_logical_span(record.binding)
        self.candidates.discard(record.group)
        record.span_start, record.ref = middle, right
        record._tree_edge_key = child.key
        self._new_interval(record.tree, new_parent, record.tokens, start, middle,
                           left, record._extra_key, age=record.last_used)
        self._bind(record)
        self._index_record(record)
        self._release_owner(old_ref)
        self.tree_stats["split_intervals"] += 1
        self._changed()

    def _path(self, record, endpoint):
        if not record.valid or not 0 < endpoint <= len(record.tokens):
            return None
        chain, node = [], record.node
        while node.parent is not None:
            segment = self._node_records.get(node.id)
            if segment is None or not segment.valid:
                return None
            if node.component_data[ComponentType.FULL].value is None:
                return None
            chain.append(segment)
            node = node.parent
        chain.reverse()
        cursor, selected = 0, []
        for segment in chain:
            if segment.span_start != cursor:
                return None
            if cursor >= endpoint:
                break
            selected.append(segment)
            cursor = segment.span_stop
        return selected if cursor >= endpoint else None

    def valid(self, binding, endpoint):
        record = self.records.get(binding.group)
        return bool(record is not None and hasattr(record, "node_id")
                    and record.generation == binding.generation
                    and binding.source == 0 and endpoint <= binding.stop
                    and self._path(record, endpoint) is not None)

    def _compose(self, record, endpoint):
        chain = self._path(record, endpoint)
        if chain is None:
            raise ValueError("Factor prefix has a missing tree interval")
        pages = [None] * ((endpoint + 15) // 16)
        for segment in chain:
            start, stop = segment.span_start, min(endpoint, segment.span_stop)
            for page_index in range(start // 16, (stop + 15) // 16):
                source_index = page_index - segment.ref.source.token_length // 16
                # A deeper edge's boundary page includes the immutable copied
                # prefix before its fork; use it for the entire composed page.
                pages[page_index] = segment.ref.pages[source_index]
        if any(page is None for page in pages):
            raise RuntimeError("Composed Factor prefix contains a page hole")
        ref = self.pool.publish_page_view(
            self._descriptor(record.tokens, 0, endpoint, "lease"), pages)
        view = Record(record.group, record.tokens[:endpoint], PagedTokenSpan(self.pool, ref),
                      record.generation, valid=True)
        view.ref, view.tree, view._extra_key = ref, record.tree, record._extra_key
        self.tree_stats["composed_views"] += 1
        return view, chain

    def acquire(self, rid, group, endpoint):
        previous = self.leases.get(rid)
        if previous is not None and previous.group == group and len(previous.slots) == endpoint:
            return True
        record = self.records.get(group)
        if record is None or not hasattr(record, "node_id") or not self.valid(record.binding, endpoint):
            if previous is not None:
                # Callers currently ignore False; do not silently restore a
                # changed route through the previous, possibly shorter view.
                raise ValueError("Rematched Factor route is no longer available")
            return False
        view, chain = self._compose(record, endpoint)
        try:
            self.pool.acquire(view.ref)
        except Exception:
            self._release_owner(view.ref)
            raise
        view.readers = 1
        self.leases[rid] = view
        if previous is not None:
            self._release_record(previous)
        self._clock += 1
        for segment in chain:
            segment.last_used = self._clock
        self._dirty = True
        return True

    def _release_record(self, record):
        self.pool.release_reader(record.ref)
        record.readers -= 1
        if record.readers == 0:
            self._release_owner(record.ref)
            self.tree_stats["released_views"] += 1
        self._dirty = True

    def _drop(self, record):
        if hasattr(record, "node_id"):
            raise RuntimeError("Tree interval ownership must retire through its node")
        self.records.pop(record.group, None)
        self._release_owner(record.ref)

    def publish(self, tree, req, tokens):
        started = time.perf_counter()
        capture = self.pending.get(req.rid)
        if capture is None:
            continuation = self.continuations.get(req.rid)
            if continuation is not None and len(tokens) > len(continuation.tokens):
                # A capacity-skipped chunk advanced the working State but did
                # not extend Factor coverage. No old view may back that gap.
                self.release(req.rid)
            return
        stop = len(capture.tokens)
        if tuple(tokens[:stop]) != capture.tokens:
            raise RuntimeError("Tree Factor publication content mismatch")
        match = tree.match_prefix(MatchPrefixParams(
            key=RadixKey(array("q", capture.tokens), req.extra_key),
            convreplay_restore_endpoint=stop))
        if not match.convreplay_restore_accepted:
            raise RuntimeError("Tree Factor publication lacks Full-KV")
        capture.ref = self.pool.mark_ready(capture.ref)
        capture.slots.ref = capture.ref
        nodes, node = [], tree.tree_core.node_by_id(match.last_device_node)
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        cursor = 0
        for node in reversed(nodes):
            end = cursor + len(node.key)
            existing = self._node_records.get(node.id)
            if existing is None:
                ref = self._slice_owner(capture.ref, capture.tokens, cursor, end, f"edge-{node.id}")
                self._new_interval(tree, node, capture.tokens, cursor, end, ref, req.extra_key)
            else:
                if (existing.span_start, existing.span_stop) != (cursor, end):
                    raise RuntimeError("Published Factor interval no longer matches its tree edge")
                self.tree_stats["publication_duplicate_tokens"] += end-cursor
            cursor = end
        if cursor != stop:
            raise RuntimeError("Tree Factor publication endpoint was not materialized in the tree")
        self.pending.pop(req.rid)
        self.records.pop(capture.group, None)
        previous = self.continuations.pop(req.rid, None)
        if previous is not None:
            self._release_record(previous)
        if stop < len(req.origin_input_ids):
            self.pool.acquire(capture.ref)
            capture.readers = 1
            self.continuations[req.rid] = capture
        else:
            self._release_owner(capture.ref)
            self.tree_stats["capture_refs_retired"] += 1
        self._changed()
        self._drain()
        self.stats["published"] += 1
        self.stats["publish_ms"] += (time.perf_counter()-started)*1000

    def _factor_leaf(self, record):
        return not any(child.id in self._node_records for child in record.node.children.values())

    def retire_node(self, node_or_group):
        record = (self.records.get(node_or_group) if isinstance(node_or_group, str)
                  else self._node_records.get(getattr(node_or_group, "id", node_or_group)))
        if record is None or not self._factor_leaf(record):
            return False
        if not self.pool.can_retire_shared(record.ref):
            return False
        self._withdraw(record)
        return True

    def _withdraw(self, record):
        record.valid = False
        self.records.pop(record.group, None)
        self._node_records.pop(record.node_id, None)
        self.candidates.discard(record.group)
        record.tree.unregister_convreplay_logical_span(record.binding)
        index = getattr(self, "coverage_index", None)
        if index is not None:
            index.invalidate(record.group)
        self._release_owner(record.ref)
        self.tree_stats["retired_intervals"] += 1
        self.stats["evicted"] += 1
        self._changed()

    def invalidate(self, binding):
        record = self.records.get(binding.group)
        if record is None or record.generation != binding.generation:
            return
        if not hasattr(record, "node_id"):
            return
        # KV-path invalidation cannot leave routable descendants across a gap.
        stack, victims = [record.node], []
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            candidate = self._node_records.get(node.id)
            if candidate is not None:
                victims.append(candidate)
        for candidate in reversed(victims):
            self._withdraw(candidate)

    def _maintain_candidates(self):
        start = time.perf_counter()
        if self.value_adapter.refresh():
            self._cost_version += 1
            self._dirty = True
        if self._dirty:
            live = set()
            for record in self._node_records.values():
                live.add(record.group)
                pages = self._reclaim_pages(record)
                if not self._factor_leaf(record) or not pages or not self.pool.can_retire_shared(record.ref):
                    self.candidates.discard(record.group)
                    continue
                action = ReclaimAction(record.group, record.generation, 0, pages,
                                       self.value_adapter.loss(record, 0),
                                       self._cost_version, record.last_used)
                self.candidates.replace(record.group, (action,))
                self.tree_stats["candidate_updates"] += 1
            self._dirty = False
        self.tree_stats["candidate_maintenance_ms"] += (time.perf_counter()-start)*1000

    def _reclaim_pages(self, record, keep_tokens=0):
        # publish_page_view rejects duplicate physical pages in every owner.
        offset = (keep_tokens - record.ref.source.token_length) // 16 if keep_tokens else 0
        pages = record.ref.pages[offset:]
        return sum(self.pool._cache_refs[p] == 1 and self.pool._reader_refs[p] == 0
                   for p in pages)

    def _reclaim_snapshot(self, record):
        return (record.group, record.generation, record.valid, record.tokens, record.span_start,
                record.span_stop, record.ref, record.binding, record.last_used,
                record.node.parent.id, tuple(record.node.key.token_ids),
                self._ownership_version, self._cost_version,
                tuple((p, self.pool._cache_refs.get(p), self.pool._reader_refs.get(p))
                      for p in record.ref.pages))

    def _tail_fallback(self, reason):
        self.tail_reclaim_reason = reason
        self.tail_stats["fallbacks"] += 1
        self.tail_stats["fallback_" + reason] += 1

    def _select_tail(self, record, action, required_pages):
        self.tail_stats["attempts"] += 1
        tree = record.tree
        can_split = getattr(tree, "can_split_node_for_maintenance", None)
        split = getattr(tree, "split_node_for_maintenance", None)
        if not callable(can_split) or not callable(split):
            self._tail_fallback("capability")
            return action
        if action.loss_ms is None:
            self._tail_fallback("unknown_loss")
            return action
        alignment = math.lcm(16, tree.page_size)
        desired = min(required_pages + self.tail_reclaim_headroom_pages, action.expected_pages)
        # k is an absolute endpoint; the facade receives an edge-relative length.
        pages = 0
        for offset in range(len(record.ref.pages) - 1, -1, -1):
            page = record.ref.pages[offset]
            pages += int(self.pool._cache_refs[page] == 1 and self.pool._reader_refs[page] == 0)
            k = record.ref.source.token_length + offset * 16
            if record.span_start < k < record.span_stop and k % alignment == 0 and pages >= desired:
                if not can_split(record.node_id, k - record.span_start):
                    self._tail_fallback("split_rejected")
                    return action
                loss = self.value_adapter.loss(record, k)
                if loss is None:
                    self._tail_fallback("unknown_loss")
                    return action
                if not math.isfinite(loss) or loss < 0:
                    self._tail_fallback("invalid_loss")
                    return action
                if loss > action.loss_ms:
                    self._tail_fallback("higher_loss")
                    return action
                self.tail_stats["selected"] += 1
                self.tail_reclaim_reason = "selected"
                self._selected_tail_request = (required_pages, desired, self.tail_reclaim_headroom_pages)
                return replace(action, keep_tokens=k, expected_pages=pages, loss_ms=loss)
        self._tail_fallback("geometry")
        return action

    def select_reclaim_record(self, required_pages):
        self._selected_action = self._selected_snapshot = None
        self._selected_plan = self._selected_whole_action = None
        self._selected_tail_request = None
        self.tail_reclaim_reason = None
        if required_pages <= 0:
            return None
        self._maintain_candidates()

        def valid(action):
            record = self.records.get(action.group)
            accepted = bool(record and record.generation == action.generation
                            and self._factor_leaf(record)
                            and self.pool.can_retire_shared(record.ref))
            if not self.tail_reclaim_enabled:
                return accepted
            accepted = bool(accepted and record.valid and record.last_used == action.recency
                            and action.value_version == self._cost_version
                            and self._reclaim_pages(record) == action.expected_pages)
            if not accepted:
                self._dirty = True
            return accepted

        self._selected_action = self.candidates.select(required_pages, valid)
        if self._selected_action is not None:
            record = self.records[self._selected_action.group]
            if not self.tail_reclaim_enabled:
                return record
            self._selected_whole_action = self._selected_action
            snapshot = self._reclaim_snapshot(record)
            if self.tail_reclaim_enabled and self._selected_action.expected_pages > required_pages:
                self._selected_action = self._select_tail(record, self._selected_action, required_pages)
            if snapshot != self._reclaim_snapshot(record):
                self._reject_reclaim("Tree Factor candidate changed during selection")
            self._selected_snapshot = snapshot
            self._selected_plan = self._selected_action
            return record
        # Boundary pages can be jointly owned by an unlocked leaf and parent.
        # Removing a zero-yield leaf may expose the parent as the next candidate.
        for record in sorted(self._node_records.values(), key=lambda r: (r.last_used, r.node_id)):
            if (self._factor_leaf(record) and not self.pool.has_readers(record.ref)
                    and (not self.tail_reclaim_enabled or self._reclaim_pages(record) == 0)):
                self.tree_stats["zero_yield_fallbacks"] += 1
                if self.tail_reclaim_enabled:
                    self._selected_snapshot = self._reclaim_snapshot(record)
                return record
        return None

    def _reject_reclaim(self, message):
        self.tail_stats["execution_rejections"] += 1
        self._selected_action = self._selected_snapshot = None
        self._selected_plan = self._selected_whole_action = None
        self._selected_tail_request = None
        self._dirty = True
        raise RuntimeError(message)

    def reclaim_record(self, record, required_pages):
        # The default whole-leaf path does not pay for experimental cut validation.
        if not self.tail_reclaim_enabled:
            if not self.retire_node(record.group):
                raise RuntimeError("Tree Factor reclaim candidate changed before execution")
            return
        action = self._selected_action
        if self.tail_reclaim_enabled and self._selected_snapshot is None:
            self._reject_reclaim("Tree Factor tail reclaim requires a selected action")
        if self.tail_reclaim_enabled and self.value_adapter.refresh():
            self._cost_version += 1
            self._dirty = True
        if (self.records.get(record.group) is not record or not record.valid
                or not self._factor_leaf(record) or not self.pool.can_retire_shared(record.ref)):
            self._reject_reclaim("Tree Factor reclaim candidate changed before execution")
        if (self._selected_snapshot is not None
                and self._selected_snapshot != self._reclaim_snapshot(record)):
            self._reject_reclaim("Tree Factor reclaim snapshot changed before execution")
        if action != self._selected_plan:
            self._reject_reclaim("Tree Factor reclaim plan changed before execution")
        if action is not None and (action.group != record.group
                or action.generation != record.generation
                or action.recency != record.last_used or action.value_version != self._cost_version
                or self._selected_snapshot is None):
            self._reject_reclaim("Tree Factor reclaim action changed before execution")
        k = action.keep_tokens if action is not None else 0
        if k:
            tail_request = self._selected_tail_request
            whole = self._selected_whole_action
            if (not isinstance(tail_request, tuple) or len(tail_request) != 3
                    or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                               for v in tail_request)
                    or whole is None or tail_request[0] != required_pages
                    or not required_pages <= tail_request[1] <= whole.expected_pages
                    or tail_request[1] > action.expected_pages):
                self._reject_reclaim("Tree Factor tail reclaim receipt is no longer legal")
            tree = record.tree
            can_split = getattr(tree, "can_split_node_for_maintenance", None)
            split = getattr(tree, "split_node_for_maintenance", None)
            if (not record.span_start < k < record.span_stop
                    or k % math.lcm(16, tree.page_size)
                    or not callable(can_split) or not callable(split)
                    or not can_split(record.node_id, k - record.span_start)
                    or required_pages <= 0 or action.expected_pages < required_pages):
                self._reject_reclaim("Tree Factor tail split is no longer legal")
        expected = self._reclaim_pages(record, k)
        if action is not None and expected != action.expected_pages:
            self._reject_reclaim("Tree Factor reclaim page yield changed before execution")
        if (self._selected_snapshot is not None
                and self._selected_snapshot != self._reclaim_snapshot(record)):
            self._reject_reclaim("Tree Factor reclaim changed during execution validation")
        before = self.pool.available_pages
        start, stop = record.span_start, record.span_stop
        old_pages, age = record.ref.pages, record.last_used
        whole = self._selected_whole_action
        tail_request = self._selected_tail_request
        self._selected_action = self._selected_snapshot = None
        self._selected_plan = self._selected_whole_action = None
        self._selected_tail_request = None
        if k:
            parent_id = split(record.node_id, k - start)
            left = self._node_records.get(parent_id)
            offset = (k - start // 16 * 16) // 16
            # on_node_split must publish exactly the approved two page views.
            if (left is None or left.span_start != start or left.span_stop != k
                    or left.ref.pages != old_pages[:offset]
                    or left.last_used != age or record.last_used != age
                    or self._node_records.get(record.node_id) is not record
                    or record.span_start != k or record.span_stop != stop
                    or record.ref.pages != old_pages[offset:]
                    or record.node.parent.id != parent_id
                    or self.pool.available_pages != before):
                self._reject_reclaim("Tree Factor maintenance split violated the selected interval")
        if not self.retire_node(record.group):
            self._reject_reclaim("Tree Factor reclaim candidate changed during execution")
        actual = self.pool.available_pages - before
        if actual != expected:
            self.tail_stats["page_count_mismatches"] += 1
            self._reject_reclaim("Tree Factor reclaim physical page count mismatch")
        if k:
            original_required, target, requested_spare = tail_request
            self.tail_stats["trims"] += 1
            self.tail_stats["expected_pages"] += expected
            self.tail_stats["freed_pages"] += actual
            self.tail_stats["retained_tokens"] += k - start
            self.tail_stats["trimmed_tokens"] += stop - k
            self.tail_stats["whole_expected_pages"] += whole.expected_pages
            self.tail_stats["whole_loss_ms"] += whole.loss_ms
            self.tail_stats["tail_loss_ms"] += action.loss_ms
            self.tail_reclaim_last_trim = dict(group=record.group, start=start, stop=stop,
                keep_tokens=k, trim_start=k, trim_stop=stop,
                expected_pages=expected, freed_pages=actual, loss_ms=action.loss_ms,
                original_required_pages=original_required, target_pages=target,
                actual_pages=actual, requested_spare_pages=requested_spare,
                actual_spare_pages=max(0, actual - original_required),
                whole_expected_pages=whole.expected_pages, whole_loss_ms=whole.loss_ms,
                retained_group=left.group, retained_generation=left.generation)

    def prepare(self, requests):
        self._drain()
        self._maintain_candidates()
        return super().prepare(requests)

    def clear(self):
        if self.leases or self.pending or self.continuations:
            raise RuntimeError("Tree Factor flush requires drained requests")
        if any(self.pool.has_readers(r.ref) for r in self._node_records.values()):
            raise RuntimeError("Tree Factor flush requires drained readers")
        for record in sorted(tuple(self._node_records.values()), key=lambda r: -r.span_stop):
            self._withdraw(record)
        self._drain()
        if self._deferred_refs:
            raise RuntimeError("Tree Factor flush retained pinned ownership")
        self.records.clear()
        self.candidates.clear()
        self._selected_action = self._selected_snapshot = None
        self._selected_plan = self._selected_whole_action = None
        self._selected_tail_request = None
        self.value_adapter.clear()
        self._dirty = True
        self.slots.fill_(-1)
        self.gate_slots.fill_(-1)
        self.tree_stats = dict.fromkeys(self.tree_stats, 0)
        self.tail_stats = dict.fromkeys(self.tail_stats, 0)
        self.tail_reclaim_reason = self.tail_reclaim_last_trim = None

    def report(self):
        used = self.capacity-len(self.free)
        token_bytes = self.spec.layers * (self.spec.conv_dim*self.spec.conv_dtype.itemsize
                        + self.spec.heads_v*(self.spec.gate_dtype.itemsize+self.spec.beta_dtype.itemsize))
        refs = [r.ref for r in self._node_records.values()]
        refs += [r.ref for r in (*self.pending.values(), *self.leases.values(), *self.continuations.values())]
        refs += list(self._deferred_refs.values())
        widths = {}
        for ref in refs:
            for i, page in enumerate(ref.pages):
                widths[page] = max(widths.get(page, 0), min(16, ref.token_length-i*16))
        unused = used-sum(widths.values())
        return dict(self.stats, reclaim_strategy="tree_intervals", tree_intervals=dict(self.tree_stats),
                    tail_reclaim_enabled=self.tail_reclaim_enabled,
                    tail_reclaim_headroom_pages=self.tail_reclaim_headroom_pages,
                    tail_reclaim_stats=dict(self.tail_stats),
                    tail_reclaim_reason=self.tail_reclaim_reason,
                    tail_reclaim_last_trim=self.tail_reclaim_last_trim,
                    reclaim_selection=self.candidates.selection_mode,
                    restore_mode=self.restore_mode, eviction_policy="node_cost",
                    reuse_batch_restore=self.reuse_batch_restore,
                    direct_graphs=len(self.direct_library.graphs) if self.direct_library else 0,
                    used_tokens=used, capacity_tokens=self.capacity, allocated_pages=used//16,
                    capture_mapping_capacity=self.slots.numel(), chunk_continuations=len(self.continuations),
                    resident_payload_bytes=used*token_bytes, peak_payload_bytes=self.stats["peak_tokens"]*token_bytes,
                    allocated_payload_bytes=self.capacity*token_bytes, unused_tail_tokens=unused,
                    unused_tail_payload_bytes=unused*token_bytes, live_records=len(self._node_records),
                    deferred_retire_records=len(self._deferred_refs),
                    ownership_unit="tree_edge_interval", request_views=len(self.leases),
                    candidate_table=self.candidates.report(), reclaim_value=self.value_adapter.report(),
                    interval_snapshot=[dict(node_id=r.node_id, group=r.group, start=r.span_start,
                                            stop=r.span_stop, pages=len(r.ref.pages), generation=r.generation)
                                       for r in self._node_records.values()],
                    limitations=["Factor leaf intervals only; no State-backed interior-hole eviction."])
