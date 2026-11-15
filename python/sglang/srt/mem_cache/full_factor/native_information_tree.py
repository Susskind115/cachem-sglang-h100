"""Opt-in native information reuse with the existing tuple/SHA256 Factor ABI.

The composing class initializes information_features (a frozenset) and
information_stats (a Counter). Keys here are chain, split and publish. R9 uses
the existing use_boundary_identity_reuse switch and operation-local memos.
Prepare may set capture._information_capture_source and provide the O(1)
_information_capture_matches(req, capture) helper for trusted standard Req
inputs. Unknown producers retain the baseline tuple content comparison.
The runtime must set requires_native_insert_result from the publish feature and
pass the result of the *same synchronous insert* to publish_from_insert. An
InsertResult alone does not prove which input produced it; results must never
be saved and replayed as content receipts.
"""

import time

from sglang.srt.mem_cache.full_factor.full_factor_cache import Record
from sglang.srt.mem_cache.full_factor.full_factor_paged_cache import PagedTokenSpan
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertResult, MatchPrefixParams, PrefixMatchEvidence,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.full_factor.reclaim_change_journal import RecordSplit
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType


class NativeInformationTreeMixin:
    def _information_fallback(self, operation, reason):
        self.information_stats[f"{operation}_fallback_{reason}"] += 1

    def acquire(self, rid, group, endpoint):
        if "chain" not in self.information_features:
            return super().acquire(rid, group, endpoint)
        previous = self.leases.get(rid)
        if previous is not None and previous.group == group and len(previous.slots) == endpoint:
            return True
        record = self.records.get(group)
        chain = None
        if record is not None and hasattr(record, "node_id"):
            binding = record.binding
            if self.records.get(binding.group) is not record:
                self._information_fallback("chain", "binding_record")
                return super().acquire(rid, group, endpoint)
            if (record.generation == binding.generation and binding.source == 0
                    and endpoint <= binding.stop):
                chain = self._path(record, endpoint)
                self.information_stats["chain_path_calls"] += 1
        if chain is None:
            if previous is not None:
                raise ValueError("Rematched Factor route is no longer available")
            return False
        view, chain = self._compose(record, endpoint, chain=chain)
        try:
            self.pool.acquire(view.ref)
        except Exception:
            self._release_owner(view.ref)
            raise
        view.readers = 1
        self.leases[rid] = view
        if previous is not None:
            self._release_record(previous)
        self._touch_chain(chain)
        self._log_lease(rid=rid, endpoint=endpoint, chain=chain, rematch=previous is not None)
        self._dirty = True
        self.information_stats["chain_second_paths_avoided"] += 1
        return True

    def _compose(self, record, endpoint, *, chain=None):
        if "chain" not in self.information_features:
            return super()._compose(record, endpoint)
        if chain is None:
            chain = self._path(record, endpoint)
            self.information_stats["chain_path_calls"] += 1
        if chain is None:
            raise ValueError("Factor prefix has a missing tree interval")
        pages = [None] * ((endpoint + 15) // 16)
        for segment in chain:
            start, stop = segment.span_start, min(endpoint, segment.span_stop)
            for page_index in range(start // 16, (stop + 15) // 16):
                source_index = page_index - segment.ref.source.token_length // 16
                pages[page_index] = segment.ref.pages[source_index]
        if any(page is None for page in pages):
            raise RuntimeError("Composed Factor prefix contains a page hole")
        memo = None
        if self.use_boundary_identity_reuse:
            memo = record.tokens, {}
            first, last = chain[0], chain[-1]
            first_identities = {}
            if self._has_boundary_receipt(first):
                first_identities = self._boundary_memo(first.tokens, first.ref)[1]
                source = first_identities.get(0)
                if source is not None:
                    memo[1][0] = source
            if (endpoint == last.span_stop and self._has_boundary_receipt(last)
                    and (last.tokens is record.tokens
                         or last.tokens == record.tokens[:last.span_stop])):
                memo[1].update(first_identities if last is first
                               else self._boundary_memo(record.tokens, last.ref)[1])
        ref = self.pool.publish_page_view(
            self._descriptor(record.tokens, 0, endpoint, "lease", boundary_memo=memo,
                             integer_tokens=getattr(record, "_validated_tokens", None) is record.tokens), pages)
        view = Record(record.group, record.tokens[:endpoint], PagedTokenSpan(self.pool, ref),
                      record.generation, valid=True)
        view.ref, view.tree, view._extra_key = ref, record.tree, record._extra_key
        if self.use_native_sequence_identity and getattr(record, "_validated_tokens", None) is record.tokens:
            view._validated_tokens = view.tokens
        self.tree_stats["composed_views"] += 1
        return view, chain

    def on_node_split(self, new_parent, child):
        try:
            return self._split_information_node(new_parent, child)
        except BaseException:
            if self.use_event_coverage:
                self.value_adapter.invalidate_coverage()
            raise

    def _split_information_node(self, new_parent, child):
        if "split" not in self.information_features:
            return super().on_node_split(new_parent, child)
        record = self._node_records.get(child.id)
        if record is None:
            return super().on_node_split(new_parent, child)
        start, stop = record.span_start, record.span_stop
        middle = stop - len(child.key)
        # The old interval is the producer's geometry, before core replaced key.
        if (record.tokens is not getattr(record, "_tree_prefix_tokens", None)
                or len(record.tokens) != stop
                or len(record._tree_edge_key) != stop - start
                or child.parent is not new_parent
                or len(new_parent.key) != middle - start
                or new_parent.key.extra_key != record._extra_key
                or child.key.extra_key != record._extra_key):
            self._information_fallback("split", "unproven_geometry")
            return super().on_node_split(new_parent, child)
        self._frontier_event("split", new_parent, child)
        if not start < middle < stop:
            raise RuntimeError("Factor/tree split interval mismatch")
        self.information_stats["split_depth_walks_avoided"] += 1
        old_ref = record.ref
        memo = (self._boundary_memo(record.tokens, old_ref)
                if self.use_boundary_identity_reuse and self._has_boundary_receipt(record)
                else None)
        left = self._slice_owner(old_ref, record.tokens, start, middle, f"edge-{new_parent.id}",
                                 boundary_memo=memo,
                                 integer_tokens=getattr(record, "_validated_tokens", None) is record.tokens)
        try:
            right = self._slice_owner(old_ref, record.tokens, middle, stop, f"edge-{child.id}",
                                      boundary_memo=memo,
                                      integer_tokens=getattr(record, "_validated_tokens", None) is record.tokens)
        except Exception:
            self.pool.retire_shared(left)
            raise
        # Keep baseline owner/binding/frontier order, including its fail-stop
        # behavior: an exception here cannot roll back the native core split.
        record.tree.unregister_convreplay_logical_span(record.binding)
        self.candidates.discard(record.group)
        record.span_start, record.ref = middle, right
        if self.use_boundary_identity_reuse:
            record._tree_boundary_ref = right
        record._tree_edge_key = child.key
        left_record = self._new_interval(
            record.tree, new_parent, record.tokens, start, middle,
            left, record._extra_key, age=record.last_used,
            source_record=record, emit_change=False)
        self._inherit_factor_uses(left_record, record)
        self._bind(record)
        self._index_record(record)
        self._release_owner(old_ref)
        self.tree_stats["split_intervals"] += 1
        self._changed()
        self._frontier_event("settled")
        self._append_change_event(RecordSplit(
            record.group, left_record.group, record.group,
            left_record.tokens, record.tokens))

    def _information_insert_path(self, tree, req, result):
        """One fresh path; do not consume cached maps possibly predating a split."""
        core = tree.tree_core
        node = core.node_by_id(result.last_device_node)
        nodes = []
        while node is not core.root_node:
            if (node.parent is None or node.key.is_bigram
                    or core.node_by_id(node.id) is not node
                    or node.key.extra_key != req.extra_key
                    or len(node.key) <= 0
                    or node.parent.children.get(node.key.child_key(tree.page_size)) is not node):
                raise ValueError("Factor insert endpoint is detached or incompatible")
            full = node.component_data[ComponentType.FULL].value
            if full is None or len(full) != len(node.key):
                raise RuntimeError("Tree Factor publication lacks Full-KV")
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        self.information_stats["publish_insert_paths"] += 1
        return nodes

    def _information_finalize_insert_match(self, tree, capture, req, nodes, stop):
        # INSERT_END does not implement MATCH_END recency or finalizers. Reuse
        # the native postprocessor, with the already-resolved full path. This
        # deliberately retains its tensor assembly and recency ancestor walk.
        params = MatchPrefixParams(key=RadixKey(capture.tokens, req.extra_key),
                                   convreplay_restore_endpoint=stop)
        chunks = [node.component_data[ComponentType.FULL].value for node in nodes]
        node = nodes[-1]
        match = tree.tree_core._match_post_processor(
            params, chunks, node, node, len(chunks), stop, None, True,
            PrefixMatchEvidence(stop, "query_limit"))
        tree._apply_cache_actions(match.cache_actions)
        for component in tree._components_tuple:
            match = component.finalize_match_result_in_cache(params, match)
        if match.cache_actions:
            raise RuntimeError("Factor publication finalizer emitted cache actions")
        if not match.convreplay_restore_accepted or match.last_device_node != node.id:
            raise RuntimeError("Factor publication finalizer changed the native endpoint")

    def publish_from_insert(self, tree, req, tokens, result):
        try:
            return self._publish_information_insert(tree, req, tokens, result)
        except BaseException:
            if self.use_event_coverage:
                self.value_adapter.invalidate_coverage()
            raise

    def _publish_information_insert(self, tree, req, tokens, result):
        """Consume only the paired, completed synchronous insert; otherwise rematch.

        Incomplete native ranges retain baseline materialization/Full-KV errors.
        Unsupported component/session policies must use that path too, rather
        than assuming insert already performed the removed match's side effects.
        """
        if self._reclaim_candidate_reuse is not None:
            self._reclaim_candidate_reuse.invalidate_leaves()
        if "publish" not in self.information_features:
            return super().publish(tree, req, tokens)
        started = time.perf_counter()
        capture = self.pending.get(req.rid)
        if capture is None:
            return super().publish(tree, req, tokens)

        def fallback(reason):
            self._information_fallback("publish", reason)
            # Baseline times its own body. Account only for our preceding work.
            self.stats["publish_ms"] += (time.perf_counter() - started) * 1000
            return super(NativeInformationTreeMixin, self).publish(tree, req, tokens)

        stop = len(capture.tokens)
        receipt = getattr(capture, "_information_capture_source", None)
        matches = getattr(self, "_information_capture_matches", None)
        if receipt is not None and matches is not None:
            if not matches(req, capture):
                raise ValueError("Factor publication capture input/namespace/range changed")
            # The synchronous on-insert producer owns the tokens/result pairing.
            # Req's trusted array must not be mutated during this borrowed range.
            self.information_stats["publish_capture_checks_inherited"] += 1
        elif tuple(tokens[:stop]) != capture.tokens:
            raise RuntimeError("Tree Factor publication content mismatch")
        else:
            self.information_stats["publish_capture_tuple_checks"] += 1
        core = tree.tree_core
        if (tree.disable or core.enable_hicache or core.is_eagle
                or set(core.component_types) != {ComponentType.FULL, ComponentType.MAMBA}
                or getattr(tree, "enable_session_radix_cache", False)):
            return fallback("unsupported_match_side_effects")
        if not isinstance(result, InsertResult) or result.last_device_node is None:
            return fallback("missing_insert_result")
        if result.cache_actions or core.has_ongoing_insert():
            return fallback("unfinished_insert")
        if (type(result.prefix_len) is not int or type(result.total_len) is not int
                or not 0 <= result.prefix_len <= len(tokens)
                or result.total_len not in (0, len(tokens))):
            return fallback("insert_range")
        nodes = self._information_insert_path(tree, req, result)
        depth = sum(len(node.key) for node in nodes)
        if (stop <= 0 or depth != stop or len(tokens) != stop
                or stop % tree.page_size):
            return fallback("effective_endpoint")
        cursor = 0
        for node in nodes:
            end = cursor + len(node.key)
            existing = self._node_records.get(node.id)
            if existing is not None and (
                    existing.tree is not tree or not existing.valid
                    or existing._extra_key != req.extra_key
                    or (existing.span_start, existing.span_stop) != (cursor, end)
                    or not self.pool.is_live(existing.ref)):
                raise RuntimeError("Published Factor interval no longer matches its tree edge")
            cursor = end
        self._information_finalize_insert_match(tree, capture, req, nodes, stop)
        boundary_receipt = getattr(capture, "_boundary_capture_receipt", None)
        proven = (self.use_boundary_identity_reuse and boundary_receipt is not None
                  and boundary_receipt[0] is capture.tokens and boundary_receipt[1] is capture.ref)
        capture.ref = self.pool.mark_ready(capture.ref)
        capture.slots.ref = capture.ref
        memo = self._boundary_memo(capture.tokens, capture.ref) if proven else None
        cursor, installed = 0, []
        try:
            for node in nodes:
                end = cursor + len(node.key)
                if node.id not in self._node_records:
                    ref = self._slice_owner(capture.ref, capture.tokens, cursor, end,
                                            f"edge-{node.id}", boundary_memo=memo,
                                            integer_tokens=getattr(capture, "_validated_tokens", None) is capture.tokens)
                    installed.append((node, ref))
                    self._new_interval(tree, node, capture.tokens, cursor, end, ref,
                                       req.extra_key, source_record=capture)
                else:
                    self.tree_stats["publication_duplicate_tokens"] += end - cursor
                cursor = end
        except Exception:
            if self.use_lightweight_split_publish and self._reclaim_static_facts is not None:
                self._reclaim_static_facts.clear("publish_exception")
            for node, ref in reversed(installed):
                owner = self._node_records.get(node.id)
                if owner is not None and owner.ref is ref:
                    self._withdraw(owner)
                else:
                    self._release_owner(ref)
            self._drain()
            self.information_stats["publish_owner_rollbacks"] += 1
            raise
        self._publish_branch_evidence(req, nodes)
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
        self._frontier_event("settled")
        self._drain()
        self.information_stats["publish_rematches_avoided"] += 1
        self.stats["published"] += 1
        self.stats["publish_ms"] += (time.perf_counter() - started) * 1000
