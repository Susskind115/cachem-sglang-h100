"""Canonical Factor ownership on UnifiedTree intervals, with request-only views.

Nodes own aligned page views of their edge, including partial boundary pages.
Request leases assemble source-zero prefix refs; existing restore/capture kernels
consume them without one launch per tree edge. The first policy reclaims Factor
leaves only; State-backed interior holes are deliberately not enabled here.
"""

from array import array
from collections import Counter, OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
import logging
import math
import os
import time

from sglang.srt.mem_cache.full_factor.factor_reclaim_candidates import CandidateTable
from sglang.srt.mem_cache.full_factor.factor_reclaim_candidates import ReclaimAction
from sglang.srt.mem_cache.full_factor import tree_reclaim_policy
from sglang.srt.mem_cache.full_factor.factor_reclaim_value import FactorReclaimValueAdapter
from sglang.srt.mem_cache.full_factor.full_factor_cache import Record
from sglang.srt.mem_cache.full_factor.full_factor_paged_cache import PagedFullFactorCache, PagedTokenSpan
from sglang.srt.mem_cache.base_prefix_cache import ConvReplayLogicalSpanBinding, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayFactorDescriptor
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.full_factor.reclaim_change_journal import (
    CoverageReset,
    RecordPublished,
    RecordSplit,
    RecordWithdrawn,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

logger = logging.getLogger(__name__)


KEY = "convreplay_logical_span"


class TreeFullFactorCache(PagedFullFactorCache):
    default_reclaim_context = "reference"
    use_boundary_identity_reuse = False
    use_reclaim_snapshot_reuse = False
    use_ready_position_reuse = False
    use_lightweight_withdraw_delta = False
    use_lightweight_split_publish = False
    use_event_coverage = False
    reclaim_snapshot_diagnostics = False

    def __init__(self, *args, value_adapter=None, reclaim_selection="sequential",
                 tail_reclaim=True, tail_reclaim_headroom_pages=8,
                 reclaim_context=None, **kwargs):
        supported_selections = (
            "sequential", "satisfying", "bounded_cover", "tree_lru", "tree_lru_tail")
        if reclaim_selection not in supported_selections:
            raise ValueError("invalid reclaim selection")
        tree_lru_reclaim = reclaim_selection == "tree_lru"
        tree_lru_tail_reclaim = reclaim_selection == "tree_lru_tail"
        if (tree_lru_reclaim
                and (reclaim_context not in (None, "reference")
                     or tail_reclaim_headroom_pages != 0)):
            raise ValueError("tree_lru requires reference context and no tail headroom")
        if (tree_lru_tail_reclaim
                and (reclaim_context not in (None, "reference") or not tail_reclaim)):
            raise ValueError("tree_lru_tail requires reference context and tail reclaim")
        if reclaim_context is None:
            reclaim_context = self.default_reclaim_context
        candidate_modes = ("reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible")
        if reclaim_context not in ("reference", "reuse", "reuse_facts", "reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared", *candidate_modes):
            raise ValueError("invalid reclaim_context")
        if (not isinstance(tail_reclaim_headroom_pages, int)
                or isinstance(tail_reclaim_headroom_pages, bool)
                or tail_reclaim_headroom_pages < 0):
            raise ValueError("tail_reclaim_headroom_pages must be a nonnegative int, not bool")
        super().__init__(*args, **kwargs)
        self.reclaim_context = reclaim_context
        self._source_mapped_detail = os.environ.get("DEFERIX_SOURCE_MAPPED_PROFILE") == "on"
        self._source_mapped_event_counts = Counter()
        self._reclaim_tree_facts = None
        self._reclaim_static_facts = None
        self.reclaim_fact_stats = Counter()
        self._node_records = {}
        self._deferred_refs = OrderedDict()
        self._clock = 0
        # Factor LFU: per-record touch counts halve lazily once per epoch of
        # ``factor_lfu_halving_restores`` leases, so old popularity fades.
        self._lfu_epoch = 0
        self._lfu_leases = 0
        self._cost_version = 0
        self._clear_reclaim_selection()
        self._ownership_version = 0
        self.tail_reclaim_enabled = not tree_lru_reclaim and bool(tail_reclaim)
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
        self.tree_lru_reclaim = tree_lru_reclaim
        self.tree_lru_tail_reclaim = tree_lru_tail_reclaim
        self.tree_lru_stats = dict.fromkeys((
            "calls", "ranked_candidates", "eligibility_checks", "selected",
            "zero_yield_selected", "scan_ms",
        ), 0)
        self.candidates = CandidateTable(
            selection_mode=(
                "sequential" if self.tree_lru_reclaim or self.tree_lru_tail_reclaim
                else reclaim_selection),
            lookahead=16 if reclaim_selection == "bounded_cover" else 8,
            stable_order=reclaim_context in candidate_modes)
        self.value_adapter = value_adapter or FactorReclaimValueAdapter(self)
        self.tree_stats = dict.fromkeys((
            "installed_intervals", "split_intervals", "retired_intervals",
            "composed_views", "released_views", "candidate_updates",
            "candidate_maintenance_ms", "owned_pages_freed", "zero_yield_fallbacks",
            "capture_refs_retired", "publication_duplicate_tokens",
        ), 0)
        self._reclaim_candidate_reuse = None
        if reclaim_context in candidate_modes:
            from sglang.srt.mem_cache.full_factor.reclaim_candidate_reuse import ReclaimCandidateReuse

            self._reclaim_candidate_reuse = ReclaimCandidateReuse(
                self, short_circuit=reclaim_context != "reuse_candidates",
                eligible_dependencies=reclaim_context == "reuse_candidates_eligible")
        if reclaim_context == "reuse_candidates_eligible":
            from sglang.srt.mem_cache.full_factor.reclaim_static_facts import ReclaimStaticFacts

            self._reclaim_static_facts = ReclaimStaticFacts(self)
        self._tree_lru_frontier = None
        if tree_lru_reclaim or tree_lru_tail_reclaim:
            from .factor_leaf_frontier import FactorLeafFrontier

            self._tree_lru_frontier = FactorLeafFrontier(store=self)

    def state_reclaim_scope(self):
        if self.use_event_coverage and self.reclaim_context != "reference" and (
                self._reclaim_candidate_reuse is not None
                or self.reclaim_context in ("reuse_local", "reuse_local_cold", "reuse_shared")):
            # The tree scope refreshes dynamic proofs and handles true nesting.
            # A second adapter scope would discard still-valid coverage owners.
            return self.reclaim_scope()
        return super().state_reclaim_scope()

    @contextmanager
    def reclaim_scope(self):
        adapter = self.value_adapter
        if self._source_mapped_detail:
            self._source_mapped_event_counts.clear()
        snapshot_scope = getattr(adapter, "_snapshot_scope_reuse", None)
        if snapshot_scope is not None:
            snapshot_scope.invalidate("nested")
        previous = getattr(adapter, "_incremental_records_scope", None)
        if previous is not None:
            previous.disable("nested")
        previous_delta = getattr(self, "_lightweight_withdraw_delta", None)
        if self.use_lightweight_withdraw_delta:
            self._lightweight_withdraw_delta = {
                "valid": previous_delta is None,
                "pending": None,
                "deleted_groups": [],
                "deleted_nodes": [],
                "deleted_pages": [],
                "applied": False,
                "tree_facts_applied": False,
                "capture_records_applied": False,
                "candidate_proof_applied": False,
                "cold_inputs_applied": False,
                "cold_deleted_groups": set(),
                "changed_groups": set(),
                "dynamic_token": None,
                "ready_key": None,
                "ready_positions": {},
                "record_key": None,
            }
        if not getattr(adapter, "use_incremental_records", False):
            try:
                with self._reclaim_scope_body():
                    yield
            except BaseException:
                delta = getattr(self, "_lightweight_withdraw_delta", None)
                if delta is not None:
                    delta["valid"] = False
                raise
            finally:
                self._lightweight_withdraw_delta = previous_delta
            return
        frame = IncrementalRecordsScope(adapter)
        adapter._incremental_records_scope = frame
        if previous is not None:
            frame.disable("nested")
        try:
            with frame.observe(), self._reclaim_scope_body():
                yield
        except BaseException:
            frame.disable("exception")
            raise
        finally:
            frame.close()
            adapter._incremental_records_scope = previous
            self._lightweight_withdraw_delta = previous_delta

    def _lightweight_withdraw_event(self, event, *args):
        delta = getattr(self, "_lightweight_withdraw_delta", None)
        if delta is None or not delta["valid"]:
            return
        if event == "withdraw" and len(args) == 1:
            if delta["pending"] is not None:
                delta["valid"] = False
                return
            record = args[0]
            delta["pending"] = record, record.group, record.node_id, record.ref
            return
        if event == "settled" and not args:
            pending = delta["pending"]
            if pending is None:
                delta["valid"] = False
                return
            record, group, node_id, ref = pending
            if (self.records.get(group) is record
                    or self._node_records.get(node_id) is record):
                delta["valid"] = False
                return
            delta["deleted_groups"].append(group)
            delta["deleted_nodes"].append(node_id)
            delta["deleted_pages"].extend(getattr(ref, "pages", ()))
            delta["pending"] = None
            delta["applied"] = False
            delta["tree_facts_applied"] = False
            delta["capture_records_applied"] = False
            delta["candidate_proof_applied"] = False
            delta["cold_inputs_applied"] = False
            delta["changed_groups"].clear()
            return
        if event in ("new_interval", "split"):
            delta["valid"] = False

    def lightweight_withdraw_delta(self):
        delta = getattr(self, "_lightweight_withdraw_delta", None)
        if (delta is None or not delta["valid"] or delta["pending"] is not None
                or not delta["deleted_groups"]):
            return None
        return delta

    @contextmanager
    def _reclaim_scope_body(self):
        if self.reclaim_context == "reference":
            with super().reclaim_scope():
                yield
            return
        adapter = self.value_adapter
        previous = adapter.use_reclaim_group_reuse
        previous_facts = self._reclaim_tree_facts
        facts = None
        with ExitStack() as stack:
            static_scope = (stack.enter_context(self._reclaim_static_facts.scope(adapter))
                            if self._reclaim_static_facts is not None else None)
            if self._reclaim_candidate_reuse is not None:
                stack.enter_context(self._reclaim_candidate_reuse.scope())
            if self._reclaim_candidate_reuse is not None or self.reclaim_context == "reuse_shared":
                scope = adapter.reclaim_reuse_scope(
                                                     reuse_validation=self.use_reclaim_snapshot_reuse,
                                                     local_coverage=True, cold_summary=True,
                                                     shared_validation=True)
            elif self.reclaim_context == "reuse_local_cold":
                scope = adapter.reclaim_reuse_scope(local_coverage=True, cold_summary=True)
            elif self.reclaim_context == "reuse_local":
                scope = adapter.reclaim_reuse_scope(local_coverage=True)
            elif self.reclaim_context == "reuse_validated":
                scope = adapter.reclaim_reuse_scope(reuse_validation=True)
            else:
                scope = adapter.reclaim_reuse_scope()
            stack.enter_context(scope)
            try:
                if self._reclaim_candidate_reuse is not None or self.reclaim_context in ("reuse_facts", "reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared"):
                    if previous_facts is not None:
                        previous_facts.clear()
                    facts = self._make_reclaim_tree_facts()
                    self._reclaim_tree_facts = facts
                    stack.enter_context(adapter.record_reuse_scope())
                    if static_scope is not None:
                        static_scope.seed(facts)
                if self._reclaim_candidate_reuse is not None or self.reclaim_context in ("reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared"):
                    stack.enter_context(getattr(adapter, "cold_reuse_scope", nullcontext)())
                adapter.use_reclaim_group_reuse = True
                if self.use_reclaim_snapshot_reuse:
                    from sglang.srt.mem_cache.full_factor.reclaim_snapshot_reuse import ReclaimSnapshotReuse

                    with ReclaimSnapshotReuse(self).scope():
                        yield
                else:
                    yield
            finally:
                adapter.use_reclaim_group_reuse = previous
                if facts is not None:
                    try:
                        if static_scope is not None:
                            static_scope.retain(facts)
                    finally:
                        self.reclaim_fact_stats.update(facts.report())
                        facts.clear()
                        self._reclaim_tree_facts = previous_facts

    @staticmethod
    def _depth(node):
        depth = 0
        while node.parent is not None:
            depth += len(node.key)
            node = node.parent
        return depth

    def _make_reclaim_tree_facts(self):
        from sglang.srt.mem_cache.full_factor.reclaim_tree_facts import TransactionTreeFacts

        return TransactionTreeFacts()

    def _changed(self):
        delta = getattr(self, "_lightweight_withdraw_delta", None)
        if delta is not None and delta["pending"] is None:
            delta["valid"] = False
        self._ownership_version += 1
        self._dirty = True
        callback = getattr(self.value_adapter, "coverage_changed", None)
        if callback is not None:
            callback()

    def record_reserved(self, record):
        delta = getattr(self, "_lightweight_withdraw_delta", None)
        if delta is not None:
            delta["valid"] = False
        snapshot_scope = getattr(self.value_adapter, "_snapshot_scope_reuse", None)
        if snapshot_scope is not None:
            snapshot_scope.invalidate("record_reserved")
        frame = getattr(self.value_adapter, "_incremental_records_scope", None)
        if frame is not None:
            frame.disable("record_reserved")
        super().record_reserved(record)
        if self.use_boundary_identity_reuse:
            record._boundary_capture_receipt = record.tokens, record.ref

    def _boundary_memo(self, tokens, ref):
        """Seed one operation after its caller has proved ref/token provenance."""
        identities = {}
        if self.pool.is_live(ref):
            for endpoint in (ref.source, ref.stop):
                identity = endpoint.prefix_hash
                if (0 <= endpoint.token_length <= len(tokens)
                        and type(identity) is str and identity.startswith("sha256:")
                        and len(identity) == 71
                        and all(c in "0123456789abcdef" for c in identity[7:])):
                    identities[endpoint.token_length] = identity
        return tokens, identities

    @staticmethod
    def _has_boundary_receipt(record):
        return (record.tokens is getattr(record, "_tree_prefix_tokens", None)
                and record.ref is getattr(record, "_tree_boundary_ref", None)
                and record.ref.source.token_length == record.span_start // 16 * 16
                and record.ref.stop.token_length == record.span_stop == len(record.tokens))

    def _descriptor(self, tokens, start, stop, label, *, boundary_memo=None, integer_tokens=False):
        self.serial += 1
        namespace = f"fullfactor-{label}-{self.serial}"

        def hash_prefix(position):
            if self.use_native_sequence_identity and integer_tokens:
                return self._hash_prefix(tokens, position, integer_tokens=True, source="boundary")
            return _token_prefix_identity(tokens[:position])

        if (not self.use_boundary_identity_reuse or boundary_memo is None
                or boundary_memo[0] is not tokens):
            return ReplaySSMConvReplayFactorDescriptor(
                ReplaySSMLogicalNodeId(namespace, hash_prefix(start), start),
                ReplaySSMLogicalNodeId(namespace, hash_prefix(stop), stop),
            )
        identities = boundary_memo[1]

        def identity(position):
            if position not in identities:
                identities[position] = hash_prefix(position)
            return identities[position]

        return ReplaySSMConvReplayFactorDescriptor(
            ReplaySSMLogicalNodeId(namespace, identity(start), start),
            ReplaySSMLogicalNodeId(namespace, identity(stop), stop),
        )

    def _slice_owner(self, ref, tokens, start, stop, label, *, boundary_memo=None, integer_tokens=False):
        aligned = start // 16 * 16
        if not ref.source.token_length <= aligned < stop <= ref.stop.token_length:
            raise ValueError("Tree interval is outside its immutable Factor source")
        first = (aligned - ref.source.token_length) // 16
        last = (stop - ref.source.token_length + 15) // 16
        return self.pool.publish_page_view(
            self._descriptor(tokens, aligned, stop, label, boundary_memo=boundary_memo,
                             integer_tokens=integer_tokens),
            ref.pages[first:last])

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

    def _frontier_event(self, event, *args):
        if event in ("new_interval", "split") and self._reclaim_candidate_reuse is not None:
            self._reclaim_candidate_reuse.invalidate_leaves()
        if self.use_lightweight_split_publish and self._reclaim_static_facts is not None:
            self._reclaim_static_facts.event(event, *args)
        try:
            if self._tree_lru_frontier is not None:
                self._tree_lru_frontier.event(event, *args)
            if self._source_mapped_detail:
                self._source_mapped_event_counts[event] += 1
            self._lightweight_withdraw_event(event, *args)
            snapshot_scope = getattr(self.value_adapter, "_snapshot_scope_reuse", None)
            if snapshot_scope is not None:
                snapshot_scope.event(event, *args)
            frame = getattr(self.value_adapter, "_incremental_records_scope", None)
            if frame is not None and event != "settled":
                frame.event(event, *args)
            reuse = self._reclaim_candidate_reuse
            frontier = getattr(reuse, "frontier", None)
            if frontier is not None:
                frontier.event(event, *args)
            if frame is not None and event == "settled":
                frame.event(event, *args)
        except BaseException:
            if self._tree_lru_frontier is not None:
                self._tree_lru_frontier.invalidate("event_exception")
            if self._reclaim_candidate_reuse is not None:
                self._reclaim_candidate_reuse.invalidate_leaves()
            if self.use_lightweight_split_publish and self._reclaim_static_facts is not None:
                self._reclaim_static_facts.clear("event_exception")
            raise

    def _record_prefix(self, tokens, stop):
        return tuple(tokens[:stop])

    def _append_change_event(self, event):
        journal = getattr(self, "change_journal", None)
        if journal is not None:
            journal.append(event)

    def _new_interval(self, tree, node, tokens, start, stop, ref, extra_key, age=None,
                      *, source_record=None, emit_change=True):
        self.serial += 1
        group = f"fullfactor-node-{node.id}-{self.serial}"
        publish_shared_lru = getattr(
            self.runtime, "_publish_shared_lru_factor", None)
        copy_shared_lru = getattr(
            self.runtime, "_copy_shared_lru_factor", None)
        if age is None and callable(publish_shared_lru):
            publish_shared_lru(group)
        elif source_record is not None and callable(copy_shared_lru):
            copy_shared_lru(source_record.group, group)
        record = Record(group, self._record_prefix(tokens, stop), range(stop), self.serial, valid=True)
        if (self.use_native_prefix_invariants and type(source_record) is Record
                and source_record.tokens is tokens
                and getattr(source_record, "_validated_tokens", None) is tokens
                and type(tokens) is tuple):
            record._validated_tokens = record.tokens
        # Publication/split established this immutable prefix at the tree endpoint.
        record._tree_prefix_tokens = record.tokens
        record._tree_edge_key = node.key
        record.node, record.node_id, record.tree = node, node.id, tree
        record.span_start, record.span_stop, record.ref = start, stop, ref
        record._cold_branch_evidence = getattr(source_record, "_cold_branch_evidence", ())
        if self.use_boundary_identity_reuse:
            record._tree_boundary_ref = ref
        record._extra_key = extra_key
        record.binding = ConvReplayLogicalSpanBinding(group, 0, stop, record.generation, 0)
        self._clock += 1
        record.last_used = self._clock if age is None else age
        record.factor_uses, record.factor_uses_epoch = 0, self._lfu_epoch
        record.value_level = self._value_level()
        self.records[group] = record
        self._node_records[node.id] = record
        self._frontier_event("new_interval", record)
        self._bind(record)
        self._index_record(record)
        if self.use_event_coverage:
            # The binding is installed; native split topology may still be mid-update.
            source = (source_record.group if source_record is not None
                      and getattr(source_record, "_tree_prefix_tokens", None) is tokens
                      and source_record._extra_key == extra_key else None)
            self.value_adapter.coverage_record_added(record, source)
        if emit_change:
            source_group = (source_record.group if source_record is not None
                            and getattr(source_record, "_tree_prefix_tokens", None) is tokens
                            and source_record._extra_key == extra_key else None)
            self._append_change_event(RecordPublished(
                record.group, record.generation, record.tokens, source_group))
        self.tree_stats["installed_intervals"] += 1
        return record

    def valuation_facts(self):
        from sglang.srt.mem_cache.full_factor.tree_factor_facts import build_tree_factor_facts

        if self._reclaim_tree_facts is not None:
            return self._reclaim_tree_facts.capture(self)
        return build_tree_factor_facts(self)

    def on_node_split(self, new_parent, child):
        try:
            return self._split_factor_node(new_parent, child)
        except BaseException:
            if self.use_event_coverage:
                self.value_adapter.invalidate_coverage()
            raise

    def _split_factor_node(self, new_parent, child):
        self._frontier_event("split", new_parent, child)
        record = self._node_records.get(child.id)
        if record is None:
            return
        start, stop, middle = record.span_start, record.span_stop, self._depth(new_parent)
        if not start < middle < stop or len(child.key) != stop-middle:
            raise RuntimeError("Factor/tree split interval mismatch")
        old_ref = record.ref
        memo = (self._boundary_memo(record.tokens, old_ref)
                if self.use_boundary_identity_reuse and self._has_boundary_receipt(record)
                else None)
        left = self._slice_owner(old_ref, record.tokens, start, middle, f"edge-{new_parent.id}",
                                 boundary_memo=memo)
        try:
            right = self._slice_owner(old_ref, record.tokens, middle, stop, f"edge-{child.id}",
                                      boundary_memo=memo)
        except Exception:
            self.pool.retire_shared(left)
            raise
        # Core split copied the child's old binding into the new parent. Remove
        # those owners together, then publish two canonical edge bindings.
        record.tree.unregister_convreplay_logical_span(record.binding)
        self.candidates.discard(record.group)
        record.span_start, record.ref = middle, right
        if self.use_boundary_identity_reuse:
            record._tree_boundary_ref = right
        record._tree_edge_key = child.key
        left_record = self._new_interval(
            record.tree, new_parent, record.tokens, start, middle, left,
            record._extra_key, age=record.last_used, source_record=record,
            emit_change=False)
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
        memo = None
        if self.use_boundary_identity_reuse:
            memo = record.tokens, {}
            first, last = chain[0], chain[-1]
            first_identities = {}
            if self._has_boundary_receipt(first):
                # Only the empty prefix is independent of ancestor content.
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
            self._descriptor(record.tokens, 0, endpoint, "lease", boundary_memo=memo), pages)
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
        self._touch_chain(chain)
        self._log_lease(rid=rid, endpoint=endpoint, chain=chain, rematch=previous is not None)
        touch_shared_lru = getattr(
            self.runtime, "_touch_shared_lru_factors", None)
        if callable(touch_shared_lru):
            touch_shared_lru(segment.group for segment in chain)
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
        try:
            return self._publish_guarded(tree, req, tokens)
        except BaseException:
            if self.use_event_coverage:
                self.value_adapter.invalidate_coverage()
            raise

    def _publish_guarded(self, tree, req, tokens):
        if self._reclaim_candidate_reuse is not None:
            self._reclaim_candidate_reuse.invalidate_leaves()
        if getattr(self.runtime, "_deferix_config", None) is None:
            return self._publish_runtime(tree, req, tokens)
        observer = getattr(self.runtime, "_deferix_observer", None)
        if observer is not None:
            return observer.invoke(self, "publish", self._publish_deferix, tree, req, tokens)
        return self._publish_deferix(tree, req, tokens)

    def _publish_deferix(self, tree, req, tokens):
        pending = self.pending.get(req.rid)
        result = self._publish_runtime(tree, req, tokens)
        observer = getattr(self.runtime, "_deferix_observer", None)
        if observer is not None and observer.enabled and req.rid.startswith("life_") and pending is not None:
            observer.stats["factor_events"].append(dict(
                kind="publish", rid=str(req.rid), time_ns=time.perf_counter_ns(),
                record_group=str(pending.group), generation=int(pending.generation),
                endpoint=len(pending.tokens), valid=bool(pending.valid), **observer._inventories()))
        if pending is not None and pending.valid:
            started = time.perf_counter()
            self.coverage_index.published(pending)
            if observer is not None and observer.enabled:
                observer.stats["coverage_index_updates"] += 1
                observer.stats["coverage_index_update_ms"] += (time.perf_counter() - started) * 1000
        return result

    def _publish_branch_evidence(self, req, nodes):
        adapter = self.value_adapter
        if not getattr(adapter, "cold_branch_coverage", False):
            return False
        custom = getattr(getattr(req, "sampling_params", None), "custom_params", None)
        family = custom.get("convreplay_online_group") if type(custom) is dict else None
        if type(family) is not str or not family:
            stats = getattr(adapter, "_cold_stats", None)
            if isinstance(stats, dict):
                key = "branch_publish_missing_family"
                stats[key] = stats.get(key, 0) + 1
            return False
        total = len(req.origin_input_ids)
        event = getattr(req, "_convreplay_online_event", None)
        # The planner endpoint is a capture hint, not a measured reuse depth.
        observed = event.get("observed_overlap") if type(event) is dict else None
        if type(observed) is not int or not 0 <= observed <= total:
            observed = None
        updates = []
        for node in nodes:
            record = self._node_records[node.id]
            previous = getattr(record, "_cold_branch_evidence", ())
            evidence = {name: (seen, size) for name, seen, size in previous}
            seen, size = evidence.get(family, (None, 0))
            # An unavailable observation cannot replace earlier measured evidence.
            if observed is not None:
                evidence[family] = (
                    observed if seen is None else max(seen, observed), max(size, total)
                )
            elif family not in evidence:
                evidence[family] = (None, total)
            merged = tuple((name, *evidence[name]) for name in sorted(evidence))
            if merged != previous:
                updates.append((record, merged))
        # Finish every read/merge before changing existing canonical records.
        for record, merged in updates:
            record._cold_branch_evidence = merged
        if updates:
            adapter.coverage_changed()
        return bool(updates)

    def _publish_runtime(self, tree, req, tokens):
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
        receipt = getattr(capture, "_boundary_capture_receipt", None)
        proven = (self.use_boundary_identity_reuse and receipt is not None
                  and receipt[0] is capture.tokens and receipt[1] is capture.ref)
        capture.ref = self.pool.mark_ready(capture.ref)
        capture.slots.ref = capture.ref
        memo = self._boundary_memo(capture.tokens, capture.ref) if proven else None
        nodes, node = [], tree.tree_core.node_by_id(match.last_device_node)
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        cursor = 0
        for node in reversed(nodes):
            end = cursor + len(node.key)
            existing = self._node_records.get(node.id)
            if existing is None:
                ref = self._slice_owner(capture.ref, capture.tokens, cursor, end, f"edge-{node.id}",
                                        boundary_memo=memo)
                self._new_interval(tree, node, capture.tokens, cursor, end, ref, req.extra_key,
                                   source_record=capture)
            else:
                if (existing.span_start, existing.span_stop) != (cursor, end):
                    raise RuntimeError("Published Factor interval no longer matches its tree edge")
                self.tree_stats["publication_duplicate_tokens"] += end-cursor
            cursor = end
        if cursor != stop:
            raise RuntimeError("Tree Factor publication endpoint was not materialized in the tree")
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
        reuse = self._reclaim_candidate_reuse
        try:
            frame = getattr(self.value_adapter, "_incremental_records_scope", None)
            if frame is not None:
                frame.begin_withdraw(record)
            record.valid = False
            self.records.pop(record.group, None)
            self._node_records.pop(record.node_id, None)
            self.candidates.discard(record.group)
            self._frontier_event("withdraw", record)
            record.tree.unregister_convreplay_logical_span(record.binding)
            index = getattr(self, "coverage_index", None)
            if index is not None:
                index.invalidate(record.group)
            self._release_owner(record.ref)
            self.tree_stats["retired_intervals"] += 1
            self.stats["evicted"] += 1
            self._changed()
            self._frontier_event("settled")
            if reuse is not None:
                reuse.withdrawn(record)
            if self.use_event_coverage:
                self.value_adapter.coverage_record_removed(record)
            self._append_change_event(RecordWithdrawn(record.group, record.generation))
        except BaseException:
            if self.use_event_coverage:
                self.value_adapter.invalidate_coverage()
            if reuse is not None:
                reuse.invalidate_leaves()
            raise

    def invalidate(self, binding):
        result = self._invalidate_runtime(binding)
        if getattr(self.runtime, "_deferix_config", None) is not None:
            record = self.records.get(binding.group)
            if record is None or not record.valid:
                started = time.perf_counter()
                self.coverage_index.invalidate(binding.group)
                observer = getattr(self.runtime, "_deferix_observer", None)
                if observer is not None and observer.enabled:
                    observer.stats["coverage_index_updates"] += 1
                    observer.stats["coverage_index_update_ms"] += (time.perf_counter() - started) * 1000
        return result

    def _invalidate_runtime(self, binding):
        if self._reclaim_candidate_reuse is not None:
            self._reclaim_candidate_reuse.invalidate_leaves()
        frame = getattr(self.value_adapter, "_incremental_records_scope", None)
        if frame is not None:
            frame.disable("invalidate")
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
        observer = getattr(self.runtime, "_deferix_observer", None)
        if observer is not None:
            return observer.invoke(self, "candidate", self._maintain_candidates_runtime)
        return self._maintain_candidates_runtime()

    def _maintain_candidates_runtime(self):
        return tree_reclaim_policy.maintain_candidates(self)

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

    @staticmethod
    def _batch_reclaim_snapshot(snapshot):
        # Global ownership/cost epochs legitimately advance within one cover.
        return snapshot[:11] + snapshot[13:]

    def _tail_fallback(self, reason):
        self.tail_reclaim_reason = reason
        self.tail_stats["fallbacks"] += 1
        self.tail_stats["fallback_" + reason] += 1

    def _select_tail(self, record, action, required_pages):
        if self.tree_lru_tail_reclaim:
            return self._select_tree_lru_tail(record, action, required_pages)
        return tree_reclaim_policy.select_tail(self, record, action, required_pages)

    def _clear_reclaim_selection(self):
        """Discard the one pending handoff without changing facts or reports."""
        self._selected_action = self._selected_snapshot = None
        self._selected_plan = self._selected_whole_action = None
        self._selected_tail_request = None
        self._selected_reclaims = {}

    def validate_reclaim_action(self, action):
        accepted = bool(action.group in self.records)
        record = self.records.get(action.group)
        accepted = bool(accepted and record.generation == action.generation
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

    def select_reclaim_record(self, required_pages):
        try:
            observer = getattr(self.runtime, "_deferix_observer", None)
            if observer is not None:
                return observer.invoke(self, "select", self._select_reclaim_record_runtime, required_pages)
            return self._select_reclaim_record_runtime(required_pages)
        except BaseException:
            # Selection may have consumed a candidate before a later hook failed.
            self._clear_reclaim_selection()
            self._dirty = True
            raise

    def _select_reclaim_record_runtime(self, required_pages):
        if self.tree_lru_reclaim or self.tree_lru_tail_reclaim:
            self._clear_reclaim_selection()
            self.tail_reclaim_reason = None
            record = self._select_tree_lru_record()
            if record is not None and self.tree_lru_tail_reclaim:
                self._install_tree_lru_tail(record, required_pages)
            return record
        return tree_reclaim_policy.select_record(self, required_pages)

    def select_reclaim_records(self, required_pages):
        try:
            observer = getattr(self.runtime, "_deferix_observer", None)
            if observer is not None:
                return observer.invoke(self, "select", self._select_reclaim_records_runtime,
                                       required_pages)
            return self._select_reclaim_records_runtime(required_pages)
        except BaseException:
            self._clear_reclaim_selection()
            self._dirty = True
            raise

    def _select_reclaim_records_runtime(self, required_pages):
        if self.tree_lru_reclaim or self.tree_lru_tail_reclaim:
            self._clear_reclaim_selection()
            self.tail_reclaim_reason = None
            record = self._select_tree_lru_record()
            if record is not None and self.tree_lru_tail_reclaim:
                self._install_tree_lru_tail(record, required_pages)
            return ((record, required_pages),) if record is not None else ()
        return tree_reclaim_policy.select_records(self, required_pages)

    def _select_tree_lru_record(self):
        started = time.perf_counter()
        self.tree_lru_stats["calls"] += 1
        # Structural membership follows publication/split/withdraw events.
        # Reader eligibility, LFU decay and recency remain live on every call.
        # All ranking keys end in the unique group, so iteration order cannot
        # change the chosen victim; the valuation frontier keeps its old order.
        leaves = (self._tree_lru_frontier.records(canonical_order=False)
                  if self._tree_lru_frontier is not None else None)
        if leaves is None:
            leaves = (record for record in self._node_records.values()
                      if record.valid and self._factor_leaf(record))
        candidates = [record for record in leaves if record.valid]
        lfu = self._factor_lfu_config() is not None

        def recency(record):
            if lfu:
                return self._factor_uses(record), record.last_used, record.group
            config = getattr(self.runtime, "_deferix_config", None)
            ticks = getattr(self.runtime, "_factor_shared_lru_ticks", None)
            if (
                config is not None
                and getattr(config, "shared_lru_reclaim", False)
                and ticks is not None
                and record.group in ticks
            ):
                return ticks[record.group], record.group
            return record.last_used, record.group

        # Ranking is cheap and independent of physical eligibility. The first
        # eligible record in this order is exactly the previous min over all
        # eligible leaves; later records cannot win and need no page walk.
        self.tree_lru_stats["ranked_candidates"] += len(candidates)
        selected = None
        for record in sorted(candidates, key=recency):
            self.tree_lru_stats["eligibility_checks"] += 1
            if self.pool.can_retire_shared(record.ref):
                selected = record
                break
        if selected is not None:
            self.tree_lru_stats["selected"] += 1
            self.tree_lru_stats["zero_yield_selected"] += (
                self._reclaim_pages(selected) == 0
            )
        self.tree_lru_stats["scan_ms"] += (time.perf_counter() - started) * 1000
        return selected

    def _touch_chain(self, chain):
        """One lease of ``chain``: refresh recency and count a Factor LFU use."""
        self._clock += 1
        level = self._value_level()
        for segment in chain:
            segment.last_used = self._clock
            segment.factor_uses = self._factor_uses(segment) + 1
            segment.factor_uses_epoch = self._lfu_epoch
            segment.value_level = level
        self._advance_lfu_epoch()

    def _log_lease(self, *, rid, endpoint, chain, rematch):
        """factor_lease_log: one line per lease with the touched chain."""
        config = getattr(self.runtime, "_deferix_config", None)
        if config is None or not config.factor_lease_log:
            return
        logger.info(
            "Deferix Factor lease rid=%s endpoint=%d rematch=%d clock=%d chain=%s",
            rid, endpoint, rematch, self._clock,
            ",".join(f"{s.span_start}-{s.span_stop}:{self._factor_uses(s)}" for s in chain))

    def _factor_lfu_config(self):
        """The Deferix config when Factor eviction is LFU, else None."""
        config = getattr(self.runtime, "_deferix_config", None)
        return config if config is not None and config.factor_eviction == "lfu" else None

    def _inherit_factor_uses(self, left_record, record):
        """A split keeps the Factor LFU count (and value level) on both halves."""
        left_record.factor_uses = record.factor_uses
        left_record.factor_uses_epoch = record.factor_uses_epoch
        left_record.value_level = record.value_level

    def _value_config(self):
        """The Deferix config under shared-pool value eviction, else None."""
        config = getattr(self.runtime, "_deferix_config", None)
        return config if config is not None and config.value_eviction else None

    def _value_level(self):
        """The runtime GreedyDual inflation level (0 outside value eviction)."""
        return self.runtime.value_level if self._value_config() is not None else 0.0

    def _factor_value(self, record):
        """Per-frame priority: each lease turns a page's 16 prefill tokens into replay."""
        config = self._value_config()
        per_use = 16 * (config.value_prefill_us - config.value_replay_us)
        return record.value_level + self._factor_uses(record) * per_use

    def _value_state_yields(self, selected):
        """Shared-pool value eviction: a State priced below the Factor victim yields.

        ``selected`` is this reclaim step's Factor selection (possibly empty).
        When a State is retired instead, the pending Factor handoff is
        discarded; otherwise the inflation level rises to the Factor victim,
        which the caller reclaims next.
        """
        if self._value_config() is None:
            return False
        record = selected[0][0] if selected else None
        below = self._factor_value(record) if record is not None else math.inf
        if self.runtime.evict_value_state(below=below):
            self._clear_reclaim_selection()
            self.stats["value_state_yields"] += 1
            return True
        if record is not None:
            self.runtime.raise_value_level(below)
        return False

    def _factor_uses(self, record):
        """Touch count after the halvings of the epochs it missed."""
        return record.factor_uses >> min(self._lfu_epoch - record.factor_uses_epoch, 63)

    def _advance_lfu_epoch(self):
        config = getattr(self.runtime, "_deferix_config", None)
        if config is None:
            return
        self._lfu_leases += 1
        if self._lfu_leases % config.factor_lfu_halving_restores == 0:
            self._lfu_epoch += 1

    def _install_tree_lru_tail(self, record, required_pages):
        """Select one LRU leaf and trim only the smallest legal suffix."""
        pages = self._reclaim_pages(record)
        whole = ReclaimAction(
            record.group, record.generation, 0, pages, 0.0,
            self._cost_version, record.last_used)
        self._install_reclaim_handoff(record, whole, required_pages)

    def _select_tree_lru_tail(self, record, action, required_pages):
        self.tail_stats["attempts"] += 1
        tree = record.tree
        can_split = getattr(tree, "can_split_node_for_maintenance", None)
        split = getattr(tree, "split_node_for_maintenance", None)
        if not callable(can_split) or not callable(split):
            self._tail_fallback("capability")
            return action
        desired = min(required_pages + self.tail_reclaim_headroom_pages,
                      action.expected_pages)
        alignment = math.lcm(16, tree.page_size)
        pages = 0
        for offset in range(len(record.ref.pages) - 1, -1, -1):
            page = record.ref.pages[offset]
            pages += int(self.pool._cache_refs[page] == 1
                         and self.pool._reader_refs[page] == 0)
            keep = record.ref.source.token_length + offset * 16
            if (record.span_start < keep < record.span_stop
                    and keep % alignment == 0 and pages >= desired):
                if not can_split(record.node_id, keep - record.span_start):
                    self._tail_fallback("split_rejected")
                    return action
                self.tail_stats["selected"] += 1
                self.tail_reclaim_reason = "selected"
                self._selected_tail_request = (
                    required_pages, desired, self.tail_reclaim_headroom_pages)
                return ReclaimAction(
                    record.group, record.generation, keep, pages, 0.0,
                    action.value_version, record.last_used)
        self._tail_fallback("geometry")
        return action

    def _install_reclaim_handoff(self, record, action, required_pages):
        """Prepare one action in a bounded cover without mutating ownership."""
        whole = action
        snapshot = self._reclaim_snapshot(record)
        selected = action
        self._selected_tail_request = None
        if self.tail_reclaim_enabled and action.expected_pages > required_pages:
            selected = self._select_tail(record, action, required_pages)
        if snapshot != self._reclaim_snapshot(record):
            self._reject_reclaim("Tree Factor candidate changed during selection")
        self._selected_reclaims[record.group] = (
            selected, snapshot, whole, self._selected_tail_request, required_pages)
        self._selected_action = selected
        self._selected_snapshot = snapshot
        self._selected_plan = selected
        self._selected_whole_action = whole
        return selected

    def _reject_reclaim(self, message):
        self.tail_stats["execution_rejections"] += 1
        self._clear_reclaim_selection()
        self._dirty = True
        if self._reclaim_candidate_reuse is not None:
            self._reclaim_candidate_reuse.clear()
        raise RuntimeError(message)

    def reclaim_record(self, record, required_pages):
        config = getattr(self.runtime, "_deferix_config", None)
        if config is None or not config.factor_reclaim_log:
            return self._reclaim_record_reported(record, required_pages)
        start, stop, last_used = record.span_start, record.span_stop, record.last_used
        uses, before = self._factor_uses(record), self.pool.available_pages
        result = self._reclaim_record_reported(record, required_pages)
        # A tail trim retires the right part, so its start moves to the cut.
        logger.info(
            "Deferix Factor reclaim group=%s start=%d stop=%d keep=%d freed=%d "
            "required=%d last_used=%d uses=%d",
            record.group, start, stop, record.span_start if record.span_start != start else 0,
            self.pool.available_pages - before, required_pages, last_used, uses)
        return result

    def _reclaim_record_reported(self, record, required_pages):
        try:
            if (getattr(self.runtime, "_deferix_config", None) is not None
                    and getattr(self.runtime, "_deferix_observer", None) is not None):
                from .reclaim_reporting import reclaim

                return reclaim(self, record, required_pages, self._reclaim_record_runtime)
            return self._reclaim_record_runtime(record, required_pages)
        except BaseException:
            # Discard the handoff, but never pretend to roll back tree mutation.
            self._clear_reclaim_selection()
            self._dirty = True
            raise

    def _reclaim_record_runtime(self, record, required_pages):
        # The default whole-leaf path does not pay for experimental cut validation.
        if not self.tail_reclaim_enabled:
            self._selected_reclaims.pop(record.group, None)
            if not self._selected_reclaims:
                self._selected_action = self._selected_snapshot = None
                self._selected_plan = self._selected_whole_action = None
                self._selected_tail_request = None
            if not self.retire_node(record.group):
                raise RuntimeError("Tree Factor reclaim candidate changed before execution")
            return
        handoff = self._selected_reclaims.get(record.group)
        batched = handoff is not None
        if batched:
            action, selected_snapshot, whole, tail_request, planned_required = handoff
            if required_pages != planned_required:
                self._reject_reclaim("Tree Factor batch reclaim required pages changed")
        else:
            action = self._selected_action
            selected_snapshot = self._selected_snapshot
            whole = self._selected_whole_action
            tail_request = self._selected_tail_request
        if self.tail_reclaim_enabled and selected_snapshot is None:
            self._reject_reclaim("Tree Factor tail reclaim requires a selected action")
        if self.tail_reclaim_enabled and not batched and self.value_adapter.refresh():
            self._cost_version += 1
            self._dirty = True
        if (self.records.get(record.group) is not record or not record.valid
                or not self._factor_leaf(record) or not self.pool.can_retire_shared(record.ref)):
            self._reject_reclaim("Tree Factor reclaim candidate changed before execution")
        current_snapshot = self._reclaim_snapshot(record)
        expected_snapshot = (self._batch_reclaim_snapshot(current_snapshot)
                             if batched else current_snapshot)
        comparable_snapshot = (self._batch_reclaim_snapshot(selected_snapshot)
                               if batched else selected_snapshot)
        if comparable_snapshot != expected_snapshot:
            self._reject_reclaim("Tree Factor reclaim snapshot changed before execution")
        if not batched and action != self._selected_plan:
            self._reject_reclaim("Tree Factor reclaim plan changed before execution")
        if action is not None and (action.group != record.group
                or action.generation != record.generation
                or action.recency != record.last_used or action.value_version != self._cost_version
                or selected_snapshot is None):
            self._reject_reclaim("Tree Factor reclaim action changed before execution")
        k = action.keep_tokens if action is not None else 0
        if k:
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
        current_snapshot = self._reclaim_snapshot(record)
        expected_snapshot = (self._batch_reclaim_snapshot(current_snapshot)
                             if batched else current_snapshot)
        comparable_snapshot = (self._batch_reclaim_snapshot(selected_snapshot)
                               if batched else selected_snapshot)
        if comparable_snapshot != expected_snapshot:
            self._reject_reclaim("Tree Factor reclaim changed during execution validation")
        before = self.pool.available_pages
        start, stop = record.span_start, record.span_stop
        old_pages, age = record.ref.pages, record.last_used
        self._selected_reclaims.pop(record.group, None)
        if not self._selected_reclaims:
            self._selected_action = self._selected_snapshot = None
            self._selected_plan = self._selected_whole_action = None
            self._selected_tail_request = None
            self._dirty = True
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

    def restore(self, batch, readers):
        observer = getattr(self.runtime, "_deferix_observer", None)
        if observer is not None:
            return observer.invoke(self, "restore", super().restore, batch, readers)
        return super().restore(batch, readers)

    def prepare(self, requests):
        self._drain()
        # Build valuation candidates only when allocation needs reclamation.
        return super().prepare(requests)

    def clear(self):
        result = self._clear_runtime()
        if getattr(self.runtime, "_deferix_config", None) is not None:
            self.coverage_index.clear()
            self._demand_reclaims, self._cold_trace, self._tail_trace = [], [], []
            self._demand_reclaims_dropped = self._cold_dropped = self._tail_dropped = 0
        self._append_change_event(CoverageReset())
        return result

    def _clear_runtime(self):
        if self._tree_lru_frontier is not None:
            self._tree_lru_frontier.clear()
        if self._reclaim_candidate_reuse is not None:
            self._reclaim_candidate_reuse.invalidate_leaves()
        if self._reclaim_static_facts is not None:
            self._reclaim_static_facts.clear()
        if self.leases or self.pending or self.continuations:
            raise RuntimeError("Tree Factor flush requires drained requests")
        if any(self.pool.has_readers(r.ref) for r in self._node_records.values()):
            raise RuntimeError("Tree Factor flush requires drained readers")
        for record in sorted(tuple(self._node_records.values()), key=lambda r: -r.span_stop):
            self._withdraw(record)
        self._drain()
        if self._deferred_refs:
            raise RuntimeError("Tree Factor flush retained pinned ownership")
        if hasattr(self, "_restore_identity_cache"):
            self._restore_identity_cache.clear()
        self.records.clear()
        self.candidates.clear()
        if self._reclaim_candidate_reuse is not None:
            self._reclaim_candidate_reuse.clear()
        self._clear_reclaim_selection()
        self.value_adapter.clear()
        if self._reclaim_tree_facts is not None:
            self._reclaim_tree_facts.clear()
        self.reclaim_fact_stats.clear()
        self._source_mapped_event_counts.clear()
        self._dirty = True
        self.slots.fill_(-1)
        self.gate_slots.fill_(-1)
        self.tree_stats = dict.fromkeys(self.tree_stats, 0)
        self.tail_stats = dict.fromkeys(self.tail_stats, 0)
        self.tail_reclaim_reason = self.tail_reclaim_last_trim = None

    def report(self):
        result = self._report_runtime()
        if getattr(self.runtime, "_deferix_config", None) is not None:
            result.update(demand_reclaims=self._demand_reclaims,
                          demand_reclaims_dropped=self._demand_reclaims_dropped,
                          demand_worker_report=getattr(self.runtime._online_planner, "_last_demand_worker_report", None),
                          cold_tail_values=self.value_adapter.cold_report(),
                          cold_tail_reclaims=dict(rows=self._cold_trace, dropped=self._cold_dropped),
                          tail_reclaim_trace=dict(rows=self._tail_trace, dropped=self._tail_dropped))
            journal = getattr(self, "change_journal", None)
            if journal is not None:
                result["reclaim_change_events"] = journal.report()
        return result

    def _report_runtime(self):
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
                    reclaim_context=self.reclaim_context,
                    reclaim_selection=(
                        "tree_lru_tail" if self.tree_lru_tail_reclaim
                        else "tree_lru" if self.tree_lru_reclaim
                        else self.candidates.selection_mode),
                    tree_lru=dict(self.tree_lru_stats),
                    reclaim_tree_facts=dict(self.reclaim_fact_stats),
                    **({"sglang.srt.mem_cache.full_factor.reclaim_static_facts": self._reclaim_static_facts.report()}
                       if self._reclaim_static_facts is not None else {}),
                    tail_reclaim_enabled=self.tail_reclaim_enabled,
                    tail_reclaim_headroom_pages=self.tail_reclaim_headroom_pages,
                    tail_reclaim_stats=dict(self.tail_stats),
                    tail_reclaim_reason=self.tail_reclaim_reason,
                    tail_reclaim_last_trim=self.tail_reclaim_last_trim,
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


# Pin native methods after the cache class is defined, before callers patch it.
from sglang.srt.mem_cache.full_factor.reclaim_incremental_records import IncrementalRecordsScope
