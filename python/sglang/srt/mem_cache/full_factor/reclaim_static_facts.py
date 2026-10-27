"""One bounded static seed between eligible reclaim scopes, never a proof.

Topology is lent read-only to a new exact TransactionTreeFacts instance. Its
ordinary capture must validate it before reuse. RecordSnapshot values enter
an independent memo and still pass _capture_records' dynamic validation.
Nested scopes invalidate the entire enclosing chain's publication rights.
Opt-in split/publish marks select one current-closure assembly, sharing only
unchanged immutable payloads through the builder's existing receipt checks.
"""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
import weakref
import time

from sglang.srt.mem_cache.full_factor.cold_tail_value import ColdTailValueAdapter
from sglang.srt.mem_cache.full_factor.factor_reclaim_value import (
    FactorCostSnapshot, FactorReclaimValueAdapter, RecordSnapshot,
)
from sglang.srt.mem_cache.full_factor.reclaim_tree_facts import TransactionTreeFacts
from sglang.srt.mem_cache.full_factor.tree_factor_facts import _TransactionTopology


_CAPTURE_RECORDS = FactorReclaimValueAdapter._capture_records
_RECORD_SCOPE = FactorReclaimValueAdapter.record_reuse_scope


def _supported(adapter):
    return (type(adapter) in (FactorReclaimValueAdapter, ColdTailValueAdapter)
            and getattr(adapter._capture_records, "__func__", None) is _CAPTURE_RECORDS
            and getattr(adapter.record_reuse_scope, "__func__", None) is _RECORD_SCOPE)


@dataclass(frozen=True)
class _StaticSeed:
    topology: _TransactionTopology
    records: object
    tokens: int


class _StaticScope:
    def __init__(self, manager, adapter, seed):
        self.manager, self.adapter = manager, adapter
        self.generation = manager._generation
        self.borrowed = seed
        self.pending = None
        self.captures = getattr(adapter, "_stats", {}).get("snapshot_captures", 0)

    def seed(self, facts):
        if self.manager.store.use_lightweight_split_publish:
            facts._static_manager = self.manager
            facts._static_generation = self.generation
        if self.borrowed is None:
            return
        facts._topology = self.borrowed.topology
        self.adapter._reclaim_record_cache = dict(self.borrowed.records)
        self.manager._stats["seeded_scopes"] += 1
        self.manager._stats["seeded_records"] += len(self.borrowed.records)

    def retain(self, facts):
        try:
            self._retain(facts)
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            self.pending = None
            self.manager.clear("invalid_static_seed")

    def _retain(self, facts):
        manager, adapter = self.manager, self.adapter
        if self.generation != manager._generation or manager._depth != 1:
            return
        if manager.store.value_adapter is not adapter or not _supported(adapter):
            manager.clear("adapter_changed")
            return
        snapshot = adapter.snapshot
        counts = facts.report()
        if (type(facts) is not TransactionTreeFacts
                or type(facts._topology) is not _TransactionTopology
                or not counts["reclaim_tree_captures"]
                or counts["reclaim_tree_unsupported_captures"]):
            manager.clear("unknown_facts")
            return
        if (type(snapshot) is not FactorCostSnapshot or snapshot.reason is not None
                or adapter._epoch is None
                or adapter._stats.get("snapshot_captures", 0) <= self.captures):
            manager.clear("unknown_snapshot")
            return
        topology, memo, limits = facts._topology, adapter._reclaim_record_cache, adapter.limits
        # SnapshotLimits currently has no edges field. Bound the retained
        # ancestor closure as well, including branches whose owners withdrew.
        edge_limit = getattr(limits, "edges", 2 * limits.records + 1)
        if (len(topology.owners) > limits.records or len(topology.edges) > edge_limit
                or type(memo) is not dict or len(memo) > limits.records):
            manager.clear("size_bound")
            return
        retained = {}
        for group, item in memo.items():
            if (type(item) is not tuple or len(item) != 2
                    or type(item[1]) is not RecordSnapshot):
                manager.clear("unknown_record_memo")
                return
            record, frozen = item
            if (manager.store.records.get(group) is record
                    and topology.owners.get(record.node_id) is record):
                retained[group] = item
        token_limit = limits.records * limits.prefix_tokens
        tokens = sum(len(edge.tokens) for edge in topology.edges)
        if (tokens > token_limit
                or any(len(record.tokens) > limits.prefix_tokens
                       for record in topology.owners.values())
                or any(static is not None and len(static.prefix_tokens) > limits.prefix_tokens
                       for static in topology.static_facts)
                or any(len(item[1].tokens) > limits.prefix_tokens for item in retained.values())):
            manager.clear("size_bound")
            return
        # No dynamic facts, path validity, evidence, READY, demand or losses.
        self.pending = _StaticSeed(topology, MappingProxyType(retained), tokens)
        if self.borrowed is not None:
            if (counts["reclaim_tree_reuse_captures"]
                    and topology.edges is self.borrowed.topology.edges):
                manager._stats["hits"] += 1
            else:
                manager._stats["topology_misses"] += 1


class ReclaimStaticFacts:
    """Serving-thread owner; counters survive clear(), retained gauges do not.

    Store.clear() releases the seed immediately. A direct adapter.clear() is
    detected lazily on the next scope entry or report, before any seed reuse.

    hits counts seeded scopes ending with the validated borrowed partition.
    Existing transaction full_builds/reuse_captures and adapter RecordSnapshot
    builds/reuses remain the construction counters (including within scopes).
    retained_tokens counts edge token slots, not process memory usage.
    """

    def __init__(self, store):
        self.store = store
        self._seed = None
        self._adapter_ref = None
        self._snapshot_ref = None
        self._generation = 0
        self._depth = 0
        self.changed_node_ids = set()
        self._stats = Counter(dict.fromkeys((
            "scopes", "seeds", "seeded_scopes", "seeded_records", "hits",
            "topology_misses", "drops", "freshness_boundaries",
        ), 0))

    def clear(self, reason="clear"):
        self._seed = self._adapter_ref = self._snapshot_ref = None
        self.changed_node_ids.clear()
        self._generation += 1
        self._stats["drops"] += 1
        self._stats["drop_" + reason] += 1

    def event(self, event, *args):
        # Only mark geometry. Never inspect the tree inside a split callback:
        # the native parent's children map has not yet been updated there.
        if event in ("withdraw", "settled"):
            return
        facts = self.store._reclaim_tree_facts
        if self._seed is None and (facts is None or facts._topology is None
                or facts._static_manager is not self
                or facts._static_generation != self._generation):
            return
        started = time.perf_counter()
        try:
            if event == "split" and len(args) == 2:
                self.changed_node_ids.update(node.id for node in args)
            elif event == "new_interval" and len(args) == 1:
                self.changed_node_ids.add(args[0].node_id)
            else:
                self.clear("unknown_event")
                return
            self._stats["local_events"] += 1
            self._stats["local_pending_peak"] = max(
                self._stats["local_pending_peak"], len(self.changed_node_ids))
            limits = self.store.value_adapter.limits
            if len(self.changed_node_ids) > getattr(limits, "edges", 2 * limits.records + 1):
                self.clear("changed_nodes_bound")
        finally:
            self._stats["local_event_ms"] += (time.perf_counter() - started) * 1000

    def local_changes(self, facts):
        return (self.store.use_lightweight_split_publish and self._depth == 1
                and facts._static_manager is self
                and facts._static_generation == self._generation
                and bool(self.changed_node_ids))

    def captured(self, facts):
        if (facts._static_manager is self
                and facts._static_generation == self._generation):
            # A successful capture incorporates all preceding events on this
            # serving thread. Events after this point survive scope exit.
            self._stats["local_consumed_nodes"] += len(self.changed_node_ids)
            self.changed_node_ids.clear()

    def _check_adapter(self, adapter):
        if self._seed is None:
            return
        if self._adapter_ref() is not adapter or not _supported(adapter):
            self.clear("adapter_changed")
        elif adapter.snapshot is None or adapter._epoch is None:
            # Detect adapter.clear() without changing or wrapping its API.
            self.clear("adapter_cleared")
        elif self._snapshot_ref() is not adapter.snapshot:
            # Also reject clear()+refresh or an external capture between scopes.
            self.clear("snapshot_changed")

    def _fresh(self, adapter):
        adapter.coverage_changed()
        # Demand retains the adapter's existing epoch/batch freeze semantics.
        # _capture_snapshot refreshes READY/coverage; do not clear legal memos.
        self._stats["freshness_boundaries"] += 1

    @contextmanager
    def scope(self, adapter):
        self._stats["scopes"] += 1
        self._depth += 1
        frame = None
        try:
            if self._depth > 1:
                self.clear("nested")
            self._check_adapter(adapter)
            if not _supported(adapter):
                self.clear("unsupported_adapter")
            frame = _StaticScope(self, adapter, self._seed)
            self._seed = self._adapter_ref = self._snapshot_ref = None
            self._fresh(adapter)
            yield frame
            if (frame.generation == self._generation and self._depth == 1
                    and frame.pending is not None):
                self._seed = frame.pending
                self._adapter_ref = weakref.ref(adapter)
                self._snapshot_ref = weakref.ref(adapter.snapshot)
                self._stats["seeds"] += 1
        except BaseException:
            self.clear("exception")
            raise
        finally:
            try:
                # Also force an outer refresh after nested promotion returns.
                self._fresh(adapter)
            except BaseException:
                self.clear("exception")
                raise
            finally:
                self._depth -= 1
                if frame is not None:
                    frame.borrowed = frame.pending = None

    def report(self):
        self._check_adapter(self.store.value_adapter)
        seed = self._seed
        return dict(self._stats,
                    local_pending_nodes=len(self.changed_node_ids),
                    retained_seeds=int(seed is not None),
                    retained_records=len(seed.records) if seed is not None else 0,
                    retained_owners=len(seed.topology.owners) if seed is not None else 0,
                    retained_edges=len(seed.topology.edges) if seed is not None else 0,
                    retained_tokens=seed.tokens if seed is not None else 0)
