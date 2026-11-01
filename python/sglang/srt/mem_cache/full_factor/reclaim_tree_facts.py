"""Explicit, serving-thread tree-fact reuse within one reclaim transaction.

The owner attaches this object only for one page-fault scope and calls clear()
in its finally block. Captures validate the current live ancestor closure;
retired-edge content is scanned only when still needed by a live descendant.
This reuses immutable construction, not incremental tree maintenance. Owner
withdrawals retain the bounded edge partition; new owners or changes within
the live closure take the full builder path by default. Opt-in split/publish
assembly shares unchanged static payloads; O(N) scans and dense output remain.
"""

from collections import Counter
from dataclasses import replace
from types import MappingProxyType

from sglang.srt.mem_cache.full_factor.tree_factor_facts import _build_tree_factor_facts
from sglang.srt.mem_cache.full_factor.reclaim_fact_events import ReclaimFactEventLedger, fact_event_ledger_enabled


class TransactionTreeFacts:
    """Retain proven static structure, never validity or losses.

    capture(store) returns TreeFactorFacts or the same None fallback as the
    ordinary builder. Each result owns fresh dynamic facts and a match dict;
    opted-in shrinking coverage may inherit its immutable cached match tuples.
    clear() drops all retained references; report() retains cumulative counts.
    An object can be reused after clear(), starting with a full build.
    """

    def __init__(self, store=None):
        self._topology = None
        self._static_manager = None
        self._static_generation = None
        self._local_static_reused = False
        self._reused = False
        self._delta_reused = False
        self._delta_pending = None
        self._fallback_reason = None
        self._capturing = False
        self._previous_facts = None
        self._events = None
        self._store = None
        self._stats = Counter({
            "reclaim_tree_captures": 0,
            "reclaim_tree_full_builds": 0,
            "reclaim_tree_reuse_captures": 0,
            "reclaim_tree_reused_facts": 0,
            "reclaim_tree_rebuilt_facts": 0,
            "reclaim_tree_reused_edges": 0,
            "reclaim_tree_rebuilt_edges": 0,
            "reclaim_tree_skipped_edges": 0,
            "reclaim_tree_fallbacks": 0,
            "reclaim_tree_unsupported_captures": 0,
            "reclaim_tree_delta_attempts": 0,
            "reclaim_tree_delta_success": 0,
            "reclaim_tree_delta_new_edges": 0,
            "reclaim_tree_delta_reused_edges": 0,
            "reclaim_tree_delta_bound_fallback": 0,
            "reclaim_tree_event_count": 0,
            "reclaim_tree_event_affected_records": 0,
            "reclaim_tree_event_full_dirty": 0,
            "reclaim_tree_static_hits": 0,
            "reclaim_tree_static_misses": 0,
            "reclaim_tree_rebuilt_edges": 0,
            "reclaim_tree_rebuilt_tokens": 0,
            "static_hits": 0,
            "static_misses": 0,
            "rebuilt_edges": 0,
            "rebuilt_tokens": 0,
            "reclaim_tree_dynamic_reused": 0,
            "reclaim_tree_dynamic_rebuilt": 0,
        })
        if store is not None:
            self._configure_event_ledger(store)

    def _configure_event_ledger(self, store):
        enabled = fact_event_ledger_enabled(store)
        if not enabled:
            if self._events is not None:
                self._events.clear()
            self._events = None
            self._store = store
            return False
        if self._events is None or self._store is not store:
            self._events = ReclaimFactEventLedger()
        self._store = store
        return True

    def note_delta(self, delta):
        """Record only the bounded topology attempt; facts stay dynamic."""
        self._stats["reclaim_tree_delta_attempts"] += 1
        if delta.topology is not None:
            self._delta_pending = (delta.delta_new_edges, delta.delta_reused_edges)
        elif delta.reason == "edge_limit":
            self._stats["reclaim_tree_delta_bound_fallback"] += 1

    @property
    def affected_groups(self):
        """Return groups affected by events in the current transaction scope."""
        return frozenset() if self._events is None else self._events.affected_groups

    def register_record(self, record):
        if self._events is not None:
            self._events.register_record(record)

    def register_records(self, records):
        if self._events is not None:
            self._events.register_records(records)

    def note_event(self, kind, *, pages=(), ref_key=None, node_ids=(),
                   affected_groups=(), store=None):
        """Record scope-local impact without changing fact validity decisions."""
        if store is not None:
            self._configure_event_ledger(store)
        if self._events is None:
            return
        before = self._events.impact()
        self._events.event(kind, pages=pages, ref_key=ref_key, node_ids=node_ids,
                           affected_groups=affected_groups)
        after = self._events.impact()
        self._stats["reclaim_tree_event_count"] += 1
        self._stats["reclaim_tree_event_affected_records"] += (
            after.event_affected_records - before.event_affected_records)
        self._stats["reclaim_tree_event_full_dirty"] += (
            after.event_full_dirty - before.event_full_dirty)

    def capture(self, store):
        self._configure_event_ledger(store)
        detail_events = Counter(getattr(store, "_source_mapped_event_counts", ()))
        if hasattr(store, "_source_mapped_event_counts"):
            store._source_mapped_event_counts.clear()
        if self._capturing:
            self._stats["reclaim_tree_fallbacks"] += 1
            self._stats["reclaim_tree_fallback_nested"] += 1
            return _build_tree_factor_facts(store)
        had_topology = self._topology is not None
        self._reused = False
        self._delta_reused = False
        self._delta_pending = None
        self._fallback_reason = None
        self._stats["reclaim_tree_captures"] += 1
        self._local_static_reused = False
        self._capturing = True
        try:
            facts = None
            delta = None
            if getattr(store, "use_lightweight_withdraw_delta", False):
                get_delta = getattr(store, "lightweight_withdraw_delta", None)
                delta = get_delta() if callable(get_delta) else None
            if (delta is not None and not delta.get("tree_facts_applied", False)
                    and self._previous_facts is not None):
                facts = self._lightweight_withdraw_facts(store, delta)
                if facts is not None:
                    delta["tree_facts_applied"] = True
                    self._delta_reused = True
                    self._stats["reclaim_tree_lightweight_withdraw_reuses"] += 1
            if facts is None:
                facts = _build_tree_factor_facts(store, _transaction=self)
        except Exception:
            if getattr(store, "use_radix_fact_view", False) is not True:
                self._capturing = False
                raise
            self._topology = None
            self._fallback_reason = "exception"
            facts = _build_tree_factor_facts(store)
        except BaseException:
            self.clear()
            raise
        finally:
            self._capturing = False
        delta_reused = self._delta_reused and facts is not None
        reused = self._reused and not delta_reused and facts is not None
        local_static = self._local_static_reused and facts is not None
        if local_static:
            self._stats["reclaim_tree_local_static_captures"] += 1
            self._stats["reclaim_tree_local_static_reused_edges"] += facts.static_hits
            self._stats["reclaim_tree_local_static_rebuilt_edges"] += facts.rebuilt_edges
            self._stats["reclaim_tree_local_static_rebuilt_tokens"] += facts.rebuilt_tokens
        if not delta_reused and not local_static:
            if reused:
                self._stats["reclaim_tree_reuse_captures"] += 1
            else:
                self._stats["reclaim_tree_full_builds"] += 1
        if facts is None:
            self._stats["reclaim_tree_unsupported_captures"] += 1
            if self._fallback_reason is None:
                self._fallback_reason = "invalid_current_facts"
        elif (getattr(store, "use_radix_fact_view", False) is True
              or getattr(store, "use_fact_event_ledger", False) is True):
            for name in ("static_hits", "static_misses", "rebuilt_edges", "rebuilt_tokens",
                         "dynamic_reused", "dynamic_rebuilt"):
                value = getattr(facts, name, 0)
                self._stats[name] += value
                self._stats["reclaim_tree_" + name] += value
        elif delta_reused and self._delta_pending is not None:
            new_edges, reused_edges = self._delta_pending
            self._stats["reclaim_tree_delta_success"] += 1
            self._stats["reclaim_tree_delta_new_edges"] += new_edges
            self._stats["reclaim_tree_delta_reused_edges"] += reused_edges
            self._delta_pending = None
        if facts is not None and self._events is not None:
            self.register_records(fact.record for fact in facts._records.values())
        if self._fallback_reason is not None and (had_topology or facts is None):
            self._stats["reclaim_tree_fallbacks"] += 1
            self._stats["reclaim_tree_fallback_" + self._fallback_reason] += 1
            if self._fallback_reason == "record_set_changed" and getattr(
                    store, "_source_mapped_detail", False):
                event_kind = ("split_or_new" if detail_events.get("split", 0)
                              or detail_events.get("new_interval", 0)
                              else "withdraw" if detail_events.get("withdraw", 0)
                              else "other")
                prefix = "reclaim_tree_detail_record_set_changed_"
                self._stats[prefix + event_kind] += 1
                self._stats[prefix + event_kind + "_deleted_records"] += detail_events.get(
                    "withdraw", 0)
                self._stats[prefix + event_kind + "_current_records"] += len(store.records)
                self._stats[prefix + event_kind + "_previous_records"] += (
                    len(self._topology.owners) if self._topology is not None else 0)
        if facts is None:
            self.clear()
        else:
            if self._static_manager is not None:
                self._static_manager.captured(self)
            previous = self._previous_facts
            if (getattr(store, "use_reclaim_snapshot_reuse", False) is True
                    and reused and previous is not None
                    and facts._edges is previous._edges
                    and facts.namespace == previous.namespace):
                covered = previous._needed_edges
                needed = facts._needed_edges
                if ((covered is None or len(covered) == len(facts._edges)
                     or (needed is not None and needed.issubset(covered)))
                        and all(previous._record(fact.record) is not None
                                for fact in facts._records.values())):
                    # Entries retain the exact prefix and immutable match tuple.
                    # Mutating either capture's dict cannot contaminate the other.
                    facts._matches.update(previous._matches)
                    self._stats["reclaim_tree_match_cache_reused_prefixes"] += len(
                        previous._matches)
            self._previous_facts = facts
            # Count only checked edges, not dormant retained branches.
            edge_count = (len(facts._needed_edges) if facts._needed_edges is not None
                          else len(facts._edges))
            if not delta_reused:
                kind = "reused" if reused else "rebuilt"
                self._stats[f"reclaim_tree_{kind}_facts"] += len(facts._records)
                self._stats[f"reclaim_tree_{kind}_edges"] += edge_count
            self._stats["reclaim_tree_skipped_edges"] += len(facts._edges) - edge_count
        return facts

    def _lightweight_withdraw_facts(self, store, delta):
        """Reuse static edges after one trusted whole-withdraw delta."""
        previous = self._previous_facts
        deleted = frozenset(delta.get("deleted_groups", ()))
        if not deleted or previous is None:
            return None
        count_fix = getattr(store, "use_withdraw_fact_count_fix", False)
        # Facts describe canonical node owners, not unpublished captures.
        owner_count = len(store._node_records) if count_fix else len(store.records)
        count_mismatch = owner_count != len(previous._records) - len(deleted)
        if count_mismatch and not count_fix:
            return None
        # The event list is cumulative, while previous advances every capture.
        # Filter idempotently, then validate the actual surviving output below.
        # Other delta consumers still need the full cumulative deletion list.
        records = {
            key: fact for key, fact in previous._records.items()
            if fact.record.group not in deleted
        }
        if len(records) != owner_count:
            return None
        if count_fix and count_mismatch:
            self._stats["reclaim_tree_withdraw_count_recovered_captures"] += 1
            self._stats["reclaim_tree_withdraw_count_recovered_records"] += len(records)
        by_stop = {}
        for stop, candidates in previous._records_by_stop.items():
            retained = tuple(fact for fact in candidates if fact.record.group not in deleted)
            if retained:
                by_stop[stop] = retained
        return replace(
            previous,
            ownership_version=store._ownership_version,
            cost_version=store._cost_version,
            _records=MappingProxyType(records),
            _records_by_stop=MappingProxyType(by_stop),
            _matches=dict(previous._matches),
            static_cache_hits=0,
            static_cache_misses=0,
            static_cache_tokens=0,
            static_hits=0,
            static_misses=0,
            rebuilt_edges=0,
            rebuilt_tokens=0,
            dynamic_reused=len(records),
            dynamic_rebuilt=0,
            _input_token=None,
        )

    def clear(self):
        self._topology = None
        self._static_manager = None
        self._static_generation = None
        self._local_static_reused = False
        self._reused = False
        self._delta_reused = False
        self._delta_pending = None
        self._fallback_reason = None
        self._capturing = False
        self._previous_facts = None
        if self._events is not None:
            self._events.clear()
        self._store = None

    def report(self):
        """Return an independent dictionary of scalar cumulative counters.

        full_builds includes unsupported/failed build attempts. reused_facts
        counts records using validated retained topology, not dynamic facts:
        all _RecordFact instances and validity/evidence are rebuilt each time.
        """
        result = dict(self._stats)
        result["event_affected_records"] = result[
            "reclaim_tree_event_affected_records"]
        result["event_full_dirty"] = result["reclaim_tree_event_full_dirty"]
        return result

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.clear()
