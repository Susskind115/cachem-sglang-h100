"""Explicit, serving-thread tree-fact reuse within one reclaim transaction.

The owner attaches this object only for one page-fault scope and calls clear()
in its finally block. Captures validate the current live ancestor closure;
retired-edge content is scanned only when still needed by a live descendant.
This reuses immutable construction, not incremental tree maintenance. Owner
withdrawals retain the bounded edge partition; new owners or changes within
the live closure take the full builder path. O(N) scans remain.
"""

from collections import Counter

from tree_factor_facts import _build_tree_factor_facts


class TransactionTreeFacts:
    """Retain proven static structure, never validity, losses or query matches.

    capture(store) returns TreeFactorFacts or the same None fallback as the
    ordinary builder. Each result owns fresh dynamic facts and match caches.
    clear() drops all retained references; report() retains cumulative counts.
    An object can be reused after clear(), starting with a full build.
    """

    def __init__(self):
        self._topology = None
        self._reused = False
        self._fallback_reason = None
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
        })

    def capture(self, store):
        had_topology = self._topology is not None
        self._reused = False
        self._fallback_reason = None
        self._stats["reclaim_tree_captures"] += 1
        try:
            facts = _build_tree_factor_facts(store, _transaction=self)
        except BaseException:
            self.clear()
            raise
        reused = self._reused and facts is not None
        self._stats["reclaim_tree_reuse_captures" if reused
                    else "reclaim_tree_full_builds"] += 1
        if facts is None:
            self._stats["reclaim_tree_unsupported_captures"] += 1
            if self._fallback_reason is None:
                self._fallback_reason = "invalid_current_facts"
        if self._fallback_reason is not None and (had_topology or facts is None):
            self._stats["reclaim_tree_fallbacks"] += 1
            self._stats["reclaim_tree_fallback_" + self._fallback_reason] += 1
        if facts is None:
            self.clear()
        else:
            # Count only checked edges, not dormant retained branches.
            kind = "reused" if reused else "rebuilt"
            edge_count = (len(facts._needed_edges) if facts._needed_edges is not None
                          else len(facts._edges))
            self._stats[f"reclaim_tree_{kind}_facts"] += len(facts._records)
            self._stats[f"reclaim_tree_{kind}_edges"] += edge_count
            self._stats["reclaim_tree_skipped_edges"] += len(facts._edges) - edge_count
        return facts

    def clear(self):
        self._topology = None
        self._reused = False
        self._fallback_reason = None

    def report(self):
        """Return an independent dictionary of scalar cumulative counters.

        full_builds includes unsupported/failed build attempts. reused_facts
        counts records using validated retained topology, not dynamic facts:
        all _RecordFact instances and validity/evidence are rebuilt each time.
        """
        return dict(self._stats)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.clear()
