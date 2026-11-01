"""Rebuild eligible candidates from the adapter's current snapshot.

The class keeps its scope interface for the existing reclaim context, but does
not retain candidate scores, dependency proofs or physical eligibility caches.
"""

from contextlib import contextmanager

from sglang.srt.mem_cache.full_factor.factor_reclaim_candidates import ReclaimAction


class ReclaimCandidateReuse:
    def __init__(self, store, *, short_circuit=False, eligible_dependencies=False):
        if eligible_dependencies and not short_circuit:
            raise ValueError("eligible_dependencies requires short_circuit")
        self.store = store
        self.short_circuit = short_circuit
        self.eligible_dependencies = eligible_dependencies
        self.active = False
        # Keep empty interfaces for existing event, scope and clear hooks.
        self.frontier = None
        self.physical = None
        self.clear()
        for name in ("dependency_checks", "retained", "rescored", "replaced",
                     "rebased", "full_fallback", "selected_rescored",
                     "dependency_rows_checked", "dependency_cold_entries_checked"):
            self.count(name, 0)
        if short_circuit:
            for name in ("physical_checked", "physical_skipped", "structure_checks",
                         "score_dependencies_built", "score_dependencies_skipped"):
                self.count(name, 0)
        if eligible_dependencies:
            for name in ("proof_full_record_checks", "proof_signatures_built",
                         "proof_record_reuses", "proof_mutable_checks"):
                self.count(name, 0)

    def count(self, name, amount=1):
        key = "reclaim_candidate_" + name
        self.store.tree_stats[key] = self.store.tree_stats.get(key, 0) + amount

    def clear(self):
        self.records = {}
        self.structure = {} if self.eligible_dependencies else None
        self.partition = None
        self.order = {}
        self._retained_actions = {}
        self._validation_token = None

    @contextmanager
    def scope(self):
        previous = self.active
        self.clear()
        self.active = True
        try:
            yield
        finally:
            self.clear()
            self.active = previous
            self.store._dirty = True

    def maintain(self):
        store, adapter = self.store, self.store.value_adapter
        try:
            self.clear()
            if adapter.refresh():
                store._cost_version += 1
                store._dirty = True
            records = tuple(store._node_records.values())
            self.order = {record.group: order for order, record in enumerate(records)}
            store.candidates.clear()
            for record in records:
                if not store._factor_leaf(record):
                    self.count("physical_skipped")
                    continue
                pages = store._reclaim_pages(record)
                if pages <= 0:
                    self.count("physical_skipped")
                    continue
                self.count("physical_checked")
                if not store.pool.can_retire_shared(record.ref):
                    continue
                # The adapter owns the score details and witnesses for this call.
                loss = adapter.loss(record, 0)
                self.count("rescored")
                action = ReclaimAction(record.group, record.generation, 0, pages,
                                       loss, store._cost_version, record.last_used)
                store.candidates.replace(record.group, (action,),
                                         order_key=self.order[record.group])
                store.tree_stats["candidate_updates"] += 1
                self.count("replaced")
            store._dirty = False
        except BaseException:
            self.clear()
            store.candidates.clear()
            store._dirty = True
            self.count("full_fallback_capture_failed")
            raise

    def selected(self, record, action):
        """Freshly scored actions have no reused-score receipt to restore."""
        return None
