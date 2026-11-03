"""Rebuild eligible candidates from the adapter's current snapshot.

Within a reclaim scope, structural leaves survive ordinary whole withdrawals.
Scores, dependency proofs and physical eligibility are not cached.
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
        self.leaves = None

    def invalidate_leaves(self):
        self.leaves = None

    def withdrawn(self, record):
        """Apply a completed whole withdrawal; only its direct parent can change."""
        if self.leaves is None:
            return
        self.leaves.pop(record.group, None)
        self.order.pop(record.group, None)
        parent = record.node.parent
        parent_record = (self.store._node_records.get(parent.id)
                         if parent is not None else None)
        if parent_record is not None:
            self.count("leaf_parent_checks")
            if self.store._factor_leaf(parent_record):
                self.leaves[parent_record.group] = parent_record
        self.count("leaf_withdraw_updates")

    def leaf_records(self):
        store = self.store
        leaves = self.leaves
        if leaves is None or not self.active:
            records = tuple(store._node_records.values())
            self.order = {record.group: order for order, record in enumerate(records)}
            leaves = {record.group: record for record in records
                      if store._factor_leaf(record)}
            self.count("leaf_builds")
            self.count("leaf_build_records", len(records))
            if self.active:
                self.leaves = leaves
        else:
            self.count("leaf_reuses")
        # Whole deletion preserves canonical relative order, including new leaves.
        return sorted(leaves.values(), key=lambda record: self.order[record.group])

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
            if adapter.refresh():
                store._cost_version += 1
                store._dirty = True
            records = self.leaf_records()
            store.candidates.clear()
            for record in records:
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
