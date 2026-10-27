"""Scope-local candidate reuse after fresh snapshot and physical validation.

Every mode still snapshots/proves all records. Eligible mode uses a scope-local
structural frontier and event-invalidated physical cache; scores remain fresh.

New-mode physical_checked/skipped count calls to can_retire_shared and guard
short-circuits. structure_checks counts attempted per-record proofs after the
global guards; score_dependencies_built/skipped counts completed captures and
ineligible skips within those proofs, not snapshot or native adapter work.
Eligible proof_full_record_checks/proof_mutable_checks count attempted record
checks; proof_signatures_built/proof_record_reuses count completed signatures
and structural receipt reuses. Local totals are flushed even on proof errors.
"""

from contextlib import contextmanager, nullcontext

from sglang.srt.mem_cache.full_factor.cold_tail_value import ColdTailValueAdapter
from sglang.srt.mem_cache.full_factor.factor_reclaim_candidates import ReclaimAction
from sglang.srt.mem_cache.full_factor.factor_reclaim_value import CostCalibration, FactorReclaimValueAdapter
from sglang.srt.mem_cache.full_factor.reclaim_validation import ReclaimValidation


_LOSSES = {FactorReclaimValueAdapter: FactorReclaimValueAdapter.loss,
           ColdTailValueAdapter: ColdTailValueAdapter.loss}
_BASE_LOSS = FactorReclaimValueAdapter.loss
_SERVICE = FactorReclaimValueAdapter._service
_PREFILL = CostCalibration.prefill
_RESTORE = CostCalibration.restore


class ReclaimCandidateReuse:
    def __init__(self, store, *, short_circuit=False, eligible_dependencies=False):
        if eligible_dependencies and not short_circuit:
            raise ValueError("eligible_dependencies requires short_circuit")
        self.store = store
        self.short_circuit = short_circuit
        self.eligible_dependencies = eligible_dependencies
        self.active = False
        self.frontier = None
        self.physical = None
        if eligible_dependencies:
            from sglang.srt.mem_cache.full_factor.factor_leaf_frontier import FactorLeafFrontier
            from sglang.srt.mem_cache.full_factor.factor_physical_eligibility import FactorPhysicalEligibility

            self.frontier = FactorLeafFrontier(self)
            self.physical = FactorPhysicalEligibility(self)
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
        if self.physical is not None:
            self.physical.clear()
        if self.frontier is not None:
            self.frontier.clear()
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
            with self.physical.scope() if self.physical is not None else nullcontext():
                yield
        finally:
            self.clear()
            self.active = previous
            self.store._dirty = True

    def _proof(self, records, eligible=None, *, frontier=None, fresh_proof=None):
        adapter = self.store.value_adapter
        if not self.active:
            raise ValueError("outside_scope")
        if (type(adapter) not in _LOSSES
                or getattr(adapter.loss, "__func__", None) is not _LOSSES[type(adapter)]
                or FactorReclaimValueAdapter.loss is not _BASE_LOSS
                or adapter._service is not _SERVICE):
            raise ValueError("unsupported_adapter")
        snapshot = adapter.snapshot
        if snapshot is None or adapter._dirty or snapshot.reason is not None:
            raise ValueError("unknown_snapshot")
        costs = snapshot.costs
        if (type(costs) is not CostCalibration
                or getattr(costs.prefill, "__func__", None) is not _PREFILL
                or getattr(costs.restore, "__func__", None) is not _RESTORE):
            raise ValueError("unsupported_cost")
        reuse = adapter._reclaim_reuse
        proof = reuse.validation if reuse is not None and reuse.active else None
        if (type(proof) is not ReclaimValidation or proof.snapshot is not snapshot
                or not proof.local_checked or proof.transaction is not self.store._reclaim_tree_facts
                or proof.topology is not proof.transaction._topology):
            raise ValueError("missing_proof")
        topology = proof.topology
        partition = (proof.transaction, topology.nodes, topology.edges)
        if self.partition is not None and any(
                old is not new for old, new in zip(self.partition, partition)):
            raise ValueError("structure_changed")
        common = (type(adapter), _LOSSES[type(adapter)], id(costs), costs,
                  tuple(vars(costs).items()), snapshot.reason, snapshot.demand_rows == 0,
                  adapter._capture_valuation_context, adapter._allow_empty_demand,
                  getattr(adapter, "cold_enabled", None), getattr(adapter, "cold_strength", None))
        current = {}
        dependencies = {} if self.eligible_dependencies else None
        structure = self.structure if self.eligible_dependencies else self.records
        lightweight_delta = None
        if getattr(self.store, "use_lightweight_withdraw_delta", False):
            get_delta = getattr(self.store, "lightweight_withdraw_delta", None)
            lightweight_delta = get_delta() if callable(get_delta) else None
        if (lightweight_delta is not None
                and not lightweight_delta.get("candidate_proof_applied", False)
                and self.eligible_dependencies and self.partition is not None
                and structure):
            deleted = set(lightweight_delta["deleted_groups"])
            changed = set(lightweight_delta["changed_groups"]) | deleted
            expected = len(structure) - len(deleted)
            if (len(records) == expected
                    and all(record.group in structure and record.group not in deleted
                            for record in records)):
                current = {group: evidence for group, evidence in structure.items()
                           if group not in deleted}
                dependencies = {}
                fast_ok = True
                for group, evidence in current.items():
                    old = self.records.get(group)
                    if old is None:
                        fast_ok = False
                        break
                    if group not in changed:
                        dependencies[group] = old[4]
                        continue
                    record = evidence[0]
                    frozen = adapter.snapshot_record(group)
                    if frozen is None:
                        fast_ok = False
                        break
                    entries = (tuple(tuple(sorted(entry.items()))
                                     for entry in adapter.cold_entries_for(group))
                               if isinstance(adapter, ColdTailValueAdapter) else ())
                    if any(type(value) not in (str, int, float, bool, tuple, type(None))
                           for entry in entries for _, value in entry):
                        fast_ok = False
                        break
                    dependencies[group] = (common, tuple(adapter.snapshot_rows(group)),
                                           entries, record.last_used)
                if fast_ok:
                    lightweight_delta["candidate_proof_applied"] = True
                    self.count("lightweight_proof_reuses")
                    self.count("lightweight_dependency_checks_avoided", len(current))
                    return current, partition, dependencies
        reuse_structure = (self.eligible_dependencies and proof is fresh_proof
                           and proof.stable is True and self.partition is not None
                           and self._validation_token is not None
                           and proof.token is not self._validation_token
                           and proof.previous_token is self._validation_token)
        if frontier is not None and len(frontier._members) != len(records):
            raise ValueError("frontier_records")
        full_checks = signatures_built = mutable_checks = record_reuses = 0
        try:
            for record in records:
                self.count("dependency_checks")
                if self.short_circuit:
                    self.count("structure_checks")
                if frontier is not None:
                    frontier.check_record(record)
                frozen = adapter.snapshot_record(record.group)
                old = structure.get(record.group)
                if reuse_structure:
                    # Producer + local prove frozen/edge stability only for this
                    # new capture linked to our last accepted token. Native
                    # frontier/eligibility reads do not write records, but retain
                    # live checks for every mutable field in the old signature.
                    mutable_checks += 1
                    if (frozen is None or type(record.span_start) is not int
                            or type(record.span_stop) is not int):
                        raise ValueError("record_proof")
                    if (old is None or old[0] is not record or old[1] is not record.tree
                            or old[2] is not record.node):
                        raise ValueError("record_changed")
                    signature = old[3]
                    if (signature[1] != record.generation or signature[2] != record.valid
                            or signature[3] != record.span_start or signature[4] != record.span_stop
                            or signature[5] != record.ref or signature[6] != record.binding
                            or signature[7] != record.node.parent.id):
                        raise ValueError("record_changed")
                    record_reuses += 1
                    evidence = old
                else:
                    if self.eligible_dependencies:
                        full_checks += 1
                    item = proof.records.get(record.group)
                    if (frozen is None or item is None or item[0] is not record
                            or item[1] != frozen
                            or type(record.span_start) is not int or type(record.span_stop) is not int):
                        raise ValueError("record_proof")
                    signature = (frozen, record.generation, record.valid, record.span_start,
                                 record.span_stop, record.ref, record.binding, record.node.parent.id,
                                 item[6])
                    if self.eligible_dependencies:
                        signatures_built += 1
                    if self.partition is not None and (old is None or old[0] is not record
                            or old[1] is not record.tree or old[2] is not record.node
                            or old[3] != signature):
                        raise ValueError("record_changed")
                    evidence = (record, record.tree, record.node, signature) if dependencies is not None else None
                if dependencies is not None:
                    current[record.group] = evidence
                    if record.group not in eligible:
                        self.count("score_dependencies_skipped")
                        continue
                # Copy every field: retaining mutable entry dictionaries would hide
                # in-place READY, evidence, or diagnostic metadata changes.
                entries = (tuple(tuple(sorted(entry.items()))
                                 for entry in adapter.cold_entries_for(record.group))
                           if isinstance(adapter, ColdTailValueAdapter) else ())
                if any(type(value) not in (str, int, float, bool, tuple, type(None))
                       for entry in entries for _, value in entry):
                    raise ValueError("cold_entry_proof")
                rows = tuple(adapter.snapshot_rows(record.group))
                self.count("dependency_rows_checked", len(rows))
                self.count("dependency_cold_entries_checked", len(entries))
                dependency = (common, rows, entries,
                              record.last_used)
                if self.short_circuit:
                    self.count("score_dependencies_built")
                if dependencies is None:
                    current[record.group] = (record, record.tree, record.node, signature, dependency)
                else:
                    dependencies[record.group] = dependency
        finally:
            if self.eligible_dependencies:
                self.count("proof_full_record_checks", full_checks)
                self.count("proof_signatures_built", signatures_built)
                self.count("proof_mutable_checks", mutable_checks)
                self.count("proof_record_reuses", record_reuses)
        if self.partition is not None and tuple(current) != tuple(
                group for group in structure if group in current):
            raise ValueError("order_changed")
        return current, partition, dependencies

    def _scan_physical(self, record):
        pages = self.store._reclaim_pages(record)
        if pages <= 0:
            self.count("physical_skipped")
            return pages, False
        self.count("physical_checked")
        if self.physical is not None:
            self.physical.count("can_retire_calls")
        return pages, self.store.pool.can_retire_shared(record.ref)

    def _eligible(self, records, *, structural=False):
        eligible = {}
        leaves = []
        for record in records:
            if not structural and not self.store._factor_leaf(record):
                self.count("physical_skipped")
                continue
            leaves.append(record)
        if self.physical is not None:
            self.physical.prune(leaves)
        for record in leaves:
            pages, can_retire = (self.physical.eligibility(record) if self.physical is not None
                                 else self._scan_physical(record))
            if pages > 0 and can_retire:
                eligible[record.group] = pages
        return eligible

    def maintain(self):
        store, adapter = self.store, self.store.value_adapter
        self._retained_actions.clear()
        try:
            previous_snapshot = (getattr(adapter, "snapshot", None)
                                 if self.eligible_dependencies else None)
            refreshed = adapter.refresh()
            if refreshed:
                store._cost_version += 1
                store._dirty = True
            reuse = (getattr(adapter, "_reclaim_reuse", None)
                     if self.eligible_dependencies else None)
            proof = reuse.validation if reuse is not None and reuse.active else None
            # A True refresh must also have published a new snapshot. Repeated
            # consumption, skipped captures and scope resets use full proofs.
            fresh_proof = (proof if proof is not None and refreshed
                           and adapter.snapshot is not previous_snapshot else None)
            records = tuple(store._node_records.values())
            # The eligibility map remains maintenance-local; only native
            # event-observed physical results may survive within this scope.
            eligible = {} if self.eligible_dependencies else None
            frontier_records = self.frontier.records() if self.frontier is not None else None
            if eligible is not None:
                eligible = self._eligible(records if frontier_records is None else frontier_records,
                                          structural=frontier_records is not None)
            try:
                current, partition, dependencies = self._proof(
                    records, eligible,
                    frontier=self.frontier if frontier_records is not None else None,
                    fresh_proof=fresh_proof)
                reason = "initial" if self.partition is None else None
            except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
                self._validation_token = None
                current, partition, dependencies = {}, None, None
                reason = str(exc) if type(exc) is ValueError else "capture_failed"
                if self.physical is not None:
                    self.physical.clear()
                if frontier_records is not None:
                    self.frontier.invalidate("proof_failed")
                    frontier_records = None
                if self.eligible_dependencies:
                    eligible = self._eligible(records)
            if reason is not None:
                self.count("full_fallback")
                self.count("full_fallback_" + reason)
                store.candidates.clear()
                self.order = {record.group: order for order, record in enumerate(records)}
            live = {}
            retained_actions = {}
            candidate_records = records if frontier_records is None else frontier_records
            if frontier_records is not None:
                groups = {record.group for record in frontier_records}
                for group in self.records.keys() - groups:
                    store.candidates.discard(group)
            for record in candidate_records:
                if eligible is None:
                    pages = store._reclaim_pages(record)
                    leaf = store._factor_leaf(record)
                    if self.short_circuit and (not leaf or pages <= 0):
                        self.count("physical_skipped")
                        can_retire = False
                    else:
                        if self.short_circuit:
                            self.count("physical_checked")
                        can_retire = store.pool.can_retire_shared(record.ref)
                    ready = leaf and pages and can_retire
                else:
                    pages = eligible.get(record.group, 0)
                    ready = pages > 0
                evidence = current.get(record.group)
                if not ready:
                    store.candidates.discard(record.group)
                    # Eligible-only mode keeps no score, action, reason or
                    # receipt for this record; its structural proof stays above.
                    if evidence is not None and not self.eligible_dependencies:
                        live[record.group] = (*evidence, None, None)
                    continue
                dependency = (dependencies.get(record.group) if dependencies is not None
                              else evidence[4] if evidence is not None else None)
                old = self.records.get(record.group)
                action = store.candidates.current_action(record.group)
                retained = (reason is None and old is not None and evidence is not None
                            and old[4] == dependency and old[5] == action
                            and action is not None and action.expected_pages == pages
                            and action.generation == record.generation
                            and action.recency == record.last_used)
                if retained:
                    loss_reason = old[6]
                    if action.value_version != store._cost_version:
                        action = store.candidates.rebase(action, store._cost_version)
                        if action is None:
                            raise RuntimeError("candidate disappeared during rebase")
                        self.count("rebased")
                    self.count("retained")
                    retained_actions[record.group] = (record, action, adapter, adapter.snapshot)
                else:
                    loss = adapter.loss(record, 0)
                    loss_reason = adapter.last_reason
                    self.count("rescored")
                    action = ReclaimAction(record.group, record.generation, 0, pages,
                                           loss, store._cost_version, record.last_used)
                    store.candidates.replace(record.group, (action,),
                                             order_key=self.order[record.group])
                    store.tree_stats["candidate_updates"] += 1
                    self.count("replaced")
                if evidence is not None:
                    if self.eligible_dependencies:
                        live[record.group] = (*evidence, dependency, action, loss_reason)
                    else:
                        live[record.group] = (*evidence, action, loss_reason)
            for group in self.records.keys() - {r.group for r in records}:
                store.candidates.discard(group)
            self.records, self.partition = live, partition
            if self.eligible_dependencies:
                self.structure = current
            self._retained_actions = retained_actions
            if self.eligible_dependencies:
                # Publish only after the whole maintenance accepted the proof.
                self._validation_token = proof.token if partition is not None else None
            store._dirty = False
        except BaseException:
            self.clear()
            store.candidates.clear()
            store._dirty = True
            self.count("full_fallback_capture_failed")
            raise

    def selected(self, record, action):
        """Restore witnesses only for this maintenance's proven reused action."""
        receipt = self._retained_actions.pop(action.group, None)
        adapter = self.store.value_adapter
        if (receipt is None or not self.active or self.partition is None
                or receipt[0] is not record or receipt[1] is not action
                or receipt[2] is not adapter or receipt[3] is not adapter.snapshot):
            return
        try:
            loss = adapter.loss(record, 0)
            self.count("selected_rescored")
            if loss != action.loss_ms:
                raise RuntimeError("reused candidate loss changed during selection")
        except BaseException:
            self.clear()
            self.store.candidates.clear()
            self.store._dirty = True
            raise
