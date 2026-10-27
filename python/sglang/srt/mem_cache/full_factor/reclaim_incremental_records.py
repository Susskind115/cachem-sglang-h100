"""Static descriptions for settled native withdrawals in one reclaim scope.

The witness route compares current registrations and live fields. The event
route retains initially validated canonical descriptions and registration rows;
observed writes revoke reuse, except for a settled native whole withdrawal.
Neither route owns dynamic facts, READY, costs or physical eligibility.
"""

from types import FunctionType
from contextlib import nullcontext

from sglang.srt.mem_cache.full_factor.factor_reclaim_value import FactorReclaimValueAdapter, CostCalibration, SnapshotLimits
from sglang.srt.mem_cache.full_factor.reclaim_group_reuse import ReclaimGroupReuse
from sglang.srt.mem_cache.full_factor.reclaim_local_coverage import ValuationMatchesSource
from sglang.srt.mem_cache.full_factor.tree_factor_cache import TreeFullFactorCache
from sglang.srt.mem_cache.full_factor.tree_factor_facts import TreeFactorFacts
from sglang.srt.mem_cache.full_factor.factor_physical_eligibility import FactorPhysicalEligibility, _supported as native_pool
from sglang.srt.mem_cache.full_factor.factor_leaf_frontier import FactorLeafFrontier
from sglang.srt.mem_cache.full_factor.factor_aware_coverage import CoverageIndex
from sglang.srt.mem_cache.full_factor.factor_coverage_view import IncrementalCoverageIndex
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore


_ADAPTER = {name: getattr(FactorReclaimValueAdapter, name) for name in (
    "_registrations", "_calibration", "_capture", "_capture_snapshot",
    "_capture_snapshot_body", "_capture_records", "coverage_changed",
    "_capture_records_body",
)}
_STORE = {name: getattr(TreeFullFactorCache, name) for name in (
    "reclaim_scope", "_reclaim_scope_body", "_withdraw", "_frontier_event",
    "_changed", "record_reserved", "invalidate", "on_node_split", "_release_owner",
)}
_RELEASE = ReclaimGroupReuse.release_contexts
_SOURCE_RELEASE = ValuationMatchesSource.release
_PHYSICAL_EVENT = FactorPhysicalEligibility.event
_FACT_RECORD = TreeFactorFacts._record
_FACT_VALID_RECORD = TreeFactorFacts.valid_record
_NODE_BY_ID = UnifiedTreeCore.node_by_id
_BINDING = FactorReclaimValueAdapter._binding
_PREFILL, _RESTORE = CostCalibration.prefill, CostCalibration.restore
_UNREGISTER = UnifiedRadixCache.unregister_convreplay_logical_span
_FRONTIER_EVENT = FactorLeafFrontier.event
_INDEX = {cls: {name: getattr(cls, name) for name in ("invalidate", "_remove", "_forget")
                if hasattr(cls, name)} for cls in (CoverageIndex, IncrementalCoverageIndex)}
_COVERAGE_INVALIDATOR = None


def register_coverage_invalidator(wrapper, original):
    """Declare the audited coverage wrapper at its installation site.

    Registration is explicit; __wrapped__ alone never grants compatibility.
    The wrapper delegates through a module global, which must stay pinned too.
    """
    global _COVERAGE_INVALIDATOR
    if (type(wrapper) is not FunctionType or original is not _STORE["invalidate"]
            or getattr(wrapper, "__wrapped__", None) is not original
            or wrapper.__globals__.get("original_invalidate") is not original):
        return False
    if _COVERAGE_INVALIDATOR is not None:
        return _supported_invalidator(wrapper)
    _COVERAGE_INVALIDATOR = wrapper, original, wrapper.__code__
    return True


def _supported_invalidator(function):
    if function is _STORE["invalidate"]:
        return True
    registered = _COVERAGE_INVALIDATOR
    return (registered is not None and function is registered[0]
            and function.__code__ is registered[2]
            and getattr(function, "__wrapped__", None) is registered[1]
            and function.__globals__.get("original_invalidate") is registered[1])


class IncrementalRecordsScope:
    def __init__(self, adapter):
        self.adapter, self.store = adapter, adapter.store
        self.disabled = False
        self.seeded = False
        self.can_seed = False
        self.entries = {}
        self.epoch = None
        self.rows = None
        self.pending = None
        self.version = self.store._ownership_version
        self.events = bool(getattr(adapter, "use_record_events", False))
        self._event_limits = adapter.limits
        self.input_revision = 0
        self._event_registration_rows = None
        self._event_withdraw = None
        self._event_deletes = set()
        if self.events:
            from sglang.srt.mem_cache.full_factor.reclaim_record_events import install_record_tracking, ensure_record_directories

            if not install_record_tracking() or not ensure_record_directories(self.store):
                self.disable("event_source_unsupported")
        self.records = self.store.records
        self.owners = self.store._node_records
        self.pool = self.store.pool
        self.capturing = False

    def observe(self):
        if not self.events or self.disabled:
            return nullcontext()
        from sglang.srt.mem_cache.full_factor.reclaim_record_events import observation_scope

        return observation_scope(self)

    def note_record_write(self, record, field):
        if self.disabled:
            return
        group = getattr(record, "group", None)
        entry = self.entries.get(group)
        owned = (entry is not None and entry[0] is record) if self.seeded else (
            self.store.records.get(group) is record)
        if not owned:
            # New membership is handled by the directory notification. Request
            # views and Records belonging to other stores are not this table.
            return
        self.input_revision += 1
        self.adapter._stats["records_event_record_writes"] += 1
        if not self.seeded:
            self.disable("event_write_before_seed")
            return
        expected = self._event_withdraw
        if expected is not None and record is expected[0] and field == "valid":
            return
        self.disable("event_static_write")

    def note_directory_write(self, directory, operation, key):
        if self.disabled:
            return
        self.input_revision += 1
        self.adapter._stats["records_event_directory_writes"] += 1
        if not self.seeded:
            self.disable("event_directory_before_seed")
            return
        expected = self._event_withdraw
        if expected is not None and operation == "delete":
            record, group, node_id = expected
            if ((directory is self.records and key == group)
                    or (directory is self.owners and key == node_id)):
                marker = id(directory), key
                if marker not in self._event_deletes and directory.get(key) is record:
                    self._event_deletes.add(marker)
                    return
        self.disable("event_directory_write")

    def capture_input_unchanged(self, revision):
        from sglang.srt.mem_cache.full_factor.reclaim_record_events import active_frame

        return (self.input_revision == revision
                and not (self.seeded and self.disabled)
                and self.adapter._incremental_records_scope is self
                and active_frame.get() is self
                and self.supported())

    def begin_withdraw(self, record):
        if not self.events or self.disabled or not self.seeded:
            return
        if self._event_withdraw is not None or not self.supported():
            self.disable("event_withdraw_boundary")
            return
        entry = self.entries.get(record.group)
        if entry is None or entry[0] is not record:
            self.disable("event_withdraw_record")
            return
        self._event_withdraw = record, record.group, record.node_id
        self._event_deletes.clear()

    def registration_rows(self):
        if not self.events or self.disabled or not self.seeded:
            return None
        if (self._event_withdraw is not None or self.version != self.store._ownership_version
                or len(self.records) != len(self.owners) or len(self.records) != len(self.entries)):
            self.disable("event_directory_boundary")
            return None
        if self._event_registration_rows is None:
            self._event_registration_rows = tuple(item[2] for item in self.entries.values())
            self.adapter._stats["records_registration_materializations"] += 1
            self.adapter._stats["records_registration_materialized_entries"] += len(self.entries)
        self.adapter._stats["records_registration_reuses"] += 1
        self.adapter._stats["records_registration_visits_avoided"] += len(self.entries)
        return self._event_registration_rows

    def note_witness_failure(self, group, record, frozen, row, witness, binding, slots):
        absent = object()
        predicates = {
            "registration_row": row == witness,
            "directory_identity": self.store.records.get(group) is record,
            "group": record.group == group,
            "generation": record.generation == witness[1],
            "valid": record.valid is witness[2],
            "tokens": id(record.tokens) == witness[3],
            "slots": record.slots is slots,
            "tree": (getattr(record, "tree", None) is not None) is witness[7],
            "binding": getattr(record, "binding", None) is binding,
            "namespace": getattr(record, "_extra_key", absent) == witness[6],
        }
        failed = [name for name, passed in predicates.items() if not passed]
        for name in failed:
            self.adapter._stats["records_witness_mismatch_" + name] += 1
        missing_pending = (failed == ["namespace"] and frozen is None and not record.valid
                           and not hasattr(record, "_extra_key") and witness[6] is None)
        if missing_pending:
            self.adapter._stats["records_witness_pending_missing_namespace"] += 1
        samples = self.adapter._record_witness_failures
        if len(samples) < 16:
            samples.append(dict(group=group, failed=failed, valid=bool(record.valid),
                                frozen_present=frozen is not None,
                                pending_missing_namespace=missing_pending))

    def disable(self, reason):
        if not self.disabled:
            self.adapter._stats["records_incremental_fallbacks"] += 1
            self.adapter._stats["records_incremental_fallback_" + reason] += 1
            if self.events and self.seeded:
                # Replacing an object can preserve every registration value.
                # Force a fresh capture instead of taking the unchanged epoch.
                self.adapter._dirty = True
                self.adapter._loss_cache.clear()
        self.disabled = True
        self.entries.clear()
        self.rows = self.epoch = self.pending = None
        self.can_seed = False
        self._event_registration_rows = self._event_withdraw = None
        self._event_deletes.clear()

    def supported(self):
        from sglang.srt.mem_cache.full_factor.reclaim_validation import native_record_input_source

        self.adapter._stats["records_native_guards"] += 1
        adapter, store = self.adapter, self.store
        if self.events:
            from sglang.srt.mem_cache.full_factor.reclaim_record_events import active_frame, tracking_supported

            if (active_frame.get() is not self or not tracking_supported()
                    or type(adapter.limits) is not SnapshotLimits
                    or adapter.limits is not self._event_limits):
                return False
        if (not adapter.use_incremental_records or adapter.use_record_input_proof
                or not native_record_input_source(adapter)
                or store.value_adapter is not adapter
                or adapter._incremental_records_scope is not self
                or store.records is not self.records or store._node_records is not self.owners
                or store.pool is not self.pool
                or any(getattr(getattr(adapter, name, None), "__func__", None) is not fn
                       for name, fn in _ADAPTER.items())
                or any(getattr(getattr(store, name, None), "__func__", None) is not fn
                       for name, fn in _STORE.items() if name != "invalidate")
                or not _supported_invalidator(getattr(getattr(store, "invalidate", None), "__func__", None))
                or adapter._binding is not _BINDING
                or not native_pool(store.pool)):
            return False
        observers = getattr(store.pool, "_mutation_observers", None)
        if type(observers) is not tuple:
            return False
        for entry in observers:
            if type(entry) is not tuple or len(entry) != 2:
                return False
            callback = entry[1]
            owner = getattr(callback, "__self__", None)
            if (type(owner) is not FactorPhysicalEligibility
                    or getattr(callback, "__func__", None) is not _PHYSICAL_EVENT
                    or owner is not getattr(store._reclaim_candidate_reuse, "physical", None)):
                return False
        reuse = adapter._reclaim_reuse
        if reuse is not None:
            if (type(reuse) is not ReclaimGroupReuse
                    or getattr(reuse.release_contexts, "__func__", None) is not _RELEASE):
                return False
            if reuse.sources is not None and (type(reuse.sources) is not list or any(
                    type(source) is not ValuationMatchesSource
                    or getattr(source.release, "__func__", None) is not _SOURCE_RELEASE
                    for source in reuse.sources)):
                return False
        topology = getattr(getattr(store, "_reclaim_tree_facts", None), "_topology", None)
        core = getattr(topology, "core", None)
        if core is not None and (type(core) is not UnifiedTreeCore
                or getattr(core.node_by_id, "__func__", None) is not _NODE_BY_ID):
            return False
        costs = adapter._costs
        return (costs is None or (type(costs) is CostCalibration
                and getattr(costs.prefill, "__func__", None) is _PREFILL
                and getattr(costs.restore, "__func__", None) is _RESTORE))

    def begin_registration(self):
        self.epoch = self.rows = None
        if not self.disabled and not self.supported():
            self.disable("unsupported_native")

    def end_registration(self, epoch):
        if not self.disabled:
            self.epoch, self.rows = epoch, epoch[1]

    def capture_epoch(self, epoch):
        if not self.disabled and self.epoch is not epoch:
            self.disable("registration_boundary")

    def prepare(self, facts):
        self.can_seed = False
        if self.disabled:
            return False
        if self.capturing:
            self.disable("nested_capture")
            return False
        if (not self.supported() or type(self.adapter._costs) is not CostCalibration
                or type(facts) is not TreeFactorFacts
                or getattr(facts._record, "__func__", None) is not _FACT_RECORD
                or getattr(facts.valid_record, "__func__", None) is not _FACT_VALID_RECORD):
            self.disable("unsupported_capture")
            return False
        if self.events and (len(self.records) != len(self.owners)
                            or len(facts._records) != len(self.owners)):
            self.disable("event_noncanonical_directory")
            return False
        if (self.rows is None or self.pending is not None
                or self.version != self.store._ownership_version
                or len(self.rows) != len(self.store.records)
                or (self.seeded and len(self.entries) != len(self.rows))):
            self.disable("scope_boundary")
            return False
        self.capturing = True
        self.can_seed = not self.seeded
        return self.seeded

    def finish(self):
        if not self.disabled and self.can_seed:
            self.seeded = True
            self.adapter._stats["records_static_map_builds"] += 1
            self.adapter._stats["records_static_map_entries"] += len(self.entries)
            if self.events:
                self._event_registration_rows = self.rows
        self.can_seed = False
        self.capturing = False

    def event(self, event, *args):
        if self.disabled:
            return
        if self.capturing:
            self.disable("capture_event")
            return
        if event == "withdraw" and len(args) == 1:
            if self.pending is not None or not self.supported():
                self.disable("withdraw_boundary")
                return
            record = args[0]
            index = getattr(self.store, "coverage_index", None)
            frontier = getattr(self.store._reclaim_candidate_reuse, "frontier", None)
            if (type(record.tree) is not UnifiedRadixCache
                    or getattr(record.tree.unregister_convreplay_logical_span, "__func__", None)
                    is not _UNREGISTER
                    or (index is not None and (type(index) not in _INDEX or any(
                        getattr(getattr(index, name, None), "__func__", None) is not fn
                        for name, fn in _INDEX[type(index)].items())))
                    or (frontier is not None and (type(frontier) is not FactorLeafFrontier
                        or getattr(frontier.event, "__func__", None) is not _FRONTIER_EVENT))):
                self.disable("withdraw_callback")
                return
            if (self.version != self.store._ownership_version
                    or (self.seeded and (record.group not in self.entries
                        or self.entries[record.group][0] is not record))):
                self.disable("withdraw_record")
                return
            self.pending = record
        elif event == "settled" and not args and self.pending is not None:
            record = self.pending
            if self.events and self.seeded:
                expected = self._event_withdraw
                if (expected is None or expected[0] is not record
                        or self._event_deletes != {(id(self.records), expected[1]),
                                                   (id(self.owners), expected[2])}):
                    self.disable("event_unsettled_directory")
                    return
            if (not self.supported() or self.store._ownership_version != self.version + 1
                    or self.store.records.get(record.group) is record
                    or self.store._node_records.get(record.node_id) is record):
                self.disable("withdraw_unsettled")
                return
            self.entries.pop(record.group, None)
            memo = self.adapter._reclaim_record_cache
            if memo is not None:
                memo.pop(record.group, None)
            self.adapter._validated_paths.pop(record.group, None)
            self.version = self.store._ownership_version
            self.pending = None
            self._event_withdraw = self._event_registration_rows = None
            self._event_deletes.clear()
            self.epoch = self.rows = None
            self.adapter._stats["records_withdraw_events"] += 1
        else:
            self.disable("event_" + event)

    def close(self):
        self.entries.clear()
        self.rows = self.epoch = self.pending = None
        self.disabled = True
        self._event_registration_rows = self._event_withdraw = None
        self._event_deletes.clear()
