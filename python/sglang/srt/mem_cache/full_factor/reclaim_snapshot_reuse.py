"""Opt-in reuse of record inputs inside the native reclaim transaction.

Demand/State registrations and the READY inventory remain freshly observed.
Only successful native whole withdrawals preserve cached record descriptions.
No alternate record numbering or snapshot representation is introduced.
"""

from contextlib import contextmanager

from sglang.srt.mem_cache.full_factor.factor_reclaim_value import FactorReclaimValueAdapter
from sglang.srt.mem_cache.full_factor.cold_tail_value import ColdTailValueAdapter
from sglang.srt.mem_cache.full_factor.factor_physical_eligibility import FactorPhysicalEligibility, _supported
from sglang.srt.mem_cache.full_factor.tree_factor_cache import TreeFullFactorCache
from sglang.srt.mem_cache.full_factor.native_information_full_factor import NativeInformationFullFactorCache


_METHODS = ("_withdraw", "_changed", "_frontier_event", "record_reserved",
            "_new_interval", "on_node_split", "reclaim_record")
_PRODUCERS = {
    cls: {name: getattr(cls, name) for name in _METHODS}
    for cls in (TreeFullFactorCache, NativeInformationFullFactorCache)
}
_RECORD_BODY = FactorReclaimValueAdapter._capture_records_body


class ReclaimSnapshotReuse:
    def __init__(self, store):
        self.store, self.adapter = store, store.value_adapter
        self.pool = store.pool
        self.active = False
        self.disabled = False
        self.rows = None
        self.rows_tuple = None
        self.ownership = store._ownership_version
        self.pending = None
        self.published = False
        self.observers = None
        self.ready_key = None
        self.positions = {}

    def count(self, name, amount=1):
        self.adapter._stats["scope_reuse_" + name] += amount

    def invalidate(self, reason):
        if not self.disabled:
            self.count("invalidations")
            self.count("fallback_" + reason)
        self.disabled = True
        self.rows = self.rows_tuple = self.pending = None
        self.positions.clear()
        self.ready_key = None
        self.published = False
        # A failed inheritance proof must not take the unchanged-epoch return.
        self.adapter._dirty = True
        self.adapter._loss_cache.clear()
        for name in ("_cold_results", "_cold_entries"):
            values = getattr(self.adapter, name, None)
            if values is not None:
                values.clear()

    def supported(self):
        methods = _PRODUCERS.get(type(self.store))
        return (methods is not None
                and type(self.adapter) in (FactorReclaimValueAdapter, ColdTailValueAdapter)
                and getattr(self.adapter._capture_records_body, "__func__", None) is _RECORD_BODY
                and all(getattr(getattr(self.store, name, None), "__func__", None) is fn
                        for name, fn in methods.items())
                and not any(getattr(self.adapter, name, False) for name in (
                    "use_incremental_records", "use_record_events", "use_record_input_proof"))
                and self.store.reclaim_context == "reuse_candidates_eligible"
                and _supported(self.pool))

    def check(self):
        if not self.active or self.disabled:
            return False
        if not self.supported() or self.store.pool is not self.pool:
            self.invalidate("implementation")
        elif self.pool._mutation_observers is not self.observers:
            self.invalidate("observers")
        elif self.pending is not None:
            self.invalidate("unsettled")
        elif self.store._ownership_version != self.ownership:
            self.invalidate("ownership")
        elif self.rows is not None and len(self.store.records) != len(self.rows):
            self.invalidate("directory_size")
        return not self.disabled

    @contextmanager
    def scope(self):
        previous = getattr(self.adapter, "_snapshot_scope_reuse", None)
        if previous is not None:
            previous.invalidate("nested")
        self.adapter._snapshot_scope_reuse = self
        self.active = True
        self.count("scopes")
        try:
            if not self.supported():
                self.invalidate("unsupported")
                yield self
                return
            # The existing physical cache is the only permitted sibling observer.
            for _, callback in self.pool._mutation_observers:
                owner = getattr(callback, "__self__", None)
                if (type(owner) is not FactorPhysicalEligibility
                        or owner.store is not self.store
                        or getattr(callback, "__func__", None) is not FactorPhysicalEligibility.event):
                    self.invalidate("unknown_observer")
                    break
            with self.pool.observe_mutations(self.pool_event):
                self.observers = self.pool._mutation_observers
                yield self
        except BaseException:
            self.invalidate("exception")
            raise
        finally:
            self.active = False
            self.rows = self.rows_tuple = self.pending = None
            self.positions.clear()
            self.adapter._snapshot_scope_reuse = previous

    def pool_event(self, kind, pages, ref_key):
        # Pool notifications run before writes: never inspect pool state here.
        if self.disabled:
            return
        pending = self.pending
        if (pending is None or kind != "replace"
                or pages != pending[2].pages
                or ref_key != (pending[2].source, pending[2].stop)):
            self.invalidate("pool_" + str(kind))
            return
        pending[3] += 1

    def event(self, event, *args):
        if self.disabled:
            return
        if event == "withdraw":
            record, = args
            if (self.pending is not None or not self.published or self.rows is None
                    or record.group not in self.rows
                    or self.store._ownership_version != self.ownership):
                self.invalidate("withdraw_source")
                return
            self.pending = [record.group, record.node_id, record.ref, 0]
        elif event == "settled":
            pending = self.pending
            if (pending is None or pending[3] != 1
                    or self.store._ownership_version != self.ownership + 1
                    or pending[0] in self.store.records
                    or pending[1] in self.store._node_records
                    or len(self.store.records) != len(self.rows) - 1):
                self.invalidate("settled")
                return
            del self.rows[pending[0]]
            self.rows_tuple = None
            self.ownership = self.store._ownership_version
            self.pending = None
            self.count("withdrawals")
        else:
            self.invalidate("event_" + str(event))

    def registration_rows(self):
        if self.disabled or self.rows is None:
            return None
        if self.rows_tuple is None:
            self.rows_tuple = tuple(self.rows.values())
            self.count("registration_materializations")
            self.count("registration_output_records", len(self.rows))
        self.count("registration_reuses")
        self.count("registration_visits_avoided", len(self.rows))
        return self.rows_tuple

    def registered(self, rows):
        if not self.disabled and self.rows is None:
            self.rows_tuple = tuple(rows)
            self.rows = {row[0]: row for row in self.rows_tuple}
            self.count("registration_seeds")

    def snapshot_published(self, snapshot):
        if self.disabled:
            return
        if snapshot.reason is not None:
            self.invalidate("unknown_snapshot")
        elif self.check():
            self.published = True

    def frozen_record(self, record):
        if self.disabled or not self.published:
            return None
        memo = self.adapter._reclaim_record_cache
        cached = memo.get(record.group) if memo is not None else None
        if cached is not None and cached[0] is record and record.group in self.rows:
            self.count("record_description_reuses")
            return cached[1]
        return None

    def ready_inventory(self, ready):
        # Current inventory is still read. Only the derived content match is cached.
        key = tuple(ready)
        if key != self.ready_key:
            self.positions.clear()
            self.ready_key = key
            self.count("ready_inventory_changes")

    def ready_positions(self, group, prefix, live_hashes):
        if self.disabled:
            return None
        cached = self.positions.get(group)
        if cached is None or cached[0] is not prefix:
            return None
        live_hashes.update(cached[2])
        self.count("ready_positions_reuses")
        return cached[1]

    def remember_positions(self, group, prefix, matching, live_hashes):
        if not self.disabled:
            hashes = {key: live_hashes[key] for position, _ in self.ready_key or ()
                      if (key := (group, position)) in live_hashes}
            self.positions[group] = prefix, matching, hashes

