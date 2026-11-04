"""Transaction-local positive cold intervals; coverage and READY stay dynamic."""

from contextlib import contextmanager
from collections.abc import Mapping
from types import MappingProxyType


class _ColdEntry(Mapping):
    """Immutable host entry used only by the opt-in snapshot reuse path."""

    __slots__ = ("_values",)

    def __init__(self, values):
        self._values = MappingProxyType(dict(values))

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return _ColdEntry, (dict(self._values),)


def _immutable_entry(entry):
    if (type(entry.get("ready")) is tuple
            and all(type(position) is int for position in entry["ready"])
            and all(type(value) in (str, int, float, type(None))
                     for key, value in entry.items() if key != "ready")):
        return _ColdEntry(entry)
    return None
class ReclaimColdInputs:
    def __init__(self):
        self.active = False
        self.records = {}
        self.groups = {}
        self.validation_token = None

    def clear(self):
        self.records = {}
        self.groups.clear()
        self.validation_token = None

    @contextmanager
    def scope(self, adapter=None):
        previous = self.active
        self.clear()
        if adapter is not None and adapter._reclaim_reuse is not None:
            adapter._reclaim_reuse.release_contexts()
        self.active = True
        try:
            yield
        finally:
            self.clear()
            if adapter is not None and adapter._reclaim_reuse is not None:
                adapter._reclaim_reuse.release_contexts()
            self.active = previous

    def _check_records(self, adapter):
        current = {}
        unchanged = True
        for frozen in adapter.snapshot_records():
            record = adapter.store.records[frozen.group]
            start = getattr(record, "span_start", None)
            stop = getattr(record, "span_stop", None)
            previous = self.records.get(frozen.group)
            # Arbitrary invalid span objects are not safe equality keys. The
            # original preparation handles them; conservatively rebuild.
            if (type(start) not in (int, type(None)) or type(stop) not in (int, type(None))
                    or previous is None or previous[0] is not record
                    or previous[1].tokens is not frozen.tokens
                    or previous[1].generation != frozen.generation
                    or previous[1].namespace != frozen.namespace
                    or previous[1].binding != frozen.binding
                    or type(previous[2]) is not type(start) or previous[2] != start
                    or type(previous[3]) is not type(stop) or previous[3] != stop):
                unchanged = False
            current[frozen.group] = record, frozen, start, stop
        adapter._cold_stats["reclaim_cold_records_checked"] += len(current)
        self.records = current
        return unchanged

    def _apply_lightweight_withdraw(self, adapter, delta, validation=None):
        """Drop settled whole-withdraw records from the existing cold view."""
        current_proof = (validation is not None and validation.local_checked
                         and adapter.snapshot is not None
                         and validation.snapshot is adapter.snapshot
                         and self.validation_token is not None
                         and self.validation_token is validation.previous_token)
        # Only the current linked proof excludes unpublished captures from the
        # member domain. Without it, retain the conservative store-wide guard.
        current = validation.records if current_proof else adapter.store.records
        applied_groups = delta.setdefault("cold_deleted_groups", set())
        deleted = tuple(group for group in delta.get("deleted_groups", ())
                        if group not in applied_groups)
        if (delta.get("cold_inputs_applied", False) or not deleted
                or not self.records
                or len(self.records) - len(deleted) != len(current)
                or any(group not in self.records or group in adapter.store.records
                       or group in current
                       for group in deleted)):
            return False
        retained = len(self.records) - len(deleted)
        self.records = {group: value for group, value in self.records.items()
                        if group not in deleted}
        self.validation_token = validation.token if current_proof else None
        applied_groups.update(deleted)
        delta["cold_inputs_applied"] = True
        adapter._cold_stats["reclaim_cold_lightweight_withdraw_reuses"] += 1
        adapter._cold_stats["reclaim_cold_record_checks_avoided"] += retained
        return True

    def prepare(self, adapter):
        stats = adapter._cold_stats
        reuse = adapter._reclaim_reuse
        snapshot_reuse = (reuse is not None and reuse.active and
                          getattr(adapter.store, "use_reclaim_snapshot_reuse", False) is True)
        shared = reuse is not None and reuse.active and reuse.shared_validation
        validation = reuse.validation if shared else None
        lightweight_delta = None
        if getattr(adapter.store, "use_lightweight_withdraw_delta", False):
            get_delta = getattr(adapter.store, "lightweight_withdraw_delta", None)
            lightweight_delta = get_delta() if callable(get_delta) else None
        lightweight_records = False
        if lightweight_delta is not None and lightweight_delta.get("valid"):
            lightweight_records = self._apply_lightweight_withdraw(
                adapter, lightweight_delta, validation)
        if lightweight_records:
            unchanged = True
        elif (validation is not None and validation.local_checked
                and validation.snapshot is adapter.snapshot):
            # Valid now is insufficient: local must have compared against the
            # exact observation that produced our retained cold templates.
            if (self.validation_token is not None
                    and self.validation_token is validation.previous_token):
                unchanged = validation.stable
                adapter._stats["reclaim_shared_cold_reuses"] += 1
                adapter._stats["reclaim_shared_cold_record_checks_avoided"] += len(validation.records)
            elif (getattr(adapter.store, "use_native_information_cold", False)
                    and not self.groups):
                # No retained templates depend on the old observation. Current
                # records were already validated by the shared local consumer.
                unchanged = True
                stats["native_information_cold_empty_checks_avoided"] += 1
                stats["native_information_cold_record_checks_avoided"] += len(validation.records)
            else:
                adapter._stats["reclaim_shared_cold_fallback_receipt_mismatch"] += 1
                unchanged = self._check_records(adapter)
            self.records = validation.records
            self.validation_token = validation.token
        else:
            if shared:
                adapter._stats["reclaim_shared_cold_fallback_missing_proof"] += 1
            unchanged = self._check_records(adapter)
            self.validation_token = None
        if not unchanged:
            self.groups.clear()
            stats["reclaim_cold_geometry_rebuilds"] += 1
        live_groups = {}
        for group, context in adapter._valuation_contexts.items():
            prefix, demand = context["prefix"], context["demand"]
            cached = self.groups.get(group)
            if (cached is None or cached[0] is not prefix or cached[1] is not demand
                    or cached[2] != adapter.cold_strength):
                templates = []

                def retain(record_group, record, matched, entry):
                    static = {key: value for key, value in entry.items()
                              if key not in ("ready", "alternative")}
                    template = (record_group, record, matched, static)
                    if snapshot_reuse:
                        template = (*template, _immutable_entry(entry))
                    templates.append(template)

                scanned = adapter._prepare_cold_group(group, context, retain)
                live_groups[group] = prefix, demand, adapter.cold_strength, tuple(templates)
                stats["reclaim_cold_groups_rebuilt"] += 1
                stats["reclaim_cold_templates_built"] += len(templates)
                # Legacy custom preparers may still return None after materializing.
                stats["reclaim_cold_record_scans"] += (
                    scanned if scanned is not None else len(context["matches"]) if prefix else 0)
                continue
            if context.get("_cold_summary_requested"):
                summary, record_count = adapter._cold_context_coverage(context)
            else:
                matches = context["matches"]
                record_count = len(matches)
                summary = adapter._cold_coverage(matches) if prefix and matches else None
            stats["reclaim_cold_group_hits"] += 1
            stats["reclaim_cold_record_scans_avoided"] += record_count if prefix else 0
            if context["matches"] is None:
                stats["reclaim_cold_matches_materializations_avoided"] += 1
                stats["reclaim_cold_matches_record_scans_avoided"] += record_count
            retained = []
            if prefix and record_count:
                best, winners, second = summary
                for template in cached[3]:
                    record_group, record, matched, static = template[:4]
                    frozen = adapter.snapshot_record(record_group)
                    if frozen is None or self.records[record_group][0] is not record:
                        if snapshot_reuse:
                            adapter._stats["scope_reuse_cold_templates_removed"] += 1
                        continue
                    alternative = second if matched == best and winners == 1 else best
                    previous = template[4] if snapshot_reuse and len(template) == 5 else None
                    entry = (previous if previous is not None
                             and previous["ready"] == context["ready"]
                             and previous["alternative"] == alternative else
                             dict(static, ready=context["ready"], alternative=alternative))
                    if snapshot_reuse and not isinstance(entry, _ColdEntry):
                        immutable = _immutable_entry(entry)
                        entry = immutable if immutable is not None else entry
                        if immutable is not None:
                            template = (*template[:4], immutable)
                        adapter._stats["scope_reuse_cold_entries_built"] += 1
                    adapter.add_cold_entry(record_group, entry)
                    retained.append(template)
            live_groups[group] = prefix, demand, adapter.cold_strength, tuple(retained)
            stats["reclaim_cold_entries_reused"] += len(retained)
        self.groups = live_groups
