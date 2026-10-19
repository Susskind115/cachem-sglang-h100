"""Transaction-local positive cold intervals; coverage and READY stay dynamic."""

from contextlib import contextmanager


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
        for frozen in adapter.snapshot.records:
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

    def prepare(self, adapter):
        stats = adapter._cold_stats
        reuse = adapter._reclaim_reuse
        shared = reuse is not None and reuse.active and reuse.shared_validation
        validation = reuse.validation if shared else None
        if (validation is not None and validation.local_checked
                and validation.snapshot is adapter.snapshot):
            # Valid now is insufficient: local must have compared against the
            # exact observation that produced our retained cold templates.
            if (self.validation_token is not None
                    and self.validation_token is validation.previous_token):
                unchanged = validation.stable
                adapter._stats["reclaim_shared_cold_reuses"] += 1
                adapter._stats["reclaim_shared_cold_record_checks_avoided"] += len(validation.records)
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
                    templates.append((record_group, record, matched, static))

                adapter._prepare_cold_group(group, context, retain)
                live_groups[group] = prefix, demand, adapter.cold_strength, tuple(templates)
                stats["reclaim_cold_groups_rebuilt"] += 1
                stats["reclaim_cold_templates_built"] += len(templates)
                stats["reclaim_cold_record_scans"] += len(context["matches"]) if prefix else 0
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
                    record_group, record, matched, static = template
                    index = adapter._indices.get(record_group)
                    if index is None or self.records[record_group][0] is not record:
                        continue
                    alternative = second if matched == best and winners == 1 else best
                    entry = dict(static, ready=context["ready"], alternative=alternative)
                    adapter._cold_entries.setdefault(index, []).append(entry)
                    retained.append(template)
            live_groups[group] = prefix, demand, adapter.cold_strength, tuple(retained)
            stats["reclaim_cold_entries_reused"] += len(retained)
        self.groups = live_groups
