"""Coverage owners with scope-local views and optional owner-event retention.

Fresh tree facts remain the validity authority. The transaction's topology
receipt proves structure; native immutable record values prove identity.
"""

from bisect import bisect_left, insort
from dataclasses import dataclass, field

from sglang.srt.mem_cache.full_factor.reclaim_change_journal import (
    CoverageReset,
    DemandGroupAdded,
    DemandGroupRemoved,
    DemandPrefixChanged,
    CoverageGroupInvalidated,
    CoverageGroupRebuilt,
    RecordPublished,
    RecordSplit,
    RecordWithdrawn,
)


def _append_change_event(adapter, event):
    journal = getattr(getattr(adapter, "store", None), "change_journal", None)
    if journal is not None:
        journal.append(event)



def materialize_valuation_matches(context):
    """Return a real tuple, resolving only this capture's proven coverage.

    Summary contexts expire on the next capture or scope boundary. Diagnostics
    needing full matches must call this while the context is still current.
    Ordinary contexts keep their existing tuple and need no local proof.
    """
    matches = context["matches"]
    if matches is not None:
        return matches
    source = context.get("_matches_source")
    if source is None:
        raise RuntimeError("valuation matches source expired")
    matches = source.materialize()
    context["matches"] = matches
    context.pop("_matches_source", None)
    return matches


@dataclass
class LocalGroupCoverage:
    prefix: tuple
    depths: dict
    owners: dict = field(default_factory=dict)
    levels: list = field(default_factory=list)
    matches: tuple | None = None

    def __post_init__(self):
        for group, depth in self.depths.items():
            self.owners.setdefault(depth, set()).add(group)
        self.levels = sorted(self.owners)

    def summary_by_key(self):
        if not self.levels:
            return 0, 0, 0, None
        maximum = self.levels[-1]
        owners = self.owners[maximum]
        winner = next(iter(owners)) if len(owners) == 1 else None
        second = self.levels[-2] if len(self.levels) > 1 else 0
        return maximum, len(owners), second, winner

    def summary(self, indices):
        maximum, count, second, winner = self.summary_by_key()
        return maximum, count, second, indices[winner] if winner is not None else None

    def delete(self, deleted, *, track_summary=False):
        if not deleted:
            return
        before = self.summary_by_key() if track_summary else None
        self.matches = None
        for group in deleted:
            depth = self.depths.pop(group)
            owners = self.owners[depth]
            owners.remove(group)
            if not owners:
                del self.owners[depth]
                self.levels.pop(bisect_left(self.levels, depth))
        if track_summary:
            return before, self.summary_by_key()

    def add(self, group, depth):
        previous = self.depths.get(group)
        if previous is not None:
            if previous == depth:
                return
            owners = self.owners[previous]
            owners.remove(group)
            if not owners:
                del self.owners[previous]
                self.levels.pop(bisect_left(self.levels, previous))
        self.matches = None
        self.depths[group] = depth
        owners = self.owners.get(depth)
        if owners is None:
            owners = self.owners[depth] = set()
            insort(self.levels, depth)
        owners.add(group)


class ValuationMatchesSource:
    """One capture's source, sharing invalidation with shallow context copies."""

    def __init__(self, value, order, stats):
        self.value, self.order, self.stats = value, order, stats

    def release(self):
        self.value = self.order = self.stats = None

    def __deepcopy__(self, memo):
        # A copied diagnostic must not clone mutable proof or extend its lease.
        return self

    def materialize(self):
        if self.value is None:
            raise RuntimeError("valuation matches source expired")
        try:
            if self.value.matches is None:
                self.value.matches = tuple(self.value.depths[group] for group in self.order)
                self.stats["reclaim_local_matches_materializations"] += 1
                self.stats["reclaim_local_matches_record_scans"] += len(self.order)
            return self.value.matches
        finally:
            self.release()


class ReclaimLocalCoverage:
    def __init__(self):
        self.records = {}
        self.groups = {}
        self.indices = {}
        self.order = ()
        self.transaction = None
        self.topology = None
        self.retain_geometry = False
        self.validation_token = None
        self.summary_changes = {}
        self.event_coverage = False
        self.pending_records = {}
        self.records_changed = False
        self.change_dropped_seen = 0

    def clear(self, *, retain_coverage=False):
        # A shared proof can still be owned by the cold consumer.
        self.records = {}
        if not retain_coverage:
            self.groups.clear()
            self.pending_records.clear()
        self.indices.clear()
        self.order = ()
        self.transaction = self.topology = None
        self.retain_geometry = False
        self.validation_token = None
        self.summary_changes.clear()
        self.records_changed = False
        for value in self.groups.values():
            value.matches = None

    def record_added(self, adapter, record, source_group=None):
        """Queue only installed owners; no tree reads inside a split callback."""
        if not self.groups:
            return
        self.pending_records[record.group] = (record, source_group)
        self.records_changed = True
        if len(self.pending_records) > adapter.limits.records:
            self._fallback(adapter._stats, "pending_record_bound")

    def record_removed(self, adapter, record):
        """Apply a completed owner removal, even after the last capture."""
        self.pending_records.pop(record.group, None)
        self.records_changed = True
        for group, value in self.groups.items():
            adapter._geometry.pop((group, record.group), None)
            if record.group not in value.depths:
                continue
            before, after = value.delete((record.group,), track_summary=True)
            previous = self.summary_changes.get(group)
            self.summary_changes[group] = (previous[0] if previous else before, after)
            adapter._stats["reclaim_event_coverage_deletions"] += 1

    def _change_record(self, current, event):
        group = event.group if isinstance(event, RecordPublished) else event.left_group
        tokens = event.tokens if isinstance(event, RecordPublished) else event.left_tokens
        item = current.get(group)
        record = item[0] if isinstance(item, tuple) and item else None
        if record is None or record.group != group or record.tokens != tokens:
            return None
        if isinstance(event, RecordPublished) and record.generation != event.generation:
            return None
        return record

    def _apply_member_event(self, adapter, event, current, stats):
        record = self._change_record(current, event)
        if record is None:
            return False
        source_group = event.source_group
        self.pending_records[record.group] = (record, source_group)
        self.records_changed = True
        for group, value in self.groups.items():
            source_depth = value.depths.get(source_group)
            if source_depth is None or record.group in value.depths:
                continue
            depth = min(source_depth, len(record.tokens))
            before = value.summary_by_key()
            value.add(record.group, depth)
            adapter._geometry[group, record.group] = value.prefix, record.tokens, depth
            previous = self.summary_changes.get(group)
            self.summary_changes[group] = (
                previous[0] if previous else before, value.summary_by_key())
            stats["reclaim_event_coverage_split_inherited"] += 1
            stats["reclaim_change_consumer_direct_additions"] += 1
        return True

    def _apply_change_events(self, adapter, events, dropped, current, stats):
        if dropped < self.change_dropped_seen:
            return False
        if dropped > self.change_dropped_seen:
            dropped_delta = dropped - self.change_dropped_seen
            self.change_dropped_seen = dropped
            stats["reclaim_change_consumer_dropped_events"] += dropped_delta
            return False
        reset_positions = [index for index, event in enumerate(events)
                           if isinstance(event, CoverageReset)]
        if reset_positions:
            stats["reclaim_change_consumer_reset_batches"] += 1
            events = events[reset_positions[-1] + 1:]
        withdrawn_later = set()
        folded_events = []
        for event in reversed(events):
            if isinstance(event, RecordWithdrawn):
                withdrawn_later.add(event.group)
                folded_events.append(event)
                continue
            if isinstance(event, (RecordPublished, RecordSplit)):
                group = event.group if isinstance(event, RecordPublished) else event.left_group
                if group in withdrawn_later:
                    stats["reclaim_change_consumer_stale_member_events"] += 1
                    continue
            folded_events.append(event)
        events = tuple(reversed(folded_events))
        stats["reclaim_change_consumer_events"] += len(events)
        for event in events:
            if isinstance(event, RecordWithdrawn):
                for group, value in self.groups.items():
                    if event.group not in value.depths:
                        continue
                    before = value.summary_by_key()
                    value.delete((event.group,))
                    adapter._geometry.pop((group, event.group), None)
                    previous = self.summary_changes.get(group)
                    self.summary_changes[group] = (
                        previous[0] if previous else before, value.summary_by_key())
                    stats["reclaim_event_coverage_deletions"] += 1
                    stats["reclaim_change_consumer_withdrawals"] += 1
            elif isinstance(event, (RecordPublished, RecordSplit)):
                if not self._apply_member_event(adapter, event, current, stats):
                    stats["reclaim_change_consumer_member_failures"] += 1
                    stats["reclaim_change_consumer_last_failure"] = (
                        type(event).__name__ + ":"
                        + (event.group if isinstance(event, RecordPublished)
                           else event.left_group))
                    return False
            elif isinstance(event, DemandGroupRemoved):
                value = self.groups.pop(event.group, None)
                if value is not None:
                    for record_group in value.depths:
                        adapter._geometry.pop((event.group, record_group), None)
                    self.summary_changes.pop(event.group, None)
            elif isinstance(event, (DemandGroupAdded, DemandPrefixChanged,
                                    CoverageReset, CoverageGroupInvalidated,
                                    CoverageGroupRebuilt)):
                # Demand and local lifecycle events are consumed by the normal
                # prefix retarget/build path or are downstream observations.
                continue
            else:
                stats["reclaim_change_consumer_unknown_events"] += 1
                return False
        return True

    def _retarget_prefix(self, adapter, group, value, prefix, current, facts):
        old = value.prefix
        if type(old) is not tuple or type(prefix) is not tuple:
            return False
        old_length, new_length = len(old), len(prefix)
        extending = new_length > old_length
        common_length = min(old_length, new_length)
        if old[:common_length] != prefix[:common_length]:
            return False

        # Only a query-limited match can grow when the same prefix is extended.
        missing = []
        if extending:
            for key in value.owners.get(old_length, ()):
                item = current.get(key)
                if item is None:
                    return False
                if len(item[1].tokens) > old_length:
                    missing.append(item[0])
        matches = facts.matching_lengths(prefix, missing) if missing else ()
        if matches is None:
            return False
        changed = {record.group: depth for record, depth in zip(missing, matches)}
        before = value.summary_by_key()
        for key, depth in value.depths.items():
            item = current.get(key)
            if item is None:
                return False
            updated = changed.get(key, depth) if extending else min(depth, new_length)
            value.add(key, updated)
            adapter._geometry[group, key] = prefix, item[1].tokens, updated
        value.prefix = prefix
        value.matches = None
        previous = self.summary_changes.get(group)
        self.summary_changes[group] = (
            previous[0] if previous else before, value.summary_by_key())
        stats = adapter._stats
        stats["tree_fact_geometry_rows"] += len(missing)
        stats["reclaim_event_coverage_prefix_rematches"] += len(missing)
        stats["reclaim_event_coverage_prefix_reused_records"] += len(value.depths) - len(missing)
        stats["reclaim_event_coverage_prefix_extensions" if extending else
              "reclaim_event_coverage_prefix_truncations"] += 1
        return True

    def _prepare_events(self, adapter, records, facts, transaction, *,
                        change_events=(), change_dropped=0):
        """Consume fresh record proofs and native immutable-owner notifications.

        Canonical owners have unique group keys and immutable token tuples.
        Tree publication and withdrawal supply membership changes; current
        bindings, spans and resource conditions still come from the producer.
        """
        reuse, stats = adapter._reclaim_reuse, adapter._stats
        validation = reuse.validation
        topology = transaction._topology
        if (validation is None or validation.transaction is not transaction
                or validation.topology is not topology):
            self._fallback(stats, "event_missing_proof")
            return False
        current = validation.records
        if not self._apply_change_events(adapter, change_events, change_dropped,
                                         current, stats):
            self._fallback(stats, "change_consumer")
            return False
        live = {group: prefix for group, prefix, _ in adapter._demand}
        pending = [(record, source) for key, (record, source) in self.pending_records.items()
                   if key in current and current[key][0] is record]
        for group in tuple(self.groups):
            value = self.groups[group]
            if (group not in live or (value.prefix is not live[group]
                    and not self._retarget_prefix(adapter, group, value, live[group], current, facts))):
                for record_group in value.depths:
                    adapter._geometry.pop((group, record_group), None)
                del self.groups[group]
                self.summary_changes.pop(group, None)
                stats["reclaim_event_coverage_query_invalidations"] += 1
                _append_change_event(adapter, CoverageGroupInvalidated(
                    group, value.prefix, "query_or_prefix"))
                continue
            if not pending and len(value.depths) == len(records):
                stats["reclaim_event_coverage_groups_retained"] += 1
                continue
            additions = [(record, source) for record, source in pending
                         if record.group not in value.depths]
            if len(value.depths) + len(additions) != len(records):
                # A count change without matching additions requires a rebuild.
                for record_group in value.depths:
                    adapter._geometry.pop((group, record_group), None)
                del self.groups[group]
                self.summary_changes.pop(group, None)
                stats["reclaim_event_coverage_membership_fallbacks"] += 1
                _append_change_event(adapter, CoverageGroupInvalidated(
                    group, value.prefix, "membership_count"))
                continue
            missing = [record for record, source in additions
                       if source not in value.depths]
            matches = facts.matching_lengths(value.prefix, missing) if missing else ()
            if matches is None:
                for record_group in value.depths:
                    adapter._geometry.pop((group, record_group), None)
                del self.groups[group]
                self.summary_changes.pop(group, None)
                stats["reclaim_event_coverage_match_fallbacks"] += 1
                _append_change_event(adapter, CoverageGroupInvalidated(
                    group, value.prefix, "match_proof"))
                continue
            stats["tree_fact_geometry_rows"] += len(missing)
            depths = dict(zip((record.group for record in missing), matches))
            before = value.summary_by_key() if additions else None
            for record, source in additions:
                if source in value.depths:
                    depth = min(value.depths[source], len(record.tokens))
                    stats["reclaim_event_coverage_split_inherited"] += 1
                else:
                    depth = depths[record.group]
                    stats["reclaim_event_coverage_new_matches"] += 1
                value.add(record.group, depth)
                adapter._geometry[group, record.group] = value.prefix, record.tokens, depth
            if additions:
                previous = self.summary_changes.get(group)
                self.summary_changes[group] = (
                    previous[0] if previous else before, value.summary_by_key())
            stats["reclaim_event_coverage_groups_retained"] += 1
        self.pending_records.clear()
        validation.previous_token = self.validation_token
        validation.local_checked = True
        validation.stable = self.validation_token is not None and not self.records_changed
        self.records = current
        self.order = tuple(record.group for record in records)
        self.indices = {group: index for index, group in enumerate(self.order)}
        self.transaction, self.topology = transaction, topology
        self.validation_token = validation.token
        self.retain_geometry = bool(self.groups)
        self.records_changed = False
        stats["reclaim_event_coverage_prepares"] += 1
        return True

    def _fallback(self, stats, reason):
        stats["reclaim_local_fallbacks"] += 1
        stats["reclaim_local_fallback_" + reason] += 1
        self.clear()

    def prepare(self, adapter, records, real_records, facts, *,
                change_events=(), change_dropped=0):
        """Validate current records, then prove stable survivors across captures.

        Native transaction facts prove current edges even when their containers
        are reconstructed. Compare topology contents as well as the current
        reuse receipt, so an intervening full capture cannot conceal a change.
        Unsupported stores use the unmodified full capture path.
        """
        if not self.event_coverage:
            self.summary_changes.clear()
        native_prepare = getattr(adapter, "_prepare_native_local_coverage", None)
        if native_prepare is not None:
            return native_prepare(self, records, real_records, facts)

        from sglang.srt.mem_cache.full_factor.reclaim_tree_facts import TransactionTreeFacts
        from sglang.srt.mem_cache.full_factor.tree_factor_facts import TreeFactorFacts

        stats = adapter._stats
        for name in ("builds", "hits", "deletions", "fallbacks", "record_checks",
                     "deletion_updates", "geometry_record_scans",
                     "geometry_record_scans_avoided", "summary_record_scans",
                     "summary_record_scans_avoided", "matches_materializations",
                     "matches_record_scans"):
            stats.setdefault("reclaim_local_" + name, 0)
        transaction = getattr(adapter.store, "_reclaim_tree_facts", None)
        reuse = adapter._reclaim_reuse
        shared = reuse is not None and reuse.active and reuse.shared_validation
        if (type(facts) is not TreeFactorFacts
                or type(transaction) is not TransactionTreeFacts
                or transaction._topology is None):
            if shared:
                stats["reclaim_shared_local_fallback_missing_proof"] += 1
            self._fallback(stats, "missing_proof")
            return False
        topology = transaction._topology
        if self.event_coverage:
            return self._prepare_events(adapter, records, facts, transaction,
                                        change_events=change_events,
                                        change_dropped=change_dropped)
        lightweight_delta = None
        if getattr(adapter.store, "use_lightweight_withdraw_delta", False):
            get_delta = getattr(adapter.store, "lightweight_withdraw_delta", None)
            lightweight_delta = get_delta() if callable(get_delta) else None
        if (lightweight_delta is not None and self.transaction is transaction
                and self.records and self.order):
            # The log is cumulative; this view already consumed earlier withdrawals.
            deleted = {group for group in lightweight_delta["deleted_groups"]
                       if group in self.records}
            expected_order = tuple(group for group in self.order if group not in deleted)
            current_order = tuple(frozen.group for frozen in records)
            if current_order == expected_order:
                current = {group: self.records[group] for group in expected_order}
                self.summary_changes.clear()
                for group, value in self.groups.items():
                    change = value.delete(deleted, track_summary=True)
                    if change is not None:
                        self.summary_changes[group] = change
                        for summary in change:
                            if summary[3] is not None:
                                lightweight_delta["changed_groups"].add(summary[3])
                        name = ("unchanged_groups" if change[0] == change[1]
                                else "changed_groups")
                        stats["scope_reuse_" + name] += 1
                    stats["reclaim_local_deletion_updates"] += len(deleted)
                validation = reuse.validation if shared else None
                previous_token = self.validation_token
                if (validation is not None and validation.transaction is transaction
                        and validation.topology is topology
                        and (self.topology is topology or (
                            self.topology is not None and transaction._reused
                            and self.topology.store is topology.store
                            and self.topology.tree is topology.tree
                            and self.topology.core is topology.core
                            and self.topology.namespace == topology.namespace
                            and self.topology.nodes is topology.nodes
                            and self.topology.edges is topology.edges))):
                    # Builders may rewrap the same immutable partition.
                    # Publish geometry continuity, not unchanged demand or scores.
                    validation.previous_token = previous_token
                    validation.local_checked = True
                    validation.stable = previous_token is not None
                    self.validation_token = validation.token
                else:
                    self.validation_token = None
                self.records = current
                self.order = expected_order
                self.indices = {group: index for index, group in enumerate(self.order)}
                self.transaction, self.topology = transaction, topology
                self.retain_geometry = True
                stats["lightweight_withdraw_coverage_reuses"] += 1
                return True
        validation = reuse.validation if shared else None
        if (validation is not None and validation.transaction is transaction
                and validation.topology is topology):
            current = validation.records
            stats["reclaim_shared_local_reuses"] += 1
            stats["reclaim_shared_local_record_checks_avoided"] += len(current)
        else:
            validation = None
            if shared:
                stats["reclaim_shared_local_fallback_missing_proof"] += 1
            current = {}
            for frozen, record in zip(records, real_records):
                stats["reclaim_local_record_checks"] += 1
                fact = facts._record(record)
                start = getattr(record, "span_start", None)
                stop = getattr(record, "span_stop", None)
                if (fact is None or not fact.valid or type(start) is not int
                        or type(stop) is not int or type(frozen.tokens) is not tuple):
                    self._fallback(stats, "record_proof")
                    return False
                current[frozen.group] = (record, frozen, start, stop, record.tree,
                                         record.node, fact.edge)

        reason = None
        previous_token = self.validation_token
        if self.topology is not None:
            previous = self.topology
            if shared:
                # The builder preserves both tuples on pure topology reuse.
                # A full rebuild creates a new partition even if the next
                # capture reports reuse again. Keep strong refs, never ids.
                partition_changed = (previous.nodes is not topology.nodes
                                     or previous.edges is not topology.edges)
                if not partition_changed:
                    stats["reclaim_shared_local_partition_reuses"] += 1
                    stats["reclaim_shared_local_topology_node_visits_avoided"] += len(previous.nodes)
                    # Structural size only; the old edge equality could already
                    # use the same tuple's identity without visiting its edges.
                    stats["reclaim_shared_local_partition_edges_reused"] += len(previous.edges)
            if (self.transaction is not transaction or not transaction._reused
                    or previous.store is not topology.store
                    or previous.tree is not topology.tree or previous.core is not topology.core
                    or previous.namespace != topology.namespace
                    or (partition_changed if shared else (
                        len(previous.nodes) != len(topology.nodes)
                        or any(a is not b for a, b in zip(previous.nodes, topology.nodes))
                        or previous.edges != topology.edges))):
                reason = "structure_changed"
            else:
                for group, item in current.items():
                    if shared:
                        stats["reclaim_shared_local_stability_record_checks"] += 1
                    old = self.records.get(group)
                    if old is None:
                        reason = "record_added"
                        break
                    record, frozen, start, stop, tree, node, edge = item
                    old_record, old_frozen, old_start, old_stop, old_tree, old_node, old_edge = old
                    if (old_record is not record or old_frozen.tokens is not frozen.tokens
                            or old_frozen.generation != frozen.generation
                            or old_frozen.namespace != frozen.namespace
                            or old_frozen.binding != frozen.binding
                            or old_start != start or old_stop != stop
                            or old_tree is not tree or old_node is not node or old_edge != edge):
                        reason = "record_changed"
                        break
        self.retain_geometry = self.topology is not None and reason is None
        if validation is not None:
            validation.previous_token = previous_token
            validation.local_checked = True
            validation.stable = self.retain_geometry
        if reason is not None:
            self._fallback(stats, reason)
        deleted = self.records.keys() - current.keys()
        stats["reclaim_local_deletions"] += len(deleted)
        live = {group: prefix for group, prefix, _ in adapter._demand}
        if self.retain_geometry:
            # Keep the ordinary cache valid after scope exit without copying
            # all surviving group/record pairs on every deletion capture.
            for group, value in self.groups.items():
                removed = deleted if group in live else value.depths.keys()
                for record_group in removed:
                    adapter._geometry.pop((group, record_group), None)
        self.groups = {group: value for group, value in self.groups.items()
                       if group in live and value.prefix is live[group]}
        track_summary = ((getattr(adapter.store, "use_reclaim_snapshot_reuse", False) is True
                          or getattr(adapter.store, "use_lightweight_withdraw_delta", False) is True)
                         and self.retain_geometry)
        for group, value in self.groups.items():
            change = value.delete(deleted, track_summary=track_summary)
            if change is not None:
                self.summary_changes[group] = change
                delta = None
                if getattr(adapter.store, "use_lightweight_withdraw_delta", False):
                    get_delta = getattr(adapter.store, "lightweight_withdraw_delta", None)
                    delta = get_delta() if callable(get_delta) else None
                if delta is not None:
                    for summary in change:
                        if summary[3] is not None:
                            delta["changed_groups"].add(summary[3])
                name = "unchanged_groups" if change[0] == change[1] else "changed_groups"
                stats["scope_reuse_" + name] += 1
            stats["reclaim_local_deletion_updates"] += len(deleted)
        self.records = current
        self.order = tuple(record.group for record in records)
        self.indices = {group: index for index, group in enumerate(self.order)}
        self.transaction, self.topology = transaction, topology
        self.validation_token = validation.token if validation is not None else None
        return True

    def get(self, adapter, group, prefix):
        value = self.groups.get(group)
        if value is None or value.prefix is not prefix:
            return None
        stats = adapter._stats
        stats["reclaim_local_hits"] += 1
        stats["reclaim_local_geometry_record_scans_avoided"] += len(self.order)
        stats["reclaim_local_summary_record_scans_avoided"] += len(self.order)
        return value

    def build(self, adapter, group, prefix, matches):
        value = LocalGroupCoverage(prefix, dict(zip(self.order, matches)))
        self.groups[group] = value
        _append_change_event(adapter, CoverageGroupRebuilt(group, prefix))
        stats = adapter._stats
        stats["reclaim_local_builds"] += 1
        stats["reclaim_local_summary_record_scans"] += len(self.order)
        if adapter._capture_valuation_context and not adapter._reclaim_reuse.cold_summary:
            value.matches = tuple(matches)
            stats["reclaim_local_matches_materializations"] += 1
            stats["reclaim_local_matches_record_scans"] += len(self.order)
        return value

    def ordered_matches(self, adapter, value):
        if value.matches is None:
            value.matches = tuple(value.depths[group] for group in self.order)
            adapter._stats["reclaim_local_matches_materializations"] += 1
            adapter._stats["reclaim_local_matches_record_scans"] += len(self.order)
        return value.matches
