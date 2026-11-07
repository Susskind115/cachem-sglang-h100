"""Report-only change events and a LocalCoverage shadow oracle.

The journal records stable producer facts; it does not validate retirement or
change any serving decision. The shadow coverage implements only proven local
updates and marks a genuine publication as unresolved until its LCP is known.
"""

from bisect import insort
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class RecordPublished:
    group: str
    generation: int
    tokens: tuple
    source_group: str | None


@dataclass(frozen=True)
class RecordSplit:
    source_group: str
    left_group: str
    right_group: str
    left_tokens: tuple
    right_tokens: tuple


@dataclass(frozen=True)
class RecordWithdrawn:
    group: str
    generation: int


@dataclass(frozen=True)
class DemandPrefixChanged:
    group: str
    old_prefix: tuple
    new_prefix: tuple


@dataclass(frozen=True)
class DemandGroupAdded:
    group: str
    prefix: tuple


@dataclass(frozen=True)
class DemandGroupRemoved:
    group: str
    prefix: tuple


@dataclass(frozen=True)
class CoverageReset:
    pass


@dataclass(frozen=True)
class CoverageGroupInvalidated:
    group: str
    prefix: tuple
    reason: str


@dataclass(frozen=True)
class CoverageGroupRebuilt:
    group: str
    prefix: tuple


@dataclass
class _ShadowGroup:
    prefix: tuple
    depths: dict
    record_lengths: dict
    owners: dict
    levels: list
    unresolved: set

    def summary(self):
        if not self.levels:
            return 0, 0, 0, None
        maximum = self.levels[-1]
        owners = self.owners[maximum]
        winner = next(iter(owners)) if len(owners) == 1 else None
        second = self.levels[-2] if len(self.levels) > 1 else 0
        return maximum, len(owners), second, winner


class LocalCoverageShadow:
    """Apply known membership/prefix changes without reading the serving tree."""

    def __init__(self):
        self.groups = {}
        self.stats = defaultdict(int)

    def sync(self, actual_groups, record_lengths=()):
        self.groups.clear()
        for group, value in actual_groups.items():
            depths = dict(value.depths)
            owners = defaultdict(set)
            for record_group, depth in depths.items():
                owners[depth].add(record_group)
            shadow = _ShadowGroup(
                prefix=value.prefix, depths=depths,
                record_lengths={record_group: None for record_group in depths},
                owners=owners, levels=sorted(owners), unresolved=set())
            self.groups[group] = shadow
        for group, length in record_lengths:
            self.set_record_length(group, length)

    def set_record_length(self, group, length):
        for value in self.groups.values():
            if group in value.record_lengths:
                value.record_lengths[group] = length

    def _add(self, coverage, group, depth, record_length=None):
        previous = coverage.depths.get(group)
        if previous is not None:
            owners = coverage.owners[previous]
            owners.remove(group)
            if not owners:
                del coverage.owners[previous]
                coverage.levels.remove(previous)
        coverage.depths[group] = depth
        coverage.record_lengths[group] = record_length
        owners = coverage.owners.setdefault(depth, set())
        if not owners:
            insort(coverage.levels, depth)
        owners.add(group)

    def _delete(self, coverage, group):
        depth = coverage.depths.pop(group, None)
        coverage.record_lengths.pop(group, None)
        coverage.unresolved.discard(group)
        if depth is None:
            return
        owners = coverage.owners[depth]
        owners.remove(group)
        if not owners:
            del coverage.owners[depth]
            coverage.levels.remove(depth)

    def apply(self, event):
        if isinstance(event, RecordWithdrawn):
            for coverage in self.groups.values():
                if event.group in coverage.depths:
                    self.stats["withdrawn_memberships"] += 1
                    self._delete(coverage, event.group)
            return
        if isinstance(event, RecordSplit):
            self.stats["splits"] += 1
            for coverage in self.groups.values():
                source_depth = coverage.depths.get(event.source_group)
                if source_depth is None:
                    coverage.unresolved.add(event.left_group)
                    continue
                depth = min(source_depth, len(event.left_tokens))
                self._add(coverage, event.left_group, depth, len(event.left_tokens))
                coverage.record_lengths[event.right_group] = len(event.right_tokens)
            return
        if isinstance(event, RecordPublished):
            self.stats["publications"] += 1
            for demand, coverage in self.groups.items():
                source_depth = (coverage.depths.get(event.source_group)
                                if event.source_group is not None else None)
                if source_depth is None:
                    coverage.unresolved.add(event.group)
                    self.stats["unresolved_publications"] += 1
                    continue
                depth = min(source_depth, len(event.tokens))
                self._add(coverage, event.group, depth, len(event.tokens))
            return
        if isinstance(event, DemandPrefixChanged):
            coverage = self.groups.get(event.group)
            if coverage is None or coverage.prefix != event.old_prefix:
                self.stats["prefix_rebase_fallbacks"] += 1
                return
            extending = len(event.new_prefix) > len(event.old_prefix)
            old_length = len(event.old_prefix)
            new_length = len(event.new_prefix)
            for group in tuple(coverage.depths):
                depth = coverage.depths[group]
                length = coverage.record_lengths.get(group)
                if not extending:
                    self._add(coverage, group, min(depth, new_length), length)
                    continue
                if depth == old_length and type(length) is int and length > old_length:
                    coverage.unresolved.add(group)
                    self.stats["unresolved_prefix_extensions"] += 1
            coverage.prefix = event.new_prefix
            return
        if isinstance(event, DemandGroupAdded):
            self.stats["demand_groups_added"] += 1
            if event.group in self.groups:
                self.stats["demand_group_rebase_fallbacks"] += 1
                return
            self.groups[event.group] = _ShadowGroup(
                event.prefix, depths={}, record_lengths={}, owners={},
                levels=[], unresolved={"__demand__"})
            return
        if isinstance(event, DemandGroupRemoved):
            self.stats["demand_groups_removed"] += 1
            self.groups.pop(event.group, None)
            return
        if isinstance(event, CoverageReset):
            self.stats["coverage_resets"] += 1
            self.groups.clear()
            return
        if isinstance(event, CoverageGroupInvalidated):
            self.stats["coverage_groups_invalidated"] += 1
            self.groups.pop(event.group, None)
            return
        if isinstance(event, CoverageGroupRebuilt):
            self.stats["coverage_groups_rebuilt"] += 1
            current = self.groups.get(event.group)
            if current is None:
                current = _ShadowGroup(
                    event.prefix, depths={}, record_lengths={}, owners={},
                    levels=[], unresolved=set())
                self.groups[event.group] = current
            current.prefix = event.prefix
            current.depths.clear()
            current.record_lengths.clear()
            current.owners.clear()
            current.levels.clear()
            current.unresolved.clear()
            current.unresolved.add("__demand__")
            return
        raise TypeError(f"Unsupported change event: {type(event).__name__}")

    def resolve(self, demand_group, group, depth, record_length=None):
        coverage = self.groups[demand_group]
        coverage.unresolved.discard(group)
        self._add(coverage, group, depth, record_length)

    def snapshot(self):
        return {
            group: (value.prefix, dict(value.depths),
                    {depth: set(groups) for depth, groups in value.owners.items()},
                    list(value.levels), value.summary(), set(value.unresolved))
            for group, value in self.groups.items()
        }


class ReclaimChangeJournal:
    """Bounded append-only diagnostics; no consumer receives events eagerly."""

    def __init__(self, *, max_events=4096):
        if type(max_events) is not int or max_events <= 0:
            raise ValueError("max_events must be a positive integer")
        self.max_events = max_events
        self.events = []
        self.dropped = 0
        self.counts = defaultdict(int)

    def append(self, event):
        kind = type(event).__name__
        self.counts[kind] += 1
        if len(self.events) >= self.max_events:
            self.dropped += 1
            return False
        self.events.append(event)
        return True

    def drain(self):
        events, self.events = tuple(self.events), []
        return events

    def take(self):
        """Drain events and return their cumulative drop count."""
        return self.drain(), self.dropped

    def report(self):
        return dict(self.counts, queued=len(self.events), dropped=self.dropped)


class LocalCoverageShadowLedger:
    """Compare journal deltas with LocalCoverage at reclaim boundaries."""

    def __init__(self):
        self.shadow = LocalCoverageShadow()
        self.records = {}
        self.initialized = False
        self.captures = 0
        self.matches = 0
        self.mismatches = 0
        self.fallbacks = 0
        self.initial_syncs = 0
        self.resyncs = 0
        self.coverage_reset_resyncs = 0
        self.unsupported_events = 0
        self.dropped_events = 0
        self.last_event_count = 0
        self.last_unresolved = 0
        self.last_reason = "not_run"
        self.last_mismatch = None
        self.mismatch_samples = []
        self._last_dropped = 0

    @staticmethod
    def _actual(actual_groups):
        return {
            group: (value.prefix, dict(value.depths),
                    {depth: set(groups) for depth, groups in value.owners.items()},
                    list(value.levels), value.summary_by_key())
            for group, value in actual_groups.items()
        }

    @staticmethod
    def _semantic(snapshot):
        return {group: value[:5] for group, value in snapshot.items()}

    def _record_lengths(self):
        return tuple((group, len(record.tokens)) for group, record in self.records.items())

    def observe_before(self, actual_groups, records=()):
        self.records = dict(records)
        if self.initialized:
            for group, length in self._record_lengths():
                self.shadow.set_record_length(group, length)

    def _resync(self, actual_groups, reason):
        self.shadow.sync(actual_groups, self._record_lengths())
        self.resyncs += 1
        self.last_reason = reason

    def observe_after(self, actual_groups, events, *, dropped=None, fallback=False):
        self.captures += 1
        if hasattr(events, "take"):
            events, journal_dropped = events.take()
            if dropped is None:
                dropped = journal_dropped
        if dropped is None:
            dropped = getattr(self, "_last_dropped", 0)
        self.last_event_count = len(events)
        if not self.initialized:
            self.shadow.sync(actual_groups, self._record_lengths())
            self.initialized = True
            self.initial_syncs += 1
            self.last_unresolved = 0
            self.last_reason = "initial_sync"
            self._last_dropped = dropped
            return
        if dropped > getattr(self, "_last_dropped", 0):
            self.dropped_events += dropped - getattr(self, "_last_dropped", 0)
            self._last_dropped = dropped
            self._resync(actual_groups, "dropped_events")
            return
        self._last_dropped = dropped
        if fallback:
            self.fallbacks += 1
            self._resync(actual_groups, "local_coverage_fallback")
            return
        reset_pending = any(isinstance(event, CoverageReset) for event in events)
        try:
            for event in events:
                self.shadow.apply(event)
        except Exception:
            self.unsupported_events += 1
            self._resync(actual_groups, "unsupported_event")
            return

        if reset_pending:
            self.coverage_reset_resyncs += 1
            self.shadow.sync(actual_groups, self._record_lengths())
            self.resyncs += 1
            self.last_unresolved = 0
            self.last_reason = "coverage_reset"
            return

        actual = self._actual(actual_groups)
        for demand, value in actual.items():
            shadow_group = self.shadow.groups.get(demand)
            if shadow_group is None:
                continue
            if "__demand__" in shadow_group.unresolved:
                for group in tuple(shadow_group.unresolved):
                    shadow_group.unresolved.discard(group)
                for group, depth in value[1].items():
                    self.shadow.resolve(demand, group, depth,
                                        len(self.records[group].tokens)
                                        if group in self.records else None)
                shadow_group.prefix = value[0]
            else:
                for group in tuple(shadow_group.unresolved):
                    depth = value[1].get(group)
                    if depth is not None:
                        self.shadow.resolve(
                            demand, group, depth,
                            len(self.records[group].tokens)
                            if group in self.records else None)

        self.last_unresolved = sum(
            len(value.unresolved) for value in self.shadow.groups.values())
        expected = self._semantic(self.shadow.snapshot())
        observed = self._actual(actual_groups)
        if expected == observed:
            self.matches += 1
            self.last_reason = "match"
            return
        self.mismatches += 1
        detail = self._mismatch_detail(expected, observed, events)
        self.last_mismatch = detail
        if len(self.mismatch_samples) < 16:
            self.mismatch_samples.append(detail)
        self._resync(actual_groups, "semantic_mismatch")

    def _mismatch_detail(self, expected, observed, events):
        changed = []
        for group in sorted(expected.keys() | observed.keys()):
            before, after = expected.get(group), observed.get(group)
            if before != after:
                changed.append(dict(group=group, expected=before, observed=after))
        return dict(
            mismatch=self.mismatches,
            event_types=[type(event).__name__ for event in events],
            added_groups=sorted(observed.keys() - expected.keys()),
            removed_groups=sorted(expected.keys() - observed.keys()),
            changed_groups=changed[:4],
        )

    def report(self):
        return dict(
            captures=self.captures, matches=self.matches,
            mismatches=self.mismatches, fallbacks=self.fallbacks,
            initial_syncs=self.initial_syncs, resyncs=self.resyncs,
            coverage_reset_resyncs=self.coverage_reset_resyncs,
            unsupported_events=self.unsupported_events,
            dropped_events=self.dropped_events,
            last_event_count=self.last_event_count,
            last_unresolved=self.last_unresolved,
            last_reason=self.last_reason,
            last_mismatch=self.last_mismatch,
            mismatch_samples=self.mismatch_samples,
        )
