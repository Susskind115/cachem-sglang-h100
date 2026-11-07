"""CPU-only maintained reclaim candidates; geometry and release stay external.

Publish immutable snapshots with replace() on ownership, touch or value changes.
When ANY live action has unknown loss, all actions use cold recency ordering;
otherwise known actions use loss/pages, then total loss and recency. Among the
first eight live cost candidates, the default satisfying mode prefers the
satisfying action with minimum total loss; if none satisfies the shortage,
choose the first ratio candidate. Sequential mode always takes the first live
cost candidate so callers can accumulate releases toward the shortage.
Bounded-cover mode returns a validated exact cover from a small window; see
reclaim_cover_plan.py.

Successful selection or validator rejection consumes the entire group. Refresh
after execution (including failed execution). A validator may replace/discard a
group; replacement versions are deferred to the next select, and the original
action is never returned after such a refresh. This class is single-threaded.

Heap compaction runs on maintenance, never by scanning groups during select.
After maintenance, heap storage is at most max(compact_min_entries,
compact_factor * live_heap_entries). Selection only reduces storage, so draining
may leave stale entries until the next maintenance call, without further growth.
"""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, replace
import heapq
import math

from sglang.srt.mem_cache.full_factor.reclaim_cover_plan import plan_cover


@dataclass(frozen=True)
class ReclaimAction:
    group: Hashable
    generation: int
    keep_tokens: int
    expected_pages: int
    loss_ms: float | None
    value_version: int = 0
    recency: int = 0


@dataclass(frozen=True)
class _Group:
    version: int
    actions: tuple[ReclaimAction, ...]
    unknown: int
    order_key: int | None = None


# The unique serial precedes group/action objects so neither is ever compared.
_Entry = tuple[float | int, float, int, int | tuple[int, int], int, ReclaimAction]


class CandidateTable:
    """Persistent group snapshots with lazy invalidation in two CPU heaps.

    value_version belongs to the caller and is passed unchanged to validate.
    Internal replacement versions are independent and never reset by clear().
    report()/stats return snapshots; cumulative counters survive clear().
    """

    def __init__(self, *, compact_min_entries: int = 64,
                 compact_factor: int = 4, lookahead: int = 8,
                 selection_mode: str = "satisfying", stable_order: bool = False) -> None:
        if selection_mode not in ("satisfying", "sequential", "bounded_cover"):
            raise ValueError("selection_mode must be satisfying, sequential or bounded_cover")
        if compact_min_entries < 0 or compact_factor < 2 or lookahead < 1:
            raise ValueError("invalid heap compaction limits")
        self._selection_mode = selection_mode
        self._stable_order = stable_order
        self._compact_min_entries = compact_min_entries
        self._compact_factor = compact_factor
        self._lookahead = 1 if selection_mode == "sequential" else lookahead
        self._groups: dict[Hashable, _Group] = {}
        self._recency_heap: list[_Entry] = []
        self._cost_heap: list[_Entry] = []
        self._version = 0
        self._serial = 0
        self._live_actions = 0
        self._unknown_actions = 0
        self._selecting = False
        self._maintenance_pending = False
        self._counts = dict.fromkeys((
            "replacements", "discards", "clears", "select_calls",
            "selected", "fallback_selections", "fallback_calls",
            "validation_calls", "validation_rejections", "validation_errors",
            "invalidated_groups", "invalidated_actions", "zero_free_excluded",
            "duplicate_actions_excluded", "heap_pushes", "heap_pops",
            "stale_heap_pops", "stale_after_validation", "deferred_heap_pops",
            "compactions", "compacted_entries",
            "lookahead_candidates", "satisfying_selections",
            "cover_calls", "cover_candidates", "cover_plans", "cover_actions",
            "cover_replans",
        ), 0)

    def replace(self, group: Hashable,
                actions: Iterable[ReclaimAction], *, order_key: int | None = None) -> None:
        """Atomically replace a group's alternatives; nonpositive pages excluded.

        Exact duplicates are deduplicated. A group snapshot must have one
        generation and at most one distinct action per keep_tokens endpoint.
        Bad inputs leave the previous snapshot intact.
        """
        hash(group)
        if self._stable_order and type(order_key) is not int:
            raise ValueError("stable-order tables require an integer order_key")
        by_keep: dict[int, ReclaimAction] = {}
        zero_free = duplicates = 0
        generation = None
        for action in actions:
            if action.group != group:
                raise ValueError("action group does not match replace group")
            if action.keep_tokens < 0:
                raise ValueError("keep_tokens must be nonnegative")
            if action.expected_pages <= 0:
                zero_free += 1
                continue
            if action.loss_ms is not None and (
                not math.isfinite(action.loss_ms) or action.loss_ms < 0
            ):
                raise ValueError("loss_ms must be finite and nonnegative or None")
            if generation is not None and generation != action.generation:
                raise ValueError("group actions must share one generation")
            generation = action.generation
            if action.keep_tokens in by_keep:
                if by_keep[action.keep_tokens] != action:
                    raise ValueError("conflicting actions at the same endpoint")
                duplicates += 1
            else:
                by_keep[action.keep_tokens] = action

        self._counts["replacements"] += 1
        self._counts["zero_free_excluded"] += zero_free
        self._counts["duplicate_actions_excluded"] += duplicates
        self._retire(group)
        self._version += 1
        snapshot = tuple(by_keep.values())
        if snapshot:
            unknown = sum(action.loss_ms is None for action in snapshot)
            self._groups[group] = _Group(self._version, snapshot, unknown, order_key)
            self._live_actions += len(snapshot)
            self._unknown_actions += unknown
            for action in snapshot:
                self._serial += 1
                serial = (order_key, self._serial) if self._stable_order else self._serial
                self._push(self._recency_heap, (
                    action.recency, 0.0, 0, serial, self._version, action,
                ))
                if action.loss_ms is not None:
                    self._push(self._cost_heap, (
                        action.loss_ms / action.expected_pages, action.loss_ms,
                        action.recency, serial, self._version, action,
                    ))
        self._maintain()

    def current_action(self, group: Hashable, keep_tokens: int = 0) -> ReclaimAction | None:
        """Read a live alternative; consumed groups are deliberately absent."""
        snapshot = self._groups.get(group)
        if snapshot is None:
            return None
        return next((a for a in snapshot.actions if a.keep_tokens == keep_tokens), None)

    def active_actions(self) -> tuple[ReclaimAction, ...]:
        """Current metadata in canonical group order for opt-in diagnostics.

        Generic tables preserve their historical group insertion order.
        """
        groups = self._groups.values()
        if self._stable_order:
            groups = sorted(groups, key=lambda snapshot: snapshot.order_key)
        return tuple(action for snapshot in groups for action in snapshot.actions)

    def rebase(self, action: ReclaimAction, value_version: int) -> ReclaimAction | None:
        """Opt-in metadata-only epoch update after caller proves equal score inputs.

        Heap keys and internal snapshot versions stay unchanged. Selection reads
        the current metadata before validation; validators cannot rebase.
        """
        if not self._stable_order:
            raise RuntimeError("metadata rebase requires a stable-order table")
        if self._selecting:
            raise RuntimeError("cannot rebase during selection")
        if self.current_action(action.group, action.keep_tokens) != action:
            return None
        snapshot = self._groups[action.group]
        updated = replace(action, value_version=value_version)
        actions = tuple(updated if a.keep_tokens == action.keep_tokens else a
                        for a in snapshot.actions)
        self._groups[action.group] = _Group(snapshot.version, actions, snapshot.unknown,
                                            snapshot.order_key)
        return updated

    def discard(self, group: Hashable) -> None:
        """Invalidate every action for group; safe if group is absent."""
        self._counts["discards"] += 1
        self._retire(group)
        self._maintain()

    def clear(self) -> None:
        """Clear candidates and heap references without resetting counters."""
        self._counts["clears"] += 1
        self._counts["invalidated_groups"] += len(self._groups)
        self._counts["invalidated_actions"] += self._live_actions
        self._groups.clear()
        self._recency_heap.clear()
        self._cost_heap.clear()
        self._live_actions = self._unknown_actions = 0

    def select(self, required_pages: int,
               validate: Callable[[ReclaimAction], bool]) -> ReclaimAction | None:
        """Validate and consume one group, or return None; no release is done.

        Nonpositive shortage is a no-op. Rejected groups are discarded; other
        groups remain available. Refreshes inside validate are never selected
        during this call. Each attempt inspects at most lookahead live cost
        candidates (one in fallback), restoring every unselected entry. Only
        the chosen action is validated. Work is bounded by the starting heap
        size times lookahead, even if validators refresh candidates. Validator
        exceptions propagate and preserve a current candidate for retry.
        Nested select calls are not supported.
        """
        if self._selecting:
            raise RuntimeError("nested select is not supported")
        self._counts["select_calls"] += 1
        if required_pages <= 0:
            return None
        cutoff = self._version
        budget = len(self._recency_heap) + len(self._cost_heap)
        deferred: list[tuple[list[_Entry], _Entry]] = []
        self._selecting = True
        used_fallback = False
        try:
            while budget and self._groups:
                fallback = self._unknown_actions > 0
                if fallback and not used_fallback:
                    self._counts["fallback_calls"] += 1
                    used_fallback = True
                heap = self._recency_heap if fallback else self._cost_heap
                if not heap:
                    break
                window: list[_Entry] = []
                width = 1 if fallback else self._lookahead
                while budget and heap and len(window) < width:
                    budget -= 1
                    entry = heapq.heappop(heap)
                    self._counts["heap_pops"] += 1
                    if not self._current(entry):
                        self._counts["stale_heap_pops"] += 1
                    elif entry[4] > cutoff:
                        deferred.append((heap, entry))
                        self._counts["deferred_heap_pops"] += 1
                    else:
                        window.append(entry)
                if not window:
                    break
                self._counts["lookahead_candidates"] += len(window)
                satisfying = ([] if fallback or self._selection_mode == "sequential"
                              else [entry for entry in window
                              if entry[5].expected_pages >= required_pages])
                entry = (min(satisfying, key=lambda item: (item[5].loss_ms,
                                                          item[:4]))
                         if satisfying else window[0])
                for other in window:
                    if other is not entry:
                        self._push(heap, other)
                        budget += 1
                action = (self.current_action(entry[5].group, entry[5].keep_tokens)
                          if self._stable_order else entry[5])
                self._counts["validation_calls"] += 1
                try:
                    accepted = validate(action)
                except BaseException:
                    self._counts["validation_errors"] += 1
                    deferred.append((heap, entry))
                    raise
                if not self._current(entry):
                    self._counts["stale_after_validation"] += 1
                    continue
                if not accepted:
                    self._counts["validation_rejections"] += 1
                    self._retire(action.group)
                    continue
                self._retire(action.group)
                self._counts["selected"] += 1
                self._counts["fallback_selections"] += int(fallback)
                self._counts["satisfying_selections"] += int(bool(satisfying))
                return action
            return None
        finally:
            for heap, entry in deferred:
                if self._current(entry):
                    self._push(heap, entry)
            self._selecting = False
            # Only callback-triggered maintenance may compact after selection.
            if self._maintenance_pending:
                self._maintenance_pending = False
                self._maintain()

    def select_cover(self, required_pages: int,
                     validate: Callable[[ReclaimAction], bool],
                     *, max_actions: int = 4) -> tuple[ReclaimAction, ...]:
        """Validate and consume a bounded exact minimum-loss page cover.

        Unknown-loss tables deliberately return no cover so the caller can use
        the existing recency fallback. Invalid candidates are discarded and the
        remaining bounded window is replanned; no selected group is consumed
        until every action in the plan passes validation.
        """
        if self._selecting:
            raise RuntimeError("nested select is not supported")
        self._counts["select_calls"] += 1
        self._counts["cover_calls"] += 1
        if required_pages <= 0 or self._unknown_actions:
            return ()
        self._selecting = True
        try:
            while True:
                window = self._cover_window(required_pages)
                self._counts["cover_candidates"] = len(window)
                plan = plan_cover(window, required_pages, max_actions=max_actions)
                if plan is None:
                    return ()
                self._counts["cover_plans"] += 1
                accepted = []
                rejected = False
                for action in plan.actions:
                    current = self.current_action(action.group, action.keep_tokens)
                    if current is None:
                        self._retire(action.group)
                        rejected = True
                        break
                    action = current if self._stable_order else action
                    self._counts["validation_calls"] += 1
                    try:
                        valid = validate(action)
                    except BaseException:
                        self._counts["validation_errors"] += 1
                        raise
                    if not valid or self.current_action(action.group, action.keep_tokens) is None:
                        self._counts["validation_rejections"] += 1
                        self._retire(action.group)
                        rejected = True
                        break
                    accepted.append(action)
                if rejected:
                    self._counts["cover_replans"] += 1
                    continue
                for action in accepted:
                    self._retire(action.group)
                self._counts["selected"] += len(accepted)
                self._counts["cover_actions"] += len(accepted)
                return tuple(accepted)
        finally:
            self._selecting = False
            if self._maintenance_pending:
                self._maintenance_pending = False
                self._maintain()

    def _cover_window(self, required_pages):
        if self._lookahead < 2:
            raise RuntimeError("bounded cover requires lookahead >= 2")
        indexed = [
            (index, action) for index, action in enumerate(self.active_actions())
            if action.loss_ms is not None
        ]
        satisfying_count = min(4, self._lookahead)
        ratio_count = max(1, self._lookahead - satisfying_count)
        ratio_key = lambda item: (
            item[1].loss_ms / item[1].expected_pages, item[1].loss_ms,
            item[1].expected_pages, item[1].recency, item[0])
        loss_key = lambda item: (
            item[1].loss_ms, item[1].expected_pages, item[1].recency, item[0])
        selected = heapq.nsmallest(ratio_count, indexed, ratio_key)
        satisfying = [item for item in indexed
                      if item[1].expected_pages >= required_pages]
        selected.extend(item for item in heapq.nsmallest(
            satisfying_count, satisfying, loss_key) if item not in selected)
        selected.sort(key=lambda item: item[0])
        return tuple(action for _, action in selected)

    def report(self) -> dict[str, int]:
        """Return O(1) live/storage gauges and cumulative maintenance counters."""
        live_entries = 2 * self._live_actions - self._unknown_actions
        heap_entries = len(self._recency_heap) + len(self._cost_heap)
        limit = max(self._compact_min_entries,
                    self._compact_factor * live_entries)
        return dict(self._counts, groups=len(self._groups),
                    live_actions=self._live_actions,
                    unknown_actions=self._unknown_actions,
                    live_heap_entries=live_entries, heap_entries=heap_entries,
                    recency_heap_entries=len(self._recency_heap),
                    cost_heap_entries=len(self._cost_heap),
                    maintenance_heap_limit=limit,
                    compaction_due=int(heap_entries > limit))

    @property
    def selection_mode(self) -> str:
        return self._selection_mode

    @property
    def stats(self) -> dict[str, int]:
        return self.report()

    def _current(self, entry: _Entry) -> bool:
        group = self._groups.get(entry[5].group)
        return group is not None and group.version == entry[4]

    def _push(self, heap: list[_Entry], entry: _Entry) -> None:
        heapq.heappush(heap, entry)
        self._counts["heap_pushes"] += 1

    def _retire(self, group: Hashable) -> None:
        previous = self._groups.pop(group, None)
        if previous is None:
            return
        count = len(previous.actions)
        self._live_actions -= count
        self._unknown_actions -= previous.unknown
        self._counts["invalidated_groups"] += 1
        self._counts["invalidated_actions"] += count

    def _maintain(self) -> None:
        if self._selecting:
            self._maintenance_pending = True
            return
        previous_size = len(self._recency_heap) + len(self._cost_heap)
        if not previous_size:
            return
        live_entries = 2 * self._live_actions - self._unknown_actions
        if not live_entries:
            self._recency_heap.clear()
            self._cost_heap.clear()
        elif previous_size > max(self._compact_min_entries,
                                 self._compact_factor * live_entries):
            self._recency_heap = [entry for entry in self._recency_heap
                                  if self._current(entry)]
            self._cost_heap = [entry for entry in self._cost_heap
                               if self._current(entry)]
            heapq.heapify(self._recency_heap)
            heapq.heapify(self._cost_heap)
        else:
            return
        self._counts["compactions"] += 1
        self._counts["compacted_entries"] += (
            previous_size - len(self._recency_heap) - len(self._cost_heap)
        )
