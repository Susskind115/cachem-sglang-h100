"""Maintained, cost-ranked reclaim actions over the existing paged lifecycle.

The serving thread owns all mutations. The value adapter reads only host-side
observations and READY State inventory; it never retires storage. This policy
supports whole retirement and prefix-preserving tail cuts, not interior holes.
"""

from collections import Counter, defaultdict
import time

from factor_reclaim_candidates import CandidateTable, ReclaimAction
from full_factor_paged_cache import PagedFullFactorCache
from full_factor_prefix_reclaim import PrefixRetainingFactorCache


class CostAwareFactorCache(PrefixRetainingFactorCache):
    def __init__(self, *args, value_adapter=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidates = CandidateTable()
        self.deferred_candidates = CandidateTable()
        self._page_owners = defaultdict(set)
        self._record_pages = {}
        self._dirty_candidates = set()
        self._blocked_candidates = set()
        self._recency = {}
        self._clock = 0
        self._value_version = 0
        self._selected_action = None
        self._selected_deferred = False
        self._maintaining = False
        self._all_values_dirty = False
        if value_adapter is None:
            from factor_reclaim_value import FactorReclaimValueAdapter

            value_adapter = FactorReclaimValueAdapter(self)
        self.value_adapter = value_adapter
        self.cost_reclaim_stats = dict.fromkeys((
            "maintenance_calls", "maintenance_ms", "candidate_refreshes",
            "selection_calls", "selection_ms", "validation_rejected",
            "ownership_fallbacks", "action_failures", "actions_executed",
            "actual_freed_pages", "estimated_loss_ms",
            "deferred_retirements", "deferred_freed_pages", "pending_capacity_waits",
        ), 0)
        self.cost_reclaim_events = []

    def _coverage_changed(self):
        callback = getattr(self.value_adapter, "coverage_changed", None)
        if callback is not None:
            callback()
            # Production values depend on alternative routes. An injected
            # independent-value adapter need only refresh changed page owners.
            self._all_values_dirty = True

    def _affected(self, pages):
        result = set()
        for page in pages:
            result.update(self._page_owners.get(page, ()))
        return result

    def _track(self, record):
        old = self._record_pages.get(record.group, ())
        pages = tuple(record.ref.pages)
        self._dirty_candidates.update(self._affected(old + pages))
        if old != pages:
            for page in old:
                owners = self._page_owners[page]
                owners.discard(record.group)
                if not owners:
                    del self._page_owners[page]
            for page in pages:
                self._page_owners[page].add(record.group)
            self._record_pages[record.group] = pages
        self._dirty_candidates.add(record.group)

    def record_reserved(self, record):
        self._clock += 1
        self._recency[record.group] = self._clock
        self._track(record)

    def _drop(self, record):
        pages = tuple(record.ref.pages)
        deferred = record.group in self._deferred
        before = self.pool.available_pages
        super()._drop(record)
        if record.group not in self.records:
            if deferred:
                self.cost_reclaim_stats["deferred_freed_pages"] += self.pool.available_pages - before
            self._dirty_candidates.update(self._affected(pages))
            for page in self._record_pages.pop(record.group, ()):
                owners = self._page_owners[page]
                owners.discard(record.group)
                if not owners:
                    del self._page_owners[page]
            self.candidates.discard(record.group)
            self.deferred_candidates.discard(record.group)
            self._recency.pop(record.group, None)
            self._coverage_changed()

    def invalidate(self, binding):
        record = self.records.get(binding.group)
        was_valid = bool(record and record.valid and record.generation == binding.generation)
        super().invalidate(binding)
        if was_valid:
            self.candidates.discard(binding.group)
            self.deferred_candidates.discard(binding.group)
            self._coverage_changed()

    def acquire(self, rid, group, endpoint):
        new_lease = rid not in self.leases
        result = super().acquire(rid, group, endpoint)
        if result and new_lease:
            record = self.leases[rid]
            self._clock += 1
            self._recency[record.group] = self._clock
            affected = self._affected(record.ref.pages)
            self._dirty_candidates.update(affected)
            for owner in affected:
                self.candidates.discard(owner)
                self.deferred_candidates.discard(owner)
        return result

    def _release_record(self, record):
        pages = tuple(record.ref.pages)
        super()._release_record(record)
        self._dirty_candidates.update(self._affected(pages))

    def release(self, rid):
        super().release(rid)
        self._maintain_candidates()

    def publish(self, tree, req, tokens):
        pending = self.pending.get(req.rid)
        super().publish(tree, req, tokens)
        if pending is not None and pending.valid:
            self._track(pending)
            self._coverage_changed()
        self._maintain_candidates()

    def prepare(self, requests):
        self._blocked_candidates.clear()
        self._drain()
        self._maintain_candidates()
        super().prepare(requests)

    def _eligible(self, record, allow_shared_readers=False):
        return bool(record is not None and record.valid and record.binding
                    and record.binding.generation == record.generation
                    and (record.group, record.generation) not in self._blocked_candidates
                    and not record.readers
                    and (allow_shared_readers or not self.pool.has_readers(record.ref)))

    def _deferred_actions(self, record):
        if not self._eligible(record, allow_shared_readers=True) or self._eligible(record):
            return ()
        pages = sum(self.pool._cache_refs[p] == 1 for p in record.ref.pages)
        if not pages:
            return ()
        return (ReclaimAction(
            group=record.group, generation=record.generation, keep_tokens=0,
            expected_pages=pages, loss_ms=self.value_adapter.loss(record, 0),
            value_version=self._value_version, recency=self._recency[record.group],
        ),)

    def _pending_reclaim_pages(self):
        refs = Counter(page for record in self._deferred.values() for page in record.ref.pages)
        return sum(self.pool._cache_refs.get(page, 0) == count for page, count in refs.items())

    def _actions(self, record):
        if not self._eligible(record):
            return ()
        unique = [self.pool._cache_refs[page] == 1 for page in record.ref.pages]
        total = sum(unique)
        if not total:
            return ()
        cuts = {0: total}
        # Geometric yield boundaries bound the action count without enumerating
        # every token. At equal yield keep the longest available prefix.
        count, threshold, last_unique = 0, 1, None
        for index in range(len(unique) - 1, 0, -1):
            if not unique[index]:
                continue
            count += 1
            last_unique = index
            if count >= threshold:
                cuts[index * 16] = count
                threshold *= 2
        if last_unique is not None:
            cuts[last_unique * 16] = count
        return tuple(ReclaimAction(
            group=record.group, generation=record.generation, keep_tokens=keep,
            expected_pages=pages, loss_ms=self.value_adapter.loss(record, keep),
            value_version=self._value_version, recency=self._recency[record.group],
        ) for keep, pages in sorted(cuts.items()))

    def _maintain_candidates(self):
        if self._maintaining:
            return
        started = time.perf_counter()
        self._maintaining = True
        try:
            if self.value_adapter.refresh():
                self._value_version += 1
                self._all_values_dirty = True
            if self._all_values_dirty:
                self._dirty_candidates.update(self.records)
                self._all_values_dirty = False
            dirty, self._dirty_candidates = self._dirty_candidates, set()
            for group in sorted(dirty):
                record = self.records.get(group)
                if record is None:
                    self.candidates.discard(group)
                    self.deferred_candidates.discard(group)
                else:
                    self.candidates.replace(group, self._actions(record))
                    self.deferred_candidates.replace(group, self._deferred_actions(record))
                self.cost_reclaim_stats["candidate_refreshes"] += 1
        finally:
            self._maintaining = False
            self.cost_reclaim_stats["maintenance_calls"] += 1
            self.cost_reclaim_stats["maintenance_ms"] += (time.perf_counter() - started) * 1000

    def _validate_action(self, action, deferred=False):
        record = self.records.get(action.group)
        valid = self._eligible(record, allow_shared_readers=deferred)
        if deferred:
            valid = valid and action.keep_tokens == 0 and self.pool.has_readers(record.ref)
        if valid:
            valid = (record.generation == action.generation
                     and action.value_version == self._value_version
                     and action.keep_tokens < len(record.tokens)
                     and action.keep_tokens % 16 == 0)
        if valid:
            pages = record.ref.pages[action.keep_tokens // 16:]
            actual = sum(self.pool._cache_refs[page] == 1 for page in pages)
            valid = actual > 0 and actual == action.expected_pages
        if not valid:
            self.cost_reclaim_stats["validation_rejected"] += 1
            if record is not None:
                self._dirty_candidates.add(record.group)
        return valid

    def select_reclaim_record(self, required_pages):
        started = time.perf_counter()
        try:
            self._maintain_candidates()
            self._selected_deferred = False
            self._selected_action = self.candidates.select(required_pages, self._validate_action)
            if self._selected_action is None and self._dirty_candidates:
                self._maintain_candidates()
                self._selected_action = self.candidates.select(required_pages, self._validate_action)
            if self._selected_action is not None:
                return self.records[self._selected_action.group]
            # Retire ownership without touching pages still read by another
            # record. Once enough capacity is pending, wait for those readers
            # instead of invalidating the rest of the cache in the same loop.
            if self._pending_reclaim_pages() >= required_pages:
                self.cost_reclaim_stats["pending_capacity_waits"] += 1
                return None
            self._selected_action = self.deferred_candidates.select(
                required_pages, lambda action: self._validate_action(action, deferred=True))
            if self._selected_action is not None:
                self._selected_deferred = True
                return self.records[self._selected_action.group]
            # Shared duplicate owners can all have zero immediate yield. Retire
            # one safe owner to make progress in ownership, then refresh peers.
            for record in self.records.values():
                if (self._eligible(record)
                        and not any(self.pool._cache_refs[p] == 1 for p in record.ref.pages)):
                    self.cost_reclaim_stats["ownership_fallbacks"] += 1
                    return record
            return None
        finally:
            self.cost_reclaim_stats["selection_calls"] += 1
            self.cost_reclaim_stats["selection_ms"] += (time.perf_counter() - started) * 1000

    def reclaim_record(self, record, required_pages):
        action, self._selected_action = self._selected_action, None
        deferred, self._selected_deferred = self._selected_deferred, False
        before = self.pool.available_pages
        old_generation = record.generation
        if action is not None and not self._validate_action(action, deferred=deferred):
            succeeded = False
        elif action is None or action.keep_tokens == 0:
            PagedFullFactorCache.reclaim_record(self, record, required_pages)
            succeeded = not record.valid
        else:
            succeeded = self.trim_record(record, action.keep_tokens, required_pages)
            if succeeded:
                self._track(record)
                self._coverage_changed()
        actual = self.pool.available_pages - before
        if not succeeded:
            self._blocked_candidates.add((record.group, old_generation))
            self.candidates.discard(record.group)
            self.deferred_candidates.discard(record.group)
            self.cost_reclaim_stats["action_failures"] += 1
        else:
            self.cost_reclaim_stats["actions_executed"] += 1
            self.cost_reclaim_stats["actual_freed_pages"] += actual
            self.cost_reclaim_stats["deferred_retirements"] += int(deferred)
            if action is not None and action.loss_ms is not None:
                self.cost_reclaim_stats["estimated_loss_ms"] += action.loss_ms
        if len(self.cost_reclaim_events) < self.TRACE_LIMIT:
            self.cost_reclaim_events.append(dict(
                group=record.group, generation=old_generation,
                keep_tokens=action.keep_tokens if action else 0,
                expected_pages=action.expected_pages if action else None,
                actual_pages=actual, loss_ms=action.loss_ms if action else None,
                required_pages=required_pages, succeeded=succeeded,
                ownership_fallback=action is None,
                deferred=deferred,
            ))

    def clear(self):
        super().clear()
        self.candidates.clear()
        self.deferred_candidates.clear()
        self._page_owners.clear()
        self._record_pages.clear()
        self._dirty_candidates.clear()
        self._blocked_candidates.clear()
        self._recency.clear()
        self._selected_action = None
        self._selected_deferred = False
        self._all_values_dirty = False
        self.value_adapter.clear()
        self.cost_reclaim_events.clear()
        self.cost_reclaim_stats = dict.fromkeys(self.cost_reclaim_stats, 0)

    def report(self):
        result = super().report()
        result.update(reclaim_strategy="maintained_marginal_cost",
                      reclaim_candidate_table=self.candidates.report(),
                      reclaim_deferred_candidate_table=self.deferred_candidates.report(),
                      reclaim_value=self.value_adapter.report(),
                      cost_reclaim=dict(self.cost_reclaim_stats),
                      cost_reclaim_events=list(self.cost_reclaim_events),
                      candidate_cut_policy="whole and geometric unique-suffix-page yields")
        return result
