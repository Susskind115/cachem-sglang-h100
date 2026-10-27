"""Scope-local physical eligibility, invalidated by native pre-write events.

The serving-thread notification contract forbids reentrant pool reads. Events
only dirty derived results; all pool reads happen later in the original scan.
This caches page yield and retirement eligibility, never has_readers or scores.
"""

from contextlib import contextmanager

from sglang.srt.mem_cache.full_factor.reclaim_fact_events import fact_event_ledger_enabled

from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorPool,
    ReplaySSMConvReplayPageId,
    ReplaySSMConvReplayPhysicalFactorPool,
)


_KINDS = frozenset(("publish_key", "allocate", "publish_view", "publish_page_view",
                    "acquire", "release_reader", "release_cache", "replace",
                    "rollback", "reserve_prefix"))
_COUNTERS = ("hits", "misses", "scans", "page_visits", "can_retire_calls",
             "events", "invalidated", "invalidations_all", "removed", "fallbacks",
             "subscriptions", "unsubscriptions")
_WRITES = ("observe_mutations", "_notify_mutation", "_publish", "publish", "reserve",
           "publish_view", "publish_page_view", "acquire", "release_reader",
           "release_cache", "_replace", "_retire_pages", "retire", "retire_shared",
           "_maybe_retire", "_rollback_allocated_pages", "mark_ready", "begin_restore",
           "finish_restore", "begin_materialization", "finish_materialization",
           "fail_restore", "reserve_prefix", "publish_captured")
# Pin functions before any fixture/diagnostic monkeypatch. Unknown subclasses
# may silently bypass pre-write notifications, so inheritance is not evidence.
_NATIVE_METHODS = {
    cls: {name: getattr(cls, name) for name in _WRITES if hasattr(cls, name)}
    for cls in (ReplaySSMConvReplayFactorPool, ReplaySSMConvReplayPhysicalFactorPool)
}


def _supported(pool):
    methods = _NATIVE_METHODS.get(type(pool))
    return (methods is not None and "observe_mutations" in methods
            and "_notify_mutation" in methods
            and all(getattr(getattr(pool, name, None), "__func__", None) is function
                    for name, function in methods.items()))


class FactorPhysicalEligibility:
    def __init__(self, reuse):
        self.reuse = reuse
        self.store = reuse.store
        fact_event_ledger_enabled(self.store)
        self._depth = 0
        self._pool = None
        self._disabled = False
        self.clear()
        for name in _COUNTERS:
            self.count(name, 0)

    def count(self, name, amount=1):
        self.reuse.count("physical_cache_" + name, amount)

    def clear(self):
        """Drop derived data without removing an enclosing scope's observer."""
        self._entries = {}
        self._pages = {}
        self._refs = {}
        self._dirty = set()
        self._all_dirty = False
        self._epoch = getattr(self, "_epoch", 0) + 1

    def _fallback(self, reason):
        self.clear()
        self._disabled = True
        self.count("fallbacks")
        self.count("fallback_" + reason)

    @contextmanager
    def scope(self):
        self.clear()
        outer = self._depth == 0
        self._depth += 1
        subscription = None
        if outer:
            self._disabled = False
            try:
                pool = self.store.pool
                if not _supported(pool):
                    self._fallback("unsupported_pool")
                else:
                    context = pool.observe_mutations(self.event)
                    context.__enter__()
                    subscription = context
                    self._pool = pool
                    self.count("subscriptions")
            except Exception:
                self._fallback("subscribe_failed")
        try:
            yield
        finally:
            self.clear()
            self._depth -= 1
            if outer:
                self._pool = None
                if subscription is not None:
                    try:
                        subscription.__exit__(None, None, None)
                        self.count("unsubscriptions")
                    except Exception:
                        self._fallback("unsubscribe_failed")

    def event(self, kind, pages, ref_key):
        """Only mark dirty. Never inspect a record or read/write the pool."""
        if not self._depth:
            return
        self._epoch += 1
        self.store._dirty = True
        transaction = getattr(self.store, "_reclaim_tree_facts", None)
        if transaction is not None:
            try:
                transaction.note_event(kind, pages=pages, ref_key=ref_key, store=self.store)
            except Exception:
                # Ledger diagnostics must not change native mutation exceptions.
                self._all_dirty = True
                self._disabled = True
        try:
            self.count("events")
            if (kind not in _KINDS or type(pages) is not tuple
                    or (ref_key is not None
                        and (type(ref_key) is not tuple or len(ref_key) != 2))):
                self._all_dirty = True
                self.count("invalidations_all")
                return
            affected = set(self._refs.get(ref_key, ())) if ref_key is not None else set()
            for page in pages:
                if type(page) is not ReplaySSMConvReplayPageId:
                    self._all_dirty = True
                    self.count("invalidations_all")
                    return
                affected.update(self._pages.get(page, ()))
            self.count("invalidated", len(affected - self._dirty))
            self._dirty.update(affected)
        except Exception:
            # A malformed event cannot abort or contaminate the pool mutation.
            self._all_dirty = True
            self._disabled = True

    def _remove(self, group):
        item = self._entries.pop(group, None)
        self._dirty.discard(group)
        if item is None:
            return
        signature, _ = item
        for index, keys in ((self._pages, signature[2]), (self._refs, (signature[3],))):
            for key in keys:
                groups = index[key]
                groups.discard(group)
                if not groups:
                    del index[key]
        self.count("removed")

    def prune(self, records):
        """Forget invalid, replaced and no-longer-structural-leaf records."""
        try:
            if (not self._disabled and self._pool is not None
                    and (self._pool is not self.store.pool or not _supported(self._pool))):
                self._fallback("pool_changed")
            live = {record.group: record for record in records if record.valid}
            for group, (signature, _) in tuple(self._entries.items()):
                if live.get(group) is not signature[0]:
                    self._remove(group)
        except Exception:
            self._fallback("prune_failed")

    @staticmethod
    def _signature(record):
        ref = record.ref
        pages = ref.pages
        if type(pages) is not tuple:
            raise ValueError("mutable_pages")
        return (record, ref, pages, (ref.source, ref.stop), record.generation,
                record.valid, record.span_start, record.span_stop)

    @staticmethod
    def _matches(old, new):
        # Equality alone misses immutable refs replaced with equal-valued refs.
        return (old[0] is new[0] and old[1] is new[1] and old[2] is new[2]
                and old[3:] == new[3:])

    def eligibility(self, record):
        """Return (page yield, can retire), preserving the native short circuit."""
        if self._all_dirty:
            self.clear()
        supported = (self.reuse.active and self._depth and not self._disabled
                     and self._pool is self.store.pool)
        signature = None
        if supported:
            try:
                signature = self._signature(record)
                group = record.group
                transaction = getattr(self.store, "_reclaim_tree_facts", None)
                if transaction is not None:
                    transaction.register_record(record)
                old = self._entries.get(group)
                if old is not None:
                    if self._matches(old[0], signature) and record.valid:
                        if group not in self._dirty:
                            self.count("hits")
                            return old[1]
                    self._remove(group)
                if not record.valid:
                    signature = None
                self.count("misses")
            except Exception:
                self._fallback("lookup_failed")
                signature = None
        else:
            # A pool replacement must not allow reuse if the old pool returns.
            if (not self._disabled and self._pool is not None
                    and self._pool is not self.store.pool):
                self._fallback("pool_changed")
        epoch = self._epoch
        self.count("scans")
        self.count("page_visits", len(record.ref.pages))
        # Do not catch native scan errors: preserve their original behavior.
        result = self.reuse._scan_physical(record)
        if signature is not None:
            try:
                if epoch != self._epoch or not self._matches(signature, self._signature(record)):
                    self._fallback("scan_changed")
                else:
                    self._entries[record.group] = (signature, result)
                    for page in signature[2]:
                        self._pages.setdefault(page, set()).add(record.group)
                    self._refs.setdefault(signature[3], set()).add(record.group)
            except Exception:
                self._fallback("index_failed")
        return result
