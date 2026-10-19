"""Observational schema-v1 capture for the current tree Factor lifecycle.

Install before constructing the cache. With defer_reports=True, the stop handler
must set cache._zero_capture.dump_enabled=True and call report() or dump().
The inherited dumper writes factor_zero_rank0.json. No probe refreshes values,
scores an extra candidate, or calls match_prefix. Physical releases are charged
to the ref actually retired, never to another owner of a shared boundary page.
"""

from dataclasses import asdict
import functools
import time

from factor_zero_capture import ZeroCapture


def _ref_key(ref):
    return ref.source, ref.stop, ref.pages


class TreeZeroCapture(ZeroCapture):
    def __init__(self, store):
        super().__init__(store)
        self.score_snapshot_ids = {}
        self.retire_metadata = {}
        self.active_action = None
        self.release_source = None

    def score(self, adapter, record, keep, value, cache_hit):
        super().score(adapter, record, keep, value, cache_hit)
        self.score_snapshot_ids[record.group, record.generation, keep,
                                self.store._cost_version] = self.snapshot_id(adapter)

    def page_counts(self, pages):
        pool = self.store.pool
        return [dict(page=asdict(page), cache_refs=pool._cache_refs.get(page, 0),
                     reader_refs=pool._reader_refs.get(page, 0),
                     resident=page in pool._page_slots) for page in pages]

    def ref_row(self, ref):
        return dict(refsource=ref.source.token_length, ref_source=asdict(ref.source),
                    ref_stop=asdict(ref.stop), pages=[asdict(p) for p in ref.pages],
                    page_counts=self.page_counts(ref.pages),
                    ref_readers=self.store.pool._own_reader_refs.get(_ref_key(ref), 0))

    def registry(self):
        rows = super().registry()
        for row, record in zip(rows, self.store.records.values()):
            row.update(node_id=getattr(record, "node_id", None),
                       span_start=getattr(record, "span_start", None),
                       span_stop=getattr(record, "span_stop", None),
                       ownership_kind="node_interval" if hasattr(record, "node_id") else "capture",
                       **self.ref_row(record.ref))
        return rows

    def ownership(self):
        pool, store = self.store.pool, self.store
        owners = []
        for kind, records in (("node_interval", store._node_records),
                              ("pending_capture", store.pending),
                              ("borrowed_view", store.leases),
                              ("continuation", store.continuations)):
            for key, record in records.items():
                owners.append(dict(kind=kind, key=key, group=record.group,
                                   generation=record.generation, readers=record.readers,
                                   **self.ref_row(record.ref)))
        for ref in store._deferred_refs.values():
            group, generation, action_id = self.retire_metadata.get(
                _ref_key(ref), (None, None, None))
            owners.append(dict(kind="deferred_owner", group=group,
                               generation=generation, action_id=action_id,
                               **self.ref_row(ref)))
        return dict(page_capacity=pool.page_capacity, available_pages=pool.available_pages,
                    unique_actual_pages=len(pool._page_slots),
                    cache_refs=sum(pool._cache_refs.values()),
                    reader_refs=sum(pool._reader_refs.values()),
                    pages=self.page_counts(tuple(pool._page_slots)), owners=owners)


def install(cache_class, defer_reports=True):
    """Patch the supported tree cache; shared score/select hooks ignore other stores.

    clear() resets warmup evidence only after the original clear succeeds.
    Ref retirement is observed at the pool instance to include deferred drains.
    An unknown cache/adapter/pool lifecycle is rejected rather than emulated.
    """
    from factor_reclaim_candidates import CandidateTable
    from factor_reclaim_value import FactorReclaimValueAdapter
    from tree_factor_cache import TreeFullFactorCache

    if not issubclass(cache_class, TreeFullFactorCache):
        raise RuntimeError("Unsupported lifecycle: requires TreeFullFactorCache")
    if getattr(cache_class, "_zero_capture_installed", False):
        raise RuntimeError("Zero capture must only be installed once")
    old_init, old_clear = cache_class.__init__, cache_class.clear
    old_report, old_reclaim = cache_class.report, cache_class.reclaim_record
    old_withdraw, old_release = cache_class._withdraw, cache_class._release_owner
    old_drain = cache_class._drain
    old_loss, old_select = FactorReclaimValueAdapter.loss, CandidateTable.select

    def attach(store):
        trace = TreeZeroCapture(store)
        trace.dump_enabled = not defer_reports
        store._zero_capture = trace
        store.candidates._tree_zero_capture = trace

    @functools.wraps(old_init)
    def initialize(store, *args, **kwargs):
        old_init(store, *args, **kwargs)
        pool = store.pool
        if (not isinstance(store.value_adapter, FactorReclaimValueAdapter)
                or not isinstance(store.candidates, CandidateTable)
                or any(not hasattr(pool, name) for name in (
                    "retire_shared", "_cache_refs", "_reader_refs", "_own_reader_refs",
                    "_page_slots"))):
            raise RuntimeError("Unsupported tree capture adapter/pool lifecycle")
        if getattr(pool, "_tree_zero_capture_owner", None) is not None:
            raise RuntimeError("Unsupported lifecycle: multiple traced caches share one pool")
        attach(store)
        pool._tree_zero_capture_owner = store
        original_retire = pool.retire_shared

        @functools.wraps(original_retire)
        def retire(ref):
            trace = store._zero_capture
            if not trace.enabled:
                return original_retire(ref)
            before = trace.page_counts(ref.pages)
            available = pool.available_pages
            result = original_retire(ref)
            after = trace.page_counts(ref.pages)
            freed = [row["page"] for row in after if not row["resident"]]
            group, generation, action_id = trace.retire_metadata.pop(
                _ref_key(ref), (None, None, None))
            trace.releases.append(dict(
                action_id=action_id, group=group, generation=generation,
                freed_pages=pool.available_pages-available, freed_page_ids=freed,
                before_pages=before, after_pages=after,
                refsource=ref.source.token_length, ref_source=asdict(ref.source),
                ref_stop=asdict(ref.stop), source=trace.release_source or "retire_shared",
                monotonic_ns=time.perf_counter_ns()))
            if action_id is not None:
                trace.actions[action_id]["end_freed_pages"] += pool.available_pages-available
            return result

        pool.retire_shared = retire

    @functools.wraps(old_clear)
    def clear(store):
        result = old_clear(store)
        attach(store)
        return result

    @functools.wraps(old_loss)
    def loss(adapter, record, keep):
        trace = getattr(adapter.store, "_zero_capture", None)
        if not isinstance(trace, TreeZeroCapture) or not trace.enabled:
            return old_loss(adapter, record, keep)
        cached = (adapter._indices.get(record.group), keep) in adapter._loss_cache
        value = old_loss(adapter, record, keep)
        trace.score(adapter, record, keep, value, cached)
        return value

    @functools.wraps(old_select)
    def select(table, required_pages, validate):
        trace = getattr(table, "_tree_zero_capture", None)
        if trace is None or not trace.enabled:
            return old_select(table, required_pages, validate)
        candidates = [asdict(a) for group in table._groups.values() for a in group.actions]
        heap = table._recency_heap if table._unknown_actions else table._cost_heap
        width = 1 if table._unknown_actions else table._lookahead
        window = [asdict(entry[5]) for entry in sorted(
            (entry for entry in heap if table._current(entry)), key=lambda entry: entry[:4])[:width]]
        result = old_select(table, required_pages, validate)
        trace.windows.append(dict(
            id=len(trace.windows), table="immediate", required_pages=required_pages,
            candidates=candidates, initial_window=window,
            selected=asdict(result) if result is not None else None,
            snapshot_id=trace.snapshot_id(trace.store.value_adapter)))
        return result

    @functools.wraps(old_withdraw)
    def withdraw(store, record):
        trace = store._zero_capture
        if trace.enabled:
            action_id = trace.active_action
            if action_id is not None:
                action = trace.actions[action_id]
                if (action["group"], action["generation"]) != (record.group, record.generation):
                    raise RuntimeError("Unsupported lifecycle: reclaim withdraws another record")
            trace.retire_metadata[_ref_key(record.ref)] = record.group, record.generation, action_id
        return old_withdraw(store, record)

    def scoped_release(original, source):
        @functools.wraps(original)
        def wrapped(store, *args, **kwargs):
            trace = store._zero_capture
            if not trace.enabled:
                return original(store, *args, **kwargs)
            previous = trace.release_source
            trace.release_source = source
            try:
                return original(store, *args, **kwargs)
            finally:
                trace.release_source = previous
        return wrapped

    @functools.wraps(old_reclaim)
    def reclaim(store, record, required_pages):
        trace = store._zero_capture
        if not trace.enabled:
            return old_reclaim(store, record, required_pages)
        if trace.active_action is not None:
            raise RuntimeError("Unsupported lifecycle: nested tree reclaim")
        action = store._selected_action
        if action is not None and (action.group, action.generation) != (record.group, record.generation):
            raise RuntimeError("Unsupported lifecycle: selected action does not match record")
        sid = (trace.score_snapshot_ids.get((action.group, action.generation,
                                             action.keep_tokens, action.value_version))
               if action is not None else trace.snapshot_id(store.value_adapter))
        row = dict(id=len(trace.actions), monotonic_ns=time.perf_counter_ns(),
                   snapshot_id=sid, loss_snapshot_id=sid,
                   group=record.group, generation=record.generation,
                   keep_tokens=action.keep_tokens if action else 0,
                   loss_ms=action.loss_ms if action else None,
                   action=asdict(action) if action else None, deferred=False,
                   required_pages=required_pages, before_records=trace.registry(),
                   before_tree=trace.tree(record.tree), ready_states=trace.ready_states(),
                   before_ownership=trace.ownership(), end_freed_pages=0,
                   reason=None if action else "unscored_zero_yield_fallback")
        before = store.pool.available_pages
        trace.actions.append(row)
        trace.active_action = row["id"]
        try:
            result = old_reclaim(store, record, required_pages)
        except BaseException as exc:
            row["error"] = type(exc).__name__
            raise
        finally:
            trace.active_action = None
            row.update(after_records=trace.registry(), after_tree=trace.tree(record.tree),
                       after_ownership=trace.ownership(),
                       immediate_freed_pages=store.pool.available_pages-before,
                       record_valid_after=record.valid, generation_after=record.generation)
        return result

    @functools.wraps(old_report)
    def report(store):
        result = old_report(store)
        result["zero_diagnostic"] = store._zero_capture.dump()
        return result

    cache_class._zero_capture_installed = True
    cache_class.__init__, cache_class.clear = initialize, clear
    cache_class.report, cache_class.reclaim_record = report, reclaim
    cache_class._withdraw = withdraw
    cache_class._release_owner = scoped_release(old_release, "release_owner")
    cache_class._drain = scoped_release(old_drain, "drain")
    FactorReclaimValueAdapter.loss, CandidateTable.select = loss, select
