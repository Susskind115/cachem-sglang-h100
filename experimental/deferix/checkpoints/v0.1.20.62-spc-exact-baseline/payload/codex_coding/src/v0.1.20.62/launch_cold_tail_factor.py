"""Frequency planner plus optional lightweight Factor-reclamation value."""

import functools
import os
import sys

import launch_posterior_factor as existing
import tree_factor_cache
from cold_tail_value import ColdTailValueAdapter

base = existing.base
tree_factor_cache.FactorReclaimValueAdapter = ColdTailValueAdapter
cache_class = base.full.FullFactorCache
old_init, old_clear = cache_class.__init__, cache_class.clear
old_reclaim, old_report = cache_class.reclaim_record, cache_class.report


@functools.wraps(old_init)
def initialize(store, *args, **kwargs):
    old_init(store, *args, **kwargs)
    store._cold_trace, store._cold_dropped = [], 0


@functools.wraps(old_clear)
def clear(store):
    result = old_clear(store)
    store._cold_trace, store._cold_dropped = [], 0
    return result


@functools.wraps(old_reclaim)
def reclaim(store, record, required_pages):
    action = store._selected_action
    details = store.value_adapter.cached_loss_details(record, action.keep_tokens) if action else None
    row = dict(group=record.group, start=record.span_start, stop=record.span_stop,
               prefix_identity=record.ref.stop.prefix_hash,
               required_pages=required_pages, loss_ms=action.loss_ms if action else None,
               empirical_ms=details["empirical_ms"] if details else None,
               cold_ms=details["cold_ms"] if details else None,
               witnesses=details["witnesses"] if details else [],
               expected_pages=action.expected_pages if action else None)
    if not store._cold_trace:
        row["remaining_candidates"] = [dict(group=a.group, loss_ms=a.loss_ms,
            expected_pages=a.expected_pages) for entry in store.candidates._groups.values()
            for a in entry.actions]
    before = store.pool.available_pages
    result = old_reclaim(store, record, required_pages)
    row["freed_pages"] = store.pool.available_pages - before
    if len(store._cold_trace) < 256:
        store._cold_trace.append(row)
    else:
        store._cold_dropped += 1
    return result


@functools.wraps(old_report)
def report(store):
    result = old_report(store)
    result["cold_tail_values"] = store.value_adapter.cold_report()
    result["cold_tail_reclaims"] = dict(rows=store._cold_trace, dropped=store._cold_dropped)
    return result


cache_class.__init__, cache_class.clear = initialize, clear
cache_class.reclaim_record, cache_class.report = reclaim, report


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        base.configured.reuse.save()
        base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
