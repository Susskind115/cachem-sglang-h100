"""Tree Factor with selectable shared demand weights and bounded reclaim facts."""

import functools
import os
import sys

import launch_tree_factor as tree
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner

base = tree.base
cache_class = base.full.FullFactorCache
old_init, old_clear = cache_class.__init__, cache_class.clear
old_reclaim, old_report = cache_class.reclaim_record, cache_class.report
old_accept = ConvReplayOnlinePlanner.accept_async


@functools.wraps(old_accept)
def accept(planner, result):
    envelope = old_accept(planner, result)
    planner._last_demand_worker_report = dict(
        revision=result.get("revision"), accepted=envelope is not None,
        groups=result.get("demand_posterior_diagnostics", {}))
    return envelope


ConvReplayOnlinePlanner.accept_async = accept


@functools.wraps(old_init)
def initialize(store, *args, **kwargs):
    old_init(store, *args, **kwargs)
    store._demand_reclaims = []
    store._demand_reclaims_dropped = 0


@functools.wraps(old_clear)
def clear(store):
    result = old_clear(store)
    store._demand_reclaims = []
    store._demand_reclaims_dropped = 0
    return result


@functools.wraps(old_reclaim)
def reclaim(store, record, required_pages):
    action = store._selected_action
    row = dict(group=record.group, start=record.span_start, stop=record.span_stop,
               loss_ms=action.loss_ms if action is not None else None,
               expected_pages=action.expected_pages if action is not None else None,
               required_pages=required_pages, mode=store.value_adapter.demand_config.mode)
    before = store.pool.available_pages
    result = old_reclaim(store, record, required_pages)
    row["freed_pages"] = store.pool.available_pages - before
    if len(store._demand_reclaims) < 256:
        store._demand_reclaims.append(row)
    else:
        store._demand_reclaims_dropped += 1
    return result


@functools.wraps(old_report)
def report(store):
    result = old_report(store)
    result["demand_reclaims"] = store._demand_reclaims
    result["demand_reclaims_dropped"] = store._demand_reclaims_dropped
    result["demand_worker_report"] = getattr(
        store.runtime._online_planner, "_last_demand_worker_report", None)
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
