"""Opt-in Factor-aware State placement; execution and observation stay frozen."""

from collections import Counter
import functools
import json
import os
from pathlib import Path
import sys
import time

import launch_long_restore_serving as base
from factor_aware_async import worker
from factor_aware_coverage import CoverageIndex, build_coverage, coverage_still_valid
import sglang.srt.mem_cache.convreplay_async_planner as async_module
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition

MODE = os.environ["FACTOR_AWARE_MODE"]
if MODE not in ("prefill", "factor") or os.environ.get("LONG_RESTORE_MODE") != "bucket8192":
    raise ValueError("Expected prefill/factor valuation and bucket8192 recovery")
hooks = base.accounting.hooks
full = base.accounting.accounting.full
STATS = dict(mode=MODE, snapshot_count=0, snapshot_ms=0.0,
             coverage_index_update_ms=0.0, coverage_index_updates=0,
             coverage_stale_rejected=0, routes=[], accepted=[], lifecycle=Counter())
async_module._worker = worker


def save():
    if hooks.RUNTIME is not None:
        path = Path(os.environ["LIFECYCLE_OUTPUT"]) / f"factor_aware_rank{hooks.rank()}.json"
        path.write_text(json.dumps(STATS, indent=2) + "\n")


original_submit = async_module.AsyncABWorker.submit


@functools.wraps(original_submit)
def submit(instance, job):
    started = time.perf_counter()
    limits = {group: data.current_prefix_limit for group, (data, _) in job["inputs"].items()}
    depths, witnesses = build_coverage(full.STORE, job["prefixes"], limits)
    job = dict(job, factor_coverage=depths, coverage_witnesses=witnesses)
    if hooks.ENABLED:
        STATS["snapshot_count"] += 1
        STATS["snapshot_ms"] += (time.perf_counter() - started) * 1000
    return original_submit(instance, job)


async_module.AsyncABWorker.submit = submit
original_advance = async_module.AsyncABWorker.advance


@functools.wraps(original_advance)
def advance(instance):
    result = original_advance(instance)
    if result is not None and "error" not in result:
        # Rank zero determines the verdict before the existing TP broadcast.
        result["coverage_stale"] = MODE == "factor" and not coverage_still_valid(
            full.STORE, result["coverage_witnesses"], result["prefixes"])
    return result


async_module.AsyncABWorker.advance = advance
original_accept = ConvReplayOnlinePlanner.accept_async


@functools.wraps(original_accept)
def accept(planner, result):
    if result.get("coverage_stale"):
        planner.async_stats["discarded"] += 1
        if hooks.ENABLED:
            STATS["coverage_stale_rejected"] += 1
        return None
    envelope = original_accept(planner, result)
    if hooks.ENABLED:
        STATS["accepted"].append(dict(revision=result["revision"],
            accepted=envelope is not None, observed=result["observed"],
            applied_observed=planner._async_observed, generation=planner.generation,
            states={g: list(v[0]) for g, v in planner._global_layouts.items()},
            solve_ms=result["solve_ms"], cpu_ms=result["cpu_ms"],
            coverage=result.get("factor_coverage", {})))
    return envelope


ConvReplayOnlinePlanner.accept_async = accept
original_init = full.FullFactorCache.__init__


@functools.wraps(original_init)
def initialize(store, *args, **kwargs):
    original_init(store, *args, **kwargs)
    store.coverage_index = CoverageIndex(store)

    def trace(rid, record, endpoint, source, source_route, promote, reused_from):
        if hooks.ENABLED and rid.startswith("life_"):
            STATS["routes"].append(dict(rid=rid, source=source, endpoint=endpoint,
                restore_tokens=endpoint-source, promotions=sum(len(v) for v in promote.values()),
                source_route=source_route, record_group=record.group))

    store.trace_restore = trace


full.FullFactorCache.__init__ = initialize
original_publish = full.FullFactorCache.publish
original_invalidate = full.FullFactorCache.invalidate
original_clear = full.FullFactorCache.clear


@functools.wraps(original_publish)
def publish(store, tree, req, tokens):
    pending = store.pending.get(req.rid)
    result = original_publish(store, tree, req, tokens)
    if pending is not None and pending.valid:
        started = time.perf_counter()
        store.coverage_index.published(pending)
        if hooks.ENABLED:
            STATS["coverage_index_updates"] += 1
            STATS["coverage_index_update_ms"] += (time.perf_counter()-started)*1000
    return result


@functools.wraps(original_invalidate)
def invalidate(store, binding):
    result = original_invalidate(store, binding)
    record = store.records.get(binding.group)
    if record is None or not record.valid:
        started = time.perf_counter()
        store.coverage_index.invalidate(binding.group)
        if hooks.ENABLED:
            STATS["coverage_index_updates"] += 1
            STATS["coverage_index_update_ms"] += (time.perf_counter()-started)*1000
    return result


@functools.wraps(original_clear)
def clear(store):
    result = original_clear(store)
    store.coverage_index.clear()
    return result


full.FullFactorCache.publish = publish
full.FullFactorCache.invalidate = invalidate
full.FullFactorCache.clear = clear
original_record = StatePlanTransition._record


@functools.wraps(original_record)
def record(transition, action, ticket):
    result = original_record(transition, action, ticket)
    if hooks.ENABLED:
        STATS["lifecycle"][action] += 1
    return result


StatePlanTransition._record = record
original_request = hooks.Req.init_next_round_input


@functools.wraps(original_request)
def request(req, *args, **kwargs):
    command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
    if command == "start":
        STATS.update(snapshot_count=0, snapshot_ms=0.0, coverage_stale_rejected=0,
                     coverage_index_update_ms=0.0, coverage_index_updates=0,
                     routes=[], accepted=[], lifecycle=Counter())
    result = original_request(req, *args, **kwargs)
    if command == "stop":
        save()
    return result


hooks.Req.init_next_round_input = request


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        save()
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
