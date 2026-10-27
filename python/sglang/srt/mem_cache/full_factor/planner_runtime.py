"""Explicit Factor coverage boundaries around the existing asynchronous planner."""

import time

from .factor_aware_coverage import build_coverage, coverage_still_valid


def prepare_snapshot(runtime, job):
    started = time.perf_counter()
    limits = {group: data.current_prefix_limit for group, (data, _) in job["inputs"].items()}
    depths, witnesses = build_coverage(runtime._full_factor_store, job["prefixes"], limits)
    prepared = dict(job, factor_coverage=depths, coverage_witnesses=witnesses)
    observer = getattr(runtime, "_deferix_observer", None)
    if observer is not None:
        observer.planner_submit(runtime._async_worker, prepared, started)
    return prepared


def validate_result(runtime, result):
    if result is not None and "error" not in result:
        result["coverage_stale"] = not coverage_still_valid(
            runtime._full_factor_store, result["coverage_witnesses"], result["prefixes"]
        )
    return result


def accept_result(planner, result):
    runtime = planner._deferix_runtime
    if result.get("coverage_stale"):
        planner.async_stats["discarded"] += 1
        envelope = None
    else:
        envelope = planner._accept_async_runtime(result)
    observer = getattr(runtime, "_deferix_observer", None)
    if observer is not None:
        observer.planner_accept(planner, result, envelope)
    planner._last_demand_worker_report = dict(
        revision=result.get("revision"), accepted=envelope is not None,
        groups=result.get("demand_posterior_diagnostics", {}))
    return envelope
