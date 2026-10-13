"""Measure per-group runtime plan construction reuse over cached coverage."""

import functools
import os
import sys
import time

import launch_factor_coverage_reuse as coverage
import runtime_plan_reuse

base = coverage.base
MODE = os.environ["RUNTIME_PLAN_REUSE_MODE"]
if MODE not in ("plain", "reuse") or coverage.MODE != "cached":
    raise ValueError("Runtime plan experiment requires cached coverage and plain/reuse mode")
if MODE == "reuse":
    runtime_plan_reuse.install(base.ConvReplayOnlinePlanner)

MEASUREMENTS = {name:dict(calls=0, wall_ms=0.0, cpu_ms=0.0) for name in ("build", "accept", "apply")}


def timed(owner, method, name):
    original = getattr(owner, method)

    @functools.wraps(original)
    def call(*args, **kwargs):
        if not base.hooks.ENABLED:
            return original(*args, **kwargs)
        start, cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            return original(*args, **kwargs)
        finally:
            row = MEASUREMENTS[name]
            row["calls"] += 1
            row["wall_ms"] += (time.perf_counter_ns()-start)/1e6
            row["cpu_ms"] += (time.thread_time_ns()-cpu)/1e6

    setattr(owner, method, call)


timed(base.ConvReplayOnlinePlanner, "_build_unified_plan", "build")
timed(base.ConvReplayOnlinePlanner, "accept_async", "accept")
timed(base.hooks.Runtime, "_apply_online_envelope", "apply")

original_save = base.save


def save():
    runtime = base.hooks.RUNTIME
    if runtime is not None:
        base.STATS["runtime_plan_reuse"] = dict(mode=MODE, measurements=MEASUREMENTS,
            cache=runtime_plan_reuse.get_report(runtime._online_planner) if MODE == "reuse" else {})
    original_save()


base.save = save
original_request = base.hooks.Req.init_next_round_input


@functools.wraps(original_request)
def request(req, *args, **kwargs):
    if (req.sampling_params.custom_params or {}).get("lifecycle_control") == "start":
        for row in MEASUREMENTS.values():
            row.update(calls=0, wall_ms=0.0, cpu_ms=0.0)
    return original_request(req, *args, **kwargs)


base.hooks.Req.init_next_round_input = request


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
        base.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
