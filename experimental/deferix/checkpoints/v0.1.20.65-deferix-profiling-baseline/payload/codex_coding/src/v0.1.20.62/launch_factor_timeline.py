"""Diagnostic clocks layered over the frozen Factor-aware serving configuration."""

import multiprocessing as mp
from factor_timeline_events import emit, flush

emit("launcher_enter", process_name=mp.current_process().name)

from contextvars import ContextVar
import functools
import os
import sys
import time

import torch
import launch_factor_aware_planner as base
import factor_timeline_ingress
import factor_timeline_planner

emit("launcher_base_imported", process_name=mp.current_process().name)
factor_timeline_ingress.install(base)
factor_timeline_planner.install(base)

hooks = base.hooks
STACK = ContextVar("factor_timeline_stack", default=())
SERIAL = 0
GPU = []


def rids(obj):
    if hasattr(obj, "rid"):
        return [obj.rid]
    if getattr(obj, "rids", None) is not None:
        return list(obj.rids)
    return [req.rid for req in getattr(obj, "reqs", ())]


def selected(values):
    for rid in values:
        if not rid.startswith("life_state_"):
            continue
        index = int(rid.rsplit("_", 1)[-1])
        if index < 64 or 256 <= index < 288 or 800 <= index < 960:
            return True
    return False


def annotate(owner, method, name, selector=None, gpu=False):
    original = getattr(owner, method)

    @functools.wraps(original)
    def call(*args, **kwargs):
        if not hooks.ENABLED or hooks.rank() != 0:
            return original(*args, **kwargs)
        global SERIAL
        parent = STACK.get()
        request_ids = selector(args, kwargs) if selector else (parent[-1]["rids"] if parent else [])
        SERIAL += 1
        frame = dict(id=SERIAL, rids=request_ids, children_cpu_ns=0, children_wall_ns=0)
        token = STACK.set((*parent, frame))
        first = last = None
        if gpu and selected(request_ids):
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
        started, cpu = time.perf_counter_ns(), time.thread_time_ns()
        result = None
        try:
            result = original(*args, **kwargs)
            return result
        finally:
            ended, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
            if last is not None:
                last.record()
                GPU.append((name, frame["id"], request_ids, first, last, started, ended))
            STACK.reset(token)
            wall_ns, cpu_ns = ended-started, cpu_end-cpu
            if parent:
                parent[-1]["children_cpu_ns"] += cpu_ns
                parent[-1]["children_wall_ns"] += wall_ns
            detail = {}
            if name == "scheduler_admit":
                detail["selected_rids"] = rids(result) if result is not None else []
            if name == "model_forward":
                batch = args[1]
                detail.update(raw_tokens=int(batch.input_ids.numel()),
                    B=len(request_ids), graph=bool(getattr(result, "can_run_graph", False)),
                    bucket=getattr(args[0].prefill_cuda_graph_runner, "last_replay_num_tokens", None))
            if name == "result_process":
                detail["request_times"] = [dict(rid=req.rid, **{
                    field+"_ns": round(getattr(req.time_stats, field)*1e9)
                    for field in ("wait_queue_entry_time", "forward_entry_time", "completion_time")})
                    for req in args[1].reqs]
            emit("host_span", rank=0, name=name, id=frame["id"],
                parent=parent[-1]["id"] if parent else None, rids=request_ids,
                start_ns=started, end_ns=ended, wall_ms=wall_ns/1e6, cpu_ms=cpu_ns/1e6,
                self_cpu_ms=(cpu_ns-frame["children_cpu_ns"])/1e6,
                self_wall_ms=(wall_ns-frame["children_wall_ns"])/1e6, **detail)

    setattr(owner, method, call)


annotate(hooks.Scheduler, "get_next_batch_to_run", "scheduler_admit",
         lambda a, k: [req.rid for req in a[0].waiting_queue])
annotate(hooks.Scheduler, "run_batch", "scheduler_run", lambda a, k: rids(a[1]))
annotate(hooks.Scheduler, "process_batch_result", "result_process", lambda a, k: rids(a[1]))
annotate(hooks.Scheduler, "_commit_replayssm_planner_observations", "commit_observations")
annotate(hooks.Runtime, "poll_async_plan", "async_poll")
annotate(hooks.Runtime, "planner_inventory", "planner_inventory")
annotate(hooks.ConvReplayOnlinePlanner, "observe", "observe")
annotate(base, "build_coverage", "coverage_snapshot")
annotate(hooks.ModelRunner, "forward", "model_forward", lambda a, k: rids(a[1]), gpu=True)
annotate(base.full.FullFactorCache, "restore", "factor_restore", gpu=True)
annotate(base.full.FullFactorCache, "prepare", "factor_capture_prepare")
annotate(base.full.FullFactorCache, "publish", "factor_publish", lambda a, k: rids(a[2]))
annotate(hooks.UnifiedRadixCache, "cache_finished_req", "cache_finish", lambda a, k: rids(a[1]))


def finish_gpu():
    if GPU:
        torch.cuda.synchronize()
        for name, serial, request_ids, first, last, started, ended in GPU:
            emit("gpu_span", rank=0, name=name, id=serial, rids=request_ids,
                elapsed_ms=first.elapsed_time(last), host_start_ns=started, host_end_ns=ended,
                definition="CUDA stream span including host submission gaps, not kernel-only")
        GPU.clear()


original_request = hooks.Req.init_next_round_input


@functools.wraps(original_request)
def request(req, *args, **kwargs):
    command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
    if command in ("start", "stop"):
        emit("control_boundary", rank=hooks.rank(), command=command)
    result = original_request(req, *args, **kwargs)
    if command == "stop":
        finish_gpu()
        flush()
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
        base.save()
        hooks.flush()
        flush()
        kill_process_tree(os.getpid(), include_parent=False)
