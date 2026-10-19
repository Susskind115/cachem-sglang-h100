"""Three bounded CUDA capture windows plus full-run host attribution."""

import functools
import os
import sys
import time

import torch
import launch_quality_full_baseline as base
from sglang.srt.distributed.parallel_state import get_tp_group

hooks = base.hooks
hooks.NSYS = False
hooks.CONTINUOUS = True
WINDOWS = (("cold", 0, 32), ("middle", 384, 416), ("late", 960, 992))
ACTIVE = None
HOST_ONLY = os.environ.get("QUALITY_PROFILE_HOST_ONLY") == "1"


def cpu_barrier():
    hooks.dist.barrier(group=get_tp_group().cpu_group)


def finish_window():
    global ACTIVE
    if ACTIVE is None:
        return
    torch.cuda.synchronize()
    cpu_barrier()
    hooks.emit(dict(kind="profile_window_stop", phase=ACTIVE, time_ns=time.perf_counter_ns()))
    torch.cuda.nvtx.range_pop()
    cpu_barrier()
    if hooks.rank() == 0:
        torch.cuda.cudart().cudaProfilerStop()
    cpu_barrier()
    hooks.TRACING = False
    ACTIVE = None


original_run = hooks.Scheduler.run_batch


@functools.wraps(original_run)
def run_batch(scheduler, batch, *args, **kwargs):
    global ACTIVE
    if HOST_ONLY:
        return original_run(scheduler, batch, *args, **kwargs)
    rids = hooks.rids_of(batch)
    indices = [int(r.rsplit("_", 1)[1]) for r in rids if r.startswith("life_")]
    phase = next((name for name, lo, hi in WINDOWS if any(lo <= i < hi for i in indices)), None)
    if phase != ACTIVE:
        finish_window()
        if phase is not None:
            torch.cuda.synchronize()
            cpu_barrier()
            if hooks.rank() == 0:
                torch.cuda.cudart().cudaProfilerStart()
            cpu_barrier()
            torch.cuda.nvtx.range_push("QUALITY_PROFILE/" + phase)
            hooks.TRACING = True
            ACTIVE = phase
            hooks.emit(dict(kind="profile_window_start", phase=phase,
                            time_ns=time.perf_counter_ns(), rids=rids))
            cpu_barrier()
    if phase is not None:
        hooks.emit(dict(kind="profile_batch", phase=phase, rids=rids,
                        time_ns=time.perf_counter_ns()))
    return original_run(scheduler, batch, *args, **kwargs)


hooks.Scheduler.run_batch = run_batch

if base.accounting.full is not None:
    cls = base.accounting.full.FullFactorCache
    for method, label in (("prepare", "full_factor_prepare"), ("restore", "full_factor_restore"),
                          ("recover", "full_factor_recover"), ("publish", "full_factor_publish"),
                          ("invalidate", "full_factor_retire"), ("_promote", "full_factor_promote")):
        hooks.annotate(cls, method, label)


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
