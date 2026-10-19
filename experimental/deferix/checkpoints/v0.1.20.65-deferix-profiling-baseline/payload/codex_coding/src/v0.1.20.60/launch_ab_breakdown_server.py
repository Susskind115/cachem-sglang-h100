"""Request-scoped NVTX attribution; no algorithm or cache-policy changes."""

from contextvars import ContextVar
import logging
import os
import sys
import time
import json

import torch
import torch.distributed as dist
import launch_ab_budget_server
from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager as Runtime
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import breakable_cuda_graph as breakable

ACTIVE = ContextVar("ab_trace_request", default=None)
CLOCK = ContextVar("ab_clock_request", default=None)
LOG = logging.getLogger("ab_breakdown")


def install():
    original_prepare = Runtime.prepare_natural_route
    original_finish = UnifiedRadixCache.cache_finished_req
    original_forward = ModelRunner.forward
    original_restore = Runtime.restore
    original_replay = breakable.BreakableCUDAGraph.replay

    def prepare(runtime, req, **kwargs):
        custom = req.sampling_params.custom_params or {}
        control = custom.get("ab_trace_control")
        if control:
            torch.cuda.synchronize()
            dist.barrier()
            if dist.get_rank() == 0:
                if control == "start":
                    torch.cuda.cudart().cudaProfilerStart()
                else:
                    torch.cuda.cudart().cudaProfilerStop()
            dist.barrier()
        traced = str(req.rid).startswith("qc_trace_")
        if traced and not hasattr(req, "_ab_nvtx_range"):
            req._ab_nvtx_range = torch.cuda.nvtx.range_start(f"REQUEST/{req.rid}")
        if traced:
            with torch.cuda.nvtx.range(f"PREPARE_ROUTE/{req.rid}"):
                return original_prepare(runtime, req, **kwargs)
        return original_prepare(runtime, req, **kwargs)

    def finish(cache, req, *args, **kwargs):
        try:
            return original_finish(cache, req, *args, **kwargs)
        finally:
            handle = getattr(req, "_ab_nvtx_range", None)
            if handle is not None:
                torch.cuda.nvtx.range_end(handle)
                del req._ab_nvtx_range

    def forward(runner, batch, *args, **kwargs):
        rids = getattr(batch, "rids", None) or []
        if len(rids)==1 and rids[0].startswith("qc_clock_"):
            data=dict(breaks=[],segments=[],restore=[])
            token=ACTIVE.set(rids[0])
            clock_token=CLOCK.set(data)
            wall,cpu=time.perf_counter_ns(),time.thread_time_ns()
            try:
                result=original_forward(runner,batch,*args,**kwargs)
            finally:
                data["forward_wall_ms"]=(time.perf_counter_ns()-wall)/1e6
                data["forward_thread_cpu_ms"]=(time.thread_time_ns()-cpu)/1e6
                CLOCK.reset(clock_token)
                ACTIVE.reset(token)
            data.update(raw=len(batch.input_ids),graph=bool(result.can_run_graph),
                        bucket=getattr(runner.prefill_cuda_graph_runner,"last_replay_num_tokens",0))
            LOG.info("AB_CLOCK_REPORT rid=%s values=%s",rids[0],json.dumps(data))
            return result
        traced = len(rids) == 1 and rids[0].startswith("qc_trace_")
        if not traced:
            return original_forward(runner, batch, *args, **kwargs)
        rid = rids[0]
        token = ACTIVE.set(rid)
        try:
            with torch.cuda.nvtx.range(f"FORWARD/{rid}"):
                result = original_forward(runner, batch, *args, **kwargs)
        finally:
            ACTIVE.reset(token)
        graph = bool(result.can_run_graph)
        bucket = getattr(runner.prefill_cuda_graph_runner, "last_replay_num_tokens", 0) if graph else 0
        LOG.info("AB_TRACE_META rid=%s raw=%d batch=%d graph=%s bucket=%d",rid,len(batch.input_ids),batch.batch_size,graph,bucket)
        return result

    def restore(runtime, batch):
        rid = ACTIVE.get()
        if rid is None:
            return original_restore(runtime,batch)
        clock=CLOCK.get()
        if clock is not None:
            wall,cpu=time.perf_counter_ns(),time.thread_time_ns()
            result=original_restore(runtime,batch)
            clock["restore"].append(dict(wall_ms=(time.perf_counter_ns()-wall)/1e6,
                                         thread_cpu_ms=(time.thread_time_ns()-cpu)/1e6))
            return result
        with torch.cuda.nvtx.range(f"RESTORE/{rid}"):
            return original_restore(runtime,batch)

    def replay(graph):
        rid = ACTIVE.get()
        if rid is None:
            return original_replay(graph)
        names = getattr(graph,"_ab_break_names",None)
        if names is None:
            names = []
            for fn in graph._break_fns:
                values = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
                inner = values.get("captured_inner")
                names.append(getattr(inner.cell_contents,"__qualname__","unknown") if inner else "unknown")
            graph._ab_break_names = names
        # This is the original replay loop with host-only NVTX annotations.
        stream = breakable.get_device_module().current_stream()
        token = breakable._current_stream_var.set(stream)
        try:
            clock=CLOCK.get()
            if clock is not None:
                for i,segment in enumerate(graph._segments):
                    wall,cpu=time.perf_counter_ns(),time.thread_time_ns()
                    segment.replay()
                    clock["segments"].append(dict(wall_ms=(time.perf_counter_ns()-wall)/1e6,
                                                 thread_cpu_ms=(time.thread_time_ns()-cpu)/1e6))
                    if i<len(graph._break_fns):
                        wall,cpu=time.perf_counter_ns(),time.thread_time_ns()
                        graph._break_fns[i]()
                        clock["breaks"].append(dict(name=names[i],wall_ms=(time.perf_counter_ns()-wall)/1e6,
                                                  thread_cpu_ms=(time.thread_time_ns()-cpu)/1e6))
                return
            for i, segment in enumerate(graph._segments):
                with torch.cuda.nvtx.range(f"GRAPH_SEGMENT/{i}"):
                    segment.replay()
                if i < len(graph._break_fns):
                    with torch.cuda.nvtx.range(f"EAGER_BREAK/{i}/{names[i]}"):
                        graph._break_fns[i]()
        finally:
            breakable._current_stream_var.reset(token)

    Runtime.prepare_natural_route = prepare
    UnifiedRadixCache.cache_finished_req = finish
    ModelRunner.forward = forward
    Runtime.restore = restore
    breakable.BreakableCUDAGraph.replay = replay


install()

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(),include_parent=False)
