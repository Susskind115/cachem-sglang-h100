"""External lifecycle timing hooks; preserve production planning and routing."""

from contextvars import ContextVar
import functools
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager as Runtime
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache import convreplay_online_planner as planner_module
from sglang.srt.mem_cache.convreplay_unified_value import UnifiedValuePlanner
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition
from sglang.srt.mem_cache.convreplay_factor_transition import FactorPlanTransition
from sglang.srt.mem_cache.convreplay_demand_profile import GroupDemandProfile
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.gdn_prefill_graph import GDNPrefillGraphMetadata
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor import gdn_prefill_graph as gdn_graph_module

OUT = Path(os.environ["LIFECYCLE_OUTPUT"])
MEASURE = os.environ.get("LIFECYCLE_INSTRUMENT") == "1"
NSYS = os.environ.get("LIFECYCLE_NSYS", "1") == "1"
CONTINUOUS = os.environ.get("LIFECYCLE_TRACE_CONTINUOUS", "0") == "1"
TOTAL = int(os.environ.get("LIFECYCLE_REQUESTS", "800"))
STACK = ContextVar("life_stack", default=())
ROWS = []
ENABLED = False
TRACING = False
WINDOW = 32
COMPLETED = 0
RUNTIME = None
SERIAL = 0


def rank():
    return dist.get_rank() if dist.is_initialized() else -1


def flush():
    if ROWS:
        with (OUT / f"events_rank{rank()}.jsonl").open("a") as stream:
            stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in ROWS)
        ROWS.clear()


def emit(row):
    ROWS.append(row)


def rids_of(obj):
    if hasattr(obj, "rid"):
        return [str(obj.rid)]
    values = getattr(obj, "rids", None)
    if values is not None:
        return list(values)
    reqs = getattr(obj, "reqs", None)
    return [str(req.rid) for req in reqs] if reqs is not None else []


def snapshot(runtime):
    planner = runtime._online_planner
    return dict(
        families=len(planner.families), refreshes=planner.refresh_count,
        deferred=planner.deferred_count, generation=planner.generation,
        async_stats=dict(planner.async_stats),
        states=len(runtime._states), factor_records=len(runtime._factors),
        factor_pages=runtime.shared_factor_pool.page_capacity-runtime.shared_factor_pool.available_pages,
        restores=runtime.restore_count, restored_requests=runtime.restored_requests,
        captures=runtime.capture_count,
        state_lifecycle=runtime._state_transition.counts if runtime._state_transition else {},
        factor_lifecycle=runtime._factor_transition.counts if runtime._factor_transition else {},
    )


def annotate(owner, method, name, selector=None, detail=None):
    original = getattr(owner, method)

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        if not (ENABLED and MEASURE):
            return original(*args, **kwargs)
        global SERIAL
        parent = STACK.get()
        rids = selector(args, kwargs) if selector else (parent[-1]["rids"] if parent else [])
        if selector and not rids and not parent:
            return original(*args, **kwargs)
        SERIAL += 1
        frame = dict(id=SERIAL, name=name, rids=rids, parent=parent[-1]["id"] if parent else None,
                     child_cpu_ns=0, child_wall_ns=0)
        token = STACK.set((*parent, frame))
        tracing = TRACING
        if tracing:
            torch.cuda.nvtx.range_push(f"LIFE/{name}/{SERIAL}")
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        result = None
        try:
            result = original(*args, **kwargs)
            return result
        finally:
            cpu_end, end = time.thread_time_ns(), time.perf_counter_ns()
            if tracing:
                torch.cuda.nvtx.range_pop()
            STACK.reset(token)
            elapsed_cpu, elapsed_wall = cpu_end-cpu, end-wall
            if parent:
                parent[-1]["child_cpu_ns"] += elapsed_cpu
                parent[-1]["child_wall_ns"] += elapsed_wall
            row = dict(kind="span", id=frame["id"], parent=frame["parent"], name=name, rids=rids,
                       start_ns=wall, end_ns=end, cpu_ms=elapsed_cpu/1e6,
                       self_cpu_ms=max(0,elapsed_cpu-frame["child_cpu_ns"])/1e6,
                       self_wall_ms=max(0,elapsed_wall-frame["child_wall_ns"])/1e6)
            if detail:
                row["detail"] = detail(args, kwargs, result)
            emit(row)

    setattr(owner, method, wrapped)


def batch_detail(args, kwargs, result):
    batch = args[1]
    return dict(batch=len(rids_of(batch)), raw_tokens=int(batch.input_ids.numel()),
                graph=bool(result.can_run_graph),
                bucket=getattr(args[0].prefill_cuda_graph_runner,"last_replay_num_tokens",0),
                state_intents=getattr(batch,"convreplay_state_capture_queue_used",0),
                factor_capture=getattr(batch,"convreplay_capture_source",None),
                endpoints=getattr(batch,"convreplay_restore_endpoints",None))


def observe_detail(args, kwargs, result):
    planner=args[0]
    return dict(refreshes=planner.refresh_count, deferred=planner.deferred_count,
                generation=planner.generation, families=len(planner.families),
                plans=None if result is None else [dict(group=p.group_id,states=p.selected_lattice_states,
                    factors=[(f.source,f.stop) for f in p.factors]) for p in result.plans])


annotate(Req,"init_next_round_input","request_prepare",lambda a,k:rids_of(a[0]))
annotate(UnifiedRadixCache,"match_prefix","tree_match")
annotate(Runtime,"prepare_natural_route","route_prepare",lambda a,k:rids_of(a[1]))
annotate(Runtime,"_observe_online_request","observe_and_apply")
annotate(Runtime,"planner_inventory","inventory")
annotate(Runtime,"poll_async_plan","async_poll")
annotate(ConvReplayOnlinePlanner,"observe","observer_planner",detail=observe_detail)
annotate(ConvReplayOnlinePlanner,"_tree_observation_family","family_observation")
annotate(GroupDemandProfile,"observe","histogram_update")
annotate(UnifiedValuePlanner,"build_family_options","family_options")
annotate(UnifiedValuePlanner,"_state_skeletons","state_skeleton")
annotate(UnifiedValuePlanner,"_prepare_factor_geometry","factor_geometry")
annotate(planner_module,"allocate_options_exact","global_dp")
annotate(ConvReplayOnlinePlanner,"_build_unified_plan","build_runtime_plan")
for cls, prefix in ((StatePlanTransition,"state"),(FactorPlanTransition,"factor")):
    for method in ("update","settle","publish","retire"):
        annotate(cls,method,f"{prefix}_{method}")
annotate(StatePlanTransition,"reserve","state_reserve")
annotate(StatePlanTransition,"_record","state_event",detail=lambda a,k,r:dict(
    action=a[1],route=a[2].route,owner=a[2].owner,phase=a[2].phase))
annotate(FactorPlanTransition,"record","factor_event",detail=lambda a,k,r:dict(
    action=a[1],route=a[2],phase=a[3].phase))
annotate(FactorPlanTransition,"settle_released","factor_settle_released")
for method, name in (
    ("prepare_state_only_batch","install_admission"), ("begin_capture","capture_prepare"),
    ("restore","restore"), ("_restore_factor_state","factor_restore"),
    ("capture_restored_prefix_states","capture_restored"), ("capture","capture_publish"),
    ("_finish_graph_install","factor_scatter_publish"),
    ("_publish_flattened_state_captures","state_copy_publish"),
    ("register_tree_spans_for_request","tree_bind"), ("finish_state_installs","finish_installs"),
    ("release_route_lease","release_lease"),
):
    # Keep historical State/Runtime spans inside the explicit Factor dispatch.
    state_method = {
        "prepare_state_only_batch": "_prepare_state_capture_batch",
        "restore": "_restore_runtime_batch",
        "register_tree_spans_for_request": "_register_runtime_tree_spans",
        "finish_state_installs": "_finish_runtime_state_installs",
        "release_route_lease": "_release_runtime_lease",
    }.get(method, method)
    annotate(Runtime, state_method if hasattr(Runtime, state_method) else method, name)
annotate(ModelRunner,"forward","forward",lambda a,k:rids_of(a[1]),batch_detail)
annotate(GDNPrefillGraphMetadata,"fill","gdn_metadata")
annotate(FlashInferAttnBackend,"init_forward_metadata_out_graph","fa_metadata")
annotate(LogitsProcessor,"_get_logits","lm_head_host")
annotate(Scheduler,"handle_generate_request","scheduler_receive",lambda a,k:rids_of(a[1]))
annotate(Scheduler,"get_next_batch_to_run","scheduler_admit",
         lambda a,k:[str(req.rid) for req in a[0].waiting_queue])
annotate(Scheduler,"run_batch","scheduler_run",lambda a,k:rids_of(a[1]))
annotate(Scheduler,"process_batch_result","result_process",lambda a,k:rids_of(a[1]))
annotate(UnifiedRadixCache,"cache_finished_req","cache_finish",lambda a,k:rids_of(a[1]))


original_init = Runtime.__init__
def runtime_init(runtime,*args,**kwargs):
    global RUNTIME
    original_init(runtime,*args,**kwargs)
    if os.environ.get("FULL_FACTOR_SKIP_LEGACY_INSTALL")=="1" and (
        runtime._online_planner is None or runtime._online_planner.enable_factors
        or getattr(runtime.model_runner.server_args,"convreplay_online_cache_budget",None) is None
    ):
        raise ValueError("Skipping legacy Factor slots requires bounded State-only online planning")
    RUNTIME=runtime
Runtime.__init__=runtime_init

if os.environ.get("FULL_FACTOR_SKIP_LEGACY_INSTALL")=="1":
    original_gdn_graph=gdn_graph_module.gdn_prefill_graph_forward
    def state_only_gdn_graph(*args,**kwargs):
        # Apply the same static graph optimization to the physical-State control.
        return original_gdn_graph(*args,**dict(kwargs,install_states=()))
    gdn_graph_module.gdn_prefill_graph_forward=state_only_gdn_graph

original_prepare=Req.init_next_round_input
def prepare(req,*args,**kwargs):
    global ENABLED,TRACING
    custom=req.sampling_params.custom_params or {}
    command=custom.get("lifecycle_control")
    if command=="start":
        if MEASURE and NSYS and CONTINUOUS:
            torch.cuda.synchronize()
            if rank()==0:
                torch.cuda.cudart().cudaProfilerStart()
            TRACING=True
        ENABLED=True
        emit(dict(kind="start",time_ns=time.perf_counter_ns(),snapshot=snapshot(RUNTIME)))
    elif command=="stop":
        if TRACING:
            torch.cuda.synchronize()
            if rank()==0:
                torch.cuda.cudart().cudaProfilerStop()
            TRACING=False
        emit(dict(kind="stop",time_ns=time.perf_counter_ns(),snapshot=snapshot(RUNTIME)))
        ENABLED=False
        flush()
    elif MEASURE and NSYS and not CONTINUOUS and str(req.rid).startswith("life_"):
        index=int(str(req.rid).rsplit("_",1)[1])
        if index in (0,TOTAL-WINDOW) and not TRACING:
            if rank()==0:
                torch.cuda.cudart().cudaProfilerStart()
            TRACING=True
            emit(dict(kind="trace_start",time_ns=time.perf_counter_ns(),index=index))
    return original_prepare(req,*args,**kwargs)
Req.init_next_round_input=prepare

original_finish=UnifiedRadixCache.cache_finished_req
def finish(cache,req,*args,**kwargs):
    global COMPLETED,TRACING
    result=original_finish(cache,req,*args,**kwargs)
    if ENABLED and str(req.rid).startswith("life_"):
        COMPLETED+=1
        if MEASURE and not CONTINUOUS and COMPLETED==WINDOW and TRACING:
            torch.cuda.synchronize()
            if rank()==0:
                torch.cuda.cudart().cudaProfilerStop()
            TRACING=False
            emit(dict(kind="trace_stop",time_ns=time.perf_counter_ns(),completed=COMPLETED))
        if COMPLETED%64==0:
            emit(dict(kind="inventory",time_ns=time.perf_counter_ns(),completed=COMPLETED,snapshot=snapshot(RUNTIME)))
            flush()
    return result
UnifiedRadixCache.cache_finished_req=finish


if __name__=="__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        flush()
        kill_process_tree(os.getpid(),include_parent=False)
