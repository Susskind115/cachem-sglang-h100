"""Fixed-layout cost probe; production planner sources are not modified."""

import json
import logging
import os
from pathlib import Path
import sys
import time
from contextvars import ContextVar

import torch
import torch.distributed as dist
import launch_quality_comb_observed
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner,_OnlineFamily
from sglang.srt.mem_cache.convreplay_runtime_plan import ConvReplayPlanEnvelope,PLAN_SCHEMA_VERSION
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption,FactorCandidate
from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager as Runtime
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.gdn_convreplay_paged_restore import PagedConvReplayRestoreLibrary
from sglang.srt.mem_cache.convreplay_factor_transition import FactorPlanTransition

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(os.environ["DENSE_COST_OUTPUT"])
TRUNKS=json.loads((ROOT/"codex_coding/results/v0.1.20.60/quality_comb/sources.json").read_text())["families"]
LOG=logging.getLogger("dense_cost_probe")
PROFILE_RUNTIME=ContextVar("dense_profile_runtime",default=None)


def fingerprint(runtime):
    return dict(states=sorted((g,int(e),int(ref.slot_id),int(ref.generation))
        for (g,e),ref in runtime._state_replica_refs.items()),
        factor_pages=sorted({repr(p) for record in runtime._factors.values() for p in record.ref.pages}))


def snapshot(runtime,name):
    if dist.get_rank()!=0:
        return
    value=dict(fingerprint=fingerprint(runtime),factors=[dict(group=g,stop=stop,
        source=record.ref.source.token_length,phase=record.phase,pages=len(record.ref.pages))
        for (g,stop),record in runtime._factors.items()],
        registered_states=len(runtime._tree_registered_state_routes),
        registered_factors=len(runtime._tree_registered_factor_routes))
    (OUT/f"{name}.json").write_text(json.dumps(value,indent=2)+"\n")


def fixed_observe(planner,tokens,*,evidence=None,native_depth=None,runtimes=None):
    group=next((f"dense-{i}" for i,f in enumerate(TRUNKS) if tokens[:256]==f["trunk_tokens"][:256]),None)
    if group is None:
        raise ValueError("Only declared producer prefixes may enter the fixed-layout fixture")
    if not getattr(planner,"_dense_initialized",False):
        planner.families={}
        for i,record in enumerate(TRUNKS):
            trunk=record["trunk_tokens"]
            g=f"dense-{i}"
            planner.families[g]=_OnlineFamily(g,planner._join_key(trunk),list(trunk),
                planning_prefix=list(trunk),observed_endpoint=1024,request_count=1,
                endpoint_suffix_counts={(1008,16):1})
        planner._dense_initialized=True
    planner.last_event=dict(family_id=group,source=896,observed_endpoint=1024,
                           producer_group=group,producer_source=896)
    if getattr(planner,"_dense_published",False):
        return None
    lane=planner._dense_lane
    plans=[]
    for family in planner.families.values():
        factors=() if lane in ("state","anchor") else (FactorCandidate(896,1008,7,(1008,)),)
        option=LayoutOption((896,960) if lane=="state" else (896,),factors,
                            2 if lane=="state" else 1 if lane=="anchor" else 1.875,-1,1,1,0,0,0)
        plans.append(planner._build_unified_plan(family,option))
    planner.generation+=1
    planner._dense_published=True
    envelope=ConvReplayPlanEnvelope(PLAN_SCHEMA_VERSION,planner.generation,tuple(plans))
    envelope.validate()
    LOG.info("DENSE_FIXED_PLAN lane=%s generation=%d groups=%d",lane,planner.generation,len(plans))
    return envelope


def install():
    original_prepare=Runtime.prepare_natural_route
    original_reset=Runtime.reset_runtime_state
    original_finish=UnifiedRadixCache.cache_finished_req
    original_match=UnifiedRadixCache.match_prefix
    original_restore=Runtime.restore
    original_factor=Runtime._restore_factor_state
    original_forward=ModelRunner.forward
    original_capture=Runtime.prepare_state_only_batch
    original_paged_library=Runtime._paged_restore_library
    original_paged_restore=PagedConvReplayRestoreLibrary.restore
    original_release=Runtime.release_route_lease
    original_settle_released=FactorPlanTransition.settle_released

    def settle_released(transition):
        if getattr(transition,"_dense_full_settlement",False):
            return transition.settle()
        return original_settle_released(transition)

    def paged_library(runtime,pool):
        if getattr(runtime._online_planner,"_dense_lane",None)=="factor_legacy":
            return None
        return original_paged_library(runtime,pool)

    def paged_restore(library,source,ref):
        library._dense_calls=getattr(library,"_dense_calls",0)+1
        runtime=PROFILE_RUNTIME.get()
        started=time.perf_counter()
        result=original_paged_restore(library,source,ref)
        if runtime is not None:
            runtime._dense_breakdown["paged_library_ms"]+=1000*(time.perf_counter()-started)
        return result

    def release(runtime,rid):
        active=PROFILE_RUNTIME.get()
        started=time.perf_counter()
        result=original_release(runtime,rid)
        if active is runtime:
            runtime._dense_breakdown["release_lease_ms"]+=1000*(time.perf_counter()-started)
        return result

    def prepare(runtime,req,**kwargs):
        custom=req.sampling_params.custom_params or {}
        if custom.get("dense_lane"):
            runtime._online_planner._dense_lane=custom["dense_lane"]
        transition=getattr(runtime,"_factor_transition",None)
        if transition is not None:
            transition._dense_full_settlement=getattr(runtime._online_planner,"_dense_lane",None)=="factor_settle_legacy"
        if custom.get("dense_snapshot"):
            snapshot(runtime,custom["dense_snapshot"])
        return original_prepare(runtime,req,**kwargs)

    def reset(runtime):
        value=original_reset(runtime)
        runtime._online_planner._dense_published=False
        return value

    def capture(runtime,requests):
        value=original_capture(runtime,requests)
        for req in requests:
            custom=req.sampling_params.custom_params or {}
            if custom.get("dense_producer"):
                custom["convreplay_kv_keep_end"]=1024
        return value

    def finish(cache,req,is_insert=True,**kwargs):
        custom=req.sampling_params.custom_params or {}
        probe=custom.get("dense_probe",False)
        return original_finish(cache,req,is_insert=False if probe else is_insert,**kwargs)

    def match(cache,params):
        result=original_match(cache,params)
        req=params.req
        if req is not None and (req.sampling_params.custom_params or {}).get("dense_probe"):
            LOG.info("DENSE_MATCH rid=%s full=%d recurrent=%d",req.rid,
                     result.full_kv_hit_length,len(result.device_indices))
        return result

    def restore(runtime,batch):
        rids=getattr(batch,"rids",None) or []
        runtime._dense_rids=rids
        runtime._dense_factor_calls=0
        library=getattr(runtime,"_paged_restore_graph_library",None)
        before=getattr(library,"_dense_calls",0)
        profile=any(rid.startswith("qc_profile_") for rid in rids)
        attribution=profile and os.environ.get("DENSE_ATTRIBUTION")=="1"
        runtime._dense_breakdown=dict(paged_library_ms=0,factor_body_ms=0,release_lease_ms=0)
        token=PROFILE_RUNTIME.set(runtime if attribution else None)
        started=time.perf_counter()
        if profile:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
        try:
            result=original_restore(runtime,batch)
        finally:
            PROFILE_RUNTIME.reset(token)
        if profile:
            b.record()
            batch._dense_restore_events=(a,b)
        if any(rid.startswith("qc_") for rid in rids):
            LOG.info("DENSE_RESTORE rids=%s factor_calls=%d enqueue_ms=%.6f paged_calls=%d",rids,
                     runtime._dense_factor_calls,(time.perf_counter()-started)*1000,
                     getattr(getattr(runtime,"_paged_restore_graph_library",None),"_dense_calls",0)-before)
        if attribution:
            LOG.info("DENSE_BREAKDOWN rids=%s values=%s",rids,json.dumps(runtime._dense_breakdown))
        return result

    def factor(runtime,group,endpoint,*,materialize):
        runtime._dense_factor_calls=getattr(runtime,"_dense_factor_calls",0)+1
        started=time.perf_counter()
        result=original_factor(runtime,group,endpoint,materialize=materialize)
        if PROFILE_RUNTIME.get() is runtime:
            runtime._dense_breakdown["factor_body_ms"]+=1000*(time.perf_counter()-started)
        return result

    def forward(runner,forward_batch,*args,**kwargs):
        batch=forward_batch
        rids=getattr(batch,"rids",None) or []
        profile=any(rid.startswith("qc_profile_") for rid in rids)
        if profile:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            started=time.perf_counter()
        value=original_forward(runner,batch,*args,**kwargs)
        if profile:
            b.record()
            b.synchronize()
            events=getattr(batch,"_dense_restore_events",None)
            restore_ms=events[0].elapsed_time(events[1]) if events else 0.0
            total=a.elapsed_time(b)
            graph=bool(value.can_run_graph)
            bucket=getattr(runner.prefill_cuda_graph_runner,"last_replay_num_tokens",0) if graph else 0
            LOG.info("DENSE_GPU rids=%s total_ms=%.6f restore_ms=%.6f remainder_ms=%.6f cpu_ms=%.6f batch=%d raw=%d graph=%s bucket=%d",
                rids,total,restore_ms,total-restore_ms,(time.perf_counter()-started)*1000,
                batch.batch_size,len(batch.input_ids),graph,bucket)
        return value

    ConvReplayOnlinePlanner.observe=fixed_observe
    Runtime.prepare_natural_route=prepare
    Runtime.reset_runtime_state=reset
    Runtime.prepare_state_only_batch=capture
    Runtime._paged_restore_library=paged_library
    Runtime.release_route_lease=release
    FactorPlanTransition.settle_released=settle_released
    PagedConvReplayRestoreLibrary.restore=paged_restore
    Runtime.restore=restore
    Runtime._restore_factor_state=factor
    UnifiedRadixCache.cache_finished_req=finish
    UnifiedRadixCache.match_prefix=match
    ModelRunner.forward=forward


install()

if __name__=="__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(),include_parent=False)
