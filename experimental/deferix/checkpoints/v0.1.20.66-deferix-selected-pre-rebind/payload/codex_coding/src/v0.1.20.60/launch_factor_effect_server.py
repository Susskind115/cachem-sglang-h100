"""Controlled routing ablation on a naturally installed, frozen Factor inventory."""

from contextvars import ContextVar
import json
import logging
import os
from pathlib import Path
import sys
import time

import torch.distributed as dist
import launch_quality_comb_observed
from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager as Runtime
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

DISABLE_FACTOR=ContextVar('probe_disable_factor',default=False)
OUT=Path(os.environ['FACTOR_PROBE_OUTPUT'])
LOGGER=logging.getLogger('factor_effect_probe')


def fingerprint(runtime):
    return dict(
        states=sorted((str(g),int(e),int(ref.generation),int(ref.slot_id))
                      for (g,e),ref in runtime._state_replica_refs.items()),
        factor_pages=sorted({repr(page) for record in runtime._factors.values() for page in record.ref.pages}),
        observations=sum(f.request_count for f in runtime._online_planner.families.values()),
        refreshes=runtime._online_planner.refresh_count,
    )


def snapshot(runtime, name):
    if dist.get_rank()!=0:
        return
    rows=[]
    for (group,stop),record in runtime._factors.items():
        if record.phase!='ready' or record.prefix_tokens is None:
            continue
        if (group,stop,record.ref.pages[0].generation) not in runtime._tree_registered_factor_routes:
            continue
        rows.append(dict(group=group,source=record.ref.source.token_length,stop=stop,
            prefix_tokens=list(record.prefix_tokens[:stop]),
            pages=len(record.ref.pages)))
    value=dict(fingerprint=fingerprint(runtime),factors=rows)
    (OUT/f'{name}.json').write_text(json.dumps(value,indent=2)+'\n')


def install():
    match_original=UnifiedRadixCache.match_prefix
    finish_original=UnifiedRadixCache.cache_finished_req
    has_original=Runtime.has_logical_span
    restore_original=Runtime._restore_factor_state
    register_original=Runtime.register_tree_spans_for_request
    prepare_original=Runtime.prepare_natural_route
    capture_original=Runtime.prepare_state_only_batch

    def register(runtime,tree,req,tokens):
        result=register_original(runtime,tree,req,tokens)
        if not getattr(runtime,'_effect_inventory_frozen',False) and any(
            record.phase=='ready' and (group,stop,record.ref.pages[0].generation)
            in runtime._tree_registered_factor_routes
            for (group,stop),record in runtime._factors.items()
        ):
            runtime._effect_inventory_frozen=True
            LOGGER.info('FACTOR_EFFECT_FREEZE generation=%d observed=%d',
                runtime._online_planner.generation,
                sum(f.request_count for f in runtime._online_planner.families.values()))
        return result

    def disable_observation(req):
        custom=req.sampling_params.custom_params
        if not isinstance(custom,dict):
            custom={}
            req.sampling_params.custom_params=custom
        custom['convreplay_disable_online_observation']=True

    def prepare(runtime,req,**kwargs):
        if getattr(runtime,'_effect_inventory_frozen',False):
            disable_observation(req)
        return prepare_original(runtime,req,**kwargs)

    def capture(runtime,requests):
        if getattr(runtime,'_effect_inventory_frozen',False):
            for req in requests:
                disable_observation(req)
        return capture_original(runtime,requests)

    def has_factor(runtime,binding,endpoint):
        return False if DISABLE_FACTOR.get() else has_original(runtime,binding,endpoint)

    def match(cache,params):
        req=params.req
        custom=getattr(getattr(req,'sampling_params',None),'custom_params',None) or {}
        probe=custom.get('factor_effect_probe',False)
        runtime=getattr(cache.req_to_token_pool,'_convreplay_runtime_manager',None)
        if probe and runtime is not None:
            runtime._effect_probe_rid=req.rid
            if custom.get('factor_effect_snapshot'):
                snapshot(runtime,custom['factor_effect_snapshot'])
            runtime._effect_probe_before=fingerprint(runtime)
        token=DISABLE_FACTOR.set(probe and custom.get('factor_effect_route')=='state')
        try:
            result=match_original(cache,params)
        finally:
            DISABLE_FACTOR.reset(token)
        if probe:
            LOGGER.info('FACTOR_EFFECT_MATCH rid=%s lane=%s x=%d c=%d',req.rid,
                custom.get('factor_effect_route','control'),result.full_kv_hit_length,len(result.device_indices))
        return result

    def finish(cache,req,is_insert=True,**kwargs):
        custom=getattr(req.sampling_params,'custom_params',None) or {}
        probe=custom.get('factor_effect_probe',False)
        result=finish_original(cache,req,is_insert=False if probe else is_insert,**kwargs)
        if probe:
            runtime=cache.req_to_token_pool._convreplay_runtime_manager
            assert fingerprint(runtime)==runtime._effect_probe_before, 'Probe changed physical inventory or demand'
            LOGGER.info('FACTOR_EFFECT_INVENTORY_UNCHANGED rid=%s',req.rid)
            runtime._effect_probe_rid=None
        return result

    def restore(runtime,group,endpoint,*,materialize):
        begin=time.perf_counter()
        result=restore_original(runtime,group,endpoint,materialize=materialize)
        rid=getattr(runtime,'_effect_probe_rid',None)
        if rid:
            LOGGER.info('FACTOR_EFFECT_RESTORE rid=%s endpoint=%d materialize=%s cpu_enqueue_ms=%.6f',
                        rid,endpoint,materialize,(time.perf_counter()-begin)*1000)
        return result

    Runtime.has_logical_span=has_factor
    Runtime._restore_factor_state=restore
    Runtime.register_tree_spans_for_request=register
    Runtime.prepare_natural_route=prepare
    Runtime.prepare_state_only_batch=capture
    UnifiedRadixCache.match_prefix=match
    UnifiedRadixCache.cache_finished_req=finish


install()

if __name__=='__main__':
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(),include_parent=False)
