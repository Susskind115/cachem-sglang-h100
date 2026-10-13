"""One real post-restore batch, repeated with identical mutable GPU state.

Each target uses a fresh server. The diagnostic pause invalidates that run's
online latency; only the paired execute() measurements are performance data.
"""

import copy
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist

from batch_bucket_contract import MODES, ORDERS, REPEATS, WARMUPS

CASES = {"b1_5981": (1,5981), "b2_5038": (2,5038), "b4_7821": (4,7821),
         "b1_8192": (1,8192), "b2_8192": (2,8192)}
ACTIVE = False
EAGER_CAPTURE_CALLS = 0
CAPTURE_STATS = []


def clone_value(value):
    if isinstance(value,torch.Tensor):
        return value.detach().clone()
    if isinstance(value,list):
        return [clone_value(v) for v in value]
    if isinstance(value,tuple):
        return tuple(clone_value(v) for v in value)
    if isinstance(value,dict):
        return {k:clone_value(v) for k,v in value.items()}
    return value


def clone_batch(batch):
    result=copy.copy(batch)
    for name,value in vars(batch).items():
        setattr(result,name,clone_value(value))
    result.forward_metadata_ready=False
    result.forward_metadata_planned_bs=None
    result.forward_metadata_planned_num_tokens=None
    result.gdn_prefill_graph_metadata=None
    return result


class CacheSnapshot:
    def __init__(self,runner,store):
        cache=runner.req_to_token_pool.mamba_pool.mamba_cache
        kv=runner.token_to_kv_pool.full_kv_pool
        assert not kv.is_quantized_kv_cache and not kv.use_hnd
        tensors=[("temporal",cache.temporal), *[(f"conv{i}",v) for i,v in enumerate(cache.conv)],
                 *[(f"key{i}",v) for i,v in enumerate(kv.k_buffer)],
                 *[(f"value{i}",v) for i,v in enumerate(kv.v_buffer)],
                 ("factor_raw",store.raw),("factor_g",store.g),("factor_beta",store.beta),
                 ("factor_slots",store.slots),("factor_gate_slots",store.gate_slots),
                 ("req_to_token",runner.req_to_token_pool.req_to_token)]
        mapping=getattr(runner.req_to_token_pool,"req_index_to_mamba_index_mapping",None)
        if mapping is not None:
            tensors.append(("req_to_mamba",mapping))
        # Preserve views at their original addresses. These explicit tensors
        # cover live State, capture destinations, all Full KV (including slot0),
        # Factor payloads and the addressing metadata consumed by either path.
        self.items=[(name,value,value.detach().clone()) for name,value in tensors]
        self.bytes=sum(saved.numel()*saved.element_size() for _,_,saved in self.items)

    def restore(self):
        for _,value,saved in self.items:
            value.copy_(saved)

    def equal(self,names=None):
        return all(torch.equal(value.view(torch.uint8),saved.view(torch.uint8))
                   for name,value,saved in self.items if names is None or name in names)


def errors(actual,expected):
    assert actual.shape==expected.shape
    if actual.numel()==0:
        return dict(finite=True,max_abs=0.0,mean_abs=0.0,relative_l2=0.0,empty=True)
    a,b=actual.float(),expected.float()
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return dict(finite=False,max_abs=None,mean_abs=None,relative_l2=None)
    difference=a-b
    return dict(finite=True,max_abs=float(difference.abs().max()),mean_abs=float(difference.abs().mean()),
                relative_l2=float(torch.linalg.vector_norm(difference)/torch.linalg.vector_norm(b).clamp_min(1e-12)))


def factor_layer_errors(actual,expected):
    """Untimed GDN-input checkpoints, not proof of the first divergent operator."""
    layers=[]
    first=None
    for index in range(actual["factor_raw"].shape[1]):
        metrics={key:errors(actual[key][:,index],expected[key][:,index])
                 for key in ("factor_raw","factor_g","factor_beta")}
        exact=all(torch.equal(actual[key][:,index],expected[key][:,index]) for key in metrics)
        layers.append(dict(layer_index=index,exact_equal=exact,errors=metrics))
        if not exact and first is None:
            first=index
    return dict(first_different_gdn_layer=first,layers=layers,
        scope="Captured pre-convolution raw input and transformed gates; exact differences are diagnostic, not a tolerance verdict.")


def output_views(runner,store,batch,logits):
    cache=runner.req_to_token_pool.mamba_pool.mamba_cache
    req_pool=runner.req_to_token_pool
    indices=[req_pool.translate_mamba_indices(req_pool.get_mamba_indices(batch.req_pool_indices)).reshape(-1)]
    if batch.mamba_track_mask is not None and batch.mamba_track_indices is not None:
        indices.append(req_pool.translate_mamba_indices(batch.mamba_track_indices[batch.mamba_track_mask]).reshape(-1))
    valid=batch.convreplay_state_capture_queue_valid
    if valid is not None:
        indices.append(req_pool.translate_mamba_indices(batch.convreplay_state_capture_queue_dst_slot[valid]).reshape(-1))
    slots=torch.unique(torch.cat(indices).long())
    assert bool((slots>=0).all()) and bool((slots<cache.temporal.shape[1]).all())
    raw=torch.unique(store.slots[store.slots>=0])
    gates=torch.unique(store.gate_slots[store.gate_slots>=0])
    return dict(logits=logits.detach().clone(),temporal=cache.temporal.index_select(1,slots),
        conv=cache.conv[0].index_select(1,slots),
        factor_raw=store.raw[raw//16,:,:,raw%16].clone(),
        factor_g=store.g[gates//16,:,:,gates%16].clone(),
        factor_beta=store.beta[gates//16,:,:,gates%16].clone())


def kernel_trace_summary(path):
    payload=json.loads(path.read_text())
    events=[e for e in payload["traceEvents"] if e.get("cat")=="kernel" and e.get("ph")=="X"]
    spans=sorted((e["ts"],e["ts"]+e["dur"]) for e in events)
    merged=[]
    for begin,end in spans:
        if merged and begin<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],end)
        else:
            merged.append([begin,end])
    return dict(kernels=len(events),summed_kernel_ms=sum(e["dur"] for e in events)/1000,
        kernel_busy_union_ms=sum(b-a for a,b in merged)/1000,
        first_to_last_kernel_ms=(max(b for _,b in spans)-spans[0][0])/1000 if spans else None,
        activity_available=bool(spans),
        caveat="Separate instrumented iteration; kernel sum may overlap and includes communication kernels. Not the repeated timing sample.")


def benchmark(graph,batch,base,case,output,original_can):
    global ACTIVE,EAGER_CAPTURE_CALLS
    from sglang.srt.distributed.parallel_state import get_tp_group
    runner,store=graph.model_runner,base.full.STORE
    rank=dist.get_rank()
    cpu_group=get_tp_group().cpu_group
    assert runner.server_args.disable_overlap_schedule
    assert not runner.server_args.enable_eplb
    assert batch.mamba_logical_cursors is None and batch.mamba_factor_continuation_tokens is None
    assert batch.convreplay_capture_session is None
    assert not any(s is not None and s.prepared for s in runner.attn_backend.linear_attn_backend.convreplay_install_graph_states)
    torch.cuda.synchronize()
    frozen=clone_batch(batch)
    snapshot=CacheSnapshot(runner,store)
    torch.cuda.synchronize()
    assert snapshot.equal()
    graph_stats=copy.deepcopy(graph.gdn_graph_stats)
    head_stats=copy.deepcopy(base.full.HEAD_STATS)
    original_buckets=list(graph.capture_num_tokens)
    attrs={name:getattr(graph,name) for name in ("raw_num_tokens","raw_bs","last_replay_num_tokens") if hasattr(graph,name)}
    cache_stats=copy.deepcopy(store.stats)
    report=dict(case=case,rank=rank,batch=int(batch.batch_size),tokens=int(batch.input_ids.numel()),
        rids=list(batch.rids),lengths=list(batch.extend_seq_lens_cpu),prefixes=list(batch.extend_prefix_lens_cpu),
        input_sha256=hashlib.sha256(batch.input_ids.cpu().numpy().tobytes()).hexdigest(),
        snapshot_bytes=snapshot.bytes,snapshot_tensors=[dict(name=n,shape=list(t.shape),dtype=str(t.dtype)) for n,t,_ in snapshot.items],
        rows=[],correctness={},warmups_per_mode=WARMUPS,rounds=len(ORDERS),repeats_per_mode_per_round=REPEATS,
        scope="execute() including attention metadata and logits, after one real restore; no planner, allocator, restore or publication inside repeated region",
        limitations=["CUDA events measure stream elapsed including host submission gaps, not isolated kernel execution.",
                     "Full cache resets and TP barriers are excluded; resets also standardize memory/cache history.",
                     "The diagnostic server pause changes subsequent arrival/batching; online TTFT is not a performance result.",
                     "Eager uses the online FullFactor capture path; instrumentation counts calls without adding capture work."])
    report["capture_stats"]=list(CAPTURE_STATS)
    report["gdn_decoder_layer_ids"]=list(runner.req_to_token_pool.mamba_pool.mamba_layer_ids)
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    references=None

    def restore():
        snapshot.restore()
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

    def prepare_mode(mode,current):
        global EAGER_CAPTURE_CALLS
        EAGER_CAPTURE_CALLS=0
        graph.capture_num_tokens=[8192] if mode=="graph8" or current.input_ids.numel()>6144 else [6144]
        if mode not in ("eager","native_eager_check"):
            assert original_can(graph,current), "Snapshot not graph eligible"

    def dispatch(mode,current):
        if mode in ("eager","native_eager_check"):
            return runner.eager_runner.execute(current)
        return graph.execute(current,**runner._extend_forward_kwargs(current,None))

    def execute(mode,current):
        prepare_mode(mode,current)
        return dispatch(mode,current)

    original_store_capture=store.capture_layer
    had_instance_capture="capture_layer" in vars(store)

    def counted_capture(*args,**kwargs):
        global EAGER_CAPTURE_CALLS
        EAGER_CAPTURE_CALLS+=1
        return original_store_capture(*args,**kwargs)

    store.capture_layer=counted_capture
    ACTIVE=True
    try:
        # Verify the online capture path without an experiment-only substitute.
        restore()
        execute("native_eager_check",clone_batch(frozen))
        torch.cuda.synchronize()
        report["native_eager_capture_check"]=dict(active_factor_tokens=int((store.slots>=0).sum()),
            capture_calls=EAGER_CAPTURE_CALLS,
            payload_unchanged=snapshot.equal({"factor_raw","factor_g","factor_beta"}))
        assert EAGER_CAPTURE_CALLS==store.spec.layers
        for mode in MODES:
            for _ in range(WARMUPS):
                restore()
                value=execute(mode,clone_batch(frozen))
                torch.cuda.synchronize()
            payload=output_views(runner,store,frozen,value.next_token_logits)
            if references is None:
                references=payload
            report["correctness"][mode]={k:errors(v,references[k]) for k,v in payload.items()}
            report["correctness"][mode]["factor_layers"]=factor_layer_errors(payload,references)
            report["correctness"][mode]["argmax_equal"]=bool(torch.equal(payload["logits"].argmax(-1),references["logits"].argmax(-1)))
            report["correctness"][mode]["eager_capture_calls"]=EAGER_CAPTURE_CALLS
            assert all(report["correctness"][mode][k]["finite"] for k in payload)
            if mode=="eager":
                assert EAGER_CAPTURE_CALLS==store.spec.layers
            if payload is not references:
                del payload
        reference_logits=references["logits"]
        del references
        for round_id,order in enumerate(ORDERS):
            for mode in order:
                for repeat in range(REPEATS):
                    restore()
                    current=clone_batch(frozen)
                    prepare_mode(mode,current)
                    torch.cuda.synchronize()
                    cpu_start=time.thread_time_ns()
                    wall_start=time.perf_counter_ns()
                    begin.record()
                    value=dispatch(mode,current)
                    end.record()
                    submitted=time.perf_counter_ns()
                    cpu_end=time.thread_time_ns()
                    end.synchronize()
                    finished=time.perf_counter_ns()
                    report["rows"].append(dict(mode=mode,round=round_id,repeat=repeat,
                        bucket=0 if mode=="eager" else int(graph.last_replay_num_tokens),
                        cpu_submit_ms=(cpu_end-cpu_start)/1e6,submit_wall_ms=(submitted-wall_start)/1e6,
                        gpu_stream_ms=begin.elapsed_time(end),forward_wall_ms=(finished-wall_start)/1e6,
                        argmax_equal=bool(torch.equal(value.next_token_logits.argmax(-1),reference_logits.argmax(-1)))))
        # Profiling is a separate diagnostic pass, outside all timing samples.
        report["kernel_profiles"]={}
        for mode in MODES:
            restore()
            current=clone_batch(frozen)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function("batch_bucket/"+mode):
                    execute(mode,current)
                    torch.cuda.synchronize()
            if rank==0:
                path=output/f"kernel_{mode}.json"
                prof.export_chrome_trace(str(path))
                report["kernel_profiles"][mode]=kernel_trace_summary(path)
            dist.barrier(group=cpu_group)
    finally:
        if had_instance_capture:
            store.capture_layer=original_store_capture
        else:
            del store.capture_layer
        snapshot.restore()
        for name,value in vars(batch).items():
            saved=getattr(frozen,name,None)
            if isinstance(value,torch.Tensor) and isinstance(saved,torch.Tensor):
                value.copy_(saved)
        batch.forward_metadata_ready=False
        graph.capture_num_tokens=original_buckets
        graph.gdn_graph_stats=graph_stats
        for name,value in attrs.items():
            setattr(graph,name,value)
        base.full.HEAD_STATS.clear()
        base.full.HEAD_STATS.update(head_stats)
        store.stats.clear()
        store.stats.update(cache_stats)
        torch.cuda.synchronize()
        report["final_cache_restore_equal"]=snapshot.equal()
        ACTIVE=False
    assert report["final_cache_restore_equal"]
    report["status"]="completed"
    report["numerical_equivalence_certified"]=False
    report["validation_scope"]="execution completed and initial caches restored; all numeric errors are retained, not certified"
    with (output/f"probe_rank{rank}.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    dist.barrier(group=cpu_group)


def install(base,case,output):
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
    original_can=PrefillCudaGraphRunner.can_run_graph
    original_capture=PrefillCudaGraphRunner.capture_one_shape
    done=False

    def capture(graph,num_tokens,*args,**kwargs):
        torch.cuda.synchronize()
        before=torch.cuda.memory_allocated()
        reserved=torch.cuda.memory_reserved()
        started=time.perf_counter()
        value=original_capture(graph,num_tokens,*args,**kwargs)
        torch.cuda.synchronize()
        CAPTURE_STATS.append(dict(tokens=num_tokens,wall_ms=(time.perf_counter()-started)*1000,
            allocated_delta_bytes=torch.cuda.memory_allocated()-before,
            reserved_delta_bytes=torch.cuda.memory_reserved()-reserved,
            note="Incremental capture in descending bucket order with shared graph memory pool"))
        return value

    def eligible(graph,forward_batch):
        nonlocal done
        batch=forward_batch
        business=any(str(r).startswith("life_state_") for r in (batch.rids or ()))
        if business and not ACTIVE:
            # Capture both buckets at startup, but replay the original8k policy
            # for the business prefix that creates this target's real snapshot.
            graph.capture_num_tokens=[n for n in graph.capture_num_tokens if n!=6144]
            shape=(int(batch.batch_size),int(batch.input_ids.numel()))
            if not done and shape==CASES[case]:
                done=True
                assert original_can(graph,batch)
                benchmark(graph,batch,base,case,output,original_can)
        return original_can(graph,batch)

    PrefillCudaGraphRunner.capture_one_shape=capture
    PrefillCudaGraphRunner.can_run_graph=eligible
