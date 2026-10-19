"""Same-snapshot native/expanded-collective forward timings, without stage hooks."""

import copy
import hashlib
import json
import time

import torch
import torch.distributed as dist

import batch_bucket_probe as common

MODES = ("native_eager", "expanded_eager", "native_graph8", "expanded_graph8",
         "native_graph6_8", "expanded_graph6_8")
ORDERS = (MODES,
          ("expanded_graph8", "native_graph8", "expanded_graph6_8", "native_graph6_8", "expanded_eager", "native_eager"),
          MODES[4:] + MODES[:4])
ENABLED = False
ACTIVE = False
VARIANTS = {}
ROUTES = {}
TABLES = ("_graphs", "_outputs", "_capture_inputs")


def install(base, case, output):
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

    original_ar = GroupCoordinator.all_reduce
    original_capture = PrefillCudaGraphRunner.capture_one_shape
    original_can = PrefillCudaGraphRunner.can_run_graph
    done = False

    def allreduce(group, value):
        if group.world_size == 1 or value.is_cpu:
            return original_ar(group, value)
        comm = group.ca_comm
        if comm is None or type(comm).__name__ != "CustomAllReduceV2":
            raise RuntimeError("Expected CustomAllReduceV2")
        assert comm.max_pull_size == 32 * 1024 * 1024 and not comm.disabled
        expanded = comm.config
        native = expanded.clip(max_push_bytes=comm.max_push_size, max_pull_bytes=16*1024*1024)
        comm.config = expanded if ENABLED else native
        try:
            if not ACTIVE and value.ndim == 2 and value.shape[0] in (4096,6144,8192):
                algo, pull_mode = comm._pick_algo(value.numel()*value.element_size(), comm._can_use_graph())
                key = (ENABLED, torch.cuda.is_current_stream_capturing(), value.shape[0],
                       str(value.dtype), "NCCL" if algo is None else algo.name, pull_mode.name)
                ROUTES[key] = ROUTES.get(key, 0) + 1
            return original_ar(group, value)
        finally:
            comm.config = expanded

    def capture(graph, tokens, *args, **kwargs):
        global ENABLED
        assert not args and not kwargs.get("prefix_num_chunks") and not kwargs.get("recompute_no_kv")
        previous = ENABLED
        ENABLED = False
        try:
            result = original_capture(graph, tokens, *args, **kwargs)
            if tokens not in (6144, 8192):
                return result
            key = ShapeKey(size=tokens)
            VARIANTS[(tokens, False)] = {name: getattr(graph.backend, name)[key] for name in TABLES}
            expanded_key = ShapeKey(size=tokens, variant_label="custom_ar32")
            original_one = graph.backend.capture_one
            def capture_expanded(_key, *pos, **kw):
                assert _key == key
                return original_one(expanded_key, *pos, **kw)
            ENABLED = True
            graph.backend.capture_one = capture_expanded
            try:
                original_capture(graph, tokens, *args, **kwargs)
            finally:
                graph.backend.capture_one = original_one
            VARIANTS[(tokens, True)] = {name: getattr(graph.backend, name)[expanded_key] for name in TABLES}
            return result
        finally:
            ENABLED = previous

    def eligible(graph, batch):
        nonlocal done
        if not ACTIVE and any(str(r).startswith("life_state_") for r in (batch.rids or ())):
            graph.capture_num_tokens = [n for n in graph.capture_num_tokens if n != 6144]
            if not done and (batch.batch_size, batch.input_ids.numel()) == common.CASES[case]:
                done = True
                assert original_can(graph, batch)
                benchmark(graph, batch, base, case, output, original_can)
        return original_can(graph, batch)

    GroupCoordinator.all_reduce = allreduce
    PrefillCudaGraphRunner.capture_one_shape = capture
    PrefillCudaGraphRunner.can_run_graph = eligible


def benchmark(graph, batch, base, case, output, original_can):
    global ENABLED, ACTIVE
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

    runner, store = graph.model_runner, base.full.STORE
    assert runner.server_args.disable_overlap_schedule and not runner.server_args.enable_eplb
    assert batch.mamba_logical_cursors is None and batch.mamba_factor_continuation_tokens is None
    assert batch.convreplay_capture_session is None
    assert not any(s is not None and s.prepared for s in runner.attn_backend.linear_attn_backend.convreplay_install_graph_states)
    rank, cpu_group = dist.get_rank(), get_tp_group().cpu_group
    torch.cuda.synchronize()
    frozen, snapshot = common.clone_batch(batch), common.CacheSnapshot(runner, store)
    torch.cuda.synchronize()
    assert snapshot.equal()
    buckets, graph_stats = list(graph.capture_num_tokens), copy.deepcopy(graph.gdn_graph_stats)
    store_stats, head_stats = copy.deepcopy(store.stats), copy.deepcopy(base.full.HEAD_STATS)
    attrs = {name:getattr(graph,name) for name in ("raw_num_tokens","raw_bs","last_replay_num_tokens") if hasattr(graph,name)}
    report = dict(case=case, rank=rank, batch=batch.batch_size, tokens=batch.input_ids.numel(),
        rids=list(batch.rids), lengths=list(batch.extend_seq_lens_cpu), prefixes=list(batch.extend_prefix_lens_cpu),
        input_sha256=hashlib.sha256(batch.input_ids.cpu().numpy().tobytes()).hexdigest(),
        rounds=3, warmups_per_mode=2, rows=[], correctness={}, snapshot_bytes=snapshot.bytes,
        online_ttft_valid=False, scope="post-restore execute only; native16 versus expanded32 admission; communicator workspace is32MiB in both arms")
    references = {}
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    original_store_capture = store.capture_layer
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_store_capture(*args, **kwargs)

    def restore():
        snapshot.restore()
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

    def prepare(mode, current):
        global ENABLED
        nonlocal calls
        calls = 0
        policy, route = mode.split("_", 1)
        ENABLED = policy == "expanded"
        bucket = 0 if route == "eager" else (6144 if route == "graph6_8" and report["tokens"] <= 6144 else 8192)
        if bucket:
            key = ShapeKey(size=bucket)
            for name, value in VARIANTS[(bucket, ENABLED)].items():
                getattr(graph.backend, name)[key] = value
            graph.capture_num_tokens = [bucket]
            assert original_can(graph, current)
        return bucket

    def execute(mode, current):
        if mode.endswith("_eager"):
            return runner.eager_runner.execute(current)
        return graph.execute(current, **runner._extend_forward_kwargs(current, None))

    ACTIVE = True
    try:
        store.capture_layer = counted
        for mode in MODES:
            for _ in range(2):
                restore()
                current = common.clone_batch(frozen)
                prepare(mode, current)
                value = execute(mode, current)
                torch.cuda.synchronize()
            payload = common.output_views(runner, store, frozen, value.next_token_logits)
            policy = mode.split("_", 1)[0]
            if mode.endswith("_eager"):
                assert calls == store.spec.layers
                references[policy] = payload
            reference = references[policy]
            report["correctness"][mode] = {key:common.errors(v,reference[key]) for key,v in payload.items()}
            report["correctness"][mode]["capture_calls"] = calls
            report["correctness"][mode]["argmax_equal"] = bool(torch.equal(payload["logits"].argmax(-1),reference["logits"].argmax(-1)))
            assert all(report["correctness"][mode][key]["finite"] for key in payload)
            if payload is not reference:
                del payload
        reference_logits = {policy:data["logits"] for policy,data in references.items()}
        del references
        store.capture_layer = original_store_capture
        for round_id, order in enumerate(ORDERS):
            for mode in order:
                restore()
                current = common.clone_batch(frozen)
                bucket = prepare(mode, current)
                torch.cuda.synchronize()
                cpu_start, wall_start = time.thread_time_ns(), time.perf_counter_ns()
                begin.record()
                value = execute(mode, current)
                end.record()
                cpu_end = time.thread_time_ns()
                end.synchronize()
                finished = time.perf_counter_ns()
                report["rows"].append(dict(mode=mode, round=round_id, bucket=bucket,
                    cpu_submit_ms=(cpu_end-cpu_start)/1e6, gpu_stream_ms=begin.elapsed_time(end),
                    forward_wall_ms=(finished-wall_start)/1e6,
                    argmax_equal=bool(torch.equal(value.next_token_logits.argmax(-1),reference_logits[mode.split("_",1)[0]].argmax(-1)))))
    finally:
        store.capture_layer = original_store_capture
        ENABLED = False
        snapshot.restore()
        for name, value in vars(batch).items():
            saved = getattr(frozen,name,None)
            if isinstance(value,torch.Tensor) and isinstance(saved,torch.Tensor):
                value.copy_(saved)
        batch.forward_metadata_ready = False
        for bucket in (6144,8192):
            key = ShapeKey(size=bucket)
            for name, value in VARIANTS[(bucket,False)].items():
                getattr(graph.backend,name)[key] = value
        graph.capture_num_tokens, graph.gdn_graph_stats = buckets, graph_stats
        for name,value in attrs.items():
            setattr(graph,name,value)
        store.stats.clear()
        store.stats.update(store_stats)
        base.full.HEAD_STATS.clear()
        base.full.HEAD_STATS.update(head_stats)
        torch.cuda.synchronize()
        report["final_cache_restore_equal"] = snapshot.equal()
        ACTIVE = False
    assert report["final_cache_restore_equal"]
    report["routes"] = [dict(expanded=k[0], capturing=k[1], tokens=k[2], dtype=k[3],
        algo=k[4], pull_mode=k[5], calls=v) for k,v in ROUTES.items()]
    with (output / f"collective_rank{rank}.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    dist.barrier(group=cpu_group)
