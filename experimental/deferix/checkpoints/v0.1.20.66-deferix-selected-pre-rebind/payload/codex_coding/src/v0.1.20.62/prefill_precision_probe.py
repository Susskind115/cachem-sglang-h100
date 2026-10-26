"""Untimed, same-snapshot checkpoints around the first Qwen3.5 layer."""

import copy
import json
from pathlib import Path

import torch
import torch.distributed as dist

import batch_bucket_probe as common

LABEL = None
BUFFERS = {}
LAYERS = {}
ROUTES = {}


def record(name, value):
    if LABEL is None:
        return
    if isinstance(value, torch.Tensor):
        BUFFERS.setdefault(LABEL, {})[name] = value.detach().clone()
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            record(f"{name}.{index}", item)


def install(base, case, output, fp32_allreduce=False, fixed_allreduce=False):
    from sglang.srt.models.qwen3_5 import Qwen3_5LinearDecoderLayer, Qwen3_5AttentionDecoderLayer
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
    from sglang.srt.distributed.parallel_state import GroupCoordinator

    original_ar = GroupCoordinator.all_reduce
    original_inplace = GroupCoordinator._all_reduce_in_place
    original_outplace = GroupCoordinator._all_reduce_out_place

    def note(group, value, method):
        if LABEL is not None:
            key = (group.unique_name, str(value.dtype), tuple(value.shape), method,
                   getattr(group.pynccl_comm, "disabled", None))
            entries = ROUTES.setdefault(LABEL, {})
            entries[key] = entries.get(key, 0) + 1

    def inplace(group, value):
        note(group, value, "inplace")
        return original_inplace(group, value)

    def outplace(group, value, outplace_all_reduce_method):
        note(group, value, outplace_all_reduce_method)
        return original_outplace(group, value, outplace_all_reduce_method)

    def allreduce(group, value):
        # Diagnostic intervention only, not a serving default or speed result.
        if fixed_allreduce and value.ndim == 2 and 4096 <= value.shape[0] < 8192 and value.dtype == torch.bfloat16:
            padded = value.new_zeros((8192, value.shape[1]))
            padded[:value.shape[0]].copy_(value)
            return original_ar(group, padded)[:value.shape[0]]
        if fp32_allreduce and value.ndim == 2 and value.shape[0] >= 4096 and value.dtype == torch.bfloat16:
            return original_ar(group, value.float()).to(value.dtype)
        return original_ar(group, value)

    GroupCoordinator.all_reduce = allreduce
    GroupCoordinator._all_reduce_in_place = inplace
    GroupCoordinator._all_reduce_out_place = outplace

    original_init = Qwen3_5LinearDecoderLayer.__init__
    original_mha_init = Qwen3_5AttentionDecoderLayer.__init__
    original_capture = PrefillCudaGraphRunner.capture_one_shape
    original_can = PrefillCudaGraphRunner.can_run_graph
    done = False

    def initialize(layer, *args, **kwargs):
        original_init(layer, *args, **kwargs)
        if layer.layer_id not in (0, 1, 2):
            return
        LAYERS[layer.layer_id] = layer
        prefix = f"l{layer.layer_id}"
        modules = [("input_norm", layer.input_layernorm),
                   ("qkvz", layer.linear_attn.in_proj_qkvz),
                   ("ba", layer.linear_attn.in_proj_ba)]
        if layer.layer_id == 0:
            modules += [("out_proj", layer.linear_attn.out_proj),
                        ("post_norm", layer.post_attention_layernorm),
                        ("moe", layer.mlp), ("decoder", layer)]
        for name, module in modules:
            module.register_forward_hook(
                lambda _module, _args, value, key=f"{prefix}.{name}": record(key, value))
        if layer.layer_id == 0:
            def attn_pre(_module, _args, kw):
                for key in ("mixed_qkv", "a", "b"):
                    record(f"l0.attn_in.{key}", kw[key])
            layer.linear_attn.attn.register_forward_pre_hook(attn_pre, with_kwargs=True)
            layer.linear_attn.attn.register_forward_hook(
                lambda _module, _args, value: record("l0.gdn", value[0]))
            heads = layer.linear_attn.num_v_heads // layer.linear_attn.attn_tp_size
            def norm_pre(_module, args):
                for key, value in zip(("x", "z"), args):
                    record(f"l0.gated_norm_in.{key}", value.reshape(-1, heads, value.shape[-1]))
            layer.linear_attn.norm.register_forward_pre_hook(norm_pre)
            layer.linear_attn.norm.register_forward_hook(
                lambda _module, _args, value: record("l0.gated_norm", value.reshape(-1, heads, value.shape[-1])))
            def post_norm_pre(_module, args):
                for key, value in zip(("x", "residual"), args):
                    record(f"l0.post_norm_in.{key}", value)
            layer.post_attention_layernorm.register_forward_pre_hook(post_norm_pre)

    def initialize_mha(layer, *args, **kwargs):
        original_mha_init(layer, *args, **kwargs)
        if layer.layer_id != 3:
            return
        for name, module in (("input_norm", layer.input_layernorm), ("qkv", layer.qkv_proj),
                             ("attn", layer.attn), ("out_proj", layer.o_proj),
                             ("post_norm", layer.post_attention_layernorm), ("moe", layer.mlp)):
            module.register_forward_hook(
                lambda _module, _args, value, key=f"l3.{name}": record(key, value))
        def mha_pre(_module, args):
            for key, value in zip(("q", "k", "v"), args):
                record(f"l3.attn_in.{key}", value)
        layer.attn.register_forward_pre_hook(mha_pre)

    def capture(graph, tokens, *args, **kwargs):
        global LABEL
        previous = LABEL
        LABEL = f"graph{tokens}" if tokens in (6144, 8192) else None
        try:
            return original_capture(graph, tokens, *args, **kwargs)
        finally:
            LABEL = previous

    def eligible(graph, batch):
        nonlocal done
        if any(str(r).startswith("life_state_") for r in (batch.rids or ())):
            graph.capture_num_tokens = [n for n in graph.capture_num_tokens if n != 6144]
            if not done and (batch.batch_size, batch.input_ids.numel()) == common.CASES[case]:
                done = True
                assert original_can(graph, batch)
                diagnose(graph, batch, base, case, output, original_can)
        return original_can(graph, batch)

    Qwen3_5LinearDecoderLayer.__init__ = initialize
    Qwen3_5AttentionDecoderLayer.__init__ = initialize_mha
    PrefillCudaGraphRunner.capture_one_shape = capture
    PrefillCudaGraphRunner.can_run_graph = eligible


def diagnose(graph, batch, base, case, output, original_can):
    global LABEL
    from sglang.srt.distributed.parallel_state import get_tp_group
    runner, store = graph.model_runner, base.full.STORE
    cpu_group = get_tp_group().cpu_group
    rank = dist.get_rank()
    torch.cuda.synchronize()
    frozen = common.clone_batch(batch)
    snapshot = common.CacheSnapshot(runner, store)
    original_buckets = list(graph.capture_num_tokens)
    stats = copy.deepcopy(graph.gdn_graph_stats)
    store_stats = copy.deepcopy(store.stats)
    head_stats = copy.deepcopy(base.full.HEAD_STATS)
    tokens = batch.input_ids.numel()
    report = dict(case=case, rank=rank, tokens=tokens, rids=batch.rids,
                  lengths=batch.extend_seq_lens_cpu, prefixes=batch.extend_prefix_lens_cpu,
                  performance_valid=False, modes={}, factor_layers={},
                  gdn_decoder_layer_ids=list(runner.req_to_token_pool.mamba_pool.mamba_layer_ids))
    reference = None
    factor_reference = None
    communication = {}
    try:
        for mode in ("eager", "eager_repeat", "graph8192", "graph6144"):
            if mode == "graph6144" and tokens > 6144:
                continue
            snapshot.restore()
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)
            current = common.clone_batch(frozen)
            LABEL = mode if mode.startswith("eager") else None
            if mode.startswith("eager"):
                result = runner.eager_runner.execute(current)
            else:
                graph.capture_num_tokens = [int(mode[5:])]
                assert original_can(graph, current)
                result = graph.execute(current, **runner._extend_forward_kwargs(current, None))
            torch.cuda.synchronize()
            factor_values = common.output_views(runner, store, frozen, result.next_token_logits)
            if factor_reference is None:
                factor_reference = factor_values
            report["factor_layers"][mode] = common.factor_layer_errors(factor_values, factor_reference)
            if factor_values is not factor_reference:
                del factor_values
            stages = {key: value[:tokens].clone() for key, value in BUFFERS[mode].items()}
            assert "l0.gdn" in stages and "l0.moe" in stages and "l1.qkvz.0" in stages, stages.keys()
            stages["logits"] = result.next_token_logits.detach().clone()
            communication[mode] = {key: stages[f"l0.post_norm_in.{key}"].cpu()
                                   for key in ("x", "residual")}
            if reference is None:
                reference = stages
                communication["local_projection"] = stages["l0.out_proj.0"].cpu()
                layer = LAYERS[0].linear_attn
                req_pool = runner.req_to_token_pool
                indices = req_pool.translate_mamba_indices(req_pool.get_mamba_indices(batch.req_pool_indices)).long().reshape(-1)
                initial = {name: value for name, _, value in snapshot.items}
                replay = {key: stages[f"l0.attn_in.{key}"].cpu() for key in ("mixed_qkv", "a", "b")}
                replay.update({key: getattr(layer.attn, key).detach().cpu() if getattr(layer.attn, key) is not None else None
                               for key in ("conv_weights", "bias", "A_log", "dt_bias")})
                replay.update(state=initial["temporal"][0].index_select(0, indices).cpu(),
                              conv=initial["conv0"][0].index_select(0, indices).cpu(),
                              lengths=batch.extend_seq_lens_cpu, prefixes=batch.extend_prefix_lens_cpu,
                              gdn_output=stages["l0.gdn"].cpu(),
                              dimensions={key: getattr(layer.attn, key) for key in
                                          ("num_q_heads", "num_k_heads", "num_v_heads", "head_q_dim", "head_k_dim", "head_v_dim")})
                torch.save(replay, output / f"gdn_input_rank{rank}.pt")
            assert stages.keys() == reference.keys(), (stages.keys(), reference.keys())
            report["modes"][mode] = {key: dict(common.errors(value, reference[key]),
                                                 shape=list(value.shape), exact_equal=torch.equal(value, reference[key]))
                                      for key, value in stages.items()}
            if stages is not reference:
                del stages
    finally:
        LABEL = None
        snapshot.restore()
        graph.capture_num_tokens = original_buckets
        graph.gdn_graph_stats = stats
        store.stats.clear()
        store.stats.update(store_stats)
        base.full.HEAD_STATS.clear()
        base.full.HEAD_STATS.update(head_stats)
        batch.forward_metadata_ready = False
        torch.cuda.synchronize()
        report["final_cache_restore_equal"] = snapshot.equal()
    assert report["final_cache_restore_equal"]
    report["communication_routes"] = {mode: [dict(group=key[0], dtype=key[1], shape=key[2],
        method=key[3], pynccl_disabled=key[4], calls=count) for key, count in rows.items()]
        for mode, rows in ROUTES.items()}
    torch.save(communication, output / f"communication_rank{rank}.pt")
    with (output / f"precision_rank{rank}.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    dist.barrier(group=cpu_group)
