import hashlib
from array import array
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.replayssm_prefix_bootstrap import (
    _mixed_prefix_extend_eligible,
    apply_replayssm_mixed_prefix_extend,
    build_replayssm_prefix_restore_requests,
    build_replayssm_segmented_factor_capture_requests,
    replayssm_runtime_compatibility,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMPrefixRuntime
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMReplicaTier,
    ReplaySSMRestoreMode,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def test_mixed_extend_is_enabled_only_for_authoritative_online_policy():
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(
                multimodal_inputs=None,
                input_embeds=None,
                positional_embed_overrides=None,
            )
        ],
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_linear_replayssm_mixed_prefix_extend=True,
            tp_size=1,
            pp_size=1,
            disable_overlap_schedule=True,
            enable_dp_attention=False,
        )
    )

    assert _mixed_prefix_extend_eligible(
        batch, model_runner, "planner_v3_cluster_milp_authoritative"
    )
    assert not _mixed_prefix_extend_eligible(
        batch, model_runner, "planner_v3_cluster_milp_advisory"
    )


def test_static_bootstrap_splits_full_blocks_and_partial_endpoint():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=4),
        active_temporal=temporal,
        active_conv=conv,
    )
    token_ids = list(range(130))
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(130),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
    )
    req_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        translate_mamba_indices=lambda indices: indices,
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_linear_replayssm_prefix_runtime=True,
            model_path="qwen3.5-9b",
            mamba_ssm_dtype="float32",
            tp_size=1,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1")),
        ps=SimpleNamespace(tp_rank=0),
        req_to_token_pool=req_pool,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[req],
    )
    requests = build_replayssm_prefix_restore_requests(batch, model_runner)
    assert requests is not None and len(requests) == 1
    request = requests[0]
    steps = request.execution.program.steps
    assert [step.mode for step in steps] == [
        ReplaySSMRestoreMode.ROOT_STATE,
        ReplaySSMRestoreMode.RECOMPUTE,
    ]
    assert [edge.token_length for edge in steps[1].edges] == [16] * 8 + [2]
    assert request.execution.program.target.token_length == 130
    assert request.desired_layout.endpoint_factors == frozenset({steps[1].edges[-1]})
    request.execution.release()


def test_static_bootstrap_can_force_recompute_without_factor_capture():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=4),
        active_temporal=temporal,
        active_conv=conv,
    )
    token_ids = list(range(16))
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(16),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
    )
    req_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        translate_mamba_indices=lambda indices: indices,
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_linear_replayssm_prefix_runtime=True,
            linear_replayssm_prefix_static_policy="recompute",
            model_path="qwen3.5-9b",
            mamba_ssm_dtype="float32",
            tp_size=1,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1")),
        ps=SimpleNamespace(tp_rank=0),
        req_to_token_pool=req_pool,
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])
    request = build_replayssm_prefix_restore_requests(batch, model_runner)[0]
    assert request.desired_layout.state_replicas == {}
    assert request.desired_layout.factor_replicas == {}
    assert request.execution.program.steps[1].mode == ReplaySSMRestoreMode.RECOMPUTE
    request.execution.release()


def test_mixed_prefix_extend_truncates_recompute_restore_to_root():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=4),
        active_temporal=temporal,
        active_conv=conv,
    )
    token_ids = list(range(16))
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(16),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_linear_replayssm_prefix_runtime=True,
            enable_linear_replayssm_mixed_prefix_extend=True,
            disable_overlap_schedule=True,
            linear_replayssm_prefix_static_policy="recompute",
            model_path="qwen3.5-9b",
            mamba_ssm_dtype="float32",
            tp_size=1,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1")),
        ps=SimpleNamespace(tp_rank=0),
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            translate_mamba_indices=lambda indices: indices,
        ),
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])
    request = build_replayssm_prefix_restore_requests(batch, model_runner)[0]
    assert request.execution.program.target.token_length == 0
    assert request.mixed_extend_start_length == 0
    assert request.attention_prefix_length == 16
    assert all(
        step.mode != ReplaySSMRestoreMode.RECOMPUTE
        for step in request.execution.program.steps
    )
    request.execution.release()


def test_mixed_prefix_extend_rewrites_one_text_forward_batch():
    req = SimpleNamespace(get_fill_ids=lambda: list(range(10)))
    batch = SimpleNamespace(reqs=[req], multimodal_inputs=[None])
    restore = SimpleNamespace(
        mixed_extend_start_length=2,
        attention_prefix_length=6,
        kv_indices=100 + torch.arange(6),
        direct_factor_spans=(),
        factor_native_spans=(
            SimpleNamespace(page_id=7, offset=3, length=4),
            SimpleNamespace(page_id=8, offset=0, length=16),
        ),
    )
    forward_batch = SimpleNamespace(
        replayssm_prefix_restore_requests=[restore],
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        input_embeds=None,
        replace_embeds=None,
        global_num_tokens_cpu=None,
        mamba_track_indices=None,
        mamba_track_mask=None,
        mamba_track_seqlens=None,
        seq_lens_cpu=torch.tensor([10]),
        seq_lens=torch.tensor([10]),
        input_ids=torch.tensor([6, 7, 8, 9]),
        out_cache_loc=torch.tensor([106, 107, 108, 109]),
        positions=torch.arange(6, 10, dtype=torch.int32),
        extend_logprob_start_lens_cpu=[3],
        num_token_non_padded_cpu=4,
        num_token_non_padded=torch.tensor(4, dtype=torch.int32),
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(tp_size=1, pp_size=1),
        model_config=SimpleNamespace(model_is_mrope=True),
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=SimpleNamespace(
                record_mixed_extend=lambda **kwargs: setattr(
                    forward_batch, "recorded_replay_tokens", kwargs["replay_tokens"]
                )
            )
        ),
    )
    apply_replayssm_mixed_prefix_extend(forward_batch, batch, model_runner)
    assert forward_batch.input_ids.tolist() == list(range(2, 10))
    assert forward_batch.out_cache_loc.tolist() == list(range(102, 110))
    assert forward_batch.extend_num_tokens == 8
    assert forward_batch.extend_seq_lens.tolist() == [8]
    assert forward_batch.extend_prefix_lens.tolist() == [2]
    assert forward_batch.extend_seq_lens_cpu == [8]
    assert forward_batch.extend_prefix_lens_cpu == [2]
    assert forward_batch.positions.tolist() == list(range(2, 10))
    assert forward_batch.extend_logprob_start_lens_cpu == [7]
    assert forward_batch.num_token_non_padded_cpu == 8
    assert int(forward_batch.num_token_non_padded) == 8
    assert forward_batch.mrope_positions.shape == (3, 8)
    assert forward_batch.replayssm_direct_factor_pages.tolist() == [[7, 8]]
    assert forward_batch.replayssm_direct_factor_offsets.tolist() == [[3, 0]]
    assert forward_batch.replayssm_direct_factor_lengths.tolist() == [[4, 16]]
    assert forward_batch.recorded_replay_tokens == 4


def test_static_all_factor_respects_physical_persistent_page_capacity():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=6),
        active_temporal=temporal,
        active_conv=conv,
        physical_budget=SimpleNamespace(persistent_factor_pages=2),
    )
    token_ids = list(range(64))
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(64),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_linear_replayssm_prefix_runtime=True,
            linear_replayssm_prefix_static_policy="all_factor",
            model_path="qwen3.5-9b",
            mamba_ssm_dtype="float32",
            tp_size=1,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1")),
        ps=SimpleNamespace(tp_rank=0),
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            translate_mamba_indices=lambda indices: indices,
        ),
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])
    request = build_replayssm_prefix_restore_requests(batch, model_runner)[0]
    factor_edges = tuple(request.desired_layout.factor_replicas)
    assert len(factor_edges) == 2
    assert [edge.child.token_length for edge in factor_edges] == [16, 32]
    request.execution.release()


def test_planner_v2_bootstrap_uses_registry_and_cold_recompute_layout():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=2),
        active_temporal=temporal,
        active_conv=conv,
    )
    runtime.attach_online_planner(
        SimpleNamespace(
            resolve_chain=lambda token_ids, matched, extra_key: SimpleNamespace(
                namespace="planner-chain"
            )
        )
    )
    token_ids = list(range(16))
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(16),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_linear_replayssm_prefix_runtime=True,
            linear_replayssm_prefix_static_policy="planner_v2",
            linear_replayssm_planner_state_hbm_ms=0.1,
            linear_replayssm_planner_state_dram_ms=1.0,
            linear_replayssm_planner_factor_hbm_ms=0.2,
            linear_replayssm_planner_factor_dram_ms=0.8,
            linear_replayssm_planner_recompute_ms=2.0,
            model_path="qwen3.5-9b",
            mamba_ssm_dtype="float32",
            tp_size=1,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1")),
        ps=SimpleNamespace(tp_rank=0),
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            translate_mamba_indices=lambda indices: indices,
        ),
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])
    request = build_replayssm_prefix_restore_requests(batch, model_runner)[0]
    assert request.desired_layout.namespace == "planner-chain"
    assert request.desired_layout.factor_replicas == {}
    assert request.execution.program.steps[1].mode == ReplaySSMRestoreMode.RECOMPUTE
    request.execution.release()


@pytest.mark.parametrize("source_kind", ("legacy", "unified"))
def test_planner_v2_uses_exact_native_seed_without_duplicate_restore(source_kind):
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=2),
        active_temporal=temporal,
        active_conv=conv,
    )
    runtime.attach_online_planner(
        SimpleNamespace(
            resolve_chain=lambda token_ids, matched, extra_key: SimpleNamespace(
                namespace="planner-chain"
            )
        )
    )
    token_ids = list(range(64))
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(64),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
        mamba_recovery_source_key=(source_kind, 17),
        mamba_recovery_source_prefix_len=64,
    )
    model_runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_linear_replayssm_prefix_runtime=True,
            linear_replayssm_prefix_static_policy="planner_v2",
            model_path="qwen3.5-9b",
            mamba_ssm_dtype="float32",
            tp_size=1,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1")),
        ps=SimpleNamespace(tp_rank=0),
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            translate_mamba_indices=lambda indices: indices,
        ),
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])

    assert build_replayssm_prefix_restore_requests(batch, model_runner) is None


def test_planner_owned_seed_compiles_direct_state_load():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=2),
        active_temporal=temporal,
        active_conv=conv,
    )
    server_args = SimpleNamespace(
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_planner_state_hbm_ms=0.1,
        linear_replayssm_planner_state_dram_ms=1.0,
        linear_replayssm_planner_factor_hbm_ms=0.2,
        linear_replayssm_planner_factor_dram_ms=0.8,
        linear_replayssm_planner_recompute_ms=2.0,
        model_path="qwen3.5-9b",
        mamba_ssm_dtype="float32",
        tp_size=1,
    )
    model_config = SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1"))
    ps = SimpleNamespace(tp_rank=0)
    compatibility = replayssm_runtime_compatibility(server_args, model_config, ps)
    planner = SimpleNamespace(
        compatibility=compatibility,
        resolve_chain=lambda token_ids, matched, extra_key: SimpleNamespace(
            namespace="planner-seed-chain"
        ),
    )
    runtime.attach_online_planner(planner)
    token_ids = list(range(70))
    binding = runtime.capture_seed_state(
        token_ids=token_ids,
        token_length=70,
        extra_key=None,
        active_slot=1,
    )
    assert binding is not None
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(70),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
        mamba_recovery_source_key=None,
        mamba_recovery_source_prefix_len=None,
        replayssm_prefix_state_binding=binding,
    )
    model_runner = SimpleNamespace(
        server_args=server_args,
        model_config=model_config,
        ps=ps,
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            translate_mamba_indices=lambda indices: indices,
        ),
    )

    request = build_replayssm_prefix_restore_requests(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req]), model_runner
    )[0]

    assert [step.mode for step in request.execution.program.steps] == [
        ReplaySSMRestoreMode.LOAD_STATE
    ]
    assert request.execution.program.target == binding.node
    assert request.desired_layout is None
    telemetry = runtime.telemetry()
    assert telemetry.direct_state_restore_compiles == 1
    assert telemetry.restore_index_builds == 0
    request.execution.release()


def test_planner_state_restore_marks_exact_desired_factor_for_natural_capture():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=2),
        active_temporal=temporal,
        active_conv=conv,
    )
    server_args = SimpleNamespace(
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_planner_state_hbm_ms=0.1,
        linear_replayssm_planner_state_dram_ms=1.0,
        linear_replayssm_planner_factor_hbm_ms=0.2,
        linear_replayssm_planner_factor_dram_ms=0.8,
        linear_replayssm_planner_recompute_ms=2.0,
        model_path="qwen3.5-9b",
        mamba_ssm_dtype="float32",
        tp_size=1,
    )
    model_config = SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1"))
    ps = SimpleNamespace(tp_rank=0)
    compatibility = replayssm_runtime_compatibility(server_args, model_config, ps)
    planner = SimpleNamespace(
        compatibility=compatibility,
        resolve_chain=lambda token_ids, matched, extra_key: SimpleNamespace(
            namespace="planner-capture-chain"
        ),
    )
    runtime.attach_online_planner(planner)
    token_ids = list(range(80))
    binding = runtime.capture_seed_state(
        token_ids=token_ids,
        token_length=64,
        extra_key=None,
        active_slot=1,
    )
    assert binding is not None
    child = ReplaySSMLogicalNodeId(
        binding.node.namespace,
        hashlib.sha256(array("q", token_ids).tobytes()).hexdigest(),
        80,
    )
    edge = ReplaySSMLogicalEdgeId(binding.node, child)
    layout = ReplaySSMDesiredLayout(
        epoch=runtime.allocate_plan_epoch(),
        namespace=binding.node.namespace,
        compatibility=compatibility,
        block=runtime.block,
        state_replicas={binding.node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )
    runtime.reconcile(layout)
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(64),
        extend_range=SimpleNamespace(length=16),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
        mamba_recovery_source_key=None,
        mamba_recovery_source_prefix_len=None,
        replayssm_prefix_state_binding=binding,
        replayssm_factor_capture_edge=None,
        replayssm_factor_capture_length=None,
    )
    model_runner = SimpleNamespace(
        server_args=server_args,
        model_config=model_config,
        ps=ps,
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            translate_mamba_indices=lambda indices: indices,
        ),
    )

    request = build_replayssm_prefix_restore_requests(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req]), model_runner
    )[0]

    assert request.execution.program.target == binding.node
    assert req.replayssm_factor_capture_edge == edge
    assert req.replayssm_factor_capture_length == 16
    request.execution.release()

    req.replayssm_segmented_factor_capture_edge = edge
    req.replayssm_seed_track_idx = torch.tensor(1)
    model_runner.req_to_token_pool.req_to_token = torch.arange(80).view(1, -1)
    captures = build_replayssm_segmented_factor_capture_requests(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req]), model_runner
    )
    assert len(captures) == 1
    assert captures[0].edge == edge
    assert captures[0].restore.active_slot == 1
    assert captures[0].restore.execution.program.target == binding.node
    assert captures[0].restore.kv_indices.tolist() == list(range(80))
    captures[0].restore.execution.release()


def test_planner_state_restore_captures_factor_inside_long_extend_in_band():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=2),
        active_temporal=temporal,
        active_conv=conv,
    )
    server_args = SimpleNamespace(
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_static_policy="planner_v2",
        linear_replayssm_planner_state_hbm_ms=0.1,
        linear_replayssm_planner_state_dram_ms=1.0,
        linear_replayssm_planner_factor_hbm_ms=0.2,
        linear_replayssm_planner_factor_dram_ms=0.8,
        linear_replayssm_planner_recompute_ms=2.0,
        model_path="qwen3.5-9b",
        mamba_ssm_dtype="float32",
        tp_size=1,
    )
    model_config = SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1"))
    ps = SimpleNamespace(tp_rank=0)
    compatibility = replayssm_runtime_compatibility(server_args, model_config, ps)
    runtime.attach_online_planner(
        SimpleNamespace(
            compatibility=compatibility,
            resolve_chain=lambda token_ids, matched, extra_key: SimpleNamespace(
                namespace="planner-long-capture-chain"
            ),
        )
    )
    token_ids = list(range(96))
    binding = runtime.capture_seed_state(
        token_ids=token_ids,
        token_length=64,
        extra_key=None,
        active_slot=1,
    )
    assert binding is not None
    child = ReplaySSMLogicalNodeId(
        binding.node.namespace,
        hashlib.sha256(array("q", token_ids[:71]).tobytes()).hexdigest(),
        71,
    )
    edge = ReplaySSMLogicalEdgeId(binding.node, child)
    layout = ReplaySSMDesiredLayout(
        epoch=runtime.allocate_plan_epoch(),
        namespace=binding.node.namespace,
        compatibility=compatibility,
        block=runtime.block,
        state_replicas={binding.node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
        endpoint_factors=frozenset({edge}),
    )
    runtime.reconcile(layout)
    req = SimpleNamespace(
        prefix_indices=1000 + torch.arange(64),
        extend_range=SimpleNamespace(length=32),
        get_fill_ids=lambda: token_ids,
        extra_key=None,
        mamba_pool_idx=torch.tensor(1),
        req_pool_idx=0,
        mamba_recovery_source_key=None,
        mamba_recovery_source_prefix_len=None,
        replayssm_prefix_state_binding=binding,
        replayssm_factor_capture_edge=None,
        replayssm_factor_capture_length=None,
    )
    model_runner = SimpleNamespace(
        server_args=server_args,
        model_config=model_config,
        ps=ps,
        req_to_token_pool=SimpleNamespace(
            replayssm_prefix_runtime=runtime,
            translate_mamba_indices=lambda indices: indices,
        ),
    )

    request = build_replayssm_prefix_restore_requests(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req]), model_runner
    )[0]

    assert request.execution.program.target == binding.node
    assert req.replayssm_factor_capture_edge == edge
    assert req.replayssm_factor_capture_length == 7
    request.execution.release()

    req.replayssm_seed_track_length = 80
    request = build_replayssm_prefix_restore_requests(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req]), model_runner
    )[0]
    assert req.replayssm_factor_capture_edge is None
    assert req.replayssm_factor_capture_length is None
    request.execution.release()


def test_short_request_does_not_shrink_deeper_static_desired_layout():
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=16,
        state_stride=64,
        state_capacity=1,
        factor_allocator=ReplaySSMFactorPageAllocator(size=8),
        active_temporal=temporal,
        active_conv=conv,
    )
    token_ids = list(range(64))
    req_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        translate_mamba_indices=lambda indices: indices,
    )
    server_args = SimpleNamespace(
        enable_linear_replayssm_prefix_runtime=True,
        linear_replayssm_prefix_static_policy="all_factor",
        model_path="qwen3.5-9b",
        mamba_ssm_dtype="float32",
        tp_size=1,
    )
    model_runner = SimpleNamespace(
        server_args=server_args,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(_commit_hash="r1")),
        ps=SimpleNamespace(tp_rank=0),
        req_to_token_pool=req_pool,
    )

    def build_request(length, ids=token_ids):
        req = SimpleNamespace(
            prefix_indices=1000 + torch.arange(length),
            get_fill_ids=lambda: ids,
            extra_key=None,
            mamba_pool_idx=torch.tensor(1),
            req_pool_idx=0,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req])
        return build_replayssm_prefix_restore_requests(batch, model_runner)[0]

    deep = build_request(64)
    deep_layout = deep.desired_layout
    deep.execution.release()
    short = build_request(32)
    assert short.desired_layout is deep_layout
    assert (
        max(edge.child.token_length for edge in short.desired_layout.factor_replicas)
        == 64
    )
    short.execution.release()

    unrelated = build_request(32, list(range(100, 164)))
    assert unrelated.desired_layout.namespace != deep_layout.namespace
    assert (
        max(
            edge.child.token_length for edge in unrelated.desired_layout.factor_replicas
        )
        == 32
    )
    unrelated.execution.release()
