from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.replayssm_prefix_bootstrap import (
    build_replayssm_prefix_restore_requests,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMPrefixRuntime
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMRestoreMode
from sglang.srt.model_executor.forward_batch_info import ForwardMode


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
