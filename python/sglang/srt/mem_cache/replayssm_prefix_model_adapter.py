"""Build no-KV-write Qwen3.5 forwards for ReplaySSM recompute holes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from sglang.srt.mem_cache.replayssm_prefix_executor import ReplaySSMRecomputeAdapter
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMPrefixRestoreExecution,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode


@dataclass(frozen=True)
class ReplaySSMModelRestoreRequest:
    """Inputs needed to replay cached token blocks for one request."""

    execution: ReplaySSMPrefixRestoreExecution
    active_slot: int
    req_pool_index: int
    token_ids: torch.Tensor
    kv_indices: torch.Tensor

    def __post_init__(self) -> None:
        if self.active_slot < 1 or self.req_pool_index < 0:
            raise ValueError("restore request has an invalid request or State slot")
        if self.token_ids.ndim != 1 or self.kv_indices.ndim != 1:
            raise ValueError("restore token IDs and KV indices must be one-dimensional")
        if self.token_ids.shape[0] != self.kv_indices.shape[0]:
            raise ValueError("restore token IDs and KV indices must have equal length")
        if self.execution.program.target.token_length > self.token_ids.shape[0]:
            raise ValueError("restore payload does not cover the program target")


class ReplaySSMModelRecomputeAdapter(ReplaySSMRecomputeAdapter):
    """Replay one token run through the model without overwriting attention KV."""

    def __init__(
        self,
        *,
        request: ReplaySSMModelRestoreRequest,
        device: torch.device | str,
        init_forward_metadata: Callable[[ForwardBatch], None],
        run_model: Callable[[ForwardBatch], object],
        model_is_mrope: bool,
    ) -> None:
        self.request = request
        self.device = torch.device(device)
        self.init_forward_metadata = init_forward_metadata
        self.run_model = run_model
        self.model_is_mrope = model_is_mrope

    def recompute(
        self,
        *,
        start: ReplaySSMLogicalNodeId,
        end: ReplaySSMLogicalNodeId,
        active_slot: int,
    ) -> None:
        if active_slot != self.request.active_slot:
            raise ValueError("recompute active State slot changed after compilation")
        forward_batch = self.build_forward_batch(start=start, end=end)
        self.init_forward_metadata(forward_batch)
        self.run_model(forward_batch)

    def build_forward_batch(
        self,
        *,
        start: ReplaySSMLogicalNodeId,
        end: ReplaySSMLogicalNodeId,
    ) -> ForwardBatch:
        if start.namespace != end.namespace:
            raise ValueError("recompute run crosses logical namespaces")
        start_pos = start.token_length
        end_pos = end.token_length
        if not 0 <= start_pos < end_pos <= self.request.token_ids.shape[0]:
            raise ValueError("recompute run is outside the retained prefix")
        token_count = end_pos - start_pos
        input_ids = self.request.token_ids[start_pos:end_pos].to(
            self.device, non_blocking=True
        )
        kv_indices = self.request.kv_indices[start_pos:end_pos].to(
            self.device, non_blocking=True
        )
        positions = torch.arange(
            start_pos, end_pos, dtype=torch.int64, device=self.device
        )
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=input_ids,
            req_pool_indices=torch.tensor(
                [self.request.req_pool_index], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([end_pos], dtype=torch.int64, device=self.device),
            out_cache_loc=kv_indices,
            seq_lens_sum=end_pos,
            seq_lens_cpu=torch.tensor([end_pos], dtype=torch.int64),
            orig_seq_lens=torch.tensor(
                [end_pos], dtype=torch.int32, device=self.device
            ),
            positions=positions,
            extend_num_tokens=token_count,
            extend_seq_lens=torch.tensor(
                [token_count], dtype=torch.int32, device=self.device
            ),
            extend_prefix_lens=torch.tensor(
                [start_pos], dtype=torch.int32, device=self.device
            ),
            extend_start_loc=torch.tensor([0], dtype=torch.int32, device=self.device),
            extend_prefix_lens_cpu=[start_pos],
            extend_seq_lens_cpu=[token_count],
            num_token_non_padded_cpu=token_count,
            is_prefill_only=True,
            global_forward_mode=ForwardMode.EXTEND,
            replayssm_prefix_recompute=True,
        )
        if self.model_is_mrope:
            forward_batch.mrope_positions = positions.unsqueeze(0).expand(3, -1)
            forward_batch.replayssm_text_mrope_from_positions = True
        return forward_batch
