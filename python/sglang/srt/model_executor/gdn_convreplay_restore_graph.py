"""Grouped Arm C restore and fixed-address CUDA Graph wrapper."""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass

import torch

from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule_fwd
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkv_split_gdn_prefill,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayGatheredPayload,
    ReplaySSMConvReplayTensorSpec,
)


RESTORE_BUCKETS = (16, 32, 64, 128, 256)


def canonical_convreplay_restore_lengths(max_tokens: int) -> tuple[int, ...]:
    """Return all exact segment lengths reachable by an install contract."""
    if max_tokens <= 0:
        raise ValueError("ConvReplay canonical restore length must be positive")
    tails = range(1, min(max_tokens, 15) + 1)
    chunks = range(16, max_tokens + 1, 16)
    return tuple(tails) + tuple(chunks)


def select_convreplay_restore_bucket(
    token_length: int,
    buckets: tuple[int, ...] = RESTORE_BUCKETS,
) -> int:
    if token_length <= 0:
        raise ValueError("ConvReplay restore length must be positive")
    bucket = next((value for value in buckets if value >= token_length), None)
    if bucket is None:
        raise ValueError("ConvReplay restore length exceeds captured buckets")
    return bucket


def split_convreplay_restore_segments(token_length: int) -> tuple[int, ...]:
    """Use one full-chunk graph and one exact sub-chunk tail at most."""
    if token_length <= 0:
        raise ValueError("ConvReplay restore length must be positive")
    if token_length > RESTORE_BUCKETS[-1] * 2:
        raise ValueError(
            "ConvReplay restore length must be within [1, "
            f"{RESTORE_BUCKETS[-1] * 2}]"
        )
    # A 272-token chain is restored as 256 + 16. Keeping the first segment at
    # the captured 256-token graph avoids an uncaptured exact 272-token graph.
    if token_length > RESTORE_BUCKETS[-1]:
        return (RESTORE_BUCKETS[-1], token_length - RESTORE_BUCKETS[-1])
    full = token_length // 16 * 16
    tail = token_length - full
    if tail == 0:
        return (full,)
    if full == 0:
        return (tail,)
    return full, tail


@functools.cache
def _conv_metadata(device: torch.device, tokens: int):
    return (
        torch.tensor([0, tokens], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([True], dtype=torch.bool, device=device),
    )


@functools.cache
def _state_indices(device: torch.device, layers: int):
    return torch.arange(layers, dtype=torch.int32, device=device)


def run_grouped_convreplay_restore(
    *,
    source_state: torch.Tensor,
    destination_state: torch.Tensor,
    conv_inputs: torch.Tensor,
    base_conv: torch.Tensor,
    factor_g: torch.Tensor,
    factor_beta: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias: torch.Tensor,
    group_size: int = 16,
) -> None:
    """Restore recurrent State while batching projection/GDN across layers."""
    layers, heads_v, head_dim, state_dim = source_state.shape
    if head_dim != state_dim or heads_v % 2:
        raise ValueError("ConvReplay restore has an unsupported recurrent shape")
    tokens = conv_inputs.shape[-1]
    if destination_state.shape != source_state.shape:
        raise ValueError("ConvReplay destination State shape mismatch")
    if conv_inputs.shape[:2] != (layers, conv_weights.shape[1]):
        raise ValueError("ConvReplay convolution input shape mismatch")
    if factor_g.shape != (layers, heads_v, tokens):
        raise ValueError("ConvReplay gate shape mismatch")
    if factor_beta.shape != factor_g.shape:
        raise ValueError("ConvReplay beta shape mismatch")
    if group_size <= 0:
        raise ValueError("ConvReplay layer group size must be positive")

    heads_q = heads_k = heads_v // 2
    query_start, cache_index, has_initial_state = _conv_metadata(
        conv_inputs.device, tokens
    )
    destination_state.copy_(source_state)

    for start in range(0, layers, group_size):
        stop = min(start + group_size, layers)
        actual_group = stop - start
        convolved_parts = []
        for layer in range(start, stop):
            convolved_parts.append(
                causal_conv1d_fn(
                    conv_inputs[layer].contiguous(),
                    conv_weights[layer],
                    conv_bias[layer],
                    base_conv[layer].unsqueeze(0).clone(),
                    query_start,
                    [tokens],
                    cache_indices=cache_index,
                    has_initial_state=has_initial_state,
                    activation="silu",
                )
            )
        convolved = torch.stack(convolved_parts)
        mixed = convolved.transpose(1, 2).reshape(
            actual_group * tokens, convolved.shape[1]
        )
        q, k, v = fused_qkv_split_gdn_prefill(
            mixed,
            heads_q,
            heads_k,
            heads_v,
            head_dim,
            head_dim,
            head_dim,
        )
        q = l2norm_fwd(q.view(actual_group, tokens, heads_q, head_dim))
        k = l2norm_fwd(k.view(actual_group, tokens, heads_k, head_dim))
        v = v.view(actual_group, tokens, heads_v, head_dim)
        g = factor_g[start:stop].transpose(1, 2).contiguous()
        beta = factor_beta[start:stop].transpose(1, 2).contiguous()
        state_indices = _state_indices(source_state.device, layers)[:actual_group]
        chunk_gated_delta_rule_fwd(
            q,
            k,
            v,
            g,
            beta,
            head_dim**-0.5,
            destination_state[start:stop],
            state_indices,
            update_state=True,
        )


@dataclass
class ReplaySSMConvReplayRestoreGraphState:
    spec: ReplaySSMConvReplayTensorSpec
    bucket_tokens: int
    source_state: torch.Tensor
    destination_state: torch.Tensor
    conv_inputs: torch.Tensor
    base_conv: torch.Tensor
    factor_g: torch.Tensor
    factor_beta: torch.Tensor
    endpoint_conv: torch.Tensor
    valid_tokens: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        spec: ReplaySSMConvReplayTensorSpec,
        bucket_tokens: int,
        device: torch.device | str,
    ) -> ReplaySSMConvReplayRestoreGraphState:
        select_convreplay_restore_bucket(bucket_tokens)
        device = torch.device(device)
        state_shape = (spec.layers, spec.heads_v, spec.head_dim, spec.head_dim)
        return cls(
            spec=spec,
            bucket_tokens=bucket_tokens,
            source_state=torch.zeros(state_shape, dtype=torch.float32, device=device),
            destination_state=torch.zeros(
                state_shape, dtype=torch.float32, device=device
            ),
            conv_inputs=torch.zeros(
                (spec.layers, spec.conv_dim, bucket_tokens),
                dtype=spec.conv_dtype,
                device=device,
            ),
            base_conv=torch.zeros(
                (spec.layers, spec.conv_dim, spec.conv_window),
                dtype=spec.conv_dtype,
                device=device,
            ),
            factor_g=torch.zeros(
                (spec.layers, spec.heads_v, bucket_tokens),
                dtype=spec.gate_dtype,
                device=device,
            ),
            factor_beta=torch.zeros(
                (spec.layers, spec.heads_v, bucket_tokens),
                dtype=spec.beta_dtype,
                device=device,
            ),
            endpoint_conv=torch.zeros(
                (spec.layers, spec.conv_dim, spec.conv_window),
                dtype=spec.conv_dtype,
                device=device,
            ),
        )

    def prepare(
        self,
        *,
        source_state: torch.Tensor,
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
        factor_g: torch.Tensor,
        factor_beta: torch.Tensor,
    ) -> None:
        token_length = conv_inputs.shape[-1]
        if token_length != self.bucket_tokens:
            raise ValueError("ConvReplay graph payload must match its exact shape")
        expected_state = tuple(self.source_state.shape)
        if tuple(source_state.shape) != expected_state:
            raise ValueError("ConvReplay source State shape mismatch")
        if tuple(conv_inputs.shape) != (
            self.spec.layers,
            self.spec.conv_dim,
            token_length,
        ):
            raise ValueError("ConvReplay input payload shape mismatch")
        if tuple(base_conv.shape) != tuple(self.base_conv.shape):
            raise ValueError("ConvReplay base Conv shape mismatch")
        if tuple(factor_g.shape) != (
            self.spec.layers,
            self.spec.heads_v,
            token_length,
        ) or tuple(factor_beta.shape) != tuple(factor_g.shape):
            raise ValueError("ConvReplay gating payload shape mismatch")

        self.source_state.copy_(source_state)
        self.conv_inputs.zero_()
        self.factor_g.zero_()
        self.factor_beta.zero_()
        self.conv_inputs[:, :, :token_length].copy_(conv_inputs)
        self.base_conv.copy_(base_conv)
        self.factor_g[:, :, :token_length].copy_(factor_g)
        self.factor_beta[:, :, :token_length].copy_(factor_beta)
        history = torch.cat((base_conv, conv_inputs), dim=-1)
        self.endpoint_conv.copy_(history[:, :, -self.spec.conv_window :])
        self.valid_tokens = token_length

    def prepare_payload(
        self,
        *,
        source_state: torch.Tensor,
        payload: ReplaySSMConvReplayGatheredPayload,
    ) -> None:
        self.prepare(
            source_state=source_state,
            conv_inputs=payload.conv_inputs,
            base_conv=payload.base_conv,
            factor_g=payload.factor_g,
            factor_beta=payload.factor_beta,
        )


class ReplaySSMConvReplayRestoreGraph:
    """One fixed token-bucket Arm C restore graph on the current stream."""

    def __init__(
        self,
        *,
        state: ReplaySSMConvReplayRestoreGraphState,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor,
        group_size: int = 16,
    ) -> None:
        if not state.source_state.is_cuda:
            raise ValueError("ConvReplay Restore Graph requires CUDA tensors")
        self.state = state
        self.conv_weights = conv_weights
        self.conv_bias = conv_bias
        self.group_size = group_size

        for _ in range(2):
            self._run()
        torch.cuda.synchronize(device=state.source_state.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._run()

    def _run(self) -> None:
        run_grouped_convreplay_restore(
            source_state=self.state.source_state,
            destination_state=self.state.destination_state,
            conv_inputs=self.state.conv_inputs,
            base_conv=self.state.base_conv,
            factor_g=self.state.factor_g,
            factor_beta=self.state.factor_beta,
            conv_weights=self.conv_weights,
            conv_bias=self.conv_bias,
            group_size=self.group_size,
        )

    def replay(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.graph.replay()
        return self.state.destination_state, self.state.endpoint_conv


class ReplaySSMConvReplayRestoreGraphLibrary:
    """Lazily capture exact full-chunk and tail graphs sharing one stream."""

    def __init__(
        self,
        *,
        spec: ReplaySSMConvReplayTensorSpec,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor,
        group_size: int = 16,
    ) -> None:
        self.spec = spec
        self.conv_weights = conv_weights
        self.conv_bias = conv_bias
        self.group_size = group_size
        self._graphs: dict[int, ReplaySSMConvReplayRestoreGraph] = {}
        self._capture_ms_by_length: dict[int, float] = {}

    def _graph(self, tokens: int) -> ReplaySSMConvReplayRestoreGraph:
        graph = self._graphs.get(tokens)
        if graph is None:
            started = time.perf_counter()
            state = ReplaySSMConvReplayRestoreGraphState.allocate(
                spec=self.spec,
                bucket_tokens=tokens,
                device=self.conv_weights.device,
            )
            graph = ReplaySSMConvReplayRestoreGraph(
                state=state,
                conv_weights=self.conv_weights,
                conv_bias=self.conv_bias,
                group_size=self.group_size,
            )
            self._graphs[tokens] = graph
            self._capture_ms_by_length[tokens] = (
                time.perf_counter() - started
            ) * 1000
        return graph

    def restore(
        self,
        *,
        source_state: torch.Tensor,
        payload: ReplaySSMConvReplayGatheredPayload,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        segments = split_convreplay_restore_segments(payload.token_length)
        cursor = 0
        current_state = source_state
        endpoint_conv = payload.base_conv
        for segment_tokens in segments:
            stop = cursor + segment_tokens
            graph = self._graph(segment_tokens)
            if cursor == 0:
                base_conv = payload.base_conv
            else:
                base_conv = payload.conv_inputs[
                    :, :, cursor - self.spec.conv_window : cursor
                ]
            graph.state.prepare(
                source_state=current_state,
                conv_inputs=payload.conv_inputs[:, :, cursor:stop],
                base_conv=base_conv,
                factor_g=payload.factor_g[:, :, cursor:stop],
                factor_beta=payload.factor_beta[:, :, cursor:stop],
            )
            current_state, endpoint_conv = graph.replay()
            cursor = stop
        return current_state, endpoint_conv

    def warm(self, token_lengths: tuple[int, ...]) -> None:
        """Capture every exact segment required by the planned endpoints."""
        segments = tuple(
            dict.fromkeys(
                segment_tokens
                for token_length in token_lengths
                for segment_tokens in split_convreplay_restore_segments(token_length)
            )
        )
        for segment_tokens in segments:
            self._graph(segment_tokens)

    def warm_canonical(self, max_tokens: int) -> None:
        """Capture all tail and full-chunk lengths in a bounded contract."""
        self.warm(canonical_convreplay_restore_lengths(max_tokens))

    @property
    def captured_lengths(self) -> tuple[int, ...]:
        return tuple(sorted(self._graphs))

    @property
    def capture_ms_by_length(self) -> dict[int, float]:
        return dict(sorted(self._capture_ms_by_length.items()))

    @property
    def total_capture_ms(self) -> float:
        return sum(self._capture_ms_by_length.values())
