"""Minimal Arm C replay adapter for Kimi KDA layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.kernels.ops.attention.fla.kda import chunk_kda


@dataclass(frozen=True)
class KimiKdaArmCLayerWeights:
    """Live weights used to reconstruct a KDA Factor without persisting K/V."""

    conv_weights: torch.Tensor
    conv_bias: torch.Tensor | None
    f_b_weight: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor


@dataclass
class KimiKdaArmCPayload:
    """Persistent inputs for replaying one KDA Factor span.

    The payload intentionally stores the low-rank forget-gate producer rather
    than the expanded [heads, key_dim, tokens] gate. D/K intermediates are
    recomputed by the KDA kernel during restore.
    """

    layers: int
    conv_dim: int
    heads: int
    head_dim: int
    conv_window: int
    token_length: int
    conv_inputs: torch.Tensor
    base_conv: torch.Tensor
    factor_f_a: torch.Tensor
    factor_beta: torch.Tensor

    def __post_init__(self) -> None:
        expected_conv = (self.layers, self.conv_dim, self.token_length)
        expected_base = (self.layers, self.conv_dim, self.conv_window)
        expected_f_a = (self.layers, self.head_dim, self.token_length)
        expected_beta = (self.layers, self.heads, self.token_length)
        shapes = {
            "conv_inputs": (tuple(self.conv_inputs.shape), expected_conv),
            "base_conv": (tuple(self.base_conv.shape), expected_base),
            "factor_f_a": (tuple(self.factor_f_a.shape), expected_f_a),
            "factor_beta": (tuple(self.factor_beta.shape), expected_beta),
        }
        for name, (actual, expected) in shapes.items():
            if actual != expected:
                raise ValueError(
                    f"Kimi Arm C payload {name} shape {actual} != {expected}"
                )
        if self.conv_inputs.dtype != torch.bfloat16:
            raise ValueError("Kimi Arm C conv payload must use BF16")
        if self.factor_f_a.dtype != torch.bfloat16:
            raise ValueError("Kimi Arm C low-rank gate payload must use BF16")
        if self.factor_beta.dtype != torch.bfloat16:
            raise ValueError("Kimi Arm C beta payload must use BF16")

    @property
    def expanded_gate_bytes(self) -> int:
        return (
            self.layers
            * self.heads
            * self.head_dim
            * self.token_length
            * torch.float32.itemsize
        )

    @property
    def gate_sidecar_bytes(self) -> int:
        return (
            self.factor_f_a.numel() * self.factor_f_a.element_size()
            + self.factor_beta.numel() * self.factor_beta.element_size()
        )

    @property
    def persistent_bytes(self) -> int:
        return (
            self.conv_inputs.numel() * self.conv_inputs.element_size()
            + self.base_conv.numel() * self.base_conv.element_size()
            + self.factor_f_a.numel() * self.factor_f_a.element_size()
            + self.factor_beta.numel() * self.factor_beta.element_size()
        )


class KimiKdaArmCAdapter:
    """Capture and replay one KDA span using the existing KDA kernels."""

    def __init__(
        self,
        *,
        layers: int,
        conv_dim: int,
        heads: int,
        head_dim: int,
        conv_window: int,
        device: torch.device,
    ) -> None:
        self.layers = int(layers)
        self.conv_dim = int(conv_dim)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.conv_window = int(conv_window)
        self.device = torch.device(device)
        self.payload: KimiKdaArmCPayload | None = None

    def capture(
        self,
        *,
        token_length: int,
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
        factor_f_a: torch.Tensor,
        factor_beta: torch.Tensor,
    ) -> KimiKdaArmCPayload:
        payload = KimiKdaArmCPayload(
            layers=self.layers,
            conv_dim=self.conv_dim,
            heads=self.heads,
            head_dim=self.head_dim,
            conv_window=self.conv_window,
            token_length=int(token_length),
            conv_inputs=conv_inputs.to(
                device=self.device, dtype=torch.bfloat16
            ).contiguous(),
            base_conv=base_conv.to(
                device=self.device, dtype=torch.bfloat16
            ).contiguous(),
            factor_f_a=factor_f_a.to(
                device=self.device, dtype=torch.bfloat16
            ).contiguous(),
            factor_beta=factor_beta.to(
                device=self.device, dtype=torch.bfloat16
            ).contiguous(),
        )
        self.payload = payload
        return payload

    def reconstruct_forget_gate(
        self,
        layer_index: int,
        weights: KimiKdaArmCLayerWeights,
    ) -> torch.Tensor:
        if self.payload is None:
            raise RuntimeError("Kimi Arm C adapter has no captured payload")
        f_a = self.payload.factor_f_a[layer_index].t()
        # Match ColumnParallelBatchedLinear: bmm([1,T,K], [1,K,H*K]).
        return torch.bmm(
            f_a.unsqueeze(0),
            weights.f_b_weight.to(device=f_a.device).unsqueeze(0).transpose(-1, -2),
        )[0]

    def replay_layer(
        self,
        *,
        layer_index: int,
        source_state: torch.Tensor,
        source_conv: torch.Tensor,
        weights: KimiKdaArmCLayerWeights,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fresh target tensors; source States may have shared readers."""
        if self.payload is None:
            raise RuntimeError("Kimi Arm C adapter has no captured payload")
        raw = self.payload.conv_inputs[layer_index].t()
        token_length = raw.shape[0]
        state = source_state.to(device=self.device).unsqueeze(0).clone(
            memory_format=torch.contiguous_format
        )
        conv_state = (
            source_conv.to(device=self.device, dtype=raw.dtype)
            .unsqueeze(0)
            .clone(memory_format=torch.contiguous_format)
        )
        if tuple(state.shape[1:]) != (
            self.heads,
            self.head_dim,
            self.head_dim,
        ):
            raise ValueError("Kimi Arm C source temporal State has the wrong shape")
        if tuple(conv_state.shape[1:]) != (self.conv_dim, self.conv_window):
            raise ValueError("Kimi Arm C source conv State has the wrong shape")

        split = self.conv_dim // 3
        q, k, v = raw.t().split(split, dim=0)
        q_weight, k_weight, v_weight = weights.conv_weights.split(split, dim=0)
        q_conv_state, k_conv_state, v_conv_state = conv_state.split(
            split, dim=1
        )
        if weights.conv_bias is None:
            q_bias = k_bias = v_bias = None
        else:
            q_bias, k_bias, v_bias = weights.conv_bias.split(split, dim=0)

        cache_index = torch.tensor([0], device=self.device)
        has_initial_state = torch.tensor([True], device=self.device)
        query_start_loc = torch.tensor(
            [0, token_length], dtype=torch.int32, device=self.device
        )
        seq_lens_cpu = [token_length]
        common_conv = {
            "activation": "silu",
            "conv_states": q_conv_state,
            "has_initial_state": has_initial_state,
            "cache_indices": cache_index,
            "query_start_loc": query_start_loc,
            "seq_lens_cpu": seq_lens_cpu,
        }
        q = causal_conv1d_fn(q, q_weight, q_bias, **common_conv).transpose(0, 1)
        common_conv["conv_states"] = k_conv_state
        k = causal_conv1d_fn(k, k_weight, k_bias, **common_conv).transpose(0, 1)
        common_conv["conv_states"] = v_conv_state
        v = causal_conv1d_fn(v, v_weight, v_bias, **common_conv).transpose(0, 1)
        q = q.unflatten(-1, (-1, self.head_dim)).unsqueeze(0)
        k = k.unflatten(-1, (-1, self.head_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, self.head_dim)).unsqueeze(0)

        forget_gate = self.reconstruct_forget_gate(layer_index, weights)
        gate = (
            forget_gate.unflatten(-1, (-1, self.head_dim))
            .unsqueeze(0)
            .contiguous()
        )
        beta = self.payload.factor_beta[layer_index].t()
        beta = beta.reshape(1, token_length, self.heads).float().sigmoid()
        chunk_kda(
            q=q,
            k=k,
            v=v,
            g=gate,
            beta=beta,
            initial_state=state,
            initial_state_indices=cache_index,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=torch.tensor(
                [0, token_length], dtype=torch.int32, device=self.device
            ),
            A_log=weights.A_log.to(device=self.device),
            dt_bias=weights.dt_bias.to(device=self.device),
        )
        return state[0], conv_state[0]
