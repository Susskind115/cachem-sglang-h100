"""Live-forward capture adapter for Arm C ConvReplay Factors."""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayFactorRef,
    ReplaySSMConvReplayPhysicalFactorPool,
)


def _gdn_gating(a_log, a, b, dt_bias):
    """Use the production kernel on CUDA and the same formula on CPU tests."""
    if a.is_cuda:
        from sglang.kernels.ops.attention.fla.fused_gdn_gating import (
            fused_gdn_gating,
        )

        return fused_gdn_gating(a_log, a, b, dt_bias)
    return (
        -torch.exp(a_log.float())
        * torch.nn.functional.softplus(a.float() + dt_bias.float()),
        torch.sigmoid(b.float()),
    )


class ReplaySSMConvReplayLiveCaptureSession:
    """Collect per-layer live GDN outputs into one physical Arm C chain."""

    def __init__(
        self,
        *,
        pool: ReplaySSMConvReplayPhysicalFactorPool,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        active_token_start: int | None = None,
    ) -> None:
        self.pool = pool
        self.descriptor = descriptor
        if active_token_start is None:
            active_token_start = descriptor.source.token_length
        self.active_token_start = int(active_token_start)
        if self.active_token_start < 0:
            raise ValueError("ConvReplay active token start must be non-negative")
        self.ref = pool.reserve(descriptor)
        self.profile_cpu_started = None
        self.profile_gpu_started = None
        self._captured_layers: set[int] = set()
        self.source_state = torch.empty(
            (
                pool.spec.layers,
                pool.spec.heads_v,
                pool.spec.head_dim,
                pool.spec.head_dim,
            ),
            dtype=torch.float32,
            device=pool.device,
        )
        self.source_conv = torch.empty(
            (
                pool.spec.layers,
                pool.spec.conv_dim,
                pool.spec.conv_window,
            ),
            dtype=pool.spec.conv_dtype,
            device=pool.device,
        )
        self.conv_weights = torch.empty(
            (
                pool.spec.layers,
                pool.spec.conv_dim,
                pool.spec.conv_window + 1,
            ),
            dtype=pool.spec.conv_dtype,
            device=pool.device,
        )
        self.conv_bias = torch.zeros(
            (pool.spec.layers, pool.spec.conv_dim),
            dtype=pool.spec.conv_dtype,
            device=pool.device,
        )

    def capture_layer(
        self,
        *,
        layer_id: int,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        source_conv_window: torch.Tensor,
        source_state: torch.Tensor | None = None,
        conv_weights: torch.Tensor | None = None,
        conv_bias: torch.Tensor | None = None,
    ) -> None:
        if layer_id in self._captured_layers:
            raise ValueError("ConvReplay layer captured twice")
        self._capture_layer(
            layer_id=layer_id,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            a_log=a_log,
            dt_bias=dt_bias,
            source_conv_window=source_conv_window,
            source_state=source_state,
            conv_weights=conv_weights,
            conv_bias=conv_bias,
        )
        self._captured_layers.add(layer_id)

    def capture_layers_for_replay(self, layer_inputs) -> None:
        """Capture/replay the fixed per-layer writes without lifecycle updates.

        The caller must warm the production kernels first and keep both input
        tensors and typed pool storage fixed across CUDA Graph capture/replay.
        Lifecycle bookkeeping is intentionally outside this method because a
        graph replay repeats the same layer ids.
        """
        for item in layer_inputs:
            self._capture_layer(**item)

    def mark_all_layers_captured(self) -> None:
        """Publish lifecycle completion after a graph replay path."""
        self._captured_layers.update(range(self.pool.spec.layers))

    def _capture_layer(
        self,
        *,
        layer_id: int,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        source_conv_window: torch.Tensor,
        source_state: torch.Tensor | None = None,
        conv_weights: torch.Tensor | None = None,
        conv_bias: torch.Tensor | None = None,
    ) -> None:
        token_length = self.descriptor.token_length
        source_offset = self.descriptor.source.token_length - self.active_token_start
        stop_offset = self.descriptor.stop.token_length - self.active_token_start
        if source_offset < 0 or stop_offset <= source_offset:
            raise ValueError("live Factor span is outside the active token window")
        if stop_offset > int(mixed_qkv.shape[0]):
            raise ValueError("live active suffix is shorter than the Factor span")
        mixed_qkv = mixed_qkv[source_offset:stop_offset]
        a = a[source_offset:stop_offset]
        b = b[source_offset:stop_offset]
        if tuple(mixed_qkv.shape) != (token_length, self.pool.spec.conv_dim):
            raise ValueError(
                f"live mixed_qkv shape {tuple(mixed_qkv.shape)} does not match "
                f"({token_length}, {self.pool.spec.conv_dim})"
            )
        if tuple(a.shape) != (token_length, self.pool.spec.heads_v):
            raise ValueError("live gating input a has the wrong shape")
        if tuple(b.shape) != tuple(a.shape):
            raise ValueError("live gating inputs a and b have different shapes")
        if source_conv_window.ndim == 2:
            source_conv_window = source_conv_window.unsqueeze(0)
        if tuple(source_conv_window.shape) != (
            1,
            self.pool.spec.conv_dim,
            self.pool.spec.conv_window,
        ):
            raise ValueError("live source convolution window has the wrong shape")
        if source_state is not None and tuple(source_state.shape) != (
            self.pool.spec.heads_v,
            self.source_state.shape[-2],
            self.source_state.shape[-1],
        ):
            raise ValueError("live source recurrent State has the wrong shape")
        if conv_weights is not None and tuple(conv_weights.shape) != (
            self.pool.spec.conv_dim,
            self.pool.spec.conv_window + 1,
        ):
            raise ValueError("live convolution weights have the wrong shape")
        if conv_bias is not None and tuple(conv_bias.shape) != (
            self.pool.spec.conv_dim,
        ):
            raise ValueError("live convolution bias has the wrong shape")
        if mixed_qkv.device != self.pool.device:
            raise ValueError("live capture device does not match the typed pool")

        raw_inputs = mixed_qkv.t().contiguous()
        layer_id = int(layer_id)
        if source_state is not None:
            self.source_state[layer_id].copy_(source_state)
        self.source_conv[layer_id].copy_(source_conv_window[0])
        if conv_weights is not None:
            self.conv_weights[layer_id].copy_(conv_weights)
        if conv_bias is not None:
            self.conv_bias[layer_id].copy_(conv_bias)
        factor_g, factor_beta = _gdn_gating(a_log, a, b, dt_bias)
        # fused_gdn_gating returns [1, tokens, heads] on CUDA.
        factor_g = factor_g.squeeze(0).t().contiguous().to(
            self.pool.spec.gate_dtype
        )
        factor_beta = factor_beta.squeeze(0).t().contiguous().to(
            self.pool.spec.beta_dtype
        )
        self.pool.write_layer(
            self.ref,
            layer_id=layer_id,
            conv_inputs=raw_inputs,
            base_conv=source_conv_window[0].contiguous(),
            factor_g=factor_g,
            factor_beta=factor_beta,
        )

    def finish(self) -> ReplaySSMConvReplayFactorRef:
        expected = set(range(self.pool.spec.layers))
        if self._captured_layers != expected:
            missing = sorted(expected - self._captured_layers)
            raise RuntimeError(
                f"ConvReplay capture is incomplete; missing layers {missing}"
            )
        return self.ref
