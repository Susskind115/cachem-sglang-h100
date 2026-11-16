"""Kimi KDA payload/State adapters over the shared Full Factor ownership model."""

import torch
import triton

from sglang.kernels.ops.mamba.convreplay_paged_capture import capture_raw_kernel
from sglang.srt.mem_cache.replayssm_convreplay_kimi_adapter import (
    KimiKdaArmCAdapter, KimiKdaArmCLayerWeights,
)
from sglang.srt.model_executor.convreplay_transfer_graph import ConvReplayTransferGraph


class KimiStateTransfer:
    """Adapt native [window, channel] and shared [channel, window] Conv views."""

    def __init__(self, temporal, conv):
        self.canonical = ConvReplayTransferGraph(temporal, conv)
        self.native = ConvReplayTransferGraph(temporal, conv.transpose(-1, -2))

    def copy(self, temporal, conv, destination_t, destination_c, rows, gpu_slots=None):
        if ConvReplayTransferGraph._inner_contiguous(destination_c, 2):
            return self.canonical.copy(temporal, conv.contiguous(), destination_t,
                                       destination_c, rows, gpu_slots)
        native = destination_c.transpose(-1, -2)
        if not ConvReplayTransferGraph._inner_contiguous(native, 2):
            raise ValueError("Kimi Conv destination must have a native or canonical layout")
        return self.native.copy(temporal, conv.transpose(-1, -2).contiguous(),
                                destination_t, native, rows, gpu_slots)


class KimiFactorBackend:
    """Store QKV and low-rank gate producers; retain the existing page leases."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.weights = {}

    def capture(self, module, raw, f_a, beta):
        runtime = self.runtime
        store = runtime._full_factor_store
        layer = runtime.model_runner.req_to_token_pool.mamba2_layer_index(module.layer_idx)
        f_b = (module.fused_fg_b_proj.weight[0] if module.do_fuse_qkvbfg
               else module.f_b_proj.weight)
        weights = KimiKdaArmCLayerWeights(module.attn.conv_weights, module.attn.bias,
                                        f_b, module.A_log, module.dt_bias)
        previous = self.weights.get(layer)
        if previous is not None and (previous.conv_weights.data_ptr() != weights.conv_weights.data_ptr()
                                     or previous.f_b_weight.data_ptr() != f_b.data_ptr()):
            raise RuntimeError("Kimi Factor weights changed while the cache was live")
        self.weights[layer] = weights
        runtime.record_install_layer_weights(layer_index=layer,
            conv_weights=weights.conv_weights, conv_bias=weights.conv_bias)
        spec = store.pool.spec
        tokens = raw.shape[0]
        if (raw.shape != (tokens, spec.conv_dim) or f_a.shape != (tokens, spec.gate_channels)
                or beta.shape != (tokens, spec.heads_v) or tokens > store.slots.numel()):
            raise ValueError("Kimi Factor producer shape does not match its pool")
        # FP32 sidecars represent BF16 producers exactly, independently of State dtype.
        for source, slots, destination in ((raw, store.slots, store.raw),
                (f_a, store.gate_slots, store.g), (beta, store.gate_slots, store.beta)):
            if source.dtype != torch.bfloat16 or source.device != store.pool.device:
                raise ValueError("Kimi Factor producers must be local BF16 tensors")
            channels = source.shape[1]
            capture_raw_kernel[(triton.cdiv(tokens * channels, 256),)](
                source, slots, destination, layer, R=tokens, C=channels,
                PAGES=destination.shape[0], R0=source.stride(0), R1=source.stride(1),
                **{f"S{i}": stride for i, stride in enumerate(destination.stride())}, BLOCK=256)


class KimiPagedRestoreLibrary:
    """Functional paged KDA replay using the existing validated Arm C adapter.

    The first Kimi implementation uses eager replay. Page ownership, READY
    checks, source selection, and retirement stay in Full Factor/runtime.
    """

    def __init__(self, pool, backend):
        self.pool, self.backend = pool, backend
        self.graphs = {}

    def warm(self, max_tokens):
        if len(self.backend.weights) != self.pool.spec.layers:
            raise RuntimeError("Kimi Factor replay weights are not registered for every layer")

    def restore_span(self, temporal, conv, ref, offset, length):
        if not 0 <= offset < offset + length <= ref.token_length:
            raise ValueError("Kimi Factor restore is outside the leased span")
        if offset % 64 or length % 64:
            raise ValueError("Kimi tree-node replay requires 64-token State boundaries")
        payload = self.pool.gather(ref, token_length=offset + length)
        spec = self.pool.spec
        adapter = KimiKdaArmCAdapter(layers=spec.layers, conv_dim=spec.conv_dim,
            heads=spec.heads_v, head_dim=spec.head_dim, conv_window=spec.conv_window,
            device=self.pool.device)
        adapter.capture(token_length=length,
            conv_inputs=payload.conv_inputs[..., offset:offset+length], base_conv=conv,
            factor_f_a=payload.factor_g[..., offset:offset+length].to(torch.bfloat16),
            factor_beta=payload.factor_beta[..., offset:offset+length].to(torch.bfloat16))
        states, windows = [], []
        for layer in range(spec.layers):
            state, window = adapter.replay_layer(layer_index=layer,
                source_state=temporal[layer], source_conv=conv[layer], weights=self.backend.weights[layer])
            states.append(state)
            windows.append(window)
        return torch.stack(states), torch.stack(windows)
