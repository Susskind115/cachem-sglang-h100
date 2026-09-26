"""Fixed-address state-only graphs consuming Arm C pages without a gather."""

import torch
import triton

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.mamba.convreplay_paged_restore import (
    endpoint_window_kernel,
    initialize_state_kernel,
    paged_kv_kernel,
)
from sglang.srt.model_executor.gdn_convreplay_restore_graph import (
    canonical_convreplay_restore_lengths,
    split_convreplay_restore_segments,
)


class _PagedGraph:
    def __init__(self, pool, weights, bias, tokens):
        self.pool, self.weights, self.bias = pool, weights, bias
        self.tokens = tokens
        self.pages = 32
        spec = pool.spec
        self.state = torch.zeros(
            (spec.layers, spec.heads_v, spec.head_dim, spec.head_dim),
            device=pool.device,
            dtype=torch.float32,
        )
        self.conv = torch.zeros(
            (spec.layers, spec.conv_dim, spec.conv_window),
            device=pool.device,
            dtype=torch.bfloat16,
        )
        self.k = torch.empty(
            (spec.layers, tokens, spec.heads_v // 2, spec.head_dim),
            device=pool.device,
            dtype=torch.bfloat16,
        )
        self.v = torch.empty(
            (spec.layers, tokens, spec.heads_v, spec.head_dim),
            device=pool.device,
            dtype=torch.bfloat16,
        )
        self.g = torch.empty(
            (spec.layers, tokens, spec.heads_v), device=pool.device, dtype=torch.float32
        )
        self.beta = torch.empty_like(self.g, dtype=spec.beta_dtype)
        self.indices = torch.arange(spec.layers, device=pool.device, dtype=torch.int32)
        metadata = [0] * (2 * self.pages) + [
            self.state.data_ptr(),
            self.conv.data_ptr(),
            0,
            0,
            self.state.stride(0),
        ]
        self.metadata = torch.tensor(metadata, device=pool.device, dtype=torch.int64)
        for _ in range(2):
            self.run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.run()

    def run(self):
        spec, tokens, p = self.pool.spec, self.tokens, self.pages
        initialize_state_kernel[(triton.cdiv(self.state.numel(), 1024),)](
            self.metadata,
            self.state,
            P=p,
            ELEMENTS=self.state.numel(),
            LAYER_ELEMENTS=spec.heads_v * spec.head_dim**2,
            BLOCK=1024,
        )
        paged_kv_kernel[(triton.cdiv(tokens, 16), spec.layers * spec.heads_v)](
            self.pool.conv_inputs,
            self.pool.factor_g,
            self.pool.factor_beta,
            self.weights,
            self.bias,
            self.metadata,
            self.k,
            self.v,
            self.g,
            self.beta,
            P=p,
            LAYERS=spec.layers,
            H=spec.heads_v,
            D=spec.head_dim,
            C=spec.conv_dim,
            WINDOW=spec.conv_window,
            T=tokens,
            BT=16,
            BD=triton.next_power_of_2(spec.head_dim),
            num_warps=4,
        )
        g = chunk_local_cumsum(self.g, chunk_size=64)
        self.normalized_k = l2norm_fwd(self.k)
        w, u, _ = chunk_gated_delta_rule_fwd_intra(
            k=self.normalized_k, v=self.v, g=g, beta=self.beta
        )
        chunk_gated_delta_rule_fwd_h(
            k=self.normalized_k,
            w=w,
            u=u,
            g=g,
            initial_state=self.state,
            initial_state_indices=self.indices,
            save_new_value=False,
            update_state=True,
        )
        endpoint_window_kernel[
            (triton.cdiv(spec.conv_dim * spec.conv_window, 256), spec.layers)
        ](
            self.pool.conv_inputs,
            self.metadata,
            self.conv,
            P=p,
            LAYERS=spec.layers,
            C=spec.conv_dim,
            WINDOW=spec.conv_window,
            T=tokens,
            BLOCK=256,
        )

    def replay(self, source, base, slots, gate_slots, offset):
        p = self.pages
        metadata = (
            slots + [0] * (p - len(slots)) + gate_slots + [0] * (p - len(gate_slots))
        )
        metadata += [
            source.data_ptr(),
            base.data_ptr(),
            offset,
            self.tokens,
            source.stride(0),
        ]
        # Fresh pinned storage avoids overwriting an in-flight metadata upload.
        host = torch.tensor(metadata, dtype=torch.int64, pin_memory=True)
        self.metadata.copy_(host, non_blocking=True)
        self.graph.replay()
        return self.state, self.conv


class PagedConvReplayRestoreLibrary:
    def __init__(self, pool, weights, bias):
        spec = pool.spec
        if (
            not pool.conv_inputs.is_cuda
            or spec.conv_dim != 2 * spec.heads_v * spec.head_dim
        ):
            raise ValueError("Paged restore requires the CUDA GDN Q:K:V=1:1:2 shape")
        if spec.heads_v % 2 or spec.conv_window not in (1, 2, 3):
            raise ValueError("Unsupported paged GDN geometry")
        if weights.dtype != torch.bfloat16:
            raise ValueError("Paged restore requires BF16 conv weights")
        if (
            weights.shape != (spec.layers, spec.conv_dim, spec.conv_window + 1)
            or bias.shape != (spec.layers, spec.conv_dim)
            or weights.device != pool.device
            or bias.device != pool.device
            or not weights.is_contiguous()
            or not bias.is_contiguous()
        ):
            raise ValueError("Paged restore conv weights do not match the pool")
        self.pool, self.weights, self.bias = pool, weights, bias
        self.graphs = {}

    def warm(self, max_tokens):
        for length in canonical_convreplay_restore_lengths(max_tokens):
            for tokens in split_convreplay_restore_segments(length):
                self._graph(tokens)

    def _graph(self, tokens):
        if tokens not in self.graphs:
            self.graphs[tokens] = _PagedGraph(
                self.pool, self.weights, self.bias, tokens
            )
        return self.graphs[tokens]

    def restore(self, source, ref):
        pool = self.pool
        pool._validate(ref)
        d = pool.spec.head_dim
        if (
            source.dtype != torch.float32
            or source.stride()[1:] != (d * d, d, 1)
            or source.device != pool.device
            or source.shape != (pool.spec.layers, pool.spec.heads_v, d, d)
        ):
            raise ValueError(
                "Paged source State requires FP32 contiguous head matrices"
            )
        length = ref.token_length
        if length > 512:
            raise ValueError("Paged restore length exceeds the existing split contract")
        slots = [pool.page_slot(page) for page in ref.pages]
        gates = [pool.gate_slot(page) for page in ref.pages]
        base = (
            pool._conv_windows.window(ref.source_window)
            if pool._conv_windows is not None and ref.source_window is not None
            else pool.base_conv[gates[0]]
        )
        if not base.is_contiguous():
            raise ValueError("Paged restore requires a contiguous source Conv window")
        offset = 0
        for tokens in split_convreplay_restore_segments(length):
            source, conv = self._graph(tokens).replay(
                source, base, slots, gates, offset
            )
            offset += tokens
        return source, conv
