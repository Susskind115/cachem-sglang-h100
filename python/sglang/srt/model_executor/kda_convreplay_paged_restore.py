"""Fixed-workspace KDA state recovery over the shared Factor page leases."""

import torch
import triton

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_intra import chunk_kda_fwd_intra
from sglang.kernels.ops.attention.fla.kda import RCP_LN2, kda_gate_chunk_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.mamba.convreplay_paged_restore import (
    endpoint_window_kernel, initialize_state_kernel,
)
from sglang.kernels.ops.mamba.kda_convreplay_paged import (
    mask_kda_gate_kernel, paged_kda_gates_kernel, paged_kda_kv_kernel,
)


KDA_RESTORE_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)


class _KdaPagedGraph:
    def __init__(self, pool, backend, weights, bias, tokens, small_grid):
        self.pool, self.backend = pool, backend
        self.weights, self.bias, self.tokens = weights, bias, tokens
        self.small_grid = small_grid
        spec = pool.spec
        self.pages = tokens // 16
        self.state = torch.zeros((spec.layers, spec.heads_v, spec.head_dim, spec.head_dim),
                                 device=pool.device, dtype=torch.float32)
        self.conv = torch.zeros((spec.layers, spec.conv_dim, spec.conv_window),
                                device=pool.device, dtype=torch.bfloat16)
        self.k = torch.empty((spec.layers, tokens, spec.heads_v, spec.head_dim),
                             device=pool.device, dtype=torch.bfloat16)
        self.v = torch.empty_like(self.k)
        self.fa = torch.empty((spec.layers, spec.head_dim, tokens),
                              device=pool.device, dtype=torch.bfloat16)
        self.beta = torch.empty((spec.layers, tokens, spec.heads_v),
                                device=pool.device, dtype=torch.float32)
        self.raw_gate = torch.empty((spec.layers, tokens, spec.heads_v * spec.head_dim),
                                    device=pool.device, dtype=torch.bfloat16)
        layer_weights = [backend.weights[layer] for layer in range(spec.layers)]
        self.gate_log = torch.stack([w.A_log.reshape(-1) for w in layer_weights])
        self.gate_bias = torch.stack([w.dt_bias.reshape(-1) for w in layer_weights])
        self.indices = torch.arange(spec.layers, device=pool.device, dtype=torch.int64)
        # Use the same varlen autotune key as native KDA. A separate fixed-
        # length key can choose a different cumsum reduction layout after
        # long-prefill warmup and change the reconstructed FP32 State.
        self.gate_cu_seqlens = torch.arange(spec.layers + 1, device=pool.device, dtype=torch.int32) * tokens
        chunks = torch.arange(tokens // 64, device=pool.device, dtype=torch.int32)
        layer_ids = torch.arange(spec.layers, device=pool.device, dtype=torch.int32)
        self.gate_chunk_indices = torch.stack((layer_ids.repeat_interleave(len(chunks)),
                                              chunks.repeat(spec.layers)), dim=1)
        self.metadata = torch.tensor([0] * (2 * self.pages) + [
            self.state.data_ptr(), self.conv.data_ptr(), 0, 0, self.state.stride(0)],
            device=pool.device, dtype=torch.int64)
        for _ in range(2):
            self.run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.run()

    def run(self):
        pool, spec, t, p = self.pool, self.pool.spec, self.tokens, self.pages
        initialize_state_kernel[(triton.cdiv(self.state.numel(), 1024),)](
            self.metadata, self.state, P=p, ELEMENTS=self.state.numel(),
            LAYER_ELEMENTS=spec.heads_v * spec.head_dim**2, BLOCK=1024)
        paged_kda_kv_kernel[(triton.cdiv(t, 16), spec.layers * spec.heads_v)](
            pool.conv_inputs, self.weights, self.bias, self.metadata, self.k, self.v,
            P=p, LAYERS=spec.layers, H=spec.heads_v, D=spec.head_dim,
            C=spec.conv_dim, WINDOW=spec.conv_window, T=t,
            **{f"X{i}": stride for i, stride in enumerate(pool.conv_inputs.stride())},
            WEIGHT_BF16=self.weights.dtype == torch.bfloat16)
        paged_kda_gates_kernel[(triton.cdiv(t * spec.head_dim, 256), spec.layers)](
            pool.factor_g, pool.factor_beta, self.metadata, self.fa, self.beta,
            P=p, LAYERS=spec.layers, H=spec.heads_v, D=spec.head_dim, T=t,
            **{f"G{i}": stride for i, stride in enumerate(pool.factor_g.stride())},
            **{f"B{i}": stride for i, stride in enumerate(pool.factor_beta.stride())})
        self.beta.sigmoid_()
        # Pack layers as independent sequences for the native gate reduction.
        # Its H/S/BT/varlen autotune key stays the same as ordinary KDA.
        # The small-grid choice remains based on the original per-layer span.
        # Keep the native single-layer GEMM rounding. Batched GEMM can choose
        # a different reduction algorithm at small token counts.
        for layer in range(spec.layers):
            torch.bmm(self.fa[layer].t().unsqueeze(0),
                      self.backend.weights[layer].f_b_weight.t().unsqueeze(0),
                      out=self.raw_gate[layer].unsqueeze(0))
        mask_kda_gate_kernel[(triton.cdiv(self.raw_gate.numel(), 256),)](
            self.raw_gate, self.metadata, P=p, T=t, C=spec.heads_v * spec.head_dim,
            LAYERS=spec.layers)
        g = kda_gate_chunk_cumsum(
            self.raw_gate.view(1, spec.layers * t, spec.heads_v, spec.head_dim),
            A_log=self.gate_log, dt_bias=self.gate_bias, chunk_size=64, scale=RCP_LN2,
            cu_seqlens=self.gate_cu_seqlens, chunk_indices=self.gate_chunk_indices,
            params_per_sequence=True).view(spec.layers, t, spec.heads_v, spec.head_dim)
        k = l2norm_fwd(self.k)
        w, u, _, kg, _, _ = chunk_kda_fwd_intra(
            q=k, k=k, v=self.v, gk=g, beta=self.beta,
            scale=spec.head_dim**-0.5, chunk_size=64,
            fuse_diagonal=self.small_grid, fuse_recompute=self.small_grid,
            output_qk=not self.small_grid)
        chunk_gated_delta_rule_fwd_h(k=kg, w=w, u=u, gk=g,
            initial_state=self.state, initial_state_indices=self.indices,
            save_new_value=False, use_exp2=True)
        endpoint_window_kernel[(triton.cdiv(spec.conv_dim * spec.conv_window, 256), spec.layers)](
            pool.conv_inputs, self.metadata, self.conv, P=p, LAYERS=spec.layers,
            C=spec.conv_dim, WINDOW=spec.conv_window, T=t, BLOCK=256,
            **{f"X{i}": stride for i, stride in enumerate(pool.conv_inputs.stride())},
            BASE_AT_OFFSET=True)

    def replay(self, source, base, slots, gates, length):
        # All supported spans contain >=64 tokens, so their endpoint Conv reads
        # exclusively from pages. Same-graph source/output Conv aliasing is safe:
        # preprocessing consumes the old window before the endpoint kernel runs.
        base = base.contiguous()
        p = self.pages
        values = slots + [0] * (p - len(slots)) + gates + [0] * (p - len(gates))
        values += [source.data_ptr(), base.data_ptr(), 0, length, source.stride(0)]
        host = torch.tensor(values, dtype=torch.int64, pin_memory=True)
        self.metadata.copy_(host, non_blocking=True)
        self.graph.replay()
        return self.state, self.conv


class PagedKdaRestoreLibrary:
    """Single-stream restore; outputs are borrowed until the next library call.

    Callers keep source tensors and page leases live through replay, as for GDN.
    Only the selected interval is read; no full Factor payload is assembled.
    """

    def __init__(self, pool, backend):
        spec = pool.spec
        if (not pool.conv_inputs.is_cuda or spec.conv_dim != 3 * spec.heads_v * spec.head_dim
                or spec.gate_channels != spec.head_dim or spec.conv_window not in (1, 2, 3)
                or spec.head_dim not in (16, 32, 64, 128, 256)):
            raise ValueError("Unsupported paged KDA restore geometry")
        for tensor, channels, dtype in ((pool.conv_inputs, spec.conv_dim, torch.bfloat16),
                (pool.factor_g, spec.gate_channels, torch.float32),
                (pool.factor_beta, spec.heads_v, torch.float32)):
            if (tensor.ndim != 4 or tuple(tensor.shape[1:]) != (spec.layers, channels, 16)
                    or tensor.dtype != dtype or tensor.device != pool.device
                    or any(s <= 0 for s in tensor.stride())
                    or sum((n-1)*s for n,s in zip(tensor.shape,tensor.stride())) >= 2**63):
                raise ValueError("KDA paged storage does not match its geometry")
        self.pool, self.backend = pool, backend
        self.graphs = {}
        self.weights = self.bias = None

    def _bind_weights(self):
        if self.weights is not None:
            return
        spec = self.pool.spec
        if set(self.backend.weights) != set(range(spec.layers)):
            raise RuntimeError("KDA restore requires every layer's capture weights")
        weights = [self.backend.weights[i] for i in range(spec.layers)]
        if len({w.conv_weights.dtype for w in weights}) != 1:
            raise ValueError("KDA Conv weight precision must agree across layers")
        for w in weights:
            if (w.conv_weights.shape != (spec.conv_dim, spec.conv_window + 1)
                    or w.conv_weights.dtype not in (torch.bfloat16, torch.float32)
                    or w.f_b_weight.shape != (spec.heads_v * spec.head_dim, spec.head_dim)
                    or w.f_b_weight.dtype != torch.bfloat16
                    or w.A_log.numel() != spec.heads_v or not w.A_log.is_contiguous()
                    or w.dt_bias.numel() != spec.heads_v * spec.head_dim or not w.dt_bias.is_contiguous()
                    or any(t.device != self.pool.device for t in
                           (w.conv_weights, w.f_b_weight, w.A_log, w.dt_bias))):
                raise ValueError("KDA restore weights do not match its pool")
            if w.conv_bias is not None and (
                    w.conv_bias.shape != (spec.conv_dim,) or w.conv_bias.device != self.pool.device):
                raise ValueError("KDA Conv bias does not match its pool")
        self.weights = torch.stack([w.conv_weights for w in weights]).contiguous()
        self.bias = torch.stack([w.conv_bias.float() if w.conv_bias is not None else
            torch.zeros(spec.conv_dim, device=self.pool.device) for w in weights]).contiguous()

    def _graph(self, tokens, small_grid=None):
        self._bind_weights()
        if small_grid is None:
            small_grid = (tokens // 64) * self.pool.spec.heads_v <= 256
        key = tokens, small_grid
        if key not in self.graphs:
            self.graphs[key] = _KdaPagedGraph(
                self.pool, self.backend, self.weights, self.bias, tokens, small_grid)
        return self.graphs[key]

    def warm(self, max_tokens):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
            raise ValueError("KDA restore warm length must be within [1, 8192]")
        for bucket in KDA_RESTORE_BUCKETS:
            self._graph(bucket)
            # A short tail of a long span retains the original span's
            # non-small-grid arithmetic. Warm that key before serving too.
            self._graph(bucket, small_grid=False)
            if bucket >= max_tokens:
                break

    def restore_span(self, source, base, ref, offset, length):
        pool, spec = self.pool, self.pool.spec
        pool._validate(ref)
        if pool._lifecycle(ref) in ("captured", "failed", "retired"):
            raise ValueError("KDA restore requires live completed Factor capture")
        if (type(offset) is not int or type(length) is not int or offset < 0 or length <= 0
                or offset % 64 or length % 64 or offset + length > ref.token_length):
            raise ValueError("KDA restore requires an in-range 64-token aligned span")
        d = spec.head_dim
        if (source.dtype != torch.float32 or source.device != pool.device
                or source.shape != (spec.layers, spec.heads_v, d, d)
                or source.stride()[1:] != (d*d, d, 1) or source.stride(0) <= 0
                or sum((n-1)*s for n,s in zip(source.shape,source.stride())) >= 2**63):
            raise ValueError("KDA source requires FP32 contiguous head matrices")
        if (base.dtype != torch.bfloat16 or base.device != pool.device
                or base.shape != (spec.layers, spec.conv_dim, spec.conv_window)):
            raise ValueError("KDA source Conv layout does not match its pool")
        for start in range(0, length, 8192):
            size = min(8192, length - start)
            first = (offset + start) // 16
            pages = ref.pages[first:first + size // 16]
            slots = [pool.page_slot(page) for page in pages]
            gates = [pool.gate_slot(page) for page in pages]
            if (len(pages) != size // 16
                    or any(not 0 <= slot < pool.conv_inputs.shape[0] for slot in slots)
                    or any(not 0 <= slot < min(pool.factor_g.shape[0], pool.factor_beta.shape[0])
                           for slot in gates)):
                raise ValueError("KDA restore physical pages do not cover its span")
            bucket = next(b for b in KDA_RESTORE_BUCKETS if b >= size)
            # A tail segment keeps the unsegmented native numerical path.
            small_grid = (length // 64) * spec.heads_v <= 256
            source, base = self._graph(bucket, small_grid).replay(source, base, slots, gates, size)
        return source, base
