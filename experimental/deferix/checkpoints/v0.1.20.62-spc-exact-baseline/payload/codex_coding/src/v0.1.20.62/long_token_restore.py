"""Single-replay, token-addressed GDN State restore for spans up to 8192."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.mamba.convreplay_paged_restore import initialize_state_kernel
from sglang.srt.model_executor.gdn_convreplay_paged_restore import _PagedGraph


RESTORE_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


@triton.jit
def _read_token(
    X,
    Slots,
    Meta,
    layer,
    channel,
    token,
    valid,
    C: tl.constexpr,
    CAP: tl.constexpr,
    WINDOW: tl.constexpr,
    P: tl.constexpr,
):
    slot = tl.load(Slots + tl.maximum(token, 0), mask=valid & (token >= 0), other=0)
    value = tl.load(
        X + (layer * C + channel) * CAP + slot,
        mask=valid & (token >= 0),
        other=0,
    ).to(tl.float32)
    base = tl.load(Meta + 2 * P + 1).to(tl.pointer_type(tl.bfloat16))
    history = tl.load(
        base + (layer * C + channel) * WINDOW + token + WINDOW,
        mask=valid & (token < 0) & (token >= -WINDOW),
        other=0,
    ).to(tl.float32)
    return value + history


@triton.jit
def _token_kv(
    X,
    G,
    Beta,
    Weights,
    Bias,
    Slots,
    Meta,
    K,
    V,
    OutG,
    OutBeta,
    P: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    CAP: tl.constexpr,
    WINDOW: tl.constexpr,
    T: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    layer, head = tl.program_id(1) // H, tl.program_id(1) % H
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    length = tl.load(Meta + 2 * P + 3).to(tl.int32)
    valid = (t[:, None] < length) & (d[None, :] < D)
    token = t[:, None]

    channel = H * D + head * D + d[None, :]
    value = tl.load(Bias + layer * C + channel, mask=d[None, :] < D, other=0).to(
        tl.float32
    )
    value = tl.broadcast_to(value, (BT, BD))
    for tap in tl.static_range(WINDOW + 1):
        x = _read_token(
            X, Slots, Meta, layer, channel, token - WINDOW + tap,
            valid, C, CAP, WINDOW, P,
        )
        w = tl.load(
            Weights + (layer * C + channel) * (WINDOW + 1) + tap,
            mask=d[None, :] < D,
            other=0,
        ).to(tl.float32)
        value += (x * w).to(tl.bfloat16).to(tl.float32)
    value = value / (1 + tl.exp(-value))
    # Mask after projection: even a non-finite bias/weight cannot contaminate padding.
    tl.store(
        V + ((layer * T + t[:, None]) * H + head) * D + d[None, :],
        tl.where(valid, value, 0),
        mask=(t[:, None] < T) & (d[None, :] < D),
    )

    if head % 2 == 0:
        channel = H // 2 * D + head // 2 * D + d[None, :]
        value = tl.load(Bias + layer * C + channel, mask=d[None, :] < D, other=0).to(
            tl.float32
        )
        value = tl.broadcast_to(value, (BT, BD))
        for tap in tl.static_range(WINDOW + 1):
            x = _read_token(
                X, Slots, Meta, layer, channel, token - WINDOW + tap,
                valid, C, CAP, WINDOW, P,
            )
            w = tl.load(
                Weights + (layer * C + channel) * (WINDOW + 1) + tap,
                mask=d[None, :] < D,
                other=0,
            ).to(tl.float32)
            value += (x * w).to(tl.bfloat16).to(tl.float32)
        value = value / (1 + tl.exp(-value))
        tl.store(
            K + ((layer * T + t[:, None]) * (H // 2) + head // 2) * D + d[None, :],
            tl.where(valid, value, 0),
            mask=(t[:, None] < T) & (d[None, :] < D),
        )

    slot = tl.load(Slots + t, mask=(t < T) & (t < length), other=0)
    gate = tl.load(
        G + (layer * H + head) * CAP + slot,
        mask=(t < T) & (t < length),
        other=0,
    )
    beta = tl.load(
        Beta + (layer * H + head) * CAP + slot,
        mask=(t < T) & (t < length),
        other=0,
    )
    tl.store(OutG + (layer * T + t) * H + head, gate, mask=t < T)
    tl.store(OutBeta + (layer * T + t) * H + head, beta, mask=t < T)


@triton.jit
def _token_window(
    X,
    Slots,
    Meta,
    Out,
    P: tl.constexpr,
    C: tl.constexpr,
    CAP: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel, column = i // WINDOW, i % WINDOW
    length = tl.load(Meta + 2 * P + 3).to(tl.int32)
    value = _read_token(
        X, Slots, Meta, layer, channel, length - WINDOW + column,
        channel < C, C, CAP, WINDOW, P,
    )
    tl.store(Out + layer * C * WINDOW + i, value, mask=channel < C)


class _LongTokenGraph(_PagedGraph):
    def __init__(self, pool, weights, bias, tokens, slots):
        self.slots = slots
        super().__init__(pool, weights, bias, tokens)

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
        _token_kv[(triton.cdiv(tokens, 16), spec.layers * spec.heads_v)](
            self.pool.conv_inputs,
            self.pool.factor_g,
            self.pool.factor_beta,
            self.weights,
            self.bias,
            self.slots,
            self.metadata,
            self.k,
            self.v,
            self.g,
            self.beta,
            P=p,
            H=spec.heads_v,
            D=spec.head_dim,
            C=spec.conv_dim,
            CAP=self.pool.conv_inputs.shape[-1],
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
        _token_window[(triton.cdiv(spec.conv_dim * spec.conv_window, 256), spec.layers)](
            self.pool.conv_inputs,
            self.slots,
            self.metadata,
            self.conv,
            P=p,
            C=spec.conv_dim,
            CAP=self.pool.conv_inputs.shape[-1],
            WINDOW=spec.conv_window,
            BLOCK=256,
        )

    def replay_token(self, source, base, length):
        metadata = [0] * (2 * self.pages) + [
            source.data_ptr(),
            base.data_ptr(),
            0,
            length,
            source.stride(0),
        ]
        host = torch.tensor(metadata, dtype=torch.int64, pin_memory=True)
        self.metadata.copy_(host, non_blocking=True)
        self.graph.replay()
        return self.state, self.conv


class LongTokenRestoreLibrary:
    """Prewarmed per-segment buckets; longer restores chain existing graph outputs.

    Call on one CUDA stream; source/base and the pool must remain resident until
    the queued replay finishes. Caller owns synchronization across streams.
    """

    def __init__(self, pool, weights, bias, max_tokens=8192):
        spec = pool.spec
        if not isinstance(max_tokens, int) or not 1 <= max_tokens <= 8192:
            raise ValueError("max_tokens must be within [1, 8192]")
        capacity = pool.conv_inputs.shape[-1]
        if (
            not pool.conv_inputs.is_cuda
            or pool.conv_inputs.device != pool.device
            or spec.conv_dim != 2 * spec.heads_v * spec.head_dim
            or spec.heads_v % 2
            or spec.head_dim > 256
            or spec.conv_window not in (1, 2, 3)
            or pool.conv_inputs.shape != (spec.layers, spec.conv_dim, capacity)
            or pool.conv_inputs.dtype != torch.bfloat16
            or pool.conv_inputs.stride() != (spec.conv_dim * capacity, capacity, 1)
            or pool.factor_g.shape != (spec.layers, spec.heads_v, capacity)
            or pool.factor_g.dtype != torch.float32
            or pool.factor_g.device != pool.device
            or pool.factor_g.stride() != (spec.heads_v * capacity, capacity, 1)
            or pool.factor_beta.shape != (spec.layers, spec.heads_v, capacity)
            or pool.factor_beta.dtype != spec.beta_dtype
            or pool.factor_beta.device != pool.device
            or pool.factor_beta.stride() != (spec.heads_v * capacity, capacity, 1)
            or weights.dtype != torch.bfloat16
            or bias.dtype != torch.bfloat16
            or weights.device != pool.device
            or bias.device != pool.device
            or weights.shape != (spec.layers, spec.conv_dim, spec.conv_window + 1)
            or bias.shape != (spec.layers, spec.conv_dim)
            or not weights.is_contiguous()
            or not bias.is_contiguous()
        ):
            raise ValueError("Unsupported token-addressed GDN pool or convolution")
        self.pool, self.weights, self.bias = pool, weights, bias
        self.max_tokens = max_tokens
        self.slots = torch.empty(max_tokens, device=pool.device, dtype=torch.int64)
        self.graphs = {}

    def warm(self):
        for bucket in RESTORE_BUCKETS:
            self._graph(bucket)
            if bucket >= self.max_tokens:
                break

    def _graph(self, bucket):
        if bucket not in self.graphs:
            self.graphs[bucket] = _LongTokenGraph(
                self.pool, self.weights, self.bias, bucket, self.slots
            )
        return self.graphs[bucket]

    def restore(self, source, base, token_slots):
        from factor_restore_segments import restore_segments

        length = len(token_slots)
        if not 1 <= length <= self.pool.conv_inputs.shape[-1]:
            raise ValueError("Token restore length is outside the Factor arena")
        if min(token_slots) < 0 or max(token_slots) >= self.pool.conv_inputs.shape[-1]:
            raise ValueError("Token restore index is outside the Factor arena")
        segments = restore_segments(length, self.max_tokens)
        if any(bucket not in self.graphs for _, _, bucket in segments):
            raise RuntimeError("Restore bucket is not captured; call warm() first")
        for start, size, _ in segments:
            source, base = self._restore_one(source, base, token_slots[start:start+size])
        return source, base

    def _restore_one(self, source, base, token_slots):
        length = len(token_slots)
        if not 1 <= length <= self.max_tokens:
            raise ValueError(f"Token restore length must be within [1, {self.max_tokens}]")
        bucket = next(value for value in RESTORE_BUCKETS if value >= length)
        if bucket not in self.graphs:
            raise RuntimeError("Restore bucket is not captured; call warm() first")
        if min(token_slots) < 0 or max(token_slots) >= self.pool.conv_inputs.shape[-1]:
            raise ValueError("Token restore index is outside the Factor arena")
        spec = self.pool.spec
        d = spec.head_dim
        if (
            source.dtype != torch.float32
            or source.device != self.pool.device
            or source.shape != (spec.layers, spec.heads_v, d, d)
            or source.stride()[1:] != (d * d, d, 1)
        ):
            raise ValueError("Token restore requires FP32 contiguous head matrices")
        if (
            base.dtype != torch.bfloat16
            or base.device != self.pool.device
            or base.shape != (spec.layers, spec.conv_dim, spec.conv_window)
        ):
            raise ValueError("Token restore base window has the wrong shape or dtype")
        graph = self.graphs[bucket]
        # In a repeated restore, the caller may pass this graph's own output.
        # Window shifting reads neighboring columns, so an aliased output races.
        if base.data_ptr() == graph.conv.data_ptr():
            base = base.clone()
        else:
            base = base.contiguous()
        host = torch.tensor(token_slots, dtype=torch.int64, pin_memory=True)
        self.slots[:length].copy_(host, non_blocking=True)
        return graph.replay_token(source, base, length)
