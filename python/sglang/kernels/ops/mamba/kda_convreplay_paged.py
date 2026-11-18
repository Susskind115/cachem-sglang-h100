"""Paged KDA restore inputs, using the shared Arm C page/metadata contract."""

import triton
import triton.language as tl

from sglang.kernels.ops.mamba.convreplay_paged_restore import (
    _read_input, paged_element_offset,
)


@triton.jit
def paged_kda_kv_kernel(
    X, Weights, Bias, Meta, K, V,
    P: tl.constexpr, LAYERS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    C: tl.constexpr, WINDOW: tl.constexpr, T: tl.constexpr,
    X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr, X3: tl.constexpr,
    WEIGHT_BF16: tl.constexpr, BT: tl.constexpr = 16,
):
    lh = tl.program_id(1)
    layer, head = lh // H, lh % H
    t = tl.program_id(0) * BT + tl.arange(0, BT)[None, :]
    d = tl.arange(0, D)[:, None]
    offset = tl.load(Meta + 2 * P + 2)
    length = tl.load(Meta + 2 * P + 3)
    valid = (t < T) & (t < length) & (d < D)
    for part in tl.static_range(2):
        channel = (part + 1) * H * D + head * D + d
        value = tl.load(Bias + layer * C + channel, d < D, other=0).to(tl.float32)
        value = tl.broadcast_to(value, (D, BT))
        for tap in tl.static_range(WINDOW + 1):
            x = _read_input(X, Meta, layer, channel, offset + t - WINDOW + tap,
                valid, P, C, LAYERS, WINDOW, X0, X1, X2, X3, True)
            w = tl.load(Weights + (layer * C + channel) * (WINDOW + 1) + tap,
                        d < D, other=0).to(tl.float32)
            product = x * w
            if WEIGHT_BF16:
                product = product.to(tl.bfloat16).to(tl.float32)
            value += product
        value = value / (1 + tl.exp(-value))
        address = ((layer.to(tl.int64) * T + t) * H + head) * D + d
        if part == 0:
            tl.store(K + address, tl.where(valid, value, 0), (t < T) & (d < D))
        else:
            tl.store(V + address, tl.where(valid, value, 0), (t < T) & (d < D))


@triton.jit
def paged_kda_gates_kernel(
    G, Beta, Meta, FA, OutBeta,
    P: tl.constexpr, LAYERS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    T: tl.constexpr, G0: tl.constexpr, G1: tl.constexpr, G2: tl.constexpr, G3: tl.constexpr,
    B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr, B3: tl.constexpr,
    BLOCK: tl.constexpr = 256,
):
    layer = tl.program_id(1)
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel, t = index // T, index % T
    offset = tl.load(Meta + 2 * P + 2)
    length = tl.load(Meta + 2 * P + 3)
    token = offset + t
    valid = (channel < D) & (t < length)
    slot = tl.load(Meta + P + token // 16, valid, other=0)
    fa = tl.load(G + paged_element_offset(slot, layer, channel, token % 16,
                 G0, G1, G2, G3), valid, other=0)
    tl.store(FA + layer.to(tl.int64) * D * T + index, fa, channel < D)
    beta_valid = valid & (channel < H)
    beta = tl.load(Beta + paged_element_offset(slot, layer, channel, token % 16,
                   B0, B1, B2, B3), beta_valid, other=0).to(tl.float32)
    # Keep the native PyTorch sigmoid rounding in the graph. -inf pads to zero.
    beta = tl.where(beta_valid, beta, -float("inf"))
    tl.store(OutBeta + (layer.to(tl.int64) * T + t) * H + channel,
             beta, channel < H)


@triton.jit
def mask_kda_gate_kernel(Gate, Meta, P: tl.constexpr, T: tl.constexpr,
                         C: tl.constexpr, BLOCK: tl.constexpr = 256,
                         LAYERS: tl.constexpr = 1):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(Meta + 2 * P + 3)
    # Raw forget gate -inf activates to log-decay 0: padded chunks are identity.
    tl.store(Gate + index, -float("inf"),
             (index < LAYERS * T * C) & ((index // C) % T >= length))
