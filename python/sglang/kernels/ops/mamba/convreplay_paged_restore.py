"""Direct paged Arm C preprocessing for state-only GDN recovery."""

import triton
import triton.language as tl


@triton.jit
def _read_input(
    X,
    Meta,
    layer,
    channel,
    token,
    valid,
    P: tl.constexpr,
    C: tl.constexpr,
    LAYERS: tl.constexpr,
    WINDOW: tl.constexpr,
):
    slot = tl.load(
        Meta + tl.maximum(token, 0) // 16, mask=valid & (token >= 0), other=0
    )
    value = tl.load(
        X + ((slot * LAYERS + layer) * C + channel) * 16 + token % 16,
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
def paged_kv_kernel(
    X,
    G,
    Beta,
    Weights,
    Bias,
    Meta,
    K,
    V,
    OutG,
    OutBeta,
    P: tl.constexpr,
    LAYERS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    WINDOW: tl.constexpr,
    T: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    head_layer = tl.program_id(1)
    layer, head = head_layer // H, head_layer % H
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    offset = tl.load(Meta + 2 * P + 2).to(tl.int32)
    length = tl.load(Meta + 2 * P + 3).to(tl.int32)
    valid = (t[:, None] < T) & (t[:, None] < length) & (d[None, :] < D)
    token = offset + t[:, None]
    channel_v = H * D + head * D + d[None, :]
    value = tl.load(Bias + layer * C + channel_v, d[None, :] < D, other=0).to(
        tl.float32
    )
    value = tl.broadcast_to(value, (BT, BD))
    for tap in tl.static_range(WINDOW + 1):
        x = _read_input(
            X, Meta, layer, channel_v, token - WINDOW + tap, valid, P, C, LAYERS, WINDOW
        )
        w = tl.load(
            Weights + (layer * C + channel_v) * (WINDOW + 1) + tap,
            d[None, :] < D,
            other=0,
        ).to(tl.float32)
        # The existing conv rounds the BF16 product before FP32 accumulation.
        value += (x * w).to(tl.bfloat16).to(tl.float32)
    value = value / (1 + tl.exp(-value))
    tl.store(
        V + ((layer * T + t[:, None]) * H + head) * D + d[None, :],
        value,
        (t[:, None] < T) & (d[None, :] < D),
    )
    if head % 2 == 0:
        channel_k = H // 2 * D + head // 2 * D + d[None, :]
        key = tl.load(Bias + layer * C + channel_k, d[None, :] < D, other=0).to(
            tl.float32
        )
        key = tl.broadcast_to(key, (BT, BD))
        for tap in tl.static_range(WINDOW + 1):
            x = _read_input(
                X,
                Meta,
                layer,
                channel_k,
                token - WINDOW + tap,
                valid,
                P,
                C,
                LAYERS,
                WINDOW,
            )
            w = tl.load(
                Weights + (layer * C + channel_k) * (WINDOW + 1) + tap,
                d[None, :] < D,
                other=0,
            ).to(tl.float32)
            key += (x * w).to(tl.bfloat16).to(tl.float32)
        key = key / (1 + tl.exp(-key))
        # Keep normalization in the existing kernel to preserve reduction order.
        tl.store(
            K + ((layer * T + t[:, None]) * (H // 2) + head // 2) * D + d[None, :],
            key,
            (t[:, None] < T) & (d[None, :] < D),
        )
    gate_slot = tl.load(Meta + P + (offset + t) // 16, (t < T) & (t < length), other=0)
    gate_address = ((gate_slot * LAYERS + layer) * H + head) * 16 + (offset + t) % 16
    g = tl.load(G + gate_address, (t < T) & (t < length), other=0)
    beta = tl.load(Beta + gate_address, (t < T) & (t < length), other=0)
    tl.store(OutG + (layer * T + t) * H + head, g, t < T)
    tl.store(OutBeta + (layer * T + t) * H + head, beta, t < T)


@triton.jit
def initialize_state_kernel(
    Meta,
    Destination,
    P: tl.constexpr,
    ELEMENTS: tl.constexpr,
    LAYER_ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    source = tl.load(Meta + 2 * P).to(tl.pointer_type(tl.float32))
    stride = tl.load(Meta + 2 * P + 4)
    source_index = index // LAYER_ELEMENTS * stride + index % LAYER_ELEMENTS
    value = tl.load(source + source_index, index < ELEMENTS, other=0)
    tl.store(Destination + index, value, index < ELEMENTS)


@triton.jit
def endpoint_window_kernel(
    X,
    Meta,
    Out,
    P: tl.constexpr,
    LAYERS: tl.constexpr,
    C: tl.constexpr,
    WINDOW: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel, column = index // WINDOW, index % WINDOW
    offset = tl.load(Meta + 2 * P + 2).to(tl.int32)
    length = tl.load(Meta + 2 * P + 3).to(tl.int32)
    token = offset + length - WINDOW + column
    value = _read_input(
        X, Meta, layer, channel, token, channel < C, P, C, LAYERS, WINDOW
    )
    tl.store(Out + layer * C * WINDOW + index, value, channel < C)
