"""Direct paged Arm C preprocessing for state-only GDN recovery."""

import triton
import triton.language as tl


@triton.jit
def paged_element_offset(slot, layer, channel, column, S0, S1, S2, S3):
    # Promote before multiplication: a raw HotArena address can exceed 2^31.
    return (
        slot.to(tl.int64) * S0
        + layer.to(tl.int64) * S1
        + channel.to(tl.int64) * S2
        + column.to(tl.int64) * S3
    )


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
    X0: tl.constexpr = 0,
    X1: tl.constexpr = 0,
    X2: tl.constexpr = 16,
    X3: tl.constexpr = 1,
    BASE_AT_OFFSET: tl.constexpr = False,
):
    if X0 == 0:
        X0 = LAYERS * C * 16
        X1 = C * 16
    start = tl.full((), 0, tl.int64)
    if BASE_AT_OFFSET:
        start = tl.load(Meta + 2 * P + 2)
    relative = token.to(tl.int64) - start
    page = tl.maximum(token, 0) // 16
    paged = valid & (relative >= 0) & (page < P)
    slot = tl.load(
        Meta + page, mask=paged, other=0
    )
    value = tl.load(
        X + paged_element_offset(slot, layer, channel, token % 16, X0, X1, X2, X3),
        mask=paged & (slot >= 0),
        other=0,
    ).to(tl.float32)
    base = tl.load(Meta + 2 * P + 1).to(tl.pointer_type(tl.bfloat16))
    history = tl.load(
        base + (layer.to(tl.int64) * C + channel) * WINDOW + relative + WINDOW,
        mask=valid & (relative < 0) & (relative >= -WINDOW),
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
    X0: tl.constexpr = 0,
    X1: tl.constexpr = 0,
    X2: tl.constexpr = 16,
    X3: tl.constexpr = 1,
    G0: tl.constexpr = 0,
    G1: tl.constexpr = 0,
    G2: tl.constexpr = 16,
    G3: tl.constexpr = 1,
    B0: tl.constexpr = 0,
    B1: tl.constexpr = 0,
    B2: tl.constexpr = 16,
    B3: tl.constexpr = 1,
    BASE_AT_OFFSET: tl.constexpr = False,
    TRANSPOSE_TILE: tl.constexpr = False,
):
    head_layer = tl.program_id(1)
    layer, head = head_layer // H, head_layer % H
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    if TRANSPOSE_TILE:
        tile_t, tile_d = t[None, :], d[:, None]
        tile_shape: tl.constexpr = (BD, BT)
    else:
        tile_t, tile_d = t[:, None], d[None, :]
        tile_shape: tl.constexpr = (BT, BD)
    offset = tl.load(Meta + 2 * P + 2)
    length = tl.load(Meta + 2 * P + 3)
    valid = (tile_t < T) & (tile_t < length) & (tile_d < D)
    token = offset + tile_t
    channel_v = H * D + head * D + tile_d
    value = tl.load(Bias + layer * C + channel_v, tile_d < D, other=0).to(
        tl.float32
    )
    value = tl.broadcast_to(value, tile_shape)
    for tap in tl.static_range(WINDOW + 1):
        x = _read_input(
            X, Meta, layer, channel_v, token - WINDOW + tap, valid, P, C, LAYERS,
            WINDOW, X0, X1, X2, X3, BASE_AT_OFFSET
        )
        w = tl.load(
            Weights + (layer * C + channel_v) * (WINDOW + 1) + tap,
            tile_d < D,
            other=0,
        ).to(tl.float32)
        # The existing conv rounds the BF16 product before FP32 accumulation.
        value += (x * w).to(tl.bfloat16).to(tl.float32)
    value = value / (1 + tl.exp(-value))
    tl.store(
        V + ((layer.to(tl.int64) * T + tile_t) * H + head) * D + tile_d,
        tl.where(valid, value, 0),
        (tile_t < T) & (tile_d < D),
    )
    if head % 2 == 0:
        channel_k = H // 2 * D + head // 2 * D + tile_d
        key = tl.load(Bias + layer * C + channel_k, tile_d < D, other=0).to(
            tl.float32
        )
        key = tl.broadcast_to(key, tile_shape)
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
                X0, X1, X2, X3, BASE_AT_OFFSET,
            )
            w = tl.load(
                Weights + (layer * C + channel_k) * (WINDOW + 1) + tap,
                tile_d < D,
                other=0,
            ).to(tl.float32)
            key += (x * w).to(tl.bfloat16).to(tl.float32)
        key = key / (1 + tl.exp(-key))
        # Keep normalization in the existing kernel to preserve reduction order.
        tl.store(
            K + ((layer.to(tl.int64) * T + tile_t) * (H // 2) + head // 2) * D + tile_d,
            tl.where(valid, key, 0),
            (tile_t < T) & (tile_d < D),
        )
    if G0 == 0:
        G0 = LAYERS * H * 16
        G1 = H * 16
    if B0 == 0:
        B0 = LAYERS * H * 16
        B1 = H * 16
    gate_valid = (t < T) & (t < length) & ((offset + t) // 16 < P)
    gate_slot = tl.load(Meta + P + (offset + t) // 16, gate_valid, other=0)
    gate_valid = gate_valid & (gate_slot >= 0)
    gate_address = paged_element_offset(
        gate_slot, layer, head, (offset + t) % 16, G0, G1, G2, G3
    )
    beta_address = paged_element_offset(
        gate_slot, layer, head, (offset + t) % 16, B0, B1, B2, B3
    )
    g = tl.load(G + gate_address, gate_valid, other=0)
    beta = tl.load(Beta + beta_address, gate_valid, other=0)
    tl.store(OutG + (layer.to(tl.int64) * T + t) * H + head, g, t < T)
    tl.store(OutBeta + (layer.to(tl.int64) * T + t) * H + head, beta, t < T)


@triton.jit
def initialize_state_kernel(
    Meta,
    Destination,
    P: tl.constexpr,
    ELEMENTS: tl.constexpr,
    LAYER_ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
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
    X0: tl.constexpr = 0,
    X1: tl.constexpr = 0,
    X2: tl.constexpr = 16,
    X3: tl.constexpr = 1,
    BASE_AT_OFFSET: tl.constexpr = False,
):
    layer = tl.program_id(1)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel, column = index // WINDOW, index % WINDOW
    offset = tl.load(Meta + 2 * P + 2)
    length = tl.load(Meta + 2 * P + 3)
    token = offset + length - WINDOW + column
    value = _read_input(
        X, Meta, layer, channel, token, channel < C, P, C, LAYERS, WINDOW,
        X0, X1, X2, X3, BASE_AT_OFFSET
    )
    tl.store(Out + layer.to(tl.int64) * C * WINDOW + index, value, channel < C)
