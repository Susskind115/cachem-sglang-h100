"""Scatter FullFactor inputs directly into the engine's raw and gate pages."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.mamba.convreplay_paged_restore import paged_element_offset


@triton.jit(do_not_specialize=["layer"])
def capture_raw_kernel(
    Raw, Slots, Out, layer,
    R: tl.constexpr, C: tl.constexpr, PAGES: tl.constexpr,
    R0: tl.constexpr, R1: tl.constexpr,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel, token = i // R, i % R
    slot = tl.load(Slots + token, mask=channel < C, other=-1)
    valid = (channel < C) & (slot >= 0) & (slot // 16 < PAGES)
    value = tl.load(Raw + token * R0 + channel * R1, mask=valid, other=0)
    address = paged_element_offset(slot // 16, layer, channel, slot % 16, S0, S1, S2, S3)
    tl.store(Out + address, value, mask=valid)


@triton.jit(do_not_specialize=["layer"])
def capture_raw_tiled_kernel(
    Raw, Slots, Out, layer,
    R: tl.constexpr, C: tl.constexpr, PAGES: tl.constexpr,
    R0: tl.constexpr, R1: tl.constexpr,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
    BT: tl.constexpr, BC: tl.constexpr, TRANSPOSE: tl.constexpr = False,
):
    token = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    channel = tl.program_id(1).to(tl.int64) * BC + tl.arange(0, BC)
    slot = tl.load(Slots + token, mask=token < R, other=-1)
    valid = (token[:, None] < R) & (channel[None, :] < C)
    valid = valid & (slot[:, None] >= 0) & (slot[:, None] // 16 < PAGES)
    raw_address = token[:, None] * R0 + channel[None, :] * R1
    address = paged_element_offset(slot[:, None] // 16, layer, channel[None, :],
                                   slot[:, None] % 16, S0, S1, S2, S3)
    if TRANSPOSE:
        raw_address, address, valid = tl.trans(raw_address), tl.trans(address), tl.trans(valid)
    value = tl.load(Raw + raw_address, mask=valid, other=0)
    tl.store(Out + address, value, mask=valid)


@triton.jit(do_not_specialize=["layer"])
def capture_gates_kernel(
    A, B, Al, Dt, Slots, G, Beta, layer,
    R: tl.constexpr, H: tl.constexpr, PAGES: tl.constexpr,
    A0: tl.constexpr, A1: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr,
    AL0: tl.constexpr, DT0: tl.constexpr,
    G0: tl.constexpr, G1: tl.constexpr, G2: tl.constexpr, G3: tl.constexpr,
    BT0: tl.constexpr, BT1: tl.constexpr, BT2: tl.constexpr, BT3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    head, token = i // R, i % R
    slot = tl.load(Slots + token, mask=head < H, other=-1)
    valid = (head < H) & (slot >= 0) & (slot // 16 < PAGES)
    av = tl.load(A + token * A0 + head * A1, mask=valid, other=0).to(tl.float32)
    bv = tl.load(B + token * B0 + head * B1, mask=valid, other=0).to(tl.float32)
    lv = tl.load(Al + head * AL0, mask=valid, other=0).to(tl.float32)
    bias = tl.load(Dt + head * DT0, mask=valid, other=0).to(tl.float32)
    x = av + bias
    gv = -tl.exp(lv) * tl.where(x <= 20, tl.log(1 + tl.exp(x)), x)
    betav = tl.sigmoid(bv)
    g_address = paged_element_offset(slot // 16, layer, head, slot % 16, G0, G1, G2, G3)
    beta_address = paged_element_offset(slot // 16, layer, head, slot % 16, BT0, BT1, BT2, BT3)
    tl.store(G + g_address, gv, mask=valid)
    tl.store(Beta + beta_address, betav, mask=valid)


def capture_paged_values(raw, slots, destination, layer):
    """Scatter validated [tokens, channels] producers into leased page storage.

    Callers validate device/dtype/layout and own slot residency and ordering.
    The tiled transpose is independent of the recurrent model's gate semantics.
    """
    tokens, channels = raw.shape
    if tokens == 0:
        return
    tiled = tokens >= 128 and raw.stride(1) == 1
    raw_kernel = capture_raw_tiled_kernel if tiled else capture_raw_kernel
    width = 64 if tokens >= 512 else 32
    grid = ((triton.cdiv(tokens, 16), triton.cdiv(channels, width)) if tiled
            else (triton.cdiv(tokens * channels, 256),))
    tile_args = dict(BT=16, BC=width, TRANSPOSE=True) if tiled else dict(BLOCK=256)
    raw_kernel[grid](
        raw, slots, destination, layer, R=tokens, C=channels,
        PAGES=destination.shape[0], R0=raw.stride(0), R1=raw.stride(1),
        **{f"S{i}": stride for i, stride in enumerate(destination.stride())}, **tile_args,
    )


def capture_paged_layer(pool, raw, a, b, al, dt, layer, raw_token_slots, gate_token_slots):
    """Write one layer without allocating or staging a layer payload.

    Slot buffers are fixed-address int64 vectors, padded with -1; active entries
    are physical_page * 16 + in_page. Raw and gate pages are independent. The
    caller owns page residency, unique destinations, and stream ordering.
    """
    spec = pool.spec
    if type(layer) is not int or not 0 <= layer < spec.layers:
        raise ValueError("Capture layer is outside the pool")
    if raw.ndim != 2 or raw.shape[1] != spec.conv_dim:
        raise ValueError("Capture raw input must have shape [tokens, conv_dim]")
    tokens = raw.shape[0]
    if a.shape != (tokens, spec.heads_v) or b.shape != a.shape:
        raise ValueError("Capture gates must have shape [tokens, heads_v]")
    if al.shape != (spec.heads_v,) or dt.shape != al.shape:
        raise ValueError("Capture gate parameters must have shape [heads_v]")
    for slots in (raw_token_slots, gate_token_slots):
        if (
            slots.ndim != 1 or slots.numel() < tokens
            or slots.dtype != torch.int64 or not slots.is_contiguous()
        ):
            raise ValueError("Capture slots require contiguous int64 token buffers")
    for tensor in (raw, a, b, al, dt, raw_token_slots, gate_token_slots,
                   pool.conv_inputs, pool.factor_g, pool.factor_beta):
        if not tensor.is_cuda or tensor.device != pool.device:
            raise ValueError("Capture tensors must share the pool's CUDA device")
        if any(s < 0 for s in tensor.stride()) or sum(
            (n - 1) * s for n, s in zip(tensor.shape, tensor.stride())
        ) >= 2**63:
            raise ValueError("Capture tensor address exceeds signed int64 bounds")
    for tensor, channels, dtype in (
        (pool.conv_inputs, spec.conv_dim, spec.conv_dtype),
        (pool.factor_g, spec.heads_v, spec.gate_dtype),
        (pool.factor_beta, spec.heads_v, spec.beta_dtype),
    ):
        if tensor.ndim != 4 or tensor.shape[1:] != (spec.layers, channels, 16) or tensor.dtype != dtype:
            raise ValueError("Capture storage does not match the paged pool")
    if raw.dtype != spec.conv_dtype or any(
        t.dtype not in (torch.bfloat16, torch.float16, torch.float32) for t in (a, b, al, dt)
    ):
        raise ValueError("Unsupported capture input dtype")
    if tokens == 0:
        return
    capture_paged_values(raw, raw_token_slots, pool.conv_inputs, layer)
    capture_gates_kernel[(triton.cdiv(tokens * spec.heads_v, 256),)](
        a, b, al, dt, gate_token_slots, pool.factor_g, pool.factor_beta, layer,
        R=tokens, H=spec.heads_v,
        PAGES=min(pool.factor_g.shape[0], pool.factor_beta.shape[0]),
        A0=a.stride(0), A1=a.stride(1), B0=b.stride(0), B1=b.stride(1),
        AL0=al.stride(0), DT0=dt.stride(0),
        G0=pool.factor_g.stride(0), G1=pool.factor_g.stride(1),
        G2=pool.factor_g.stride(2), G3=pool.factor_g.stride(3),
        BT0=pool.factor_beta.stride(0), BT1=pool.factor_beta.stride(1),
        BT2=pool.factor_beta.stride(2), BT3=pool.factor_beta.stride(3), BLOCK=256,
    )
