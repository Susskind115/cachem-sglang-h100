"""Publish a tracked State into scratch slots using capture-stable metadata."""

import triton
import triton.language as tl


@triton.jit
def _copy_state(
    h,
    states,
    track_info,
    live_indices,
    h0: tl.constexpr,
    h1: tl.constexpr,
    h2: tl.constexpr,
    h3: tl.constexpr,
    s0: tl.constexpr,
    s1: tl.constexpr,
    s2: tl.constexpr,
    s3: tl.constexpr,
    HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(1)
    track_info += request * 3
    dst = tl.load(track_info)
    if dst >= 0:
        position = tl.load(track_info + 1)
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        head = index // (ROWS * COLS)
        row = index // COLS % ROWS
        col = index % COLS
        mask = index < HEADS * ROWS * COLS
        if position < 0:
            source = tl.load(live_indices + request)
            value = tl.load(
                states + source * s0 + head * s1 + row * s2 + col * s3, mask, other=0
            )
        else:
            value = tl.load(
                h + position * h0 + head * h1 + row * h2 + col * h3, mask, other=0
            ).to(states.dtype.element_ty)
        tl.store(states + dst * s0 + head * s1 + row * s2 + col * s3, value, mask)


@triton.jit
def _copy_conv(
    raw,
    conv,
    track_info,
    query_starts,
    r0: tl.constexpr,
    r1: tl.constexpr,
    c0: tl.constexpr,
    c1: tl.constexpr,
    c2: tl.constexpr,
    CHANNELS: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(1)
    track_info += request * 3
    dst = tl.load(track_info)
    if dst >= 0:
        boundary = tl.load(track_info + 2)
        start = tl.load(query_starts + request)
        valid = tl.load(query_starts + request + 1)
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        channel = index // WINDOW
        column = index % WINDOW
        token = tl.minimum(tl.maximum(start + boundary - WINDOW + column, start), valid - 1)
        mask = channel < CHANNELS
        value = tl.load(raw + token * r0 + channel * r1, mask, other=0)
        tl.store(conv + dst * c0 + channel * c1 + column * c2, value, mask)


def capture_graph_state(raw, checkpoints, states, conv, metadata):
    h = checkpoints.squeeze(0)
    if tuple(h.shape[1:]) != tuple(states.shape[1:]):
        raise ValueError("Graph State capture shape must match the active State shard")
    _copy_state[(triton.cdiv(states[0].numel(), 256), metadata.max_requests)](
        h,
        states,
        metadata.track_params,
        metadata.state_indices,
        *h.stride(),
        *states.stride(),
        *states.shape[1:],
        256,
    )
    _copy_conv[(triton.cdiv(conv.shape[1] * conv.shape[2], 256), metadata.max_requests)](
        raw,
        conv,
        metadata.track_params,
        metadata.query_start_loc,
        *raw.stride(),
        *conv.stride(),
        conv.shape[1],
        conv.shape[2],
        256,
    )
