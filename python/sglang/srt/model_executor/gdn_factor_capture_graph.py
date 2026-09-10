"""Capture optional Factor convolution history with stable Graph metadata."""

import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.replayssm_paged_access import page_offset, page_offsets, storage_tensor


@triton.jit
def _capture_conv_pages(
    raw,
    conv,
    conv_inputs,
    base_conv,
    input_map,
    base_map,
    pages,
    state_indices,
    query_starts,
    raw_s0: tl.constexpr,
    raw_s1: tl.constexpr,
    conv_s0: tl.constexpr,
    conv_s1: tl.constexpr,
    conv_s2: tl.constexpr,
    input_s0: tl.constexpr,
    input_s1: tl.constexpr,
    input_s2: tl.constexpr,
    base_s0: tl.constexpr,
    base_s1: tl.constexpr,
    base_s2: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
    MAPPED: tl.constexpr,
):
    slot = tl.program_id(1)
    page = tl.load(pages + slot).to(tl.int64)
    if page > 0:
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        channel = index // PAGE
        column = index % PAGE
        token = slot * PAGE + column
        valid = tl.load(query_starts + 1)
        mask = (channel < WIDTH) & (token < valid)
        value = tl.load(raw + token * raw_s0 + channel * raw_s1, mask=mask, other=0)
        tl.store(
            conv_inputs + page_offset(input_map, page, input_s0, MAPPED) + channel * input_s1 + column * input_s2,
            value,
            mask=mask,
        )
        base_mask = (channel < WIDTH) & (column < WINDOW)
        preceding = slot * PAGE + column - WINDOW
        state = tl.load(state_indices).to(tl.int64)
        initial = tl.load(
            conv + state * conv_s0 + channel * conv_s1 + column * conv_s2,
            mask=base_mask & (slot == 0),
            other=0,
        )
        history = tl.load(
            raw + preceding * raw_s0 + channel * raw_s1,
            mask=base_mask & (slot > 0) & (preceding < valid),
            other=0,
        )
        base = tl.where(slot == 0, initial, history)
        tl.store(
            base_conv + page_offset(base_map, page, base_s0, MAPPED) + channel * base_s1 + column * base_s2,
            base,
            mask=base_mask,
        )


def capture_graph_conv(layer_cache, raw, conv, metadata):
    inputs = layer_cache.replayssm_conv_inputs
    base = layer_cache.replayssm_base_conv
    pages = metadata.capture_pages
    if base.shape[-1] > inputs.shape[-1]:
        raise ValueError("Factor capture Graph requires conv history to fit one page")
    _capture_conv_pages[
        (triton.cdiv(raw.shape[1] * inputs.shape[-1], 256), pages.shape[1])
    ](
        raw,
        conv,
        storage_tensor(inputs),
        storage_tensor(base),
        page_offsets(inputs),
        page_offsets(base),
        pages,
        metadata.state_indices,
        metadata.query_start_loc,
        raw.stride(0),
        raw.stride(1),
        conv.stride(0),
        conv.stride(1),
        conv.stride(2),
        inputs.stride(0),
        inputs.stride(1),
        inputs.stride(2),
        base.stride(0),
        base.stride(1),
        base.stride(2),
        raw.shape[1],
        base.shape[-1],
        inputs.shape[-1],
        256,
        page_offsets(inputs) is not None,
    )
