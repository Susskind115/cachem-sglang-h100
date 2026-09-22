"""Device-gated Arm C capture into fixed installation staging."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from sglang.srt.mem_cache.replayssm_convreplay_install_graph import (
    ReplaySSMConvReplayInstallGraphState,
)


@triton.jit(do_not_specialize=["layer", "raw_tokens"])
def _capture_conv_and_base(
    raw,
    source_conv,
    capture_enabled,
    valid_tokens,
    capture_offset,
    source_state_slot,
    staging_conv,
    staging_base,
    raw_s0: tl.constexpr,
    raw_s1: tl.constexpr,
    source_s0: tl.constexpr,
    source_s1: tl.constexpr,
    source_s2: tl.constexpr,
    staging_s0: tl.constexpr,
    staging_s1: tl.constexpr,
    staging_s2: tl.constexpr,
    base_s0: tl.constexpr,
    base_s1: tl.constexpr,
    base_s2: tl.constexpr,
    layer,
    raw_tokens,
    WIDTH: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = index // MAX_TOKENS
    token = index % MAX_TOKENS
    enabled = tl.load(capture_enabled) != 0
    valid = tl.load(valid_tokens)
    offset = tl.load(capture_offset)
    token_mask = (
        enabled
        & (channel < WIDTH)
        & (token < valid)
        & (offset + token < raw_tokens)
    )
    raw_token = offset + token
    raw_value = tl.load(
        raw + raw_token * raw_s0 + channel * raw_s1,
        mask=token_mask,
        other=0,
    )
    tl.store(
        staging_conv
        + layer * staging_s0
        + channel * staging_s1
        + token * staging_s2,
        raw_value,
        mask=token_mask,
    )

    base_mask = enabled & (channel < WIDTH) & (token < WINDOW)
    source_slot = tl.load(source_state_slot).to(tl.int64)
    base_value = tl.load(
        source_conv
        + source_slot * source_s0
        + channel * source_s1
        + token * source_s2,
        mask=base_mask,
        other=0,
    )
    tl.store(
        staging_base
        + layer * base_s0
        + channel * base_s1
        + token * base_s2,
        base_value,
        mask=base_mask,
    )


@triton.jit(do_not_specialize=["layer", "raw_tokens"])
def _capture_gates(
    a,
    b,
    a_log,
    dt_bias,
    capture_enabled,
    valid_tokens,
    capture_offset,
    staging_g,
    staging_beta,
    a_s0: tl.constexpr,
    a_s1: tl.constexpr,
    b_s0: tl.constexpr,
    b_s1: tl.constexpr,
    g_s0: tl.constexpr,
    g_s1: tl.constexpr,
    g_s2: tl.constexpr,
    beta_s0: tl.constexpr,
    beta_s1: tl.constexpr,
    beta_s2: tl.constexpr,
    layer,
    raw_tokens,
    HEADS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = index // MAX_TOKENS
    token = index % MAX_TOKENS
    enabled = tl.load(capture_enabled) != 0
    valid = tl.load(valid_tokens)
    offset = tl.load(capture_offset)
    mask = (
        enabled
        & (head < HEADS)
        & (token < valid)
        & (offset + token < raw_tokens)
    )
    raw_token = offset + token
    a_value = tl.load(a + raw_token * a_s0 + head * a_s1, mask=mask, other=0)
    b_value = tl.load(b + raw_token * b_s0 + head * b_s1, mask=mask, other=0)
    a_log_value = tl.load(a_log + head, mask=mask, other=0)
    bias_value = tl.load(dt_bias + head, mask=mask, other=0)
    x = a_value.to(tl.float32) + bias_value.to(tl.float32)
    softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    g_value = -tl.exp(a_log_value.to(tl.float32)) * softplus_x
    beta_value = tl.sigmoid(b_value.to(tl.float32)).to(
        staging_beta.dtype.element_ty
    )
    tl.store(
        staging_g + layer * g_s0 + head * g_s1 + token * g_s2,
        g_value,
        mask=mask,
    )
    tl.store(
        staging_beta
        + layer * beta_s0
        + head * beta_s1
        + token * beta_s2,
        beta_value,
        mask=mask,
    )


def capture_convreplay_staging(
    *,
    raw_mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    source_conv: torch.Tensor,
    source_state_indices: torch.Tensor | None = None,
    layer_index: int,
    state: ReplaySSMConvReplayInstallGraphState,
) -> None:
    if not 0 <= layer_index < state.spec.layers:
        raise ValueError("ConvReplay staging layer index is outside the model")
    if raw_mixed_qkv.ndim != 2 or raw_mixed_qkv.shape[1] != state.spec.conv_dim:
        raise ValueError("ConvReplay staging raw GDN input has the wrong shape")
    if tuple(a.shape) != (raw_mixed_qkv.shape[0], state.spec.heads_v):
        raise ValueError("ConvReplay staging gate input has the wrong shape")
    if tuple(b.shape) != tuple(a.shape):
        raise ValueError("ConvReplay staging gate inputs differ in shape")
    if tuple(source_conv.shape[1:]) != (
        state.spec.conv_dim,
        state.spec.conv_window,
    ):
        raise ValueError("ConvReplay staging source Conv pool has the wrong shape")
    source_index = (
        state.source_state_slot
        if state.prepared or source_state_indices is None
        else source_state_indices
    )
    if source_index.numel() < 1:
        raise ValueError("ConvReplay staging requires a source State index")

    _capture_conv_and_base[
        (triton.cdiv(state.spec.conv_dim * state.max_tokens, 256),)
    ](
        raw_mixed_qkv,
        source_conv,
        state.capture_enabled,
        state.valid_tokens,
        state.capture_offset,
        source_index,
        state.conv_inputs,
        state.base_conv,
        raw_mixed_qkv.stride(0),
        raw_mixed_qkv.stride(1),
        source_conv.stride(0),
        source_conv.stride(1),
        source_conv.stride(2),
        state.conv_inputs.stride(0),
        state.conv_inputs.stride(1),
        state.conv_inputs.stride(2),
        state.base_conv.stride(0),
        state.base_conv.stride(1),
        state.base_conv.stride(2),
        layer_index,
        raw_mixed_qkv.shape[0],
        state.spec.conv_dim,
        state.max_tokens,
        state.spec.conv_window,
        256,
    )
    _capture_gates[(triton.cdiv(state.spec.heads_v * state.max_tokens, 256),)](
        a,
        b,
        a_log,
        dt_bias,
        state.capture_enabled,
        state.valid_tokens,
        state.capture_offset,
        state.factor_g,
        state.factor_beta,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        state.factor_g.stride(0),
        state.factor_g.stride(1),
        state.factor_g.stride(2),
        state.factor_beta.stride(0),
        state.factor_beta.stride(1),
        state.factor_beta.stride(2),
        layer_index,
        raw_mixed_qkv.shape[0],
        state.spec.heads_v,
        state.max_tokens,
        256,
    )
