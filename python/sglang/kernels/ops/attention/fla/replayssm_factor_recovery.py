"""Eagerly materialize a frozen ReplaySSM factor suffix into private states."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.op import exp, safe_exp
from sglang.kernels.ops.attention.fla.replayssm_paged_access import page_offset, page_offsets, storage_tensor


@triton.jit
def _canonical_factor_group_kernel(
    state,
    d,
    k,
    g,
    slots,
    pages,
    offsets,
    S_LAYER: tl.constexpr,
    S_SLOT: tl.constexpr,
    D_LAYER: tl.constexpr,
    D_PAGE: tl.constexpr,
    K_LAYER: tl.constexpr,
    K_PAGE: tl.constexpr,
    G_LAYER: tl.constexpr,
    G_PAGE: tl.constexpr,
    HV: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    iv, lh = tl.program_id(0), tl.program_id(1)
    layer, hv = lh // HV, lh % HV
    hk = hv // (HV // HK)
    slot = tl.load(slots).to(tl.int64)
    t = tl.arange(0, 64)
    page = tl.load(pages + t // 16).to(tl.int64)
    pos = tl.load(offsets + t // 16) + t % 16
    last_page = tl.load(pages + 3).to(tl.int64)
    last_pos = tl.load(offsets + 3) + 15
    last_g = tl.load(g + layer * G_LAYER + last_page * G_PAGE + hv * 16 + last_pos)
    prefix_g = tl.load(g + layer * G_LAYER + page * G_PAGE + hv * 16 + pos)
    ov = iv * BV + tl.arange(0, BV)
    delta = tl.load(
        d
        + layer * D_LAYER
        + page[:, None] * D_PAGE
        + hv * 16 * V
        + pos[:, None] * V
        + ov[None, :],
        mask=ov[None, :] < V,
        other=0,
    ).to(tl.float32)
    scaled = (delta * safe_exp(last_g - prefix_g)[:, None]).to(tl.bfloat16)
    gamma = exp(last_g)
    for tile in range(tl.cdiv(K, 64)):
        ok = tile * 64 + tl.arange(0, 64)
        keys = tl.load(
            k
            + layer * K_LAYER
            + page[None, :] * K_PAGE
            + hk * 16 * K
            + pos[None, :] * K
            + ok[:, None],
            mask=ok[:, None] < K,
            other=0,
        ).to(tl.bfloat16)
        ptr = (
            state
            + layer * S_LAYER
            + slot * S_SLOT
            + hv * V * K
            + ov[:, None] * K
            + ok[None, :]
        )
        old = tl.load(ptr, mask=(ov[:, None] < V) & (ok[None, :] < K), other=0).to(
            tl.float32
        )
        # Native chunk_h accumulates the dot from zero, then fuses State decay.
        restored = tl.fma(old, gamma, tl.trans(tl.dot(keys, scaled)))
        tl.store(ptr, restored, mask=(ov[:, None] < V) & (ok[None, :] < K))


def recover_replayssm_canonical_group_all_layers(
    *,
    checkpoint_state,
    d_cache,
    k_cache,
    g_cache,
    state_indices,
    factor_page_indices,
    factor_offsets,
):
    """Restore one BF16-native 64-token group from four tagged 16-token pages."""
    if checkpoint_state.dtype != torch.float32:
        raise ValueError("canonical groups require FP32 State storage")
    tensors = (
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        state_indices,
        factor_page_indices,
        factor_offsets,
    )
    if not checkpoint_state.is_cuda or any(
        t.device != checkpoint_state.device for t in tensors
    ):
        raise ValueError("canonical tensors must share one CUDA device")
    if (checkpoint_state.ndim, d_cache.ndim, k_cache.ndim, g_cache.ndim) != (
        5,
        5,
        5,
        4,
    ):
        raise ValueError("canonical State/Factor tensor ranks are invalid")
    if any(t.dtype != torch.float32 for t in (d_cache, k_cache, g_cache)):
        raise ValueError("canonical Factor payloads must use FP32 storage")
    if (
        state_indices.numel() != 1
        or factor_page_indices.numel() != 4
        or factor_offsets.numel() != 4
    ):
        raise ValueError("canonical recovery requires one State and four Factor spans")
    if d_cache.shape[-2] != 16 or k_cache.shape[-2] != 16 or g_cache.shape[-1] != 16:
        raise ValueError("canonical recovery requires 16-token physical pages")
    layers, _, hv, vdim, kdim = checkpoint_state.shape
    hk = k_cache.shape[2]
    pages = d_cache.shape[1]
    if (
        hk < 1
        or hv % hk
        or not 1 <= kdim <= 256
        or d_cache.shape != (layers, pages, hv, 16, vdim)
        or k_cache.shape != (layers, pages, hk, 16, kdim)
        or g_cache.shape != (layers, pages, hv, 16)
    ):
        raise ValueError("canonical State and Factor dimensions do not match")
    if any(
        t.stride()[-3:] != (t.shape[-2] * t.shape[-1], t.shape[-1], 1)
        for t in (checkpoint_state, d_cache, k_cache)
    ) or g_cache.stride()[-2:] != (16, 1):
        raise ValueError("canonical tensor inner dimensions must be contiguous")
    if any(
        t.dtype not in (torch.int32, torch.int64) or not t.is_contiguous()
        for t in (state_indices, factor_page_indices, factor_offsets)
    ):
        raise ValueError("canonical metadata must be contiguous integer tensors")
    _canonical_factor_group_kernel[(triton.cdiv(vdim, 32), layers * hv)](
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        state_indices,
        factor_page_indices,
        factor_offsets,
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        d_cache.stride(0),
        d_cache.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        g_cache.stride(0),
        g_cache.stride(1),
        hv,
        k_cache.shape[2],
        kdim,
        vdim,
        32,
        num_warps=4,
        num_stages=2,
    )


@triton.jit
def replayssm_factor_recovery_kernel(
    checkpoint,
    d_cache,
    k_cache,
    g_cache,
    state_indices,
    factor_page_indices,
    factor_offsets,
    factor_lengths,
    stride_state_layer: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_d_layer: tl.constexpr,
    stride_d_page: tl.constexpr,
    stride_k_layer: tl.constexpr,
    stride_k_page: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_g_page: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    BKT: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    IS_KDA: tl.constexpr,
    DOT_BF16: tl.constexpr,
    DOT_FP16: tl.constexpr,
    d_map=None, k_map=None, g_map=None,
    MAPPED: tl.constexpr = False,
    MAP_PAGES: tl.constexpr = 0,
    PAGE_ALIGNMENT: tl.constexpr = 1,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hvl = tl.program_id(2)
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)

    state_idx = tl.load(state_indices + i_n).to(tl.int64)
    factor_idx = tl.load(factor_page_indices + i_n).to(tl.int64)
    factor_offset = tl.load(factor_offsets + i_n).to(tl.int32)
    factor_len = tl.load(factor_lengths + i_n).to(tl.int32)
    if (state_idx <= 0) or (factor_idx <= 0) or (factor_len <= 0):
        return

    checkpoint += i_layer * stride_state_layer
    if MAPPED:
        d_map += i_layer * MAP_PAGES
        k_map += i_layer * MAP_PAGES
        g_map += i_layer * MAP_PAGES
    else:
        d_cache += i_layer * stride_d_layer
        k_cache += i_layer * stride_k_layer
        g_cache += i_layer * stride_g_layer

    o_v = i_v * BV + tl.arange(0, BV)
    o_c = tl.arange(0, BC)
    mask_v = o_v < V
    factor_pos = factor_offset + o_c
    cache_valid = (o_c < factor_len) & (factor_pos < MAX_CACHE_LEN)

    p_d = (
        d_cache
        + page_offset(d_map, factor_idx, stride_d_page, MAPPED, PAGE_ALIGNMENT)
        + (i_hv * MAX_CACHE_LEN + factor_pos[None, :]) * V
        + o_v[:, None]
    )
    d_all = tl.load(p_d, mask=mask_v[:, None] & cache_valid[None, :], other=0.0).to(
        tl.float32
    )

    if not IS_KDA:
        p_g = g_cache + page_offset(g_map, factor_idx, stride_g_page, MAPPED, PAGE_ALIGNMENT) + i_hv * MAX_CACHE_LEN + factor_pos
        g_all = tl.load(p_g, mask=cache_valid, other=0.0).to(tl.float32)
        g_prefix = tl.cumsum(g_all, axis=0)
        g_total = tl.sum(g_all, axis=0)
        replay_decay = tl.where(cache_valid, tl.exp(g_total - g_prefix), 0.0)
        total_decay = tl.exp(g_total)
        d_scaled = d_all * replay_decay[None, :]
    else:
        d_scaled = d_all
    if DOT_BF16:
        d_tc = d_scaled.to(tl.bfloat16)
    elif DOT_FP16:
        d_tc = d_scaled.to(tl.float16)
    else:
        d_tc = d_scaled.to(checkpoint.dtype.element_ty)

    for kk in range(NK):
        o_k = kk * BKT + tl.arange(0, BKT)
        mask_k = o_k < K
        p_state = (
            checkpoint
            + state_idx * stride_state_slot
            + i_hv * V * K
            + o_v[:, None] * K
            + o_k[None, :]
        )
        state = tl.load(p_state, mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(
            tl.float32
        )
        p_k = (
            k_cache
            + page_offset(k_map, factor_idx, stride_k_page, MAPPED, PAGE_ALIGNMENT)
            + (i_h * MAX_CACHE_LEN + factor_pos[:, None]) * K
            + o_k[None, :]
        )
        if not IS_KDA:
            keys_fp32 = tl.load(
                p_k, mask=cache_valid[:, None] & mask_k[None, :], other=0.0
            ).to(tl.float32)
            if DOT_BF16:
                keys = keys_fp32.to(tl.bfloat16)
            elif DOT_FP16:
                keys = keys_fp32.to(tl.float16)
            else:
                keys = keys_fp32.to(checkpoint.dtype.element_ty)
            recovered = state * total_decay + tl.dot(
                d_tc, keys, input_precision="ieee"
            ).to(tl.float32)
        else:
            p_g = (
                g_cache
                + page_offset(g_map, factor_idx, stride_g_page, MAPPED, PAGE_ALIGNMENT)
                + (i_hv * MAX_CACHE_LEN + factor_pos[:, None]) * K
                + o_k[None, :]
            )
            gates = tl.load(
                p_g, mask=cache_valid[:, None] & mask_k[None, :], other=0.0
            ).to(tl.float32)
            gate_prefix = tl.cumsum(gates, axis=0)
            gate_total = tl.sum(gates, axis=0)
            replay_decay = tl.where(
                cache_valid[:, None],
                tl.exp(gate_total[None, :] - gate_prefix),
                0.0,
            )
            keys = tl.load(
                p_k, mask=cache_valid[:, None] & mask_k[None, :], other=0.0
            ).to(tl.float32)
            keys = keys * replay_decay
            if DOT_BF16:
                keys = keys.to(tl.bfloat16)
            elif DOT_FP16:
                keys = keys.to(tl.float16)
            else:
                keys = keys.to(checkpoint.dtype.element_ty)
            recovered = state * tl.exp(gate_total)[None, :] + tl.dot(
                d_tc, keys, input_precision="ieee"
            ).to(
                tl.float32
            )
        tl.store(
            p_state,
            recovered.to(p_state.dtype.element_ty),
            mask=mask_v[:, None] & mask_k[None, :],
        )


@triton.jit
def replayssm_factor_run_recovery_kernel(
    checkpoint,
    d_cache,
    k_cache,
    g_cache,
    state_indices,
    factor_page_indices,
    factor_offsets,
    factor_lengths,
    num_spans,
    stride_state_layer: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_d_layer: tl.constexpr,
    stride_d_page: tl.constexpr,
    stride_k_layer: tl.constexpr,
    stride_k_page: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_g_page: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    BKT: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    IS_KDA: tl.constexpr,
    DOT_BF16: tl.constexpr,
    DOT_FP16: tl.constexpr,
    d_map=None, k_map=None, g_map=None,
    MAPPED: tl.constexpr = False,
    MAP_PAGES: tl.constexpr = 0,
    PAGE_ALIGNMENT: tl.constexpr = 1,
):
    i_v = tl.program_id(0)
    i_hvl = tl.program_id(1)
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)

    state_idx = tl.load(state_indices).to(tl.int64)
    if state_idx <= 0:
        return

    checkpoint += i_layer * stride_state_layer
    if MAPPED:
        d_map += i_layer * MAP_PAGES
        k_map += i_layer * MAP_PAGES
        g_map += i_layer * MAP_PAGES
    else:
        d_cache += i_layer * stride_d_layer
        k_cache += i_layer * stride_k_layer
        g_cache += i_layer * stride_g_layer

    o_v = i_v * BV + tl.arange(0, BV)
    o_c = tl.arange(0, BC)
    mask_v = o_v < V

    for kk in range(NK):
        o_k = kk * BKT + tl.arange(0, BKT)
        mask_k = o_k < K
        p_state = (
            checkpoint
            + state_idx * stride_state_slot
            + i_hv * V * K
            + o_v[:, None] * K
            + o_k[None, :]
        )
        state = tl.load(p_state, mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(
            tl.float32
        )

        for span_index in tl.range(0, num_spans):
            factor_idx = tl.load(factor_page_indices + span_index).to(tl.int64)
            factor_offset = tl.load(factor_offsets + span_index).to(tl.int32)
            factor_len = tl.load(factor_lengths + span_index).to(tl.int32)
            factor_pos = factor_offset + o_c
            cache_valid = (
                (factor_idx > 0) & (o_c < factor_len) & (factor_pos < MAX_CACHE_LEN)
            )

            p_d = (
                d_cache
                + page_offset(d_map, factor_idx, stride_d_page, MAPPED, PAGE_ALIGNMENT)
                + (i_hv * MAX_CACHE_LEN + factor_pos[None, :]) * V
                + o_v[:, None]
            )
            d_all = tl.load(
                p_d, mask=mask_v[:, None] & cache_valid[None, :], other=0.0
            ).to(tl.float32)

            if not IS_KDA:
                p_g = (
                    g_cache
                    + page_offset(g_map, factor_idx, stride_g_page, MAPPED, PAGE_ALIGNMENT)
                    + i_hv * MAX_CACHE_LEN
                    + factor_pos
                )
                g_all = tl.load(p_g, mask=cache_valid, other=0.0).to(tl.float32)
                g_prefix = tl.cumsum(g_all, axis=0)
                g_total = tl.sum(g_all, axis=0)
                replay_decay = tl.where(cache_valid, tl.exp(g_total - g_prefix), 0.0)
                total_decay = tl.exp(g_total)
                d_scaled = d_all * replay_decay[None, :]
            else:
                d_scaled = d_all
            if DOT_BF16:
                d_tc = d_scaled.to(tl.bfloat16)
            elif DOT_FP16:
                d_tc = d_scaled.to(tl.float16)
            else:
                d_tc = d_scaled.to(checkpoint.dtype.element_ty)

            p_k = (
                k_cache
                + page_offset(k_map, factor_idx, stride_k_page, MAPPED, PAGE_ALIGNMENT)
                + (i_h * MAX_CACHE_LEN + factor_pos[:, None]) * K
                + o_k[None, :]
            )
            if not IS_KDA:
                keys_fp32 = tl.load(
                    p_k, mask=cache_valid[:, None] & mask_k[None, :], other=0.0
                ).to(tl.float32)
                if DOT_BF16:
                    keys = keys_fp32.to(tl.bfloat16)
                elif DOT_FP16:
                    keys = keys_fp32.to(tl.float16)
                else:
                    keys = keys_fp32.to(checkpoint.dtype.element_ty)
                state = state * total_decay + tl.dot(
                    d_tc, keys, input_precision="ieee"
                ).to(tl.float32)
            else:
                p_g = (
                    g_cache
                    + page_offset(g_map, factor_idx, stride_g_page, MAPPED, PAGE_ALIGNMENT)
                    + (i_hv * MAX_CACHE_LEN + factor_pos[:, None]) * K
                    + o_k[None, :]
                )
                gates = tl.load(
                    p_g, mask=cache_valid[:, None] & mask_k[None, :], other=0.0
                ).to(tl.float32)
                gate_prefix = tl.cumsum(gates, axis=0)
                gate_total = tl.sum(gates, axis=0)
                replay_decay = tl.where(
                    cache_valid[:, None],
                    tl.exp(gate_total[None, :] - gate_prefix),
                    0.0,
                )
                keys = tl.load(
                    p_k, mask=cache_valid[:, None] & mask_k[None, :], other=0.0
                ).to(tl.float32)
                keys = keys * replay_decay
                if DOT_BF16:
                    keys = keys.to(tl.bfloat16)
                elif DOT_FP16:
                    keys = keys.to(tl.float16)
                else:
                    keys = keys.to(checkpoint.dtype.element_ty)
                state = state * tl.exp(gate_total)[None, :] + tl.dot(
                    d_tc, keys, input_precision="ieee"
                ).to(
                    tl.float32
                )

        tl.store(
            p_state,
            state.to(p_state.dtype.element_ty),
            mask=mask_v[:, None] & mask_k[None, :],
        )


def recover_replayssm_factor_suffix_all_layers(
    *,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    state_indices: torch.Tensor,
    factor_page_indices: torch.Tensor,
    factor_lengths: torch.Tensor,
    factor_offsets: torch.Tensor | None = None,
    is_kda: bool = False,
    dot_dtype: torch.dtype | None = None,
    block_v: int | None = None,
    nk: int = 2,
) -> None:
    """Fold one frozen, offset-zero factor page per row into private states."""
    if checkpoint_state.ndim != 5:
        raise ValueError("checkpoint_state must have shape [layers, slots, HV, V, K]")
    if d_cache.ndim != 5 or k_cache.ndim != 5:
        raise ValueError("d_cache and k_cache must be five-dimensional")
    if state_indices.ndim != 1 or factor_page_indices.ndim != 1:
        raise ValueError("state and factor indices must be one-dimensional")
    if factor_lengths.ndim != 1 or factor_lengths.dtype != torch.int32:
        raise ValueError("factor_lengths must be a one-dimensional int32 tensor")
    if factor_offsets is None:
        factor_offsets = torch.zeros_like(factor_lengths)
    if factor_offsets.ndim != 1 or factor_offsets.dtype != torch.int32:
        raise ValueError("factor_offsets must be a one-dimensional int32 tensor")
    batch = state_indices.shape[0]
    if (
        factor_page_indices.shape[0] != batch
        or factor_offsets.shape[0] != batch
        or factor_lengths.shape[0] != batch
    ):
        raise ValueError("factor recovery metadata must have the same batch length")

    num_layers, _num_slots, hv, v_dim, k_dim = checkpoint_state.shape
    num_k_heads = k_cache.shape[2]
    max_cache_len = d_cache.shape[3]
    if hv % num_k_heads != 0:
        raise ValueError(f"HV={hv} must be divisible by H={num_k_heads}")
    if tuple(d_cache.shape[2:]) != (hv, max_cache_len, v_dim):
        raise ValueError("d_cache shape does not match checkpoint_state")
    if tuple(k_cache.shape[2:]) != (num_k_heads, max_cache_len, k_dim):
        raise ValueError("k_cache shape does not match checkpoint_state")

    bk = triton.next_power_of_2(k_dim)
    if bk % nk != 0 or bk // nk < 16:
        raise ValueError(f"unsupported K tiling: K={k_dim}, nk={nk}")
    bkt = bk // nk
    bv = block_v if block_v is not None else min(triton.next_power_of_2(v_dim), 64)
    bc = max(16, triton.next_power_of_2(max_cache_len))
    dot_dtype = checkpoint_state.dtype if dot_dtype is None else dot_dtype
    if dot_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"unsupported ReplaySSM recovery dot dtype: {dot_dtype}")
    grid = (triton.cdiv(v_dim, bv), batch, num_layers * hv)
    replayssm_factor_recovery_kernel[grid](
        checkpoint_state,
        storage_tensor(d_cache),
        storage_tensor(k_cache),
        storage_tensor(g_cache),
        state_indices,
        factor_page_indices,
        factor_offsets,
        factor_lengths,
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        d_cache.stride(0),
        d_cache.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        g_cache.stride(0),
        g_cache.stride(1),
        H=num_k_heads,
        HV=hv,
        K=k_dim,
        V=v_dim,
        BV=bv,
        BC=bc,
        NK=nk,
        BKT=bkt,
        MAX_CACHE_LEN=max_cache_len,
        IS_KDA=is_kda,
        DOT_BF16=dot_dtype == torch.bfloat16,
        DOT_FP16=dot_dtype == torch.float16,
        d_map=page_offsets(d_cache), k_map=page_offsets(k_cache), g_map=page_offsets(g_cache),
        MAPPED=page_offsets(d_cache) is not None,
        MAP_PAGES=d_cache.shape[1],
        PAGE_ALIGNMENT=min(getattr(t, "page_alignment", 1) for t in (d_cache, k_cache, g_cache)),
        num_warps=1,
        num_stages=3,
    )


def recover_replayssm_factor_run_all_layers(
    *,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    state_indices: torch.Tensor,
    factor_page_indices: torch.Tensor,
    factor_lengths: torch.Tensor,
    factor_offsets: torch.Tensor | None = None,
    is_kda: bool = False,
    dot_dtype: torch.dtype | None = None,
    block_v: int | None = None,
    nk: int = 2,
) -> None:
    """Fold one ordered run of Factor spans into one private State."""
    if checkpoint_state.ndim != 5:
        raise ValueError("checkpoint_state must have shape [layers, slots, HV, V, K]")
    if d_cache.ndim != 5 or k_cache.ndim != 5:
        raise ValueError("d_cache and k_cache must be five-dimensional")
    if state_indices.shape != (1,):
        raise ValueError("Factor run recovery requires exactly one State index")
    if factor_page_indices.ndim != 1 or factor_page_indices.numel() < 1:
        raise ValueError("Factor run pages must be a non-empty vector")
    if factor_lengths.shape != factor_page_indices.shape:
        raise ValueError("Factor run lengths must match its pages")
    if factor_lengths.dtype != torch.int32:
        raise ValueError("factor_lengths must use int32")
    if factor_offsets is None:
        factor_offsets = torch.zeros_like(factor_lengths)
    if factor_offsets.shape != factor_page_indices.shape:
        raise ValueError("Factor run offsets must match its pages")
    if factor_offsets.dtype != torch.int32:
        raise ValueError("factor_offsets must use int32")

    num_layers, _num_slots, hv, v_dim, k_dim = checkpoint_state.shape
    num_k_heads = k_cache.shape[2]
    max_cache_len = d_cache.shape[3]
    if hv % num_k_heads != 0:
        raise ValueError(f"HV={hv} must be divisible by H={num_k_heads}")
    if tuple(d_cache.shape[2:]) != (hv, max_cache_len, v_dim):
        raise ValueError("d_cache shape does not match checkpoint_state")
    if tuple(k_cache.shape[2:]) != (num_k_heads, max_cache_len, k_dim):
        raise ValueError("k_cache shape does not match checkpoint_state")

    bk = triton.next_power_of_2(k_dim)
    if bk % nk != 0 or bk // nk < 16:
        raise ValueError(f"unsupported K tiling: K={k_dim}, nk={nk}")
    bkt = bk // nk
    bv = block_v if block_v is not None else min(triton.next_power_of_2(v_dim), 64)
    bc = max(16, triton.next_power_of_2(max_cache_len))
    dot_dtype = checkpoint_state.dtype if dot_dtype is None else dot_dtype
    if dot_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"unsupported ReplaySSM recovery dot dtype: {dot_dtype}")
    grid = (triton.cdiv(v_dim, bv), num_layers * hv)
    replayssm_factor_run_recovery_kernel[grid](
        checkpoint_state,
        storage_tensor(d_cache),
        storage_tensor(k_cache),
        storage_tensor(g_cache),
        state_indices,
        factor_page_indices,
        factor_offsets,
        factor_lengths,
        factor_page_indices.numel(),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        d_cache.stride(0),
        d_cache.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        g_cache.stride(0),
        g_cache.stride(1),
        H=num_k_heads,
        HV=hv,
        K=k_dim,
        V=v_dim,
        BV=bv,
        BC=bc,
        NK=nk,
        BKT=bkt,
        MAX_CACHE_LEN=max_cache_len,
        IS_KDA=is_kda,
        DOT_BF16=dot_dtype == torch.bfloat16,
        DOT_FP16=dot_dtype == torch.float16,
        d_map=page_offsets(d_cache), k_map=page_offsets(k_cache), g_map=page_offsets(g_cache),
        MAPPED=page_offsets(d_cache) is not None,
        MAP_PAGES=d_cache.shape[1],
        PAGE_ALIGNMENT=min(getattr(t, "page_alignment", 1) for t in (d_cache, k_cache, g_cache)),
        num_warps=1,
        num_stages=3,
    )
