# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import os
from typing import Optional, Tuple

import torch
from sglang.kernels.ops.attention.fla.replayssm_paged_access import (
    page_offset, page_offsets, storage_tensor,
)
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.op import exp, exp2, safe_exp
from sglang.kernels.ops.attention.fla.utils import (
    autotune_cache_kwargs,
    is_nvidia_hopper,
)

NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8, 16]
CHUNK_SIZE = 64
GDN_CHUNK_H_BV = int(os.getenv("SGLANG_GDN_CHUNK_H_BV", "32"))
GDN_CHUNK_H_NUM_WARPS = int(os.getenv("SGLANG_GDN_CHUNK_H_NUM_WARPS", "4"))
GDN_CHUNK_H_NUM_STAGES = int(os.getenv("SGLANG_GDN_CHUNK_H_NUM_STAGES", "2"))


@triton.autotune(
    # Single hardcoded config. The kernel writes ht (final state) back into
    # initial_state in-place; with multiple configs, triton's autotune benchmark
    # phase invokes the kernel many times for timing and corrupts the cache pool,
    # producing silently wrong output on the first user request. Restoring via
    # `restore_value=["initial_state"]` works for unit tests but OOMs on
    # production-scale models (e.g. Kimi-Linear-48B at default mem_fraction)
    # because cloning the cache pool for each benchmark exceeds available memory.
    # NT_BUCKET is kept in the autotune key for forward-compatibility (allows
    # future per-bucket configs once the kernel is refactored to write final
    # state to a separate output buffer). The env knobs keep this single-config
    # property while allowing model/hardware-local validation of the selected
    # tile without corrupting the state pool through multi-config autotune.
    configs=[
        triton.Config(
            {"BV": GDN_CHUNK_H_BV},
            num_warps=GDN_CHUNK_H_NUM_WARPS,
            num_stages=GDN_CHUNK_H_NUM_STAGES,
        )
    ],
    key=["H", "K", "V", "BT", "USE_GK", "NT_BUCKET"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    factor_d,
    factor_k,
    factor_g,
    factor_d_map,
    factor_k_map,
    factor_g_map,
    factor_page_indices,
    factor_offsets,
    factor_lengths,
    capture_raw_g,
    stride_factor_meta_seq,
    stride_factor_d_page,
    stride_factor_d_head,
    stride_factor_d_token,
    stride_factor_k_page,
    stride_factor_k_head,
    stride_factor_k_token,
    stride_factor_g_page,
    stride_factor_g_head,
    stride_factor_g_token,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FACTOR_INITIAL: tl.constexpr,
    CAPTURE_FACTOR_TOKENS: tl.constexpr,
    CAPTURE_FACTOR_START: tl.constexpr,
    CAPTURE_G_PREFIX: tl.constexpr,
    MAX_FACTOR_PAGES: tl.constexpr,
    FACTOR_PAGE_TOKENS: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT_BUCKET: tl.constexpr,
    USE_EXP2: tl.constexpr,
    MAPPED_FACTORS: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BV, BK]
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # calculate offset
    h += ((boh * H + i_h) * V * K).to(tl.int64)
    v += ((bos * H + i_h) * V).to(tl.int64)
    k += ((bos * Hg + i_h // (H // Hg)) * K).to(tl.int64)
    w += ((bos * H + i_h) * K).to(tl.int64)
    if SAVE_NEW_VALUE:
        v_new += ((bos * H + i_h) * V).to(tl.int64)
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    # Slot stride comes from the caller (initial_state.stride(0)): the state pool
    # may be an envelope-strided view (page-major / unified memory), where the
    # per-slot pitch spans ALL layers' state, not H*V*K. int64: envelope pitches
    # overflow an int32 index product.
    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    # Padded rows carry the -1 sentinel; the decode kernel guards on it
    # (fused_recurrent.py), the chunked extend path did not.
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
    if USE_INITIAL_STATE:
        h0 = h0 + i_h * V * K
    if INPLACE_UPDATE:
        ht = ht + i_h * V * K

    # load initial state
    if USE_INITIAL_STATE and valid_state:
        p_h0_1 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            p_h0_2 = tl.make_block_ptr(
                h0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
            )
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            p_h0_3 = tl.make_block_ptr(
                h0, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
            )
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            p_h0_4 = tl.make_block_ptr(
                h0, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
            )
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)

    if USE_FACTOR_INITIAL and valid_state:
        factor_pos_in_page = tl.arange(0, FACTOR_PAGE_TOKENS)
        for factor_slot in tl.range(0, MAX_FACTOR_PAGES):
            meta_offset = i_n * stride_factor_meta_seq + factor_slot
            factor_page = tl.load(factor_page_indices + meta_offset).to(tl.int64)
            factor_offset = tl.load(factor_offsets + meta_offset).to(tl.int32)
            factor_length = tl.load(factor_lengths + meta_offset).to(tl.int32)
            safe_page = tl.maximum(factor_page, 0)
            factor_token = factor_offset + factor_pos_in_page
            factor_valid = (
                (factor_page > 0)
                & (factor_pos_in_page < factor_length)
                & (factor_token < FACTOR_PAGE_TOKENS)
            )
            p_factor_g = (
                factor_g
                + page_offset(factor_g_map, safe_page, stride_factor_g_page, MAPPED_FACTORS)
                + i_h * stride_factor_g_head
                + factor_token * stride_factor_g_token
            )
            b_factor_g = tl.load(
                p_factor_g, mask=factor_valid, other=0.0
            ).to(tl.float32)
            b_factor_g_prefix = tl.cumsum(b_factor_g, axis=0)
            b_factor_g_total = tl.sum(b_factor_g, axis=0)
            b_factor_decay = tl.where(
                factor_valid,
                tl.exp(b_factor_g_total - b_factor_g_prefix),
                0.0,
            )
            b_factor_gamma = tl.exp(b_factor_g_total)

            o_factor_v = i_v * BV + tl.arange(0, BV)
            p_factor_d = (
                factor_d
                + page_offset(factor_d_map, safe_page, stride_factor_d_page, MAPPED_FACTORS)
                + i_h * stride_factor_d_head
                + factor_token[None, :] * stride_factor_d_token
                + o_factor_v[:, None]
            )
            b_factor_d = tl.load(
                p_factor_d,
                mask=(o_factor_v[:, None] < V) & factor_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            b_factor_d = b_factor_d * b_factor_decay[None, :]

            i_hg = i_h // (H // Hg)
            o_factor_k = tl.arange(0, 64)
            p_factor_k1 = (
                factor_k
                + page_offset(factor_k_map, safe_page, stride_factor_k_page, MAPPED_FACTORS)
                + i_hg * stride_factor_k_head
                + factor_token[:, None] * stride_factor_k_token
                + o_factor_k[None, :]
            )
            b_factor_k1 = tl.load(
                p_factor_k1,
                mask=factor_valid[:, None] & (o_factor_k[None, :] < K),
                other=0.0,
            ).to(tl.float32)
            b_h1 = b_h1 * b_factor_gamma + tl.dot(
                b_factor_d, b_factor_k1, input_precision="ieee"
            ).to(tl.float32)
            if K > 64:
                o_factor_k2 = 64 + o_factor_k
                p_factor_k2 = (
                    factor_k
                    + page_offset(factor_k_map, safe_page, stride_factor_k_page, MAPPED_FACTORS)
                    + i_hg * stride_factor_k_head
                    + factor_token[:, None] * stride_factor_k_token
                    + o_factor_k2[None, :]
                )
                b_factor_k2 = tl.load(
                    p_factor_k2,
                    mask=factor_valid[:, None] & (o_factor_k2[None, :] < K),
                    other=0.0,
                ).to(tl.float32)
                b_h2 = b_h2 * b_factor_gamma + tl.dot(
                    b_factor_d, b_factor_k2, input_precision="ieee"
                ).to(tl.float32)
            if K > 128:
                o_factor_k3 = 128 + o_factor_k
                p_factor_k3 = (
                    factor_k
                    + page_offset(factor_k_map, safe_page, stride_factor_k_page, MAPPED_FACTORS)
                    + i_hg * stride_factor_k_head
                    + factor_token[:, None] * stride_factor_k_token
                    + o_factor_k3[None, :]
                )
                b_factor_k3 = tl.load(
                    p_factor_k3,
                    mask=factor_valid[:, None] & (o_factor_k3[None, :] < K),
                    other=0.0,
                ).to(tl.float32)
                b_h3 = b_h3 * b_factor_gamma + tl.dot(
                    b_factor_d, b_factor_k3, input_precision="ieee"
                ).to(tl.float32)
            if K > 192:
                o_factor_k4 = 192 + o_factor_k
                p_factor_k4 = (
                    factor_k
                    + page_offset(factor_k_map, safe_page, stride_factor_k_page, MAPPED_FACTORS)
                    + i_hg * stride_factor_k_head
                    + factor_token[:, None] * stride_factor_k_token
                    + o_factor_k4[None, :]
                )
                b_factor_k4 = tl.load(
                    p_factor_k4,
                    mask=factor_valid[:, None] & (o_factor_k4[None, :] < K),
                    other=0.0,
                ).to(tl.float32)
                b_h4 = b_h4 * b_factor_gamma + tl.dot(
                    b_factor_d, b_factor_k4, input_precision="ieee"
                ).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        p_h1 = tl.make_block_ptr(
            h + i_t * stride_h, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
        )
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_h2 = tl.make_block_ptr(
                h + i_t * stride_h, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
            )
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_h3 = tl.make_block_ptr(
                h + i_t * stride_h, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
            )
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_h4 = tl.make_block_ptr(
                h + i_t * stride_h, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
            )
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(
            w, (T, K), (stride_w, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            p_w = tl.make_block_ptr(
                w, (T, K), (stride_w, 1), (i_t * BT, 64), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            p_w = tl.make_block_ptr(
                w, (T, K), (stride_w, 1), (i_t * BT, 128), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w = tl.make_block_ptr(
                w, (T, K), (stride_w, 1), (i_t * BT, 192), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        p_v = tl.make_block_ptr(
            v, (T, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = tl.load(p_v, boundary_check=(0, 1)) - b_v

        if CAPTURE_FACTOR_TOKENS > 0:
            # Record the innovation already used by this canonical chunk. The
            # extra stores do not change its output or State-update arithmetic.
            capture_t = i_t * BT + tl.arange(0, BT)
            capture_pos = capture_t - CAPTURE_FACTOR_START
            capture_slot = tl.maximum(capture_pos, 0) // FACTOR_PAGE_TOKENS
            capture_page = tl.load(
                factor_page_indices + i_n * stride_factor_meta_seq + capture_slot,
                mask=(capture_pos >= 0) & (capture_pos < CAPTURE_FACTOR_TOKENS)
                & (capture_slot < MAX_FACTOR_PAGES),
                other=0,
            ).to(tl.int64)
            capture_valid = (
                (capture_t < T)
                & (capture_pos >= 0)
                & (capture_pos < CAPTURE_FACTOR_TOKENS)
                & (capture_page > 0)
            )
            capture_offset = tl.maximum(capture_pos, 0) % FACTOR_PAGE_TOKENS
            capture_v = i_v * BV + tl.arange(0, BV)
            pd = (
                factor_d
                + page_offset(factor_d_map, capture_page, stride_factor_d_page, MAPPED_FACTORS)[:, None]
                + i_h * stride_factor_d_head
            )
            pd += capture_offset[:, None] * stride_factor_d_token + capture_v[None, :]
            tl.store(pd, b_v, mask=capture_valid[:, None] & (capture_v[None, :] < V))
            if i_v == 0:
                gates = tl.load(
                    (g if CAPTURE_G_PREFIX else capture_raw_g) + (bos + capture_t) * H + i_h,
                    mask=capture_valid,
                    other=0,
                )
                pg = (
                    factor_g
                    + page_offset(factor_g_map, capture_page, stride_factor_g_page, MAPPED_FACTORS)
                    + i_h * stride_factor_g_head
                    + capture_offset * stride_factor_g_token
                )
                tl.store(pg, gates, mask=capture_valid)
                if i_h % (H // Hg) == 0:
                    for capture_tile in range(tl.cdiv(K, 64)):
                        capture_k = capture_tile * 64 + tl.arange(0, 64)
                        keys = tl.load(
                            k + capture_t[:, None] * stride_k + capture_k[None, :],
                            mask=capture_valid[:, None] & (capture_k[None, :] < K),
                            other=0,
                        )
                        pk = (
                            factor_k
                            + page_offset(factor_k_map, capture_page, stride_factor_k_page, MAPPED_FACTORS)[:, None]
                            + (i_h // (H // Hg)) * stride_factor_k_head
                        )
                        pk += (
                            capture_offset[:, None] * stride_factor_k_token
                            + capture_k[None, :]
                        )
                        tl.store(
                            pk,
                            keys,
                            mask=capture_valid[:, None] & (capture_k[None, :] < K),
                        )

        if SAVE_NEW_VALUE:
            p_v = tl.make_block_ptr(
                v_new, (T, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            p_g = tl.make_block_ptr(
                g + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,)
            )
            b_g = tl.load(p_g, boundary_check=(0,))
            b_v = b_v * safe_exp(b_g_last - b_g)[:, None]
            b_g_last = exp(b_g_last)
            b_h1 = b_h1 * b_g_last
            if K > 64:
                b_h2 = b_h2 * b_g_last
            if K > 128:
                b_h3 = b_h3 * b_g_last
            if K > 192:
                b_h4 = b_h4 * b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            if USE_EXP2:
                b_h1 *= exp2(b_gk_last1)[None, :]
            else:
                b_h1 *= exp(b_gk_last1)[None, :]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_h2 *= exp(b_gk_last2)[None, :]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_h3 *= exp(b_gk_last3)[None, :]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_h4 *= exp(b_gk_last4)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = tl.make_block_ptr(
            k, (K, T), (1, stride_k), (0, i_t * BT), (64, BT), (0, 1)
        )
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, stride_k), (64, i_t * BT), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_h2 += tl.trans(tl.dot(b_k, b_v))
        if K > 128:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, stride_k), (128, i_t * BT), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, stride_k), (192, i_t * BT), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_h4 += tl.trans(tl.dot(b_k, b_v))

    # epilogue
    if INPLACE_UPDATE and valid_state:
        p_ht = tl.make_block_ptr(ht, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_ht = tl.make_block_ptr(
                ht, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
            )
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_ht = tl.make_block_ptr(
                ht, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
            )
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_ht = tl.make_block_ptr(
                ht, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
            )
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    save_new_value: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_indices: Optional[torch.LongTensor] = None,
    use_exp2: bool = False,
    factor_d: Optional[torch.Tensor] = None,
    factor_k: Optional[torch.Tensor] = None,
    factor_g: Optional[torch.Tensor] = None,
    factor_page_indices: Optional[torch.Tensor] = None,
    factor_offsets: Optional[torch.Tensor] = None,
    factor_lengths: Optional[torch.Tensor] = None,
    fp32_checkpoints: bool = False,
    capture_factor_tokens: int = 0,
    capture_raw_g: Optional[torch.Tensor] = None,
    update_state: bool = True,
    capture_factor_start: int = 0,
    capture_g_prefix: bool = False,
    chunk_offsets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert not (
        use_exp2 and g is not None
    ), "use_exp2 covers only the per-channel gk path; scalar g stays natural-exp"
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = CHUNK_SIZE
    factor_args = (
        factor_d,
        factor_k,
        factor_g,
        factor_page_indices,
        factor_offsets,
        factor_lengths,
    )
    if capture_factor_tokens < 0 or capture_factor_start < 0:
        raise ValueError("Factor capture length must be non-negative")
    use_factor_capture = capture_factor_tokens > 0
    if capture_g_prefix and (not use_factor_capture or k.dtype != torch.bfloat16):
        raise ValueError("canonical gate capture requires BF16 chunk inputs")
    use_factor_initial = any(arg is not None for arg in factor_args) and not use_factor_capture
    use_factor_storage = use_factor_initial or use_factor_capture
    if use_factor_storage:
        if use_factor_capture:
            if any(arg is None for arg in factor_args[:4]) or capture_raw_g is None:
                raise ValueError("Factor capture requires d/k/g, page metadata, and raw gates")
            if gk is not None or g is None:
                raise ValueError("Factor capture requires scalar GDN gates")
            if factor_offsets is not None or factor_lengths is not None:
                raise ValueError("Factor capture cannot also restore initial Factors")
            if factor_page_indices.ndim == 1:
                factor_page_indices = factor_page_indices[:, None]
        elif not all(arg is not None for arg in factor_args):
            raise ValueError("Factor initial State requires all Factor tensors")
        if initial_state is None or initial_state_indices is None:
            raise ValueError("Factor initial State requires an anchor State")
        if factor_d.ndim != 4 or factor_k.ndim != 4 or factor_g.ndim != 3:
            raise ValueError("Factor caches must be per-layer paged tensors")
        if factor_page_indices.ndim != 2:
            raise ValueError("Factor page metadata must have shape [N, pages]")
        sequence_count = B if cu_seqlens is None else cu_seqlens.numel() - 1
        if factor_page_indices.shape[0] != sequence_count:
            raise ValueError("Factor page metadata must have one row per sequence")
        if use_factor_capture and capture_raw_g.shape != (B, T, H):
            raise ValueError("Factor capture gates do not match the packed input")
        if use_factor_initial and (
            factor_offsets.shape != factor_page_indices.shape
            or factor_lengths.shape != factor_page_indices.shape
        ):
            raise ValueError("Factor offset and length metadata shapes must match")
        if factor_page_indices.shape[1] < 1:
            raise ValueError("Factor initial State requires at least one page")
        if (
            factor_page_indices.dtype != torch.int32
            or (use_factor_initial and factor_offsets.dtype != torch.int32)
            or (use_factor_initial and factor_lengths.dtype != torch.int32)
        ):
            raise ValueError("Factor metadata must use int32")
        if factor_d.dtype != torch.float32 or factor_k.dtype != torch.float32:
            raise ValueError("direct Factor initial State requires FP32 d/k")
        if factor_g.dtype != torch.float32:
            raise ValueError("direct Factor initial State requires FP32 gates")
        if factor_d.shape[1:] != (H, factor_d.shape[-2], V):
            raise ValueError("Factor d cache does not match the GDN value shape")
        if factor_k.shape[1] != Hg or factor_k.shape[-1] != K:
            raise ValueError("Factor k cache does not match the GDN key shape")
        if factor_g.shape[1:] != (H, factor_d.shape[-2]):
            raise ValueError("Factor gate cache does not match the GDN shape")
        if factor_k.shape[-2] != factor_d.shape[-2]:
            raise ValueError("Factor cache page lengths must match")
        max_factor_pages = factor_page_indices.shape[1]
        factor_page_tokens = factor_d.shape[-2]
        if capture_factor_tokens > max_factor_pages * factor_page_tokens:
            raise ValueError("Factor capture exceeds supplied page capacity")
        if use_factor_capture:
            factor_offsets = factor_lengths = initial_state_indices
    else:
        factor_d = factor_k = initial_state
        factor_g = initial_state
        factor_page_indices = factor_offsets = factor_lengths = initial_state_indices
        max_factor_pages = 1
        factor_page_tokens = 1

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = (
            len(cu_seqlens) - 1,
            len(chunk_indices),
            chunk_offsets
            if chunk_offsets is not None
            else prepare_chunk_offsets(cu_seqlens, BT),
        )
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = torch.empty(
        (B, NT, H, V, K), device=k.device,
        dtype=torch.float32 if fp32_checkpoints else k.dtype,
    )

    v_new = torch.empty_like(u) if save_new_value else None

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        # Envelope-strided state pools (page-major / unified memory) have a
        # per-slot pitch != H*V*K; contiguous pools pass exactly H*V*K.
        stride_init_state=(initial_state.stride(0) if initial_state is not None else 0),
        factor_d=storage_tensor(factor_d),
        factor_k=storage_tensor(factor_k),
        factor_g=storage_tensor(factor_g),
        factor_d_map=page_offsets(factor_d),
        factor_k_map=page_offsets(factor_k),
        factor_g_map=page_offsets(factor_g),
        MAPPED_FACTORS=page_offsets(factor_d) is not None,
        factor_page_indices=factor_page_indices,
        factor_offsets=factor_offsets,
        factor_lengths=factor_lengths,
        capture_raw_g=capture_raw_g if use_factor_capture else g,
        stride_factor_meta_seq=(
            factor_page_indices.stride(0) if use_factor_storage else 0
        ),
        stride_factor_d_page=(factor_d.stride(0) if use_factor_storage else 0),
        stride_factor_d_head=(factor_d.stride(1) if use_factor_storage else 0),
        stride_factor_d_token=(factor_d.stride(2) if use_factor_storage else 0),
        stride_factor_k_page=(factor_k.stride(0) if use_factor_storage else 0),
        stride_factor_k_head=(factor_k.stride(1) if use_factor_storage else 0),
        stride_factor_k_token=(factor_k.stride(2) if use_factor_storage else 0),
        stride_factor_g_page=(factor_g.stride(0) if use_factor_storage else 0),
        stride_factor_g_head=(factor_g.stride(1) if use_factor_storage else 0),
        stride_factor_g_token=(factor_g.stride(2) if use_factor_storage else 0),
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_INITIAL_STATE=initial_state is not None,
        USE_FACTOR_INITIAL=use_factor_initial,
        CAPTURE_FACTOR_TOKENS=capture_factor_tokens,
        CAPTURE_FACTOR_START=capture_factor_start,
        CAPTURE_G_PREFIX=capture_g_prefix,
        MAX_FACTOR_PAGES=max_factor_pages,
        FACTOR_PAGE_TOKENS=factor_page_tokens,
        INPLACE_UPDATE=update_state,
        SAVE_NEW_VALUE=v_new is not None,
        IS_VARLEN=cu_seqlens is not None,
        NT_BUCKET=(0 if NT <= 32 else (1 if NT <= 128 else 2)),
        USE_EXP2=use_exp2,
    )
    return h, v_new
