"""Fused replay-prep state-indices kernel for the mamba cuda-graph path.

``MambaAttnBackendBase._replay_metadata`` refreshes the captured per-bs
``state_indices_list`` buffer before every cuda-graph replay. The reference
form is a chain of dispatched aten ops whose host cost shows up in the bs=1
MTP inter-phase seam:

    req_pool_indices[valid_bs:] = 0             # zero padded rows (side effect)
    mamba_indices = mapping[req_pool_indices]   # get_mamba_indices gather
    mamba_indices = translate(mamba_indices)    # identity for the static pool
    mamba_indices[valid_bs:] = -1               # padding sentinel
    state_indices[:total_bs].copy_(mamba_indices)

This module fuses that chain into a single launch.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_replay_state_indices_kernel(
    req_pool_indices_ptr,  # (total_bs,) int64 — static replay buffer
    mamba_map_ptr,  # (req_pool_size,) int32 — req_index_to_mamba_index_mapping
    out_ptr,  # (total_bs,) int32 — state_indices_list[bs - 1]
    valid_bs,
    total_bs,
    BS_UPPER: tl.constexpr,
):
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs
    req = tl.load(req_pool_indices_ptr + offs, mask=valid, other=0)
    idx = tl.load(mamba_map_ptr + req, mask=valid, other=0)
    out_val = tl.where(valid, idx.to(tl.int32), -1)
    tl.store(out_ptr + offs, out_val, mask=in_range)
    # Preserve the reference chain's side effect: padded rows of the static
    # req_pool_indices buffer are zeroed so captured kernels that gather
    # with them stay in-bounds.
    zeros = tl.zeros([BS_UPPER], dtype=req.dtype)
    tl.store(req_pool_indices_ptr + offs, zeros, mask=in_range & (~valid))


def fused_replay_state_indices(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    out_state_indices: torch.Tensor,
    valid_bs: int,
    total_bs: int,
) -> torch.Tensor:
    """Fill the captured replay state-indices buffer in one launch.

    Mapping gather + padding sentinel + store into ``out_state_indices``, plus
    the reference chain's side effect of zeroing the padded rows of
    ``req_pool_indices``. Rows ``[valid_bs, total_bs)`` are padding: they get
    the ``-1`` sentinel (mamba kernels skip ``state_idx < 0``) and their
    ``req_pool_indices`` entries are zeroed.

    Callers must supply an identity virtual->physical mapping (the static
    hybrid pool); the unified pool's allocator translate is not a flat table
    gather and has to take the reference chain.

    Returns the filled ``out_state_indices[:total_bs]`` view.
    """
    _fused_replay_state_indices_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        out_state_indices,
        valid_bs,
        total_bs,
        BS_UPPER=triton.next_power_of_2(total_bs),
    )
    return out_state_indices[:total_bs]


@triton.jit
def _fused_replayssm_replay_metadata_kernel(
    req_pool_indices_ptr,
    mamba_map_ptr,
    write_pos_ptr,
    force_flush_ptr,
    factor_page_map_ptr,
    out_state_indices_ptr,
    out_write_pos_ptr,
    out_force_flush_ptr,
    out_factor_page_indices_ptr,
    valid_bs,
    total_bs,
    CACHE_LEN: tl.constexpr,
    HAS_FORCE_FLUSH: tl.constexpr,
    ADVANCE_CURSOR: tl.constexpr,
    FACTOR_MODE: tl.constexpr,
    BS_UPPER: tl.constexpr,
):
    """Prepare ReplaySSM state, cursor, flush, and optional page metadata."""
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs

    req = tl.load(req_pool_indices_ptr + offs, mask=valid, other=0)
    state_idx = tl.load(mamba_map_ptr + req, mask=valid, other=0).to(tl.int32)
    state_idx = tl.where(valid, state_idx, -1)
    tl.store(out_state_indices_ptr + offs, state_idx, mask=in_range)

    if FACTOR_MODE == 1:
        tl.store(out_factor_page_indices_ptr + offs, state_idx, mask=in_range)
    elif FACTOR_MODE == 2:
        # The reference dynamic path gathers padded rows from request row 0 after
        # zeroing req_pool_indices, while state_idx remains the -1 skip sentinel.
        factor_page = tl.load(factor_page_map_ptr + req, mask=in_range, other=0)
        tl.store(out_factor_page_indices_ptr + offs, factor_page, mask=in_range)

    zeros_req = tl.zeros([BS_UPPER], dtype=req.dtype)
    tl.store(req_pool_indices_ptr + offs, zeros_req, mask=in_range & (~valid))

    safe_slot = tl.maximum(state_idx, 0)
    cur_pos = tl.load(write_pos_ptr + safe_slot, mask=in_range, other=0)
    tl.store(out_write_pos_ptr + offs, cur_pos, mask=in_range)

    if HAS_FORCE_FLUSH:
        force_flush = tl.load(force_flush_ptr + offs, mask=in_range, other=0).to(
            tl.int32
        )
    else:
        force_flush = tl.zeros([BS_UPPER], dtype=tl.int32)
    tl.store(out_force_flush_ptr + offs, force_flush, mask=in_range)

    if ADVANCE_CURSOR:
        flushed = (cur_pos == (CACHE_LEN - 1)) | (force_flush != 0)
        next_pos = tl.where(flushed, 0, (cur_pos + 1) % CACHE_LEN)
        # Shared state slots have the same cursor and flush decision. Atomic exchange
        # preserves the reference dedup semantics without a sort/unique launch chain.
        tl.atomic_xchg(write_pos_ptr + safe_slot, next_pos, mask=valid)


def fused_replayssm_replay_metadata(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    write_pos: torch.Tensor,
    force_flush: torch.Tensor | None,
    factor_page_mapping: torch.Tensor | None,
    out_state_indices: torch.Tensor,
    out_write_pos: torch.Tensor,
    out_force_flush: torch.Tensor,
    out_factor_page_indices: torch.Tensor | None,
    valid_bs: int,
    total_bs: int,
    cache_len: int,
    advance_cursor: bool,
    factor_pool_mode: str,
) -> torch.Tensor:
    """Refresh fixed-ring ReplaySSM replay buffers and advance slot cursors.

    This is the fused equivalent of the static-pool state-index gather followed by
    the ReplaySSM cursor snapshot, force-flush copy, and deduplicated cursor update.
    ``force_flush`` is optional for KDA and CUDA Graph capture; those cases write
    zeros to ``out_force_flush``. Static factor pages reuse state indices, while
    dynamic pages gather from the request-to-page mapping.
    """
    factor_modes = {"fixed": 0, "static": 1, "dynamic": 2}
    if factor_pool_mode not in factor_modes:
        raise ValueError(f"unsupported ReplaySSM factor pool mode: {factor_pool_mode}")
    if factor_pool_mode != "fixed" and out_factor_page_indices is None:
        raise ValueError("paged ReplaySSM metadata requires an output page buffer")
    if factor_pool_mode == "dynamic" and factor_page_mapping is None:
        raise ValueError("dynamic ReplaySSM metadata requires a page mapping")

    force_flush_arg = out_force_flush if force_flush is None else force_flush
    factor_page_mapping_arg = (
        mamba_index_mapping
        if factor_page_mapping is None
        else factor_page_mapping
    )
    out_factor_page_indices_arg = (
        out_state_indices
        if out_factor_page_indices is None
        else out_factor_page_indices
    )
    _fused_replayssm_replay_metadata_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        write_pos,
        force_flush_arg,
        factor_page_mapping_arg,
        out_state_indices,
        out_write_pos,
        out_force_flush,
        out_factor_page_indices_arg,
        valid_bs,
        total_bs,
        CACHE_LEN=cache_len,
        HAS_FORCE_FLUSH=force_flush is not None,
        ADVANCE_CURSOR=advance_cursor,
        FACTOR_MODE=factor_modes[factor_pool_mode],
        BS_UPPER=triton.next_power_of_2(total_bs),
    )
    return out_state_indices[:total_bs]
