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
def _fused_replayssm_decode_graph_input_staging_kernel(
    src_input_ids_ptr,
    src_positions_ptr,
    src_out_cache_loc_ptr,
    src_req_pool_indices_ptr,
    src_seq_lens_ptr,
    src_mamba_track_indices_ptr,
    src_mamba_track_mask_ptr,
    dst_input_ids_ptr,
    dst_positions_ptr,
    dst_out_cache_loc_ptr,
    dst_req_pool_indices_ptr,
    dst_seq_lens_ptr,
    dst_mrope_positions_ptr,
    dst_mamba_track_indices_ptr,
    dst_mamba_track_mask_ptr,
    raw_bs,
    padded_bs,
    raw_num_tokens,
    padded_num_tokens,
    mrope_row_stride,
    seq_len_fill_value,
    HAS_MAMBA_TRACK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Stage the pointer-stable decode inputs consumed by a captured graph."""
    offs = tl.arange(0, BLOCK_SIZE)

    raw_token = offs < raw_num_tokens
    padded_token = offs < padded_num_tokens
    input_id = tl.load(src_input_ids_ptr + offs, mask=raw_token, other=0)
    position = tl.load(src_positions_ptr + offs, mask=raw_token, other=0)
    out_cache_loc = tl.load(src_out_cache_loc_ptr + offs, mask=raw_token, other=0)
    # input_ids uses KEEP_PAD. The other token-axis index buffers must clear
    # bucket padding on every replay.
    tl.store(dst_input_ids_ptr + offs, input_id, mask=raw_token)
    tl.store(dst_positions_ptr + offs, position, mask=padded_token)
    tl.store(dst_out_cache_loc_ptr + offs, out_cache_loc, mask=padded_token)
    # Text-only Qwen3.5 uses the same position on all three mRoPE axes.
    tl.store(dst_mrope_positions_ptr + offs, position, mask=padded_token)
    tl.store(
        dst_mrope_positions_ptr + mrope_row_stride + offs,
        position,
        mask=padded_token,
    )
    tl.store(
        dst_mrope_positions_ptr + 2 * mrope_row_stride + offs,
        position,
        mask=padded_token,
    )

    raw_row = offs < raw_bs
    padded_row = offs < padded_bs
    req_pool_index = tl.load(src_req_pool_indices_ptr + offs, mask=raw_row, other=0)
    seq_len = tl.load(src_seq_lens_ptr + offs, mask=raw_row, other=0)
    seq_len = tl.where(raw_row, seq_len, seq_len_fill_value)
    tl.store(dst_req_pool_indices_ptr + offs, req_pool_index, mask=padded_row)
    tl.store(dst_seq_lens_ptr + offs, seq_len, mask=padded_row)
    if HAS_MAMBA_TRACK:
        track_index = tl.load(
            src_mamba_track_indices_ptr + offs, mask=raw_row, other=0
        )
        track_mask = tl.load(src_mamba_track_mask_ptr + offs, mask=raw_row, other=0)
        tl.store(dst_mamba_track_indices_ptr + offs, track_index, mask=padded_row)
        tl.store(dst_mamba_track_mask_ptr + offs, track_mask, mask=padded_row)


def fused_replayssm_decode_graph_input_staging(
    *,
    src_input_ids: torch.Tensor,
    src_positions: torch.Tensor,
    src_out_cache_loc: torch.Tensor,
    src_req_pool_indices: torch.Tensor,
    src_seq_lens: torch.Tensor,
    src_mamba_track_indices: torch.Tensor | None,
    src_mamba_track_mask: torch.Tensor | None,
    dst_input_ids: torch.Tensor,
    dst_positions: torch.Tensor,
    dst_out_cache_loc: torch.Tensor,
    dst_req_pool_indices: torch.Tensor,
    dst_seq_lens: torch.Tensor,
    dst_mrope_positions: torch.Tensor,
    dst_mamba_track_indices: torch.Tensor | None,
    dst_mamba_track_mask: torch.Tensor | None,
    raw_bs: int,
    padded_bs: int,
    raw_num_tokens: int,
    padded_num_tokens: int,
    seq_len_fill_value: int,
) -> None:
    """Copy the five decode inputs needed by ReplaySSM's in-graph metadata.

    ``torch._foreach_copy_`` sends a tensor-list descriptor from pageable host
    memory before launching its multi-tensor kernel. This fixed-pointer kernel
    carries the pointers as launch arguments and folds the graph-bucket padding
    reset into the same launch.
    """
    has_mamba_track = src_mamba_track_indices is not None
    if has_mamba_track != (src_mamba_track_mask is not None):
        raise ValueError("mamba track indices and mask must be provided together")
    if has_mamba_track != (dst_mamba_track_indices is not None):
        raise ValueError("source and destination mamba track indices must match")
    if has_mamba_track != (dst_mamba_track_mask is not None):
        raise ValueError("source and destination mamba track masks must match")

    dummy = dst_req_pool_indices
    block_size = triton.next_power_of_2(max(padded_bs, padded_num_tokens))
    _fused_replayssm_decode_graph_input_staging_kernel[(1,)](
        src_input_ids,
        src_positions,
        src_out_cache_loc,
        src_req_pool_indices,
        src_seq_lens,
        dummy if src_mamba_track_indices is None else src_mamba_track_indices,
        dummy if src_mamba_track_mask is None else src_mamba_track_mask,
        dst_input_ids,
        dst_positions,
        dst_out_cache_loc,
        dst_req_pool_indices,
        dst_seq_lens,
        dst_mrope_positions,
        dummy if dst_mamba_track_indices is None else dst_mamba_track_indices,
        dummy if dst_mamba_track_mask is None else dst_mamba_track_mask,
        raw_bs,
        padded_bs,
        raw_num_tokens,
        padded_num_tokens,
        dst_mrope_positions.stride(0),
        seq_len_fill_value,
        HAS_MAMBA_TRACK=has_mamba_track,
        BLOCK_SIZE=block_size,
    )


@triton.jit
def _fused_replayssm_replay_metadata_kernel(
    req_pool_indices_ptr,
    mamba_map_ptr,
    write_pos_ptr,
    force_flush_ptr,
    seq_lens_ptr,
    factor_page_map_ptr,
    logical_cursor_slots_ptr,
    logical_cursor_map_ptr,
    logical_checkpoint_table_ptr,
    logical_conv_table_ptr,
    logical_factor_page_table_ptr,
    logical_pending_table_ptr,
    out_state_indices_ptr,
    out_write_pos_ptr,
    out_force_flush_ptr,
    out_factor_page_indices_ptr,
    out_logical_mask_ptr,
    out_logical_checkpoint_indices_ptr,
    out_logical_conv_indices_ptr,
    out_query_start_loc_ptr,
    valid_bs,
    total_bs,
    CACHE_LEN: tl.constexpr,
    HAS_FORCE_FLUSH: tl.constexpr,
    COMPUTE_FORCE_FLUSH: tl.constexpr,
    TRACK_INTERVAL: tl.constexpr,
    ADVANCE_CURSOR: tl.constexpr,
    FACTOR_MODE: tl.constexpr,
    VALID_FROM_REQ_POOL_INDICES: tl.constexpr,
    WRITE_QUERY_START_LOC: tl.constexpr,
    HAS_LOGICAL_STATE: tl.constexpr,
    LOGICAL_CURSOR_FROM_REQ: tl.constexpr,
    BS_UPPER: tl.constexpr,
):
    """Prepare ReplaySSM state, cursor, flush, and optional page metadata."""
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    req = tl.load(req_pool_indices_ptr + offs, mask=in_range, other=0)
    if VALID_FROM_REQ_POOL_INDICES:
        # Request-pool row 0 is reserved for graph padding. The replay buffer
        # registry zeros padded rows before graph launch, so an in-graph kernel
        # can derive the live width without a captured host scalar.
        valid = in_range & (req != 0)
    else:
        valid = offs < valid_bs
    if HAS_LOGICAL_STATE:
        if LOGICAL_CURSOR_FROM_REQ:
            logical_cursor = tl.load(
                logical_cursor_map_ptr + req, mask=valid, other=0
            ).to(tl.int32)
        else:
            logical_cursor = tl.load(
                logical_cursor_slots_ptr + offs, mask=valid, other=0
            ).to(tl.int32)
        logical = valid & (logical_cursor > 0)
        logical_checkpoint_idx = tl.load(
            logical_checkpoint_table_ptr + logical_cursor,
            mask=logical,
            other=0,
        ).to(tl.int32)
        logical_conv_idx = tl.load(
            logical_conv_table_ptr + logical_cursor, mask=logical, other=0
        ).to(tl.int32)
        logical_factor_page = tl.load(
            logical_factor_page_table_ptr + logical_cursor,
            mask=logical,
            other=0,
        ).to(tl.int32)
        logical_pending = tl.load(
            logical_pending_table_ptr + logical_cursor, mask=logical, other=0
        ).to(tl.int32)
    else:
        logical_cursor = tl.zeros([BS_UPPER], dtype=tl.int32)
        logical = tl.zeros([BS_UPPER], dtype=tl.int1)
        logical_checkpoint_idx = tl.zeros([BS_UPPER], dtype=tl.int32)
        logical_conv_idx = tl.zeros([BS_UPPER], dtype=tl.int32)
        logical_factor_page = tl.zeros([BS_UPPER], dtype=tl.int32)
        logical_pending = tl.zeros([BS_UPPER], dtype=tl.int32)
    physical_valid = valid & (~logical)
    state_idx = tl.load(mamba_map_ptr + req, mask=physical_valid, other=0).to(tl.int32)
    state_idx = tl.where(physical_valid, state_idx, -1)
    tl.store(out_state_indices_ptr + offs, state_idx, mask=in_range)
    if HAS_LOGICAL_STATE:
        tl.store(out_logical_mask_ptr + offs, logical, mask=in_range)
        tl.store(
            out_logical_checkpoint_indices_ptr + offs,
            logical_checkpoint_idx,
            mask=in_range,
        )
        tl.store(
            out_logical_conv_indices_ptr + offs,
            logical_conv_idx,
            mask=in_range,
        )

    if FACTOR_MODE == 1:
        factor_page = state_idx
    elif FACTOR_MODE == 2:
        # The reference dynamic path gathers padded rows from request row 0 after
        # zeroing req_pool_indices, while state_idx remains the -1 skip sentinel.
        factor_page = tl.load(factor_page_map_ptr + req, mask=in_range, other=0)
    else:
        factor_page = state_idx
    if FACTOR_MODE != 0:
        factor_page = tl.where(logical, logical_factor_page, factor_page)
        tl.store(out_factor_page_indices_ptr + offs, factor_page, mask=in_range)

    zeros_req = tl.zeros([BS_UPPER], dtype=req.dtype)
    tl.store(req_pool_indices_ptr + offs, zeros_req, mask=in_range & (~valid))

    safe_slot = tl.maximum(state_idx, 0)
    cur_pos = tl.load(write_pos_ptr + safe_slot, mask=physical_valid, other=0)
    effective_pos = tl.where(logical, logical_pending, cur_pos)
    tl.store(out_write_pos_ptr + offs, effective_pos, mask=in_range)

    if COMPUTE_FORCE_FLUSH:
        seq_len = tl.load(seq_lens_ptr + offs, mask=physical_valid, other=1)
        force_flush = (seq_len % TRACK_INTERVAL == 0).to(tl.int32)
    elif HAS_FORCE_FLUSH:
        force_flush = tl.load(force_flush_ptr + offs, mask=in_range, other=0).to(
            tl.int32
        )
    else:
        force_flush = tl.zeros([BS_UPPER], dtype=tl.int32)
    force_flush = tl.where(logical, 0, force_flush)
    tl.store(out_force_flush_ptr + offs, force_flush, mask=in_range)

    if WRITE_QUERY_START_LOC:
        valid_count = tl.sum(valid.to(tl.int32), axis=0)
        tl.store(
            out_query_start_loc_ptr + offs,
            tl.minimum(offs, valid_count),
            mask=in_range,
        )
        tl.store(out_query_start_loc_ptr + total_bs, valid_count)

    if ADVANCE_CURSOR:
        flushed = (cur_pos == (CACHE_LEN - 1)) | (force_flush != 0)
        next_pos = tl.where(flushed, 0, (cur_pos + 1) % CACHE_LEN)
        # Shared state slots have the same cursor and flush decision. Atomic exchange
        # preserves the reference dedup semantics without a sort/unique launch chain.
        tl.atomic_xchg(write_pos_ptr + safe_slot, next_pos, mask=physical_valid)
        if HAS_LOGICAL_STATE:
            tl.atomic_xchg(
                logical_pending_table_ptr + logical_cursor,
                logical_pending + 1,
                mask=logical,
            )


def fused_replayssm_replay_metadata(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    write_pos: torch.Tensor,
    force_flush: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    factor_page_mapping: torch.Tensor | None,
    out_state_indices: torch.Tensor,
    out_write_pos: torch.Tensor,
    out_force_flush: torch.Tensor,
    out_factor_page_indices: torch.Tensor | None,
    out_query_start_loc: torch.Tensor | None = None,
    valid_bs: int,
    total_bs: int,
    cache_len: int,
    track_interval: int,
    advance_cursor: bool,
    factor_pool_mode: str,
    valid_from_req_pool_indices: bool = False,
    logical_cursor_slots: torch.Tensor | None = None,
    logical_cursor_mapping: torch.Tensor | None = None,
    logical_checkpoint_table: torch.Tensor | None = None,
    logical_conv_table: torch.Tensor | None = None,
    logical_factor_page_table: torch.Tensor | None = None,
    logical_pending_table: torch.Tensor | None = None,
    out_logical_mask: torch.Tensor | None = None,
    out_logical_checkpoint_indices: torch.Tensor | None = None,
    out_logical_conv_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Refresh fixed-ring ReplaySSM replay buffers and advance slot cursors.

    This is the fused equivalent of the static-pool state-index gather followed by
    the ReplaySSM cursor snapshot, force-flush copy, and deduplicated cursor update.
    ``force_flush`` can be supplied directly by the reference path. The graph
    path instead supplies device-resident ``seq_lens`` and computes the flush
    predicate in-kernel, avoiding a pageable H2D copy and stream synchronization.
    Both are optional for KDA and CUDA Graph capture; those cases write zeros to
    ``out_force_flush``. Static factor pages reuse state indices, while dynamic
    pages gather from the request-to-page mapping.
    """
    factor_modes = {"fixed": 0, "static": 1, "dynamic": 2}
    if factor_pool_mode not in factor_modes:
        raise ValueError(f"unsupported ReplaySSM factor pool mode: {factor_pool_mode}")
    if factor_pool_mode != "fixed" and out_factor_page_indices is None:
        raise ValueError("paged ReplaySSM metadata requires an output page buffer")
    if factor_pool_mode == "dynamic" and factor_page_mapping is None:
        raise ValueError("dynamic ReplaySSM metadata requires a page mapping")
    if force_flush is not None and seq_lens is not None:
        raise ValueError("pass either force_flush or seq_lens, not both")
    if seq_lens is not None and track_interval < 1:
        raise ValueError(f"track_interval must be >= 1, got {track_interval}")
    logical_tables = (
        logical_checkpoint_table,
        logical_conv_table,
        logical_factor_page_table,
        logical_pending_table,
        out_logical_mask,
        out_logical_checkpoint_indices,
        out_logical_conv_indices,
    )
    logical_sources = (logical_cursor_slots, logical_cursor_mapping)
    has_logical_state = any(arg is not None for arg in logical_sources + logical_tables)
    if has_logical_state and not all(arg is not None for arg in logical_tables):
        raise ValueError("logical ReplaySSM metadata requires all cursor-table tensors")
    if has_logical_state and sum(arg is not None for arg in logical_sources) != 1:
        raise ValueError(
            "logical ReplaySSM metadata requires exactly one cursor source"
        )

    force_flush_arg = out_force_flush if force_flush is None else force_flush
    seq_lens_arg = out_force_flush if seq_lens is None else seq_lens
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
    out_query_start_loc_arg = (
        out_state_indices if out_query_start_loc is None else out_query_start_loc
    )
    logical_cursor_slots_arg = (
        out_state_indices if logical_cursor_slots is None else logical_cursor_slots
    )
    logical_cursor_mapping_arg = (
        out_state_indices
        if logical_cursor_mapping is None
        else logical_cursor_mapping
    )
    logical_checkpoint_table_arg = (
        out_state_indices
        if logical_checkpoint_table is None
        else logical_checkpoint_table
    )
    logical_conv_table_arg = (
        out_state_indices if logical_conv_table is None else logical_conv_table
    )
    logical_factor_page_table_arg = (
        out_state_indices
        if logical_factor_page_table is None
        else logical_factor_page_table
    )
    logical_pending_table_arg = (
        out_state_indices if logical_pending_table is None else logical_pending_table
    )
    out_logical_mask_arg = (
        out_state_indices if out_logical_mask is None else out_logical_mask
    )
    out_logical_checkpoint_indices_arg = (
        out_state_indices
        if out_logical_checkpoint_indices is None
        else out_logical_checkpoint_indices
    )
    out_logical_conv_indices_arg = (
        out_state_indices
        if out_logical_conv_indices is None
        else out_logical_conv_indices
    )
    _fused_replayssm_replay_metadata_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        write_pos,
        force_flush_arg,
        seq_lens_arg,
        factor_page_mapping_arg,
        logical_cursor_slots_arg,
        logical_cursor_mapping_arg,
        logical_checkpoint_table_arg,
        logical_conv_table_arg,
        logical_factor_page_table_arg,
        logical_pending_table_arg,
        out_state_indices,
        out_write_pos,
        out_force_flush,
        out_factor_page_indices_arg,
        out_logical_mask_arg,
        out_logical_checkpoint_indices_arg,
        out_logical_conv_indices_arg,
        out_query_start_loc_arg,
        valid_bs,
        total_bs,
        CACHE_LEN=cache_len,
        HAS_FORCE_FLUSH=force_flush is not None,
        COMPUTE_FORCE_FLUSH=seq_lens is not None,
        TRACK_INTERVAL=track_interval,
        ADVANCE_CURSOR=advance_cursor,
        FACTOR_MODE=factor_modes[factor_pool_mode],
        VALID_FROM_REQ_POOL_INDICES=valid_from_req_pool_indices,
        WRITE_QUERY_START_LOC=out_query_start_loc is not None,
        HAS_LOGICAL_STATE=has_logical_state,
        LOGICAL_CURSOR_FROM_REQ=logical_cursor_mapping is not None,
        BS_UPPER=triton.next_power_of_2(total_bs),
    )
    return out_state_indices[:total_bs]
