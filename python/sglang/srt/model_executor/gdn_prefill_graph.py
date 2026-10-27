"""Stable metadata for ordinary dense-State GDN in bucketed prefill graphs."""

from dataclasses import dataclass

import torch


def gdn_graph_ineligible_reason(batch, max_requests, allow_factor_capture=False, allow_state_capture=False,
                                allow_convreplay_state_capture=False, allow_convreplay_install=False):
    if not batch.forward_mode.is_extend() or batch.spec_info is not None:
        return "forward_mode"
    if batch.batch_size > max_requests:
        return "request_capacity"
    queue = getattr(batch, "convreplay_state_capture_queue_valid", None)
    used = getattr(batch, "convreplay_state_capture_queue_used", None)
    if (used or (queue is not None and used is None)) and not allow_convreplay_state_capture:
        return "convreplay_state_capture"
    if getattr(batch, "convreplay_capture_source", None) is not None and not allow_convreplay_install:
        return "convreplay_capture_source"
    if getattr(batch, "convreplay_capture_session", None) is not None:
        return "convreplay_capture_session"
    for field in (
        "mamba_logical_cursors",
        "mamba_factor_capture_tokens",
        "mamba_factor_continuation_tokens",
        "replayssm_direct_factor_pages",
        "replayssm_segmented_factor_capture_requests",
        "replayssm_factor_initial_ready_event",
    ):
        if field == "mamba_factor_capture_tokens" and allow_factor_capture:
            continue
        if getattr(batch, field, None) is not None:
            return field
    if getattr(batch, "replayssm_prefix_recompute", False):
        return "standalone_recompute"
    if batch.mamba_track_mask is not None and bool(batch.mamba_track_mask.any()):
        if not allow_state_capture:
            return "state_tracking"
    lengths = batch.extend_seq_lens_cpu
    if (
        lengths is None
        or len(lengths) != batch.batch_size
        or any(length <= 0 for length in lengths)
    ):
        return "sequence_lengths"
    capture = getattr(batch, "mamba_factor_capture_tokens", None)
    if capture is not None and allow_factor_capture and (
        batch.batch_size != 1
        or not getattr(batch, "mamba_factor_capture_update_state", False)
        or getattr(batch, "mamba_factor_capture_start", 0)
        or getattr(batch, "mamba_factor_capture_g_prefix", False)
        or not 0 < capture <= lengths[0]
    ):
        return "factor_capture_shape"
    return None


@dataclass
class GDNPrefillGraphMetadata:
    capacity: int
    max_requests: int
    query_start_loc: torch.Tensor
    state_indices: torch.Tensor
    has_initial_state: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_offsets: torch.Tensor
    output_chunk_indices: torch.Tensor
    capture_pages: torch.Tensor | None = None
    track_params: torch.Tensor | None = None
    fp32_checkpoints: bool = True

    @classmethod
    def allocate(cls, capacity, max_requests, device, capture_max_pages=0, state_capture=False):
        if capture_max_pages and max_requests != 1:
            raise ValueError("Factor capture Graph currently supports one request")
        if capacity < 1 or max_requests < 1:
            raise ValueError("GDN graph capacities must be positive")
        output_tile = min(64, max(16, 1 << (capacity - 1).bit_length()))
        # Per-sequence rounding can add at most N-1 chunks to the packed bound.
        chunks = (capacity + 63) // 64 + max_requests - 1
        output_chunks = (capacity + output_tile - 1) // output_tile + max_requests - 1
        return cls(
            capacity,
            max_requests,
            torch.zeros(max_requests + 1, dtype=torch.int32, device=device),
            torch.full((max_requests,), -1, dtype=torch.int32, device=device),
            torch.zeros(max_requests, dtype=torch.bool, device=device),
            torch.full((chunks, 2), -1, dtype=torch.int32, device=device),
            torch.zeros(max_requests + 1, dtype=torch.int32, device=device),
            torch.full((output_chunks, 2), -1, dtype=torch.int32, device=device),
            torch.zeros((max_requests, min(capture_max_pages, (capacity + 15) // 16)), dtype=torch.int32, device=device)
            if capture_max_pages else None,
            torch.full((max_requests, 3), -1, dtype=torch.int32, device=device) if state_capture else None,
        )

    def tensors(self):
        return (
            self.query_start_loc,
            self.state_indices,
            self.has_initial_state,
            self.chunk_indices,
            self.chunk_offsets,
            self.output_chunk_indices,
        ) + ((self.capture_pages,) if self.capture_pages is not None else ()) + ((self.track_params,) if self.track_params is not None else ())

    def fill(self, lengths, state_indices, prefix_lengths, capture_pages=None,
             track_mask=None, track_indices=None, track_seqlens=None):
        lengths = tuple(int(length) for length in lengths)
        if (
            not lengths
            or len(lengths) > self.max_requests
            or sum(lengths) > self.capacity
        ):
            raise ValueError("GDN graph request exceeds its captured capacity")
        if any(length <= 0 for length in lengths) or len(prefix_lengths) != len(
            lengths
        ):
            raise ValueError("GDN graph requires positive valid sequence lengths")
        if state_indices.numel() != len(lengths):
            raise ValueError("GDN graph State indices must match requests")
        if self.track_params is not None:
            self.track_params.fill_(-1)
            if track_mask is not None:
                masks = track_mask.tolist()
                indices = track_indices.tolist()
                seqlens = track_seqlens.tolist()
                params = []
                chunk_start = 0
                for row, length in enumerate(lengths):
                    if masks[row]:
                        relative = int(seqlens[row]) - int(prefix_lengths[row])
                        boundary = relative // 64 * 64
                        if not 0 < boundary <= length:
                            raise ValueError("State capture boundary is outside the valid prefill")
                        source = -1 if relative % 64 == 0 else chunk_start + relative // 64
                        if source < 0 and boundary != length:
                            raise ValueError("Final State capture must end at the request boundary")
                        params.append([int(indices[row]), source, boundary])
                    else:
                        params.append([-1, -1, -1])
                    chunk_start += (length + 63) // 64
                params.extend([[-1, -1, -1]] * (self.max_requests - len(lengths)))
                self.track_params.copy_(torch.tensor(params, dtype=torch.int32))
        if self.capture_pages is not None:
            self.capture_pages.zero_()
            if capture_pages is not None:
                pages = capture_pages.reshape(len(lengths), -1)
                if len(lengths) != 1 or pages.shape[1] > self.capture_pages.shape[1]:
                    raise ValueError("Factor capture metadata exceeds its Graph capacity")
                self.capture_pages[:len(lengths), :pages.shape[1]].copy_(pages)
        ends = [0]
        offsets = [0]
        chunks = []
        output_chunks = []
        output_tile = min(64, max(16, 1 << (self.capacity - 1).bit_length()))
        for seq, length in enumerate(lengths):
            ends.append(ends[-1] + length)
            offsets.append(offsets[-1] + (length + 63) // 64)
            chunks.extend((seq, chunk) for chunk in range((length + 63) // 64))
            output_chunks.extend(
                (seq, chunk)
                for chunk in range((length + output_tile - 1) // output_tile)
            )
        ends.extend([ends[-1]] * (self.max_requests - len(lengths)))
        offsets.extend([offsets[-1]] * (self.max_requests - len(lengths)))
        # Fill outside capture; empty slots/chunks must not retain a prior batch.
        self.query_start_loc.copy_(torch.tensor(ends, dtype=torch.int32))
        self.chunk_offsets.copy_(torch.tensor(offsets, dtype=torch.int32))
        self.state_indices.fill_(-1)
        self.state_indices[: len(lengths)].copy_(state_indices)
        self.has_initial_state.zero_()
        self.has_initial_state[: len(lengths)].copy_(
            torch.tensor([length > 0 for length in prefix_lengths])
        )
        for buffer, values in (
            (self.chunk_indices, chunks),
            (self.output_chunk_indices, output_chunks),
        ):
            buffer.fill_(-1)
            buffer[: len(values)].copy_(torch.tensor(values, dtype=torch.int32))


def gdn_prefill_graph_forward(
    mixed_qkv,
    a,
    b,
    conv_weights,
    conv_bias,
    activation,
    a_log,
    dt_bias,
    state_pool,
    conv_pool,
    metadata,
    *,
    num_q_heads,
    num_k_heads,
    num_v_heads,
    head_q_dim,
    head_k_dim,
    head_v_dim,
    factor_cache=None,
    capture_batch=None,
    install_states=(),
    install_source_conv=None,
    layer_index=0,
    full_factor_store=None,
):
    if full_factor_store is not None:
        full_factor_store.capture_layer(mixed_qkv, a, b, a_log, dt_bias, layer_index)
        install_states = ()
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule_fwd
    from sglang.kernels.ops.attention.fla.fused_gdn_gating import fused_gdn_gating
    from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkv_split_gdn_prefill,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

    # All staging slots are captured, including disabled ones. Their device
    # metadata, not the capture-time Python prepared flag, controls each replay.
    if install_states:
        from sglang.srt.model_executor.gdn_convreplay_install_graph import capture_convreplay_staging

        for state in install_states:
            capture_convreplay_staging(
                raw_mixed_qkv=mixed_qkv, a=a, b=b, a_log=a_log, dt_bias=dt_bias,
                source_conv=install_source_conv, layer_index=layer_index, state=state,
            )

    factor_args = {}
    if metadata.capture_pages is not None:
        from sglang.srt.model_executor.gdn_factor_capture_graph import (
            capture_graph_conv,
        )

        if factor_cache is None:
            raise ValueError("Factor capture Graph requires resident Factor buffers")
        capture_graph_conv(factor_cache, mixed_qkv, conv_pool, metadata)
        factor_args = {
            "factor_d": factor_cache.replayssm_d,
            "factor_k": factor_cache.replayssm_k,
            "factor_g": factor_cache.replayssm_g,
            "factor_page_indices": metadata.capture_pages,
            "capture_factor_tokens": metadata.capture_pages.shape[1] * 16,
        }
    convolved = causal_conv1d_fn(
        mixed_qkv.T,
        conv_weights,
        conv_bias,
        conv_pool,
        metadata.query_start_loc,
        [metadata.capacity] * metadata.max_requests,
        cache_indices=metadata.state_indices,
        has_initial_state=metadata.has_initial_state,
        activation=activation,
    )
    q, k, v = fused_qkv_split_gdn_prefill(
        convolved.T,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_q_dim,
        head_k_dim,
        head_v_dim,
    )
    g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
    q, k = l2norm_fwd(q), l2norm_fwd(k)
    _, output, _, _, checkpoints, _ = chunk_gated_delta_rule_fwd(
        q,
        k,
        v,
        g,
        beta,
        head_k_dim**-0.5,
        state_pool,
        metadata.state_indices,
        cu_seqlens=metadata.query_start_loc,
        chunk_indices=metadata.chunk_indices,
        chunk_offsets=metadata.chunk_offsets,
        output_chunk_indices=metadata.output_chunk_indices,
        fp32_checkpoints=(metadata.track_params is not None or (
            capture_batch is not None and capture_batch.convreplay_state_capture_queue_valid is not None
        )) and metadata.fp32_checkpoints,
        **factor_args,
    )
    if metadata.track_params is not None:
        from sglang.srt.model_executor.gdn_state_capture_graph import (
            capture_graph_state,
        )

        capture_graph_state(mixed_qkv, checkpoints, state_pool, conv_pool, metadata)
    if capture_batch is not None and capture_batch.convreplay_state_capture_queue_valid is not None:
        from sglang.kernels.ops.mamba.flattened_state_capture_triton import capture_flattened_state

        capture_flattened_state(
            mixed_qkv.T, checkpoints, conv_pool, state_pool,
            capture_batch.convreplay_state_capture_queue_valid,
            capture_batch.convreplay_state_capture_queue_conv_end,
            capture_batch.convreplay_state_capture_queue_checkpoint_source,
            capture_batch.convreplay_state_capture_queue_dst_slot,
        )
    return output
