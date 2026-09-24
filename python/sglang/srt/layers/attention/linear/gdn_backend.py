import copy
import os
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch

from sglang.kernels.ops.attention.fla.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.configs.hybrid_arch import hybrid_gdn_config
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    build_verify_intermediate_state_indices,
    get_linear_attn_decode_backend,
    get_linear_attn_prefill_backend,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_server_args
from sglang.srt.utils import is_cpu, is_cuda, is_hip, is_npu, is_xpu
from sglang.srt.utils.common import rank0_log

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk_delta_h import (
        CHUNK_SIZE as FLA_CHUNK_SIZE,
    )

if is_cuda() or is_hip():
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkv_split_gdn_prefill,
    )

MAX_FUSED_QKV_SPLIT_DIM = 8192


@dataclass(frozen=True)
class _MixedExtendSubset:
    forward_batch: ForwardBatch
    metadata: object
    token_indices: torch.Tensor


@dataclass(frozen=True)
class _MixedExtendPlan:
    source_batch: ForwardBatch
    source_metadata: object
    logical: _MixedExtendSubset
    physical: _MixedExtendSubset


if is_cuda():
    from sglang.srt.layers.attention.mamba.causal_conv1d import (
        causal_conv1d_fn as causal_conv1d_fn_cuda,
    )

    causal_conv1d_fn = causal_conv1d_fn_cuda
elif is_xpu():
    from sgl_kernel import causal_conv1d_fn_xpu, causal_conv1d_update_xpu

    causal_conv1d_fn = causal_conv1d_fn_xpu
    causal_conv1d_update = causal_conv1d_update_xpu
elif is_npu():
    from sgl_kernel_npu.fla.fused_gdn_gating import fused_gdn_gating_npu
    from sgl_kernel_npu.mamba.causal_conv1d import (
        causal_conv1d_fn_npu,
        causal_conv1d_update_npu,
    )

    fused_gdn_gating = fused_gdn_gating_npu
    causal_conv1d_fn = causal_conv1d_fn_npu
    causal_conv1d_update = causal_conv1d_update_npu
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    causal_conv1d_fn = causal_conv1d_fn_cpu
    causal_conv1d_update = causal_conv1d_update_cpu
    fused_gdn_gating = torch.ops.sgl_kernel.fused_gdn_gating_cpu


def _capture_replayssm_conv_decode(
    *,
    layer_cache,
    raw_mixed_qkv: torch.Tensor,
    page_indices: torch.Tensor,
    write_pos: torch.Tensor,
    conv_states: torch.Tensor,
    conv_indices: torch.Tensor,
    logical_conv_states: Optional[torch.Tensor] = None,
    logical_conv_indices: Optional[torch.Tensor] = None,
    logical_mask: Optional[torch.Tensor] = None,
) -> None:
    """Capture one raw conv input and the page-start conv window per row."""
    conv_inputs = layer_cache.replayssm_conv_inputs
    base_conv = layer_cache.replayssm_base_conv
    if conv_inputs is None:
        return
    if os.environ.get("SGLANG_REPLAYSSM_FUSED_CONV_DECODE") == "1":
        from sglang.srt.model_executor.gdn_decode_conv_capture import capture_decode_conv

        capture_decode_conv(
            layer_cache=layer_cache, raw_mixed_qkv=raw_mixed_qkv,
            page_indices=page_indices, write_pos=write_pos,
            conv_states=conv_states, conv_indices=conv_indices,
            logical_conv_states=logical_conv_states, logical_conv_indices=logical_conv_indices,
            logical_mask=logical_mask,
        )
        return
    pages = page_indices.to(torch.long).clamp(0, conv_inputs.shape[0] - 1)
    positions = write_pos.to(torch.long).clamp(0, conv_inputs.shape[-1] - 1)
    conv_inputs[pages, :, positions] = raw_mixed_qkv
    old_base = base_conv[pages]
    source_base = conv_states[conv_indices.to(torch.long).clamp(min=0)]
    if logical_mask is not None:
        if logical_conv_states is None or logical_conv_indices is None:
            raise ValueError("logical conv capture requires state and indices")
        logical_source_base = logical_conv_states[logical_conv_indices.to(torch.long)]
        source_base = torch.where(
            logical_mask[:, None, None], logical_source_base, source_base
        )
    base_conv[pages] = torch.where(
        (positions == 0)[:, None, None], source_base, old_base
    )


def _capture_replayssm_conv_packed(
    *,
    layer_cache,
    raw_mixed_qkv: torch.Tensor,
    page_indices: torch.Tensor,
    token_indices: torch.Tensor,
    write_pos: torch.Tensor,
    conv_states: torch.Tensor,
    conv_indices: torch.Tensor,
    capture_start: int = 0,
) -> None:
    """Capture packed equal-length extend inputs into page-aligned storage."""
    conv_inputs = layer_cache.replayssm_conv_inputs
    base_conv = layer_cache.replayssm_base_conv
    if conv_inputs is None:
        return
    pages = page_indices.to(torch.long).clamp(0, conv_inputs.shape[0] - 1)
    if pages.ndim == 1:
        expanded_pages = pages.unsqueeze(0).expand_as(write_pos).reshape(-1)
        positions = (
            write_pos.reshape(-1).to(torch.long).clamp(0, conv_inputs.shape[-1] - 1)
        )
    elif pages.ndim == 2:
        batch_size = pages.shape[0]
        page_tokens = conv_inputs.shape[-1]
        page_slots = torch.div(write_pos, page_tokens, rounding_mode="floor")
        page_slots = page_slots.clamp(0, pages.shape[1] - 1).to(torch.long)
        rows = torch.arange(batch_size, device=pages.device).unsqueeze(0)
        expanded_pages = pages[rows, page_slots].reshape(-1)
        positions = torch.remainder(write_pos, page_tokens).reshape(-1).to(torch.long)
    else:
        raise ValueError("packed Factor pages must be one- or two-dimensional")
    tokens = token_indices.reshape(-1).to(torch.long)
    conv_inputs[expanded_pages, :, positions] = raw_mixed_qkv[tokens]
    source_base = conv_states[conv_indices.to(torch.long)]
    if capture_start:
        window = base_conv.shape[-1]
        if capture_start < window:
            raise ValueError("nonzero capture offset must include the conv history")
        preceding = token_indices[0, :, None] + torch.arange(
            -window, 0, device=raw_mixed_qkv.device
        )[None, :]
        source_base = raw_mixed_qkv[preceding.long()].transpose(1, 2)
    if pages.ndim == 1:
        start_columns = (write_pos == 0).any(dim=0)
        old_base = base_conv[pages]
        base_conv[pages] = torch.where(
            start_columns[:, None, None], source_base, old_base
        )
        return

    base_conv[pages[:, 0]] = source_base
    conv_window = base_conv.shape[-1]
    if pages.shape[1] > 1:
        sequence_starts = token_indices[0].to(torch.long)[:, None, None]
        page_starts = (
            torch.arange(1, pages.shape[1], device=pages.device, dtype=torch.long)
            * conv_inputs.shape[-1]
        )[None, :, None]
        window_offsets = torch.arange(
            -conv_window, 0, device=pages.device, dtype=torch.long
        )[None, None, :]
        base_tokens = sequence_starts + page_starts + window_offsets
        prior_inputs = raw_mixed_qkv[base_tokens]
        base_conv[pages[:, 1:]] = prior_inputs.transpose(-1, -2)


def flashinfer_gdn_prefill_default(model_runner: ModelRunner) -> Optional[str]:
    """FlashInfer for the narrow SM100 GDN prefill domain we validated, else None."""
    args = model_runner.server_args
    if (
        args.linear_attn_prefill_backend is not None
        or args.linear_attn_backend != "triton"
        or args.enable_page_major_kv_layout
        or not is_cuda()
        or torch.cuda.get_device_capability()[0] != 10
    ):
        return None

    cuda_version = torch.version.cuda
    chunk_size = args.chunked_prefill_size
    config = hybrid_gdn_config(model_runner.model_config)
    if (
        cuda_version is None
        or int(cuda_version.split(".", 1)[0]) < 13
        or args.enable_dynamic_chunking
        or chunk_size is None
        or not 1 <= chunk_size <= 8192
        or getattr(config, "linear_key_head_dim", None) != 128
        or getattr(config, "linear_value_head_dim", None) != 128
        or model_runner.req_to_token_pool.mamba_pool.mamba_cache.temporal.dtype
        != torch.bfloat16
    ):
        return None

    from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
        is_flashinfer_gdn_prefill_available,
    )

    if not is_flashinfer_gdn_prefill_available():
        return None

    rank0_log("Defaulting SM100 GDN prefill backend to FlashInfer.")
    return "flashinfer"


class GDNKernelDispatcher:
    """Dispatches GDN kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
    ):
        triton_kernel = TritonGDNKernel()
        self.tree_verify_kernel = triton_kernel

        cutedsl_kernel = None
        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                CuteDSLGDNKernel,
            )

            cutedsl_kernel = CuteDSLGDNKernel()
            self.decode_kernel = cutedsl_kernel
        elif decode_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                FlashInferGDNKernel,
            )

            flashinfer_kernel = FlashInferGDNKernel()
            self.decode_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN decode backend: {decode_backend}")

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            # Reuse the CuteDSL kernel if already created for decode
            if cutedsl_kernel is None:
                from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                    CuteDSLGDNKernel,
                )

                cutedsl_kernel = CuteDSLGDNKernel()
            # The CuteDSL prefill kernel only exists on SM100+ (Blackwell).
            # On SM90 (Hopper) fall back to Triton so users can pick
            # `cutedsl` uniformly across hardware.
            if cutedsl_kernel.supports_prefill:
                self.extend_kernel = cutedsl_kernel
            else:
                rank0_log(
                    "CuTe DSL GDN prefill is not supported on this GPU "
                    "(requires SM100+). Falling back to Triton for prefill."
                )
                self.extend_kernel = triton_kernel
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            # Reuse the FlashInfer kernel if already created for decode
            if decode_backend.is_flashinfer():
                self.extend_kernel = flashinfer_kernel
            else:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    FlashInferGDNKernel,
                )

                flashinfer_kernel = FlashInferGDNKernel()
                self.extend_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN prefill backend: {prefill_backend}")

        # Verify kernel: use FlashInfer when the selected FlashInfer kernel
        # supports MTP verify. SM90 uses the fp32-state path; SM100 uses the
        # bf16-state adapter in FlashInferGDNKernel.
        if (
            decode_backend.is_flashinfer() or prefill_backend.is_flashinfer()
        ) and flashinfer_kernel.supports_target_verify:
            self.verify_kernel = flashinfer_kernel
            self.verify_kernel_is_flashinfer = True
        else:
            self.verify_kernel = triton_kernel
            self.verify_kernel_is_flashinfer = False

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )
        self.supports_factor_short_extend = isinstance(
            self.decode_kernel, TritonGDNKernel
        )
        self.supports_factor_capture_extend = isinstance(
            self.extend_kernel, TritonGDNKernel
        )

        rank0_log(
            f"GDN kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"extend={self.extend_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__} "
            f"packed_decode={self.supports_packed_decode}"
        )

    @property
    def extend_uses_state_checkpoints(self) -> bool:
        return self.extend_kernel.uses_state_checkpoints

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Attempt packed decode. Returns output tensor or None if
        the decode kernel does not support packed decode."""
        if not self.supports_packed_decode:
            return None
        return self.decode_kernel.packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.decode_kernel.decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def factor_short_extend(self, *args, **kwargs) -> torch.Tensor:
        if not self.supports_factor_short_extend:
            raise RuntimeError("factor short-extend requires the Triton GDN backend")
        return self.decode_kernel.factor_short_extend(*args, **kwargs)

    def factor_capture_extend(self, *args, **kwargs) -> torch.Tensor:
        if not self.supports_factor_capture_extend:
            raise RuntimeError("factor capture requires the Triton GDN prefill backend")
        return self.extend_kernel.factor_capture_extend(*args, **kwargs)

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> tuple:
        return self.extend_kernel.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # FlashInfer verify supports a linear MTP chain. Tree-shaped drafts
        # carry parent indices and must use Triton even when decode/prefill use
        # FlashInfer.
        verify_kernel = (
            self.tree_verify_kernel
            if kwargs.get("retrieve_parent_token") is not None
            else self.verify_kernel
        )
        return verify_kernel.target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )


class GDNAttnBackend(MambaAttnBackendBase):
    """Attention backend for GDN (Gated Delta Network) linear attention."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.model_runner = model_runner
        self.conv_states_shape = (
            model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape
        )
        if not is_cpu() and not is_npu():
            assert self.conv_states_shape[-1] < FLA_CHUNK_SIZE, (
                f"{self.conv_states_shape[-1]=} should be less than {FLA_CHUNK_SIZE}"
            )

        decode_backend = get_linear_attn_decode_backend()
        prefill_backend = get_linear_attn_prefill_backend()
        self.kernel_dispatcher = GDNKernelDispatcher(decode_backend, prefill_backend)
        if model_runner.server_args.linear_replayssm_canonical_factor_groups:
            if model_runner.dtype != torch.bfloat16:
                raise ValueError("canonical Factor groups currently require a BF16 model")
            runtime = model_runner.req_to_token_pool.replayssm_prefix_runtime
            runtime.canonical_factor_groups = True
        if (
            model_runner.server_args.linear_replayssm_prefix_fp32_checkpoints
            or model_runner.server_args.linear_replayssm_native_factor_capture
            or model_runner.server_args.linear_replayssm_chunk_factor_capture
        ) and (
            not (is_cuda() or is_hip())
            or not isinstance(self.kernel_dispatcher.extend_kernel, TritonGDNKernel)
        ):
            raise ValueError("Precise GDN checkpoint/capture modes require GPU Triton prefill")
        # Sized past the pool for attn_tp-padded warmup/MLP-sync batches (see helper).
        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size,
                model_runner.server_args,
                model_runner.device,
            )
        )
        self._mixed_extend_plan: Optional[_MixedExtendPlan] = None
        convreplay_manager = getattr(
            model_runner, "_convreplay_runtime_manager", None
        )
        self.convreplay_runtime_manager = convreplay_manager
        self.convreplay_install_graph_state = (
            None
            if convreplay_manager is None
            else convreplay_manager.install_graph_state
        )
        self.convreplay_install_graph_states = (
            ()
            if convreplay_manager is None
            else tuple(convreplay_manager.install_graph_states)
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        self._mixed_extend_plan = None
        logical = forward_batch.mamba_logical_cursors is not None
        if logical:
            logical_rows = forward_batch.mamba_logical_row_indices
            if logical_rows is None or logical_rows.numel() != len(
                forward_batch.mamba_logical_cursors
            ):
                raise RuntimeError(
                    "logical ReplaySSM row indices must match logical cursors"
                )
            self.forward_metadata.replayssm_logical_conv_indices = (
                forward_batch.mamba_logical_conv_indices
            )
            self.forward_metadata.replayssm_logical_checkpoint_indices = (
                forward_batch.mamba_logical_checkpoint_indices
            )
            if logical_rows.numel() == forward_batch.batch_size:
                self.forward_metadata.replayssm_factor_page_indices = (
                    forward_batch.mamba_logical_factor_pages
                )
                self.forward_metadata.replayssm_write_pos = (
                    forward_batch.mamba_logical_factor_lengths
                )
                self.forward_metadata.replayssm_force_flush = torch.zeros_like(
                    forward_batch.mamba_logical_factor_lengths
                )
        capture_tokens = forward_batch.mamba_factor_capture_tokens
        capture_pages = forward_batch.mamba_factor_capture_page_indices
        if capture_pages is not None:
            self.forward_metadata.replayssm_factor_page_indices = capture_pages
        if (
            capture_tokens is not None
            and self.kernel_dispatcher.supports_factor_capture_extend
        ):
            slots = self.forward_metadata.mamba_cache_indices.to(torch.long)
            valid_slots = slots[slots >= 0]
            if valid_slots.numel() > 0:
                self.req_to_token_pool.mamba_pool.replayssm_write_pos[valid_slots] = (
                    0
                    if forward_batch.mamba_factor_capture_update_state
                    else capture_tokens
                )
        continuation_tokens = forward_batch.mamba_factor_continuation_tokens
        if continuation_tokens is not None:
            batch_size = (
                int(forward_batch.mamba_logical_row_indices.numel())
                if logical
                else forward_batch.batch_size
            )
            token_offsets = torch.arange(
                continuation_tokens, device=self.device, dtype=torch.int64
            )[:, None]
            sequence_starts = (
                torch.arange(batch_size, device=self.device, dtype=torch.int64)
                * continuation_tokens
            )[None, :]
            self.forward_metadata.replayssm_continuation_token_indices = (
                sequence_starts + token_offsets
            )
            if logical:
                write_pos = (
                    forward_batch.mamba_logical_factor_lengths[None, :]
                    + torch.arange(
                        continuation_tokens, device=self.device, dtype=torch.int32
                    )[:, None]
                )
            else:
                write_pos = (
                    torch.arange(
                        continuation_tokens, device=self.device, dtype=torch.int32
                    )[:, None]
                    .expand(-1, batch_size)
                    .clone()
                    - 1
                )
                write_pos[0].copy_(forward_batch.mamba_recovery_factor_lengths)
            self.forward_metadata.replayssm_continuation_write_pos = write_pos
        if self.forward_metadata.has_mamba_track_mask:
            self.forward_metadata.mamba_track_mask_indices = (
                forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
            )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )
            if self.kernel_dispatcher.extend_uses_state_checkpoints:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    maybe_build_flashinfer_checkpoint_plan,
                )

                maybe_build_flashinfer_checkpoint_plan(
                    forward_batch, self.forward_metadata, self.device
                )

    def _capture_flattened_conv_states(
        self,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
    ) -> None:
        """Capture raw conv windows for every valid flattened State intent."""
        valid = forward_batch.convreplay_state_capture_queue_valid
        if valid is None:
            return
        rows = forward_batch.convreplay_state_capture_queue_row.long()
        boundaries = forward_batch.convreplay_state_capture_queue_boundary.long()
        destinations = forward_batch.convreplay_state_capture_queue_dst_slot.long()
        window = int(conv_states.shape[-1])
        chunk_size = int(get_server_args().mamba_cache_chunk_size)

        relative = boundaries - forward_batch.extend_prefix_lens.long()[rows]
        aligned = relative.div(chunk_size, rounding_mode="floor") * chunk_size
        starts = forward_batch.extend_start_loc.long()[rows] + aligned - window
        indices = starts[:, None] + torch.arange(
            window, device=mixed_qkv.device, dtype=torch.int64
        )[None, :]
        indices.clamp_(0, mixed_qkv.shape[1] - 1)
        captured = mixed_qkv[:, indices].transpose(0, 1)
        previous = conv_states[destinations]
        valid_view = valid.view((valid.shape[0],) + (1,) * (captured.ndim - 1))
        conv_states[destinations] = torch.where(
            valid_view, captured, previous
        )

    def _capture_flattened_ssm_states(
        self,
        forward_batch: ForwardBatch,
        h: Optional[torch.Tensor],
        ssm_states: torch.Tensor,
    ) -> None:
        """Capture recurrent checkpoints for every valid flattened intent."""
        valid = forward_batch.convreplay_state_capture_queue_valid
        if valid is None:
            return
        if h is None:
            raise RuntimeError("Flattened State capture requires GDN checkpoints")
        rows = forward_batch.convreplay_state_capture_queue_row.long()
        boundaries = forward_batch.convreplay_state_capture_queue_boundary.long()
        destinations = forward_batch.convreplay_state_capture_queue_dst_slot.long()
        chunk_size = int(get_server_args().mamba_cache_chunk_size)
        checkpoint_counts = (
            (forward_batch.extend_seq_lens.long() - 1)
            .div(chunk_size, rounding_mode="floor")
            + 1
        )
        checkpoint_starts = torch.zeros(
            checkpoint_counts.numel() + 1,
            dtype=torch.int64,
            device=h.device,
        )
        checkpoint_starts[1:] = torch.cumsum(checkpoint_counts, dim=0)
        relative = boundaries - forward_batch.extend_prefix_lens.long()[rows]
        encoded_relative = relative + 1
        sources = checkpoint_starts[rows] + encoded_relative.div(
            chunk_size, rounding_mode="floor"
        )
        sources.clamp_(0, h.shape[1] - 1)

        compact_h = h.squeeze(0)
        captured = compact_h[sources].to(ssm_states.dtype, copy=False)
        previous = ssm_states[destinations]
        valid_view = valid.view((valid.shape[0],) + (1,) * (captured.ndim - 1))
        ssm_states[destinations] = torch.where(
            valid_view, captured, previous
        )

    def _forward_decode_with_state(
        self,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        conv_cache_indices: torch.Tensor,
        state_cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        replayssm_write_pos: Optional[torch.Tensor],
        replayssm_force_flush: Optional[torch.Tensor],
        replayssm_factor_page_indices: Optional[torch.Tensor],
        logical_conv_states: Optional[torch.Tensor] = None,
        logical_ssm_states: Optional[torch.Tensor] = None,
        logical_conv_cache_indices: Optional[torch.Tensor] = None,
        logical_state_cache_indices: Optional[torch.Tensor] = None,
        logical_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        replayssm_d = layer_cache.replayssm_d
        replayssm_k = layer_cache.replayssm_k
        replayssm_g = layer_cache.replayssm_g

        if layer_cache.replayssm_conv_inputs is not None:
            assert replayssm_factor_page_indices is not None
            assert replayssm_write_pos is not None
            _capture_replayssm_conv_decode(
                layer_cache=layer_cache,
                raw_mixed_qkv=mixed_qkv,
                page_indices=replayssm_factor_page_indices,
                write_pos=replayssm_write_pos,
                conv_states=conv_states,
                conv_indices=conv_cache_indices,
                logical_conv_states=logical_conv_states,
                logical_conv_indices=logical_conv_cache_indices,
                logical_mask=logical_mask,
            )
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=conv_cache_indices,
            logical_conv_state=logical_conv_states,
            logical_conv_state_indices=logical_conv_cache_indices,
            logical_mask=logical_mask,
        )

        # Skip split + reshape + separate gating kernel by consuming
        # the packed mixed_qkv directly in a single fused Triton kernel.
        if self.kernel_dispatcher.supports_packed_decode:
            return self.kernel_dispatcher.packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=state_cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                replayssm_d=replayssm_d,
                replayssm_k=replayssm_k,
                replayssm_g=replayssm_g,
                replayssm_write_pos=replayssm_write_pos,
                replayssm_force_flush=replayssm_force_flush,
                replayssm_factor_page_indices=replayssm_factor_page_indices,
                replayssm_logical_state=logical_ssm_states,
                replayssm_logical_state_indices=logical_state_cache_indices,
                replayssm_logical_mask=logical_mask,
            )

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        # Reshape from [bs, h*d] to [1, bs, h, d]
        bs = mixed_qkv.shape[0]
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        return self.kernel_dispatcher.decode(
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=state_cache_indices,
            query_start_loc=query_start_loc,
        )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        metadata = self.forward_metadata
        graph_logical = getattr(metadata, "replayssm_logical_mask", None) is not None
        if graph_logical:
            layer_index = self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
            logical_pool = self.req_to_token_pool.replayssm_logical_state_pool
            output = self._forward_decode_with_state(
                layer,
                mixed_qkv,
                a,
                b,
                conv_states=layer_cache.conv[0],
                ssm_states=layer_cache.temporal,
                conv_cache_indices=metadata.mamba_cache_indices,
                state_cache_indices=metadata.mamba_cache_indices,
                query_start_loc=metadata.query_start_loc,
                replayssm_write_pos=metadata.replayssm_write_pos,
                replayssm_force_flush=metadata.replayssm_force_flush,
                replayssm_factor_page_indices=(metadata.replayssm_factor_page_indices),
                logical_conv_states=logical_pool.conv[0][layer_index],
                logical_ssm_states=logical_pool.bundle_pool.temporal[layer_index],
                logical_conv_cache_indices=(metadata.replayssm_logical_conv_indices),
                logical_state_cache_indices=(
                    metadata.replayssm_logical_checkpoint_indices
                ),
                logical_mask=metadata.replayssm_logical_mask,
            )
            self._track_mamba_state_decode(
                forward_batch,
                layer_cache.conv[0],
                layer_cache.temporal,
                metadata.mamba_cache_indices,
                layer.layer_id,
            )
            return output
        logical = forward_batch.mamba_logical_cursors is not None
        logical_rows = forward_batch.mamba_logical_row_indices if logical else None
        mixed = (
            logical_rows is not None
            and logical_rows.numel() != forward_batch.batch_size
        )

        if not mixed:
            if logical:
                layer_index = self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
                logical_pool = self.req_to_token_pool.replayssm_logical_state_pool
                conv_states = logical_pool.conv[0][layer_index]
                ssm_states = logical_pool.bundle_pool.temporal[layer_index]
                conv_indices = metadata.replayssm_logical_conv_indices
                state_indices = metadata.replayssm_logical_checkpoint_indices
            else:
                conv_states = layer_cache.conv[0]
                ssm_states = layer_cache.temporal
                conv_indices = metadata.mamba_cache_indices
                state_indices = metadata.mamba_cache_indices
            output = self._forward_decode_with_state(
                layer,
                mixed_qkv,
                a,
                b,
                conv_states=conv_states,
                ssm_states=ssm_states,
                conv_cache_indices=conv_indices,
                state_cache_indices=state_indices,
                query_start_loc=metadata.query_start_loc,
                replayssm_write_pos=metadata.replayssm_write_pos,
                replayssm_force_flush=metadata.replayssm_force_flush,
                replayssm_factor_page_indices=(metadata.replayssm_factor_page_indices),
            )
            if not logical:
                self._track_mamba_state_decode(
                    forward_batch,
                    conv_states,
                    ssm_states,
                    metadata.mamba_cache_indices,
                    layer.layer_id,
                )
            return output

        assert logical_rows is not None
        logical_rows = logical_rows.to(device=mixed_qkv.device, dtype=torch.long)
        physical_mask = torch.ones(
            forward_batch.batch_size, dtype=torch.bool, device=mixed_qkv.device
        )
        physical_mask[logical_rows] = False
        physical_rows = physical_mask.nonzero(as_tuple=True)[0]
        subset_query_start = torch.arange(
            logical_rows.numel() + 1,
            dtype=torch.int32,
            device=mixed_qkv.device,
        )

        layer_index = self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
        logical_pool = self.req_to_token_pool.replayssm_logical_state_pool
        logical_output = self._forward_decode_with_state(
            layer,
            mixed_qkv[logical_rows],
            a[logical_rows],
            b[logical_rows],
            conv_states=logical_pool.conv[0][layer_index],
            ssm_states=logical_pool.bundle_pool.temporal[layer_index],
            conv_cache_indices=metadata.replayssm_logical_conv_indices,
            state_cache_indices=metadata.replayssm_logical_checkpoint_indices,
            query_start_loc=subset_query_start,
            replayssm_write_pos=forward_batch.mamba_logical_factor_lengths,
            replayssm_force_flush=torch.zeros_like(
                forward_batch.mamba_logical_factor_lengths
            ),
            replayssm_factor_page_indices=(forward_batch.mamba_logical_factor_pages),
        )

        physical_query_start = torch.arange(
            physical_rows.numel() + 1,
            dtype=torch.int32,
            device=mixed_qkv.device,
        )
        physical_output = self._forward_decode_with_state(
            layer,
            mixed_qkv[physical_rows],
            a[physical_rows],
            b[physical_rows],
            conv_states=layer_cache.conv[0],
            ssm_states=layer_cache.temporal,
            conv_cache_indices=metadata.mamba_cache_indices[physical_rows],
            state_cache_indices=metadata.mamba_cache_indices[physical_rows],
            query_start_loc=physical_query_start,
            replayssm_write_pos=(
                None
                if metadata.replayssm_write_pos is None
                else metadata.replayssm_write_pos[physical_rows]
            ),
            replayssm_force_flush=(
                None
                if metadata.replayssm_force_flush is None
                else metadata.replayssm_force_flush[physical_rows]
            ),
            replayssm_factor_page_indices=(
                None
                if metadata.replayssm_factor_page_indices is None
                else metadata.replayssm_factor_page_indices[physical_rows]
            ),
        )
        output = logical_output.new_empty(
            (logical_output.shape[0], forward_batch.batch_size)
            + tuple(logical_output.shape[2:])
        )
        output.index_copy_(1, logical_rows, logical_output)
        output.index_copy_(1, physical_rows, physical_output)
        if metadata.has_mamba_track_mask:
            self._track_mamba_state_decode(
                forward_batch,
                layer_cache.conv[0],
                layer_cache.temporal,
                metadata.mamba_cache_indices,
                layer.layer_id,
            )
        return output

    @staticmethod
    def _packed_sequence_subset(
        rows: list[int], extend_lens: list[int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        starts = [0]
        for length in extend_lens:
            starts.append(starts[-1] + length)
        token_indices = [
            token for row in rows for token in range(starts[row], starts[row + 1])
        ]
        subset_starts = [0]
        for row in rows:
            subset_starts.append(subset_starts[-1] + extend_lens[row])
        return (
            torch.tensor(token_indices, dtype=torch.long, device=device),
            torch.tensor(subset_starts, dtype=torch.int32, device=device),
        )

    def _build_mixed_extend_plan(self, forward_batch: ForwardBatch) -> _MixedExtendPlan:
        logical_rows_cpu = forward_batch.mamba_logical_row_indices_cpu
        if logical_rows_cpu is None:
            raise RuntimeError("mixed logical ReplaySSM extend requires logical rows")
        extend_lens = forward_batch.extend_seq_lens_cpu
        if extend_lens is None or len(extend_lens) != forward_batch.batch_size:
            raise RuntimeError(
                "mixed logical ReplaySSM extend requires one length per batch row"
            )

        logical_row_set = set(logical_rows_cpu)
        physical_rows_cpu = [
            row for row in range(forward_batch.batch_size) if row not in logical_row_set
        ]
        device = forward_batch.extend_seq_lens.device
        logical_tokens, logical_query_start = self._packed_sequence_subset(
            logical_rows_cpu, extend_lens, device
        )
        physical_tokens, physical_query_start = self._packed_sequence_subset(
            physical_rows_cpu, extend_lens, device
        )
        original_metadata = self.forward_metadata

        def build_subset(
            rows_cpu: list[int],
            token_indices: torch.Tensor,
            query_start_loc: torch.Tensor,
            *,
            logical: bool,
        ) -> _MixedExtendSubset:
            rows = torch.tensor(rows_cpu, dtype=torch.long, device=device)
            subset_batch = copy.copy(forward_batch)
            subset_batch.batch_size = len(rows_cpu)
            subset_batch.extend_seq_lens_cpu = [extend_lens[row] for row in rows_cpu]
            subset_batch.extend_seq_lens = forward_batch.extend_seq_lens[rows]
            subset_batch.extend_prefix_lens = forward_batch.extend_prefix_lens[rows]
            subset_batch.req_pool_indices = forward_batch.req_pool_indices[rows]
            subset_batch.seq_lens = forward_batch.seq_lens[rows]
            subset_batch.mamba_track_mask = None
            subset_batch.mamba_track_indices = None
            subset_batch.mamba_track_seqlens = None
            subset_batch.mamba_factor_capture_tokens = None

            subset_metadata = copy.copy(original_metadata)
            subset_metadata.query_start_loc = query_start_loc
            subset_metadata.has_mamba_track_mask = False
            subset_metadata.mamba_track_mask_indices = None
            subset_metadata.conv_states_mask_indices = None
            if logical:
                subset_batch.mamba_logical_row_indices_cpu = list(range(len(rows_cpu)))
                subset_batch.mamba_logical_row_indices = torch.arange(
                    len(rows_cpu), dtype=torch.long, device=device
                )
                subset_metadata.mamba_cache_indices = (
                    original_metadata.mamba_cache_indices[rows]
                )
                subset_metadata.replayssm_factor_page_indices = (
                    forward_batch.mamba_logical_factor_pages
                )
                subset_metadata.replayssm_write_pos = (
                    forward_batch.mamba_logical_factor_lengths
                )
                subset_metadata.replayssm_force_flush = torch.zeros_like(
                    forward_batch.mamba_logical_factor_lengths
                )
            else:
                subset_batch.mamba_logical_cursors = None
                subset_batch.mamba_logical_row_indices_cpu = None
                subset_batch.mamba_logical_row_indices = None
                subset_batch.mamba_logical_factor_pages_cpu = None
                subset_batch.mamba_logical_factor_pages = None
                subset_batch.mamba_logical_factor_lengths = None
                subset_batch.mamba_factor_continuation_tokens = None
                if forward_batch.mamba_track_mask is not None:
                    subset_batch.mamba_track_mask = forward_batch.mamba_track_mask[rows]
                if forward_batch.mamba_track_indices is not None:
                    subset_batch.mamba_track_indices = (
                        forward_batch.mamba_track_indices[rows]
                    )
                if forward_batch.mamba_track_seqlens is not None:
                    subset_batch.mamba_track_seqlens = (
                        forward_batch.mamba_track_seqlens[rows]
                    )
                subset_metadata.mamba_cache_indices = (
                    original_metadata.mamba_cache_indices[rows]
                )
                subset_metadata.replayssm_factor_page_indices = (
                    None
                    if original_metadata.replayssm_factor_page_indices is None
                    else original_metadata.replayssm_factor_page_indices[rows]
                )
                subset_metadata.replayssm_write_pos = (
                    None
                    if original_metadata.replayssm_write_pos is None
                    else original_metadata.replayssm_write_pos[rows]
                )
                subset_metadata.replayssm_force_flush = (
                    None
                    if original_metadata.replayssm_force_flush is None
                    else original_metadata.replayssm_force_flush[rows]
                )
                subset_metadata.has_mamba_track_mask = bool(
                    subset_batch.mamba_track_mask is not None
                    and subset_batch.mamba_track_mask.any()
                )
                if subset_metadata.has_mamba_track_mask:
                    subset_metadata.track_conv_indices = self._init_track_conv_indices(
                        query_start_loc, subset_batch
                    )
                    (
                        subset_metadata.track_ssm_h_src,
                        subset_metadata.track_ssm_h_dst,
                        subset_metadata.track_ssm_final_src,
                        subset_metadata.track_ssm_final_dst,
                    ) = self._init_track_ssm_indices(
                        subset_metadata.mamba_cache_indices, subset_batch
                    )
                    subset_metadata.mamba_track_mask_indices = (
                        subset_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                    )
                    subset_metadata.conv_states_mask_indices = (
                        subset_batch.mamba_track_indices[
                            subset_metadata.mamba_track_mask_indices
                        ]
                    )
                    if self.kernel_dispatcher.extend_uses_state_checkpoints:
                        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                            maybe_build_flashinfer_checkpoint_plan,
                        )

                        maybe_build_flashinfer_checkpoint_plan(
                            subset_batch, subset_metadata, self.device
                        )
            return _MixedExtendSubset(
                forward_batch=subset_batch,
                metadata=subset_metadata,
                token_indices=token_indices,
            )

        return _MixedExtendPlan(
            source_batch=forward_batch,
            source_metadata=original_metadata,
            logical=build_subset(
                logical_rows_cpu,
                logical_tokens,
                logical_query_start,
                logical=True,
            ),
            physical=build_subset(
                physical_rows_cpu,
                physical_tokens,
                physical_query_start,
                logical=False,
            ),
        )

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        logical_rows_cpu = forward_batch.mamba_logical_row_indices_cpu
        mixed = (
            forward_batch.mamba_logical_cursors is not None
            and logical_rows_cpu is not None
            and len(logical_rows_cpu) != forward_batch.batch_size
        )
        if not mixed:
            return self._forward_extend_impl(
                layer, forward_batch, mixed_qkv, a, b, **kwargs
            )
        assert isinstance(mixed_qkv, torch.Tensor)
        original_metadata = self.forward_metadata
        plan = getattr(self, "_mixed_extend_plan", None)
        if (
            plan is None
            or plan.source_batch is not forward_batch
            or plan.source_metadata is not original_metadata
        ):
            plan = self._build_mixed_extend_plan(forward_batch)
            self._mixed_extend_plan = plan

        def run_subset(
            subset: _MixedExtendSubset,
        ) -> torch.Tensor:
            self.forward_metadata = subset.metadata
            return self._forward_extend_impl(
                layer,
                subset.forward_batch,
                mixed_qkv[subset.token_indices],
                a[subset.token_indices],
                b[subset.token_indices],
                **kwargs,
            )

        try:
            logical_output = run_subset(plan.logical)
            physical_output = run_subset(plan.physical)
        finally:
            self.forward_metadata = original_metadata

        output = logical_output.new_empty(
            (logical_output.shape[0], mixed_qkv.shape[0])
            + tuple(logical_output.shape[2:])
        )
        output.index_copy_(1, plan.logical.token_indices, logical_output)
        output.index_copy_(1, plan.physical.token_indices, physical_output)
        return output

    def _forward_extend_impl(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        raw_mixed_qkv = mixed_qkv
        seq_len = mixed_qkv.shape[0]

        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        logical = forward_batch.mamba_logical_cursors is not None
        if logical:
            layer_index = self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
            logical_pool = self.req_to_token_pool.replayssm_logical_state_pool
            conv_states = logical_pool.conv[0][layer_index]
            ssm_states = logical_pool.bundle_pool.temporal[layer_index]
            conv_cache_indices = forward_metadata.replayssm_logical_conv_indices
            state_cache_indices = forward_metadata.replayssm_logical_checkpoint_indices
        else:
            conv_states = mamba_cache_params.conv[0]
            ssm_states = mamba_cache_params.temporal
            conv_cache_indices = cache_indices
            state_cache_indices = cache_indices
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            intermediate_state_indices = self.verify_intermediate_state_indices
        else:
            has_initial_states = forward_batch.extend_prefix_lens > 0

        prepared_install_states = [
            state
            for state in self.convreplay_install_graph_states
            if state is not None and state.prepared
        ]
        layer_index = self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
        if not is_target_verify:
            self.convreplay_runtime_manager.record_install_layer_weights(
                layer_index=layer_index,
                conv_weights=layer.conv_weights,
                conv_bias=layer.bias,
            )
        if prepared_install_states and not is_target_verify:
            from sglang.srt.model_executor.gdn_convreplay_install_graph import (
                capture_convreplay_staging,
            )

            source_conv = self.convreplay_runtime_manager.install_source_conv(
                layer_index
            )
            for install_state in prepared_install_states:
                capture_convreplay_staging(
                    raw_mixed_qkv=raw_mixed_qkv,
                    a=a,
                    b=b,
                    a_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    source_conv=source_conv,
                    source_state_indices=state_cache_indices,
                    layer_index=layer_index,
                    state=install_state,
                )

        if forward_batch.convreplay_payload_audit:
            audit_manager = getattr(
                self.model_runner, "_convreplay_runtime_manager", None
            )
            if audit_manager is None:
                raise RuntimeError(
                    "ConvReplay payload audit requires a live runtime manager"
                )
            audit_manager.record_native_payload_layer(
                layer_id=self.req_to_token_pool.mamba2_layer_index(
                    layer.layer_id
                ),
                raw_mixed_qkv=raw_mixed_qkv,
                a=a,
                b=b,
                a_log=layer.A_log,
                dt_bias=layer.dt_bias,
            )

        convreplay_session = getattr(
            forward_batch, "convreplay_capture_session", None
        )
        if convreplay_session is not None:
            if forward_batch.batch_size != 1:
                raise RuntimeError("ConvReplay live capture requires one request")
            convreplay_session.capture_layer(
                layer_id=self.req_to_token_pool.mamba2_layer_index(
                    layer.layer_id
                ),
                mixed_qkv=raw_mixed_qkv,
                a=a,
                b=b,
                a_log=layer.A_log,
                dt_bias=layer.dt_bias,
                source_conv_window=conv_states[state_cache_indices[0]],
                source_state=ssm_states[state_cache_indices[0]],
                conv_weights=layer.conv_weights,
                conv_bias=layer.bias,
            )

        factor_ready_event = getattr(
            forward_batch, "replayssm_factor_initial_ready_event", None
        )
        if factor_ready_event is not None:
            torch.cuda.current_stream(device=self.device).wait_event(factor_ready_event)
            forward_batch.replayssm_factor_initial_ready_event = None

        # Page-major envelope: the prefill kernels (CUDA causal_conv1d_fwd,
        # chunk_gated_delta_rule) write state back in place assuming a contiguous
        # slot layout, so they silently drop the write to the strided envelope
        # pool. Run them on contiguous per-sequence copies (identity-indexed) and
        # scatter the result back. No-op for the default contiguous pool.
        # CPU kernels (causal_conv1d_fwd_cpu, chunk_gated_delta_rule_cpu) use
        # proper indexed writes and handle non-contiguous pools directly via
        # cache_indices, so the gather/scatter round-trip is unnecessary on CPU.
        # TODO(ch-wan): drop these .contiguous() copies by making the prefill conv
        # and chunk_gated_delta_rule kernels honor the pool's real slot stride +
        # int64 indexing, like packed_decode / causal_conv1d_update already do.
        needs_state_gather = (
            (not is_target_verify)
            and (not is_cpu())
            and (not conv_states.is_contiguous() or not ssm_states.is_contiguous())
        )
        if needs_state_gather:
            conv_states_contig = conv_states[conv_cache_indices].contiguous()
            ssm_states_contig = ssm_states[state_cache_indices].contiguous()
            kernel_state_indices = torch.arange(
                cache_indices.shape[0],
                device=cache_indices.device,
                dtype=cache_indices.dtype,
            )
            kernel_conv_indices = kernel_state_indices
        else:
            conv_states_contig = conv_states
            ssm_states_contig = ssm_states
            kernel_state_indices = state_cache_indices
            kernel_conv_indices = conv_cache_indices

        capture_tokens = forward_batch.mamba_factor_capture_tokens
        continuation_tokens = forward_batch.mamba_factor_continuation_tokens
        if (
            mamba_cache_params.replayssm_conv_inputs is not None
            and not is_target_verify
            and (capture_tokens is not None or (logical and continuation_tokens))
        ):
            if capture_tokens is not None:
                batch_size = forward_batch.batch_size
                token_offsets = torch.arange(
                    capture_tokens, device=self.device, dtype=torch.int64
                )[:, None]
                sequence_starts = query_start_loc[:-1].to(torch.int64)[None, :]
                conv_token_indices = (
                    sequence_starts
                    + token_offsets
                    + forward_batch.mamba_factor_capture_start
                )
                conv_write_pos = token_offsets.expand(-1, batch_size)
            else:
                conv_token_indices = (
                    forward_metadata.replayssm_continuation_token_indices
                )
                conv_write_pos = forward_metadata.replayssm_continuation_write_pos
            _capture_replayssm_conv_packed(
                layer_cache=mamba_cache_params,
                raw_mixed_qkv=raw_mixed_qkv,
                page_indices=forward_metadata.replayssm_factor_page_indices,
                token_indices=conv_token_indices,
                write_pos=conv_write_pos,
                conv_states=conv_states,
                conv_indices=conv_cache_indices,
                capture_start=forward_batch.mamba_factor_capture_start
                if capture_tokens is not None
                else 0,
            )

        if is_target_verify:
            batch_size = seq_len // forward_batch.spec_info.draft_token_num
            draft_token_num = forward_batch.spec_info.draft_token_num
            mixed_qkv_reshaped = mixed_qkv.view(
                batch_size, draft_token_num, -1
            ).transpose(1, 2)
            mixed_qkv_processed = causal_conv1d_update(
                mixed_qkv_reshaped,
                conv_states,
                layer.conv_weights,
                layer.bias,
                layer.activation,
                conv_state_indices=cache_indices[:batch_size],
                intermediate_conv_window=intermediate_conv_window_cache,
                intermediate_state_indices=intermediate_state_indices[:batch_size],
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrieve_parent_token=retrieve_parent_token,
            )
            mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
        else:
            mixed_qkv = mixed_qkv.transpose(0, 1)
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[
                    :, forward_metadata.track_conv_indices
                ].transpose(0, 1)
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )
            self._capture_flattened_conv_states(
                forward_batch, mixed_qkv, conv_states
            )

            mixed_qkv = causal_conv1d_fn(
                mixed_qkv,
                layer.conv_weights,
                layer.bias,
                activation=layer.activation,
                conv_states=conv_states_contig,
                has_initial_state=has_initial_states,
                cache_indices=kernel_conv_indices,
                query_start_loc=query_start_loc,
                seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            ).transpose(0, 1)[:seq_len]

        if forward_batch.mamba_factor_continuation_tokens is not None:
            assert self.kernel_dispatcher.supports_factor_short_extend
            assert not forward_metadata.has_mamba_track_mask
            assert forward_metadata.replayssm_factor_page_indices is not None
            core_attn_out = self.kernel_dispatcher.factor_short_extend(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states_contig,
                cache_indices=kernel_state_indices,
                replayssm_d=mamba_cache_params.replayssm_d,
                replayssm_k=mamba_cache_params.replayssm_k,
                replayssm_g=mamba_cache_params.replayssm_g,
                frozen_factor_page_indices=(
                    forward_batch.mamba_logical_factor_pages
                    if logical
                    else forward_batch.mamba_recovery_factor_pages
                ),
                private_factor_page_indices=(
                    forward_metadata.replayssm_factor_page_indices
                ),
                token_indices=(forward_metadata.replayssm_continuation_token_indices),
                write_pos=forward_metadata.replayssm_continuation_write_pos,
                # The two-token kernel fusion is valid only when step zero
                # flushes a full page. Logical debt can end below that boundary.
                fuse_first_two=not logical,
            )
            if needs_state_gather:
                conv_states[conv_cache_indices] = conv_states_contig
                ssm_states[state_cache_indices] = ssm_states_contig
            return core_attn_out

        actual_seq_len = mixed_qkv.shape[0]
        qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
        if (is_cuda() or is_hip()) and qkv_dim <= MAX_FUSED_QKV_SPLIT_DIM:
            query, key, value = fused_qkv_split_gdn_prefill(
                mixed_qkv,
                layer.num_q_heads,
                layer.num_k_heads,
                layer.num_v_heads,
                layer.head_q_dim,
                layer.head_k_dim,
                layer.head_v_dim,
            )
        else:
            query, key, value = torch.split(
                mixed_qkv,
                [layer.q_dim, layer.k_dim, layer.v_dim],
                dim=-1,
            )
            query = query.view(1, actual_seq_len, layer.num_q_heads, layer.head_q_dim)
            key = key.view(1, actual_seq_len, layer.num_k_heads, layer.head_k_dim)
            value = value.view(1, actual_seq_len, layer.num_v_heads, layer.head_v_dim)

        if (
            forward_batch.mamba_factor_capture_tokens is not None
            and self.kernel_dispatcher.supports_factor_capture_extend
        ):
            assert not is_target_verify
            assert not forward_metadata.has_mamba_track_mask
            assert forward_metadata.replayssm_factor_page_indices is not None
            core_attn_out = self.kernel_dispatcher.factor_capture_extend(
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                ssm_states=ssm_states_contig,
                cache_indices=kernel_state_indices,
                query_start_loc=query_start_loc,
                factor_d=mamba_cache_params.replayssm_d,
                factor_k=mamba_cache_params.replayssm_k,
                factor_g=mamba_cache_params.replayssm_g,
                factor_page_indices=(forward_metadata.replayssm_factor_page_indices),
                update_state=forward_batch.mamba_factor_capture_update_state,
                capture_tokens=forward_batch.mamba_factor_capture_tokens,
                native_forward=(
                    get_server_args().linear_replayssm_native_factor_capture
                    or get_server_args().linear_replayssm_chunk_factor_capture
                ),
                capture_in_chunk=get_server_args().linear_replayssm_chunk_factor_capture,
                capture_start=forward_batch.mamba_factor_capture_start,
                capture_g_prefix=forward_batch.mamba_factor_capture_g_prefix,
            )
            if needs_state_gather:
                conv_states[conv_cache_indices] = conv_states_contig
                if forward_batch.mamba_factor_capture_update_state:
                    ssm_states[state_cache_indices] = ssm_states_contig
            return core_attn_out

        if is_target_verify:
            # ReplaySSM verify protocols: fold-every-commit (ring-write during
            # verify, fold on commit), circular ring, or the snapshotting
            # fallback when neither ring is allocated.
            mamba_pool = self.req_to_token_pool.mamba_pool
            use_replayssm_fold = (
                mamba_cache_params.replayssm_rawv is not None
                and getattr(mamba_pool, "replayssm_spec_fold", False)
                and not getattr(mamba_pool, "replayssm_is_kda", False)
            )
            use_replayssm_spec = (
                mamba_cache_params.replayssm_d is not None
                and getattr(mamba_pool, "replayssm_cache_base", None) is not None
                and not getattr(mamba_pool, "replayssm_is_kda", False)
            )
            if use_replayssm_fold:
                core_attn_out = self._replayssm_fold_target_verify(
                    layer=layer,
                    query=query,
                    key=key,
                    value=value,
                    a=a,
                    b=b,
                    layer_cache=mamba_cache_params,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    retrieve_parent_token=retrieve_parent_token,
                )
            elif use_replayssm_spec:
                core_attn_out = self._replayssm_target_verify(
                    layer=layer,
                    query=query,
                    key=key,
                    value=value,
                    a=a,
                    b=b,
                    mamba_pool=mamba_pool,
                    layer_cache=mamba_cache_params,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    draft_token_num=forward_batch.spec_info.draft_token_num,
                )
            else:
                # The recurrent fallback needs the per-draft snapshots, which
                # the pool gates OFF under --enable-linear-replayssm-spec (the
                # same flag that makes `use_replayssm_spec` true above), so
                # this branch is unreachable with a None buffer by
                # construction -- keep it loud rather than silently frozen.
                assert intermediate_state_cache is not None, (
                    "recurrent target_verify fallback requires intermediate_ssm, "
                    "which is not allocated under --enable-linear-replayssm-spec"
                )
                core_attn_out = self.kernel_dispatcher.target_verify(
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    q=query,
                    k=key,
                    v=value,
                    a=a,
                    b=b,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    intermediate_states_buffer=intermediate_state_cache,
                    intermediate_state_indices=intermediate_state_indices,
                    cache_steps=forward_batch.spec_info.draft_token_num,
                    retrieve_parent_token=retrieve_parent_token,
                )
        else:
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
            direct_factor_pages = getattr(
                forward_batch, "replayssm_direct_factor_pages", None
            )
            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                ssm_states=ssm_states_contig,
                cache_indices=kernel_state_indices,
                query_start_loc=query_start_loc,
                state_checkpoint_cu_starts=(
                    forward_metadata.state_checkpoint_cu_starts
                ),
                num_state_checkpoints=forward_metadata.num_state_checkpoints,
                fp32_checkpoints=(
                    (
                        forward_metadata.has_mamba_track_mask
                        or forward_batch.convreplay_state_capture_queue_valid
                        is not None
                    )
                    and get_server_args().linear_replayssm_prefix_fp32_checkpoints
                ),
                state_checkpoint_every_n_tokens=(
                    forward_metadata.state_checkpoint_every_n_tokens
                ),
                factor_d=(
                    mamba_cache_params.replayssm_d
                    if direct_factor_pages is not None
                    else None
                ),
                factor_k=(
                    mamba_cache_params.replayssm_k
                    if direct_factor_pages is not None
                    else None
                ),
                factor_g=(
                    mamba_cache_params.replayssm_g
                    if direct_factor_pages is not None
                    else None
                ),
                factor_page_indices=direct_factor_pages,
                factor_offsets=getattr(
                    forward_batch, "replayssm_direct_factor_offsets", None
                ),
                factor_lengths=getattr(
                    forward_batch, "replayssm_direct_factor_lengths", None
                ),
            )

            if is_npu() and last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state

            if needs_state_gather:
                # Scatter the in-place-updated contiguous copies back to the
                # strided envelope pool (advanced indexing handles the strides).
                conv_states[cache_indices] = conv_states_contig
                ssm_states[cache_indices] = ssm_states_contig

            if forward_metadata.has_mamba_track_mask:
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )
            self._capture_flattened_ssm_states(
                forward_batch,
                h,
                ssm_states,
            )

        return core_attn_out

    def _replayssm_fold_target_verify(
        self,
        *,
        layer: RadixLinearAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        layer_cache: "MambaPool.SpeculativeState",
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        retrieve_parent_token: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Ring-writing verify; the commit fold replays the accepted prefix
        into ``temporal``. Uses the vendored CuTe DSL MTP kernel when the
        dispatcher selected the FlashInfer bf16-state verify, else the Triton
        recurrent kernel (both store the same raw window)."""
        from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )

        assert retrieve_parent_token is None, (
            "ReplaySSM fold-every-commit supports a linear draft chain only "
            "(topk <= 1); EAGLE tree verify must use the recurrent verify."
        )
        seq_len = query.shape[1]
        batch_size = query_start_loc.shape[0] - 1
        draft_token_num = seq_len // batch_size
        if (
            self.kernel_dispatcher.verify_kernel_is_flashinfer
            and ssm_states.dtype == torch.bfloat16
            and draft_token_num >= 3
        ):
            from sglang.kernels.ops.attention.cutedsl_gdn_mtp_ring import (
                gated_delta_rule_mtp,
            )

            num_v_heads = value.shape[2]
            head_v_dim = value.shape[3]
            out = gated_delta_rule_mtp(
                A_log=layer.A_log.detach(),
                a=a.view(batch_size, draft_token_num, num_v_heads),
                dt_bias=layer.dt_bias.detach(),
                q=query.view(batch_size, draft_token_num, *query.shape[2:]),
                k=key.view(batch_size, draft_token_num, *key.shape[2:]),
                v=value.view(batch_size, draft_token_num, num_v_heads, head_v_dim),
                b=b.view(batch_size, draft_token_num, num_v_heads),
                initial_state_source=ssm_states,
                initial_state_indices=cache_indices,
                use_qk_l2norm_in_kernel=True,
                disable_state_update=True,
                cache_ring=True,
                replayssm_rawv=layer_cache.replayssm_rawv,
                replayssm_rawk=layer_cache.replayssm_rawk,
                replayssm_g=layer_cache.replayssm_g,
                replayssm_beta=layer_cache.replayssm_beta,
            )
            return out.view(1, seq_len, num_v_heads, head_v_dim)
        return fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=True,
            cache_ring=True,
            replayssm_rawv=layer_cache.replayssm_rawv,
            replayssm_rawk=layer_cache.replayssm_rawk,
            replayssm_g=layer_cache.replayssm_g,
            replayssm_beta=layer_cache.replayssm_beta,
        )

    def _replayssm_target_verify(
        self,
        *,
        layer: RadixLinearAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        mamba_pool: MambaPool,
        layer_cache: "MambaPool.SpeculativeState",
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        draft_token_num: int,
    ) -> torch.Tensor:
        """ReplaySSM GDN spec-verify (Part B of #28511).

        Reconstructs the verify output for the whole draft window from the frozen
        checkpoint (``temporal``) + the per-slot circular ``(d, k, g)`` ring, and
        appends this window's drafts to the rings (chunked ``d`` for output
        reconstruction; raw ``v`` / pre-norm ``k`` / fp32 ``beta`` for the
        closed-loop exact fold that replays the recurrent update into the fp32
        checkpoint at flush). The rings are PER-LAYER
        (sliced via ``mamba2_layer_cache``), while the cursors (write_pos,
        cache_base, is_flush) are PER-SLOT pool attributes shared by all GDN layers
        of the step; the cursors persist across steps and are advanced once per step
        by the worker (commit_gdn_replayssm_spec) -- here we only read them and
        write this step's ring entries. GDN has K == V, so ``temporal``
        ([slots, HV, K, V]) is consumed directly as the kernel's [slots, HV, V, K]
        checkpoint.
        """
        from sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode import (
            gdn_replayssm_spec_decode,
        )

        H, K = layer.num_k_heads, layer.head_k_dim
        HV, V = layer.num_v_heads, layer.head_v_dim
        # q/k/v may be [1, seq, *] (fallback split) or [seq, *] (fused split);
        # derive the packed token count from numel so both layouts flatten.
        seq_len = query.numel() // (H * K)
        q = query.reshape(seq_len, H, K)
        k = key.reshape(seq_len, H, K)
        v = value.reshape(seq_len, HV, V)
        a = a.reshape(seq_len, HV)
        b = b.reshape(seq_len, HV)
        d_cache = layer_cache.replayssm_d  # [slots, HV, L, V]
        max_cache_len = d_cache.shape[-2]  # ring length L
        out = q.new_empty(seq_len, HV, V)
        gdn_replayssm_spec_decode(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            checkpoint_state=layer_cache.temporal,
            d_cache=d_cache,
            k_cache=layer_cache.replayssm_k,
            g_cache=layer_cache.replayssm_g,
            # Closed-loop exact-fold rings: raw v / raw pre-norm k / fp32 beta.
            # The flush replays these through the recurrent update (bit-identical
            # to the recurrent baseline) instead of folding `d` open-loop.
            rawv_cache=layer_cache.replayssm_rawv,
            rawk_cache=layer_cache.replayssm_rawk,
            beta_cache=layer_cache.replayssm_beta,
            out=out,
            query_start_loc=query_start_loc,
            ssm_state_indices=cache_indices,
            # Per-slot cursors live on the pool (shared across all GDN layers),
            # NOT in forward_metadata: the verify kernel reads/writes them
            # block-keyed via ssm_state_indices and must NOT advance write_pos
            # (the worker does that after acceptance), so the decode-path
            # forward_metadata.replayssm_write_pos snapshot is not used here.
            write_pos=mamba_pool.replayssm_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            max_cache_len=max_cache_len,
            max_spec_len=draft_token_num,
            scale=K**-0.5,
            use_qk_l2norm_in_kernel=True,
            # SGLang marks invalid/padding requests with a negative mamba slot
            # index (valid slots start at 0), so the kernel's "null block"
            # sentinel is -1, not the vLLM default of 0.
            null_block_id=-1,
        )
        # Match the recurrent target_verify output shape (== value.shape).
        return out.reshape(value.shape)
