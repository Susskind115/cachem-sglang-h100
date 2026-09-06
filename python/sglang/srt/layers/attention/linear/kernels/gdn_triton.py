import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu, is_npu, is_xpu

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
        fused_recurrent_gdn_replayssm_decode,
        fused_recurrent_gdn_replayssm_short_extend,
    )
    from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

if is_npu():
    from sgl_kernel_npu.fla.chunk import chunk_gated_delta_rule_npu
    from sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update_npu,
    )

    chunk_gated_delta_rule = chunk_gated_delta_rule_npu
    fused_sigmoid_gating_delta_rule_update = fused_sigmoid_gating_delta_rule_update_npu
elif is_cpu():
    from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

    chunk_gated_delta_rule = chunk_gated_delta_rule_cpu
    fused_sigmoid_gating_delta_rule_update = (
        torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu
    )
elif is_xpu():
    from sglang.srt.hardware_backend.xpu.kernels.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )


class TritonGDNKernel(LinearAttnKernelBase):
    """Triton-based kernel for GDN (Gated Delta Network) linear attention."""

    supports_packed_decode: bool = not is_cpu() and not is_npu()

    def factor_capture_extend(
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
        factor_d: torch.Tensor,
        factor_k: torch.Tensor,
        factor_g: torch.Tensor,
        factor_page_indices: torch.Tensor,
        update_state: bool = False,
        capture_tokens: int | None = None,
        native_forward: bool = False,
        capture_in_chunk: bool = False,
        capture_start: int = 0,
        capture_g_prefix: bool = False,
    ) -> torch.Tensor:
        if (capture_start or capture_g_prefix) and not (native_forward and capture_in_chunk):
            raise ValueError("canonical windows require native in-chunk capture")
        if native_forward:
            if capture_tokens is None or capture_tokens < 1:
                raise ValueError(
                    "natural Factor capture requires a positive prefix length"
                )
            batch_size = query_start_loc.numel() - 1
            if batch_size < 1:
                raise ValueError(
                    "natural Factor capture requires at least one sequence"
                )
            if capture_tokens * batch_size > q.shape[1]:
                raise ValueError("Factor prefix exceeds the packed prefill input")
            from sglang.kernels.ops.attention.fla.fused_gdn_gating import (
                fused_gdn_gating,
            )

            if capture_in_chunk:
                g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
                output, _, _ = self.extend(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    factor_d=factor_d,
                    factor_k=factor_k,
                    factor_g=factor_g,
                    factor_page_indices=factor_page_indices,
                    capture_factor_tokens=capture_tokens,
                    capture_factor_start=capture_start,
                    capture_g_prefix=capture_g_prefix,
                    update_state=update_state,
                )
                return output
            if batch_size > 1 and capture_tokens > factor_d.shape[-2]:
                raise ValueError(
                    "batched natural capture currently supports one Factor page per request"
                )
            capture_pages = factor_page_indices
            if capture_pages.ndim == 2 and capture_pages.shape[1] == 1:
                capture_pages = capture_pages.flatten()
            if batch_size == 1:
                cq, ck, cv = (
                    q[:, :capture_tokens],
                    k[:, :capture_tokens],
                    v[:, :capture_tokens],
                )
                ca, cb = a[:capture_tokens], b[:capture_tokens]
            else:
                token_indices = (
                    (
                        query_start_loc[:-1, None]
                        + torch.arange(capture_tokens, device=q.device)[None, :]
                    )
                    .flatten()
                    .to(torch.long)
                )
                cq, ck, cv = (
                    tensor.index_select(1, token_indices) for tensor in (q, k, v)
                )
                ca, cb = (tensor.index_select(0, token_indices) for tensor in (a, b))
            capture_sequence = torch.arange(
                0,
                (batch_size + 1) * capture_tokens,
                capture_tokens,
                device=query_start_loc.device,
                dtype=query_start_loc.dtype,
            )
            # The side capture reads the initial State without mutating it. Only
            # the canonical chunk prefill below produces the live output/State.
            self.factor_capture_extend(
                cq,
                ck,
                cv,
                ca,
                cb,
                A_log=A_log,
                dt_bias=dt_bias,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=capture_sequence,
                factor_d=factor_d,
                factor_k=factor_k,
                factor_g=factor_g,
                factor_page_indices=capture_pages,
                update_state=False,
            )
            g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
            output, _, _ = self.extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                update_state=update_state,
            )
            return output
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=not update_state,
            cache_factor=True,
            factor_d=factor_d,
            factor_k=factor_k,
            factor_g=factor_g,
            factor_page_indices=factor_page_indices,
            block_v=min(8, v.shape[-1]),
        )

    def factor_short_extend(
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
        replayssm_d: torch.Tensor,
        replayssm_k: torch.Tensor,
        replayssm_g: torch.Tensor,
        frozen_factor_page_indices: torch.Tensor,
        private_factor_page_indices: torch.Tensor,
        token_indices: torch.Tensor,
        write_pos: torch.Tensor,
        fuse_first_two: bool = True,
    ) -> torch.Tensor:
        return fused_recurrent_gdn_replayssm_short_extend(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=ssm_states,
            d_cache=replayssm_d,
            k_cache=replayssm_k,
            g_cache=replayssm_g,
            ssm_state_indices=cache_indices,
            frozen_factor_page_indices=frozen_factor_page_indices,
            private_factor_page_indices=private_factor_page_indices,
            token_indices=token_indices,
            write_pos=write_pos,
            use_qk_l2norm_in_kernel=True,
            fuse_first_two=fuse_first_two,
        )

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
    ) -> torch.Tensor:
        """Packed decode fast path: fuse QKV extraction + gating + recurrent
        update into a single Triton kernel, eliminating intermediate tensors
        and extra kernel launches.

        Args:
            mixed_qkv: [B, qkv_dim] packed projection output after conv1d.
            a, b: [B, HV] gating inputs.
            A_log: [HV] log-space decay parameter.
            dt_bias: [HV] time-step bias.
            scale: attention scale factor (typically head_k_dim ** -0.5).
            ssm_states: [num_slots, HV, V, K] full state pool.
            cache_indices: [B] per-request state slot indices.
            num_v_heads: number of value heads (after TP sharding).
            head_v_dim: dimension per value head.

        Returns:
            output tensor of shape [1, B, HV, V] matching the existing
            decode kernel output layout.
        """
        B = mixed_qkv.shape[0]
        # Packed kernel expects output shape [B, 1, HV, V]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)

        # GDN ReplaySSM buffered decode (slice 1a). Drop-in for the packed
        # decode: same args plus the three per-layer ring caches and the
        # per-row write cursor. When any ring tensor / cursor is None (flag
        # off) we fall through to the byte-identical legacy path below.
        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        # GDN ReplaySSM (slice 2b): optional per-row force-flush (radix track
        # boundary). None when radix tracking is off / flag off; the kernel
        # treats None as "no forced flush" (byte-identical to slice 1a/1b).
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        replayssm_factor_page_indices = kwargs.get("replayssm_factor_page_indices")
        replayssm_logical_state = kwargs.get("replayssm_logical_state")
        replayssm_logical_state_indices = kwargs.get("replayssm_logical_state_indices")
        replayssm_logical_mask = kwargs.get("replayssm_logical_mask")
        if (
            replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            fused_recurrent_gdn_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=ssm_states,
                d_cache=replayssm_d,
                k_cache=replayssm_k,
                g_cache=replayssm_g,
                out=out,
                ssm_state_indices=cache_indices,
                write_pos=replayssm_write_pos,
                force_flush=replayssm_force_flush,
                factor_page_indices=replayssm_factor_page_indices,
                use_qk_l2norm_in_kernel=True,
                logical_initial_state=replayssm_logical_state,
                logical_state_indices=replayssm_logical_state_indices,
                logical_mask=replayssm_logical_mask,
            )
            return out.transpose(0, 1)

        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
        )

        # Convert [B, 1, HV, V] → [1, B, HV, V] to match existing output
        # layout. transpose() returns a view — zero cost.
        return out.transpose(0, 1)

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
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
        )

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
        recurrent_state = ssm_states
        recurrent_state_indices_args = {"initial_state_indices": cache_indices}
        if is_npu():
            recurrent_state = ssm_states[cache_indices]
            recurrent_state_indices_args = {}

        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            factor_d=kwargs.get("factor_d"),
            factor_k=kwargs.get("factor_k"),
            factor_g=kwargs.get("factor_g"),
            factor_page_indices=kwargs.get("factor_page_indices"),
            factor_offsets=kwargs.get("factor_offsets"),
            factor_lengths=kwargs.get("factor_lengths"),
            **({"fp32_checkpoints": True} if kwargs.get("fp32_checkpoints") else {}),
            **({"capture_factor_tokens": kwargs["capture_factor_tokens"]} if kwargs.get("capture_factor_tokens") else {}),
            **({"capture_factor_start": kwargs["capture_factor_start"]} if kwargs.get("capture_factor_start") else {}),
            **({"capture_g_prefix": True} if kwargs.get("capture_g_prefix") else {}),
            **({"update_state": False} if not kwargs.get("update_state", True) else {}),
            **recurrent_state_indices_args,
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
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            # target_verify specific parameters
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
