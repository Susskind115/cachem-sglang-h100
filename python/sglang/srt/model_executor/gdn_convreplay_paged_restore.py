"""Fixed-address state-only graphs consuming Arm C pages without a gather."""

from typing import TYPE_CHECKING

import torch
import triton

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.mamba.convreplay_paged_restore import (
    endpoint_window_kernel,
    initialize_state_kernel,
    paged_kv_kernel,
)
from sglang.srt.model_executor.gdn_convreplay_restore_graph import (
    canonical_convreplay_restore_lengths,
    split_convreplay_restore_segments,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.replayssm_convreplay_factor import (
        ReplaySSMConvReplayFactorRef,
    )

PAGED_RESTORE_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


def _restore_segments(length, max_tokens):
    """Use actual lengths, with one padded bucket per bounded subsegment."""
    if type(length) is not int or length < 0:
        raise ValueError("Restore length must be a nonnegative integer")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
        raise ValueError("max_tokens must be within [1, 8192]")
    return tuple(
        (start, min(max_tokens, length - start), next(
            b for b in PAGED_RESTORE_BUCKETS if b >= min(max_tokens, length - start)
        ))
        for start in range(0, length, max_tokens)
    )


class _PagedGraph:
    def __init__(self, pool, weights, bias, tokens, *, span_base=False):
        self.pool, self.weights, self.bias = pool, weights, bias
        self.tokens = tokens
        self.pages = triton.cdiv(tokens, 16) + 1
        self.span_base = span_base
        spec = pool.spec
        self.state = torch.zeros(
            (spec.layers, spec.heads_v, spec.head_dim, spec.head_dim),
            device=pool.device,
            dtype=torch.float32,
        )
        self.conv = torch.zeros(
            (spec.layers, spec.conv_dim, spec.conv_window),
            device=pool.device,
            dtype=torch.bfloat16,
        )
        self.k = torch.empty(
            (spec.layers, tokens, spec.heads_v // 2, spec.head_dim),
            device=pool.device,
            dtype=torch.bfloat16,
        )
        self.v = torch.empty(
            (spec.layers, tokens, spec.heads_v, spec.head_dim),
            device=pool.device,
            dtype=torch.bfloat16,
        )
        self.g = torch.empty(
            (spec.layers, tokens, spec.heads_v), device=pool.device, dtype=torch.float32
        )
        self.beta = torch.empty_like(self.g, dtype=spec.beta_dtype)
        self.indices = torch.arange(spec.layers, device=pool.device, dtype=torch.int32)
        metadata = [0] * (2 * self.pages) + [
            self.state.data_ptr(),
            self.conv.data_ptr(),
            0,
            0,
            self.state.stride(0),
        ]
        self.metadata = torch.tensor(metadata, device=pool.device, dtype=torch.int64)
        for _ in range(2):
            self.run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.run()

    def run(self):
        spec, tokens, p = self.pool.spec, self.tokens, self.pages
        initialize_state_kernel[(triton.cdiv(self.state.numel(), 1024),)](
            self.metadata,
            self.state,
            P=p,
            ELEMENTS=self.state.numel(),
            LAYER_ELEMENTS=spec.heads_v * spec.head_dim**2,
            BLOCK=1024,
        )
        paged_kv_kernel[(triton.cdiv(tokens, 16), spec.layers * spec.heads_v)](
            self.pool.conv_inputs,
            self.pool.factor_g,
            self.pool.factor_beta,
            self.weights,
            self.bias,
            self.metadata,
            self.k,
            self.v,
            self.g,
            self.beta,
            P=p,
            LAYERS=spec.layers,
            H=spec.heads_v,
            D=spec.head_dim,
            C=spec.conv_dim,
            WINDOW=spec.conv_window,
            T=tokens,
            BT=16,
            BD=triton.next_power_of_2(spec.head_dim),
            X0=self.pool.conv_inputs.stride(0),
            X1=self.pool.conv_inputs.stride(1),
            X2=self.pool.conv_inputs.stride(2),
            X3=self.pool.conv_inputs.stride(3),
            G0=self.pool.factor_g.stride(0),
            G1=self.pool.factor_g.stride(1),
            G2=self.pool.factor_g.stride(2),
            G3=self.pool.factor_g.stride(3),
            B0=self.pool.factor_beta.stride(0),
            B1=self.pool.factor_beta.stride(1),
            B2=self.pool.factor_beta.stride(2),
            B3=self.pool.factor_beta.stride(3),
            BASE_AT_OFFSET=self.span_base,
            # Page columns are contiguous in token order. This tile orientation
            # lowers the live address/value register footprint on paged reads.
            TRANSPOSE_TILE=True,
            num_warps=4,
        )
        g = chunk_local_cumsum(self.g, chunk_size=64)
        self.normalized_k = l2norm_fwd(self.k)
        w, u, _ = chunk_gated_delta_rule_fwd_intra(
            k=self.normalized_k, v=self.v, g=g, beta=self.beta
        )
        chunk_gated_delta_rule_fwd_h(
            k=self.normalized_k,
            w=w,
            u=u,
            g=g,
            initial_state=self.state,
            initial_state_indices=self.indices,
            save_new_value=False,
            update_state=True,
        )
        endpoint_window_kernel[
            (triton.cdiv(spec.conv_dim * spec.conv_window, 256), spec.layers)
        ](
            self.pool.conv_inputs,
            self.metadata,
            self.conv,
            P=p,
            LAYERS=spec.layers,
            C=spec.conv_dim,
            WINDOW=spec.conv_window,
            T=tokens,
            BLOCK=256,
            X0=self.pool.conv_inputs.stride(0),
            X1=self.pool.conv_inputs.stride(1),
            X2=self.pool.conv_inputs.stride(2),
            X3=self.pool.conv_inputs.stride(3),
            BASE_AT_OFFSET=self.span_base,
        )

    def replay(self, source, base, slots, gate_slots, offset, length=None):
        p = self.pages
        length = self.tokens if length is None else length
        if not self.span_base and type(offset) is int and offset >= 0:
            # Old callers pass the complete chain and its original base window.
            first = max(0, (offset - self.pool.spec.conv_window) // 16)
            stop = (offset + length + 15) // 16
            slots, gate_slots = slots[first:stop], gate_slots[first:stop]
            offset -= first * 16
        if (
            type(offset) is not int or offset < 0
            or type(length) is not int or not 1 <= length <= self.tokens
            or len(slots) != len(gate_slots)
            or len(slots) > p
            or (offset + length + 15) // 16 > len(slots)
        ):
            raise ValueError("Paged graph metadata does not cover the restore span")
        # Endpoint shifting reads neighboring columns, so output aliasing races.
        if base.data_ptr() == self.conv.data_ptr():
            base = base.clone()
        else:
            base = base.contiguous()
        metadata = (
            slots + [0] * (p - len(slots)) + gate_slots + [0] * (p - len(gate_slots))
        )
        metadata += [
            source.data_ptr(),
            base.data_ptr(),
            offset,
            length,
            source.stride(0),
        ]
        # Fresh pinned storage avoids overwriting an in-flight metadata upload.
        host = torch.tensor(metadata, dtype=torch.int64, pin_memory=True)
        self.metadata.copy_(host, non_blocking=True)
        self.graph.replay()
        return self.state, self.conv


class PagedConvReplayRestoreLibrary:
    """One-stream restore; caller keeps input tensors/pages live through replay.

    The default retains the <=512 exact-segment contract. A larger max_tokens
    opts into padded power-of-two buckets and bounded long-span execution.
    """

    def __init__(self, pool, weights, bias, max_tokens=512):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
            raise ValueError("max_tokens must be within [1, 8192]")
        spec = pool.spec
        if (
            not pool.conv_inputs.is_cuda
            or spec.conv_dim != 2 * spec.heads_v * spec.head_dim
        ):
            raise ValueError("Paged restore requires the CUDA GDN Q:K:V=1:1:2 shape")
        if spec.heads_v % 2 or not 1 <= spec.head_dim <= 256 or spec.conv_window not in (1, 2, 3):
            raise ValueError("Unsupported paged GDN geometry")
        if weights.dtype != torch.bfloat16:
            raise ValueError("Paged restore requires BF16 conv weights")
        if (
            weights.shape != (spec.layers, spec.conv_dim, spec.conv_window + 1)
            or bias.shape != (spec.layers, spec.conv_dim)
            or weights.device != pool.device
            or bias.device != pool.device
            or not weights.is_contiguous()
            or not bias.is_contiguous()
        ):
            raise ValueError("Paged restore conv weights do not match the pool")
        self.pool, self.weights, self.bias = pool, weights, bias
        for tensor, channels, dtype in (
            (pool.conv_inputs, spec.conv_dim, torch.bfloat16),
            (pool.factor_g, spec.heads_v, torch.float32),
            (pool.factor_beta, spec.heads_v, spec.beta_dtype),
        ):
            if (
                tensor.ndim != 4
                or tuple(tensor.shape[1:]) != (spec.layers, channels, 16)
                or tensor.dtype != dtype or tensor.device != pool.device
                or any(s <= 0 for s in tensor.stride())
                or sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride())) >= 2**63
            ):
                raise ValueError("Paged restore payload does not match the pool")
        self.max_tokens = max_tokens
        self.graphs = {}
        self._zero_conv = None

    def warm(self, max_tokens):
        if type(max_tokens) is not int or not 1 <= max_tokens <= self.max_tokens:
            raise ValueError("Warm length exceeds the configured segment limit")
        if self.max_tokens == 512:
            for length in canonical_convreplay_restore_lengths(max_tokens):
                for tokens in split_convreplay_restore_segments(length):
                    self._graph(tokens)
        else:
            for bucket in PAGED_RESTORE_BUCKETS:
                self._graph(bucket)
                if bucket >= max_tokens:
                    break

    def _graph(self, tokens):
        if tokens not in self.graphs:
            self.graphs[tokens] = _PagedGraph(
                self.pool, self.weights, self.bias, tokens, span_base=True
            )
        return self.graphs[tokens]

    def restore(self, source, ref):
        pool = self.pool
        pool._validate(ref)
        if self.max_tokens == 512 and ref.token_length > 512:
            raise ValueError("Paged restore length exceeds the existing split contract")
        if pool._conv_windows is not None and ref.source_window is not None:
            base = pool._conv_windows.window(ref.source_window)
        elif pool._conv_windows is not None and pool.base_conv.shape[0] == 0:
            if ref.source.token_length != 0:
                raise ValueError("Non-root Factor requires its source Conv window")
            if self._zero_conv is None:
                spec = pool.spec
                self._zero_conv = torch.zeros(
                    (spec.layers, spec.conv_dim, spec.conv_window),
                    dtype=torch.bfloat16, device=pool.device,
                )
            base = self._zero_conv
        else:
            base = pool.base_conv[pool.gate_slot(ref.pages[0])]
        return self.restore_span(source, base, ref, 0, ref.token_length)

    def restore_span(
        self, source, base, ref: "ReplaySSMConvReplayFactorRef", offset, length
    ):
        """Restore from a checkpoint at offset relative to ref.source.

        base is the Conv window immediately before offset, not ref.source's
        window when offset is nonzero. No payload is gathered or allocated.
        """
        pool = self.pool
        pool._validate(ref)
        if pool._lifecycle(ref) in ("captured", "failed", "retired"):
            raise ValueError("Paged restore requires completed, live Factor capture")
        if (
            type(offset) is not int or offset < 0
            or type(length) is not int or length < 0
            or offset + length > ref.token_length
        ):
            raise ValueError("Paged restore span is outside its Factor reference")
        d = pool.spec.head_dim
        if (
            source.dtype != torch.float32
            or source.stride()[1:] != (d * d, d, 1)
            or source.device != pool.device
            or source.shape != (pool.spec.layers, pool.spec.heads_v, d, d)
            or source.stride(0) <= 0
            or sum((n - 1) * s for n, s in zip(source.shape, source.stride())) >= 2**63
        ):
            raise ValueError(
                "Paged source State requires FP32 contiguous head matrices"
            )
        if (
            base.dtype != torch.bfloat16 or base.device != pool.device
            or base.shape != (pool.spec.layers, pool.spec.conv_dim, pool.spec.conv_window)
        ):
            raise ValueError("Paged restore source Conv window does not match the pool")
        segments = _restore_segments(length, self.max_tokens)
        if self.max_tokens == 512:
            # Retain the old exact shapes and reduction order for existing callers.
            exact = []
            for start, size, _ in segments:
                for tokens in split_convreplay_restore_segments(size):
                    exact.append((start, tokens, tokens))
                    start += tokens
            segments = exact
        for start, size, bucket in segments:
            position = offset + start
            page_start, in_page = divmod(position, 16)
            page_stop = (position + size + 15) // 16
            pages = ref.pages[page_start:page_stop]
            slots = [pool.page_slot(page) for page in pages]
            gates = [pool.gate_slot(page) for page in pages]
            if (
                any(not 0 <= slot < pool.conv_inputs.shape[0] for slot in slots)
                or any(not 0 <= slot < min(pool.factor_g.shape[0], pool.factor_beta.shape[0]) for slot in gates)
            ):
                raise ValueError("Paged restore physical page is outside its pool")
            graph = self._graph(bucket)
            source, base = graph.replay(source, base, slots, gates, in_page, size)
        return source, base
