"""Build no-KV-write Qwen3.5 forwards for ReplaySSM recompute holes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan
from sglang.srt.mem_cache.replayssm_prefix_executor import ReplaySSMRecomputeAdapter
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMPrefixRestoreExecution,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)


@dataclass(frozen=True)
class ReplaySSMModelRestoreRequest:
    """Inputs needed to replay cached token blocks for one request."""

    execution: ReplaySSMPrefixRestoreExecution
    active_slot: int
    req_pool_index: int
    token_ids: torch.Tensor
    kv_indices: torch.Tensor
    desired_layout: ReplaySSMDesiredLayout | None = None
    attention_prefix_length: int | None = None
    mixed_extend_start_length: int | None = None
    direct_factor_spans: tuple[ReplaySSMFactorSpan, ...] = ()
    factor_native_spans: tuple[ReplaySSMFactorSpan, ...] = ()
    async_factor_initial: bool = False
    selected_recovery: bool = False
    forward_state_capture: bool = False
    selected_recovery_diagnostic_recipient: Optional[object] = None

    def __post_init__(self) -> None:
        if self.forward_state_capture and not self.selected_recovery:
            raise ValueError("forward State capture requires selected recovery")
        if self.active_slot < 1 or self.req_pool_index < 0:
            raise ValueError("restore request has an invalid request or State slot")
        if self.token_ids.ndim != 1 or self.kv_indices.ndim != 1:
            raise ValueError("restore token IDs and KV indices must be one-dimensional")
        if self.token_ids.shape[0] != self.kv_indices.shape[0]:
            raise ValueError("restore token IDs and KV indices must have equal length")
        if self.execution.program.target.token_length > self.token_ids.shape[0]:
            raise ValueError("restore payload does not cover the program target")
        if self.mixed_extend_start_length is not None:
            if self.attention_prefix_length is None:
                raise ValueError("mixed extend requires an Attention prefix length")
            if not (
                0
                <= self.mixed_extend_start_length
                <= self.attention_prefix_length
                <= self.token_ids.shape[0]
            ):
                raise ValueError("mixed extend prefix bounds are invalid")
            if (
                self.execution.program.target.token_length
                != self.mixed_extend_start_length
            ):
                raise ValueError("mixed extend must restore exactly to its start")
        if self.direct_factor_spans:
            if self.mixed_extend_start_length is None:
                raise ValueError("direct Factors require mixed prefix extend")
            if len(self.direct_factor_spans) > 3:
                raise ValueError("direct Factor initial State supports at most three spans")
        if self.async_factor_initial and self.mixed_extend_start_length is None:
            raise ValueError("async Factor initial State requires mixed prefix extend")
        if self.factor_native_spans and self.mixed_extend_start_length is None:
            raise ValueError("Factor-native scan requires mixed prefix extend")
        if sum(
            (
                bool(self.direct_factor_spans),
                bool(self.factor_native_spans),
                self.async_factor_initial,
            )
        ) > 1:
            raise ValueError("Factor initial execution modes are mutually exclusive")


@dataclass(frozen=True)
class ReplaySSMSegmentedFactorCaptureRequest:
    restore: ReplaySSMModelRestoreRequest
    edge: ReplaySSMLogicalEdgeId

    def __post_init__(self) -> None:
        if self.restore.execution.program.target != self.edge.parent:
            raise ValueError("segmented Factor capture must restore its parent State")
        layout = self.restore.desired_layout
        if layout is None or self.edge not in layout.factor_replicas:
            raise ValueError("segmented Factor capture edge is not desired")


class ReplaySSMModelRecomputeAdapter(ReplaySSMRecomputeAdapter):
    """Replay one token run through the model without overwriting attention KV."""

    def __init__(
        self,
        *,
        request: ReplaySSMModelRestoreRequest,
        device: torch.device | str,
        init_forward_metadata: Callable[[ForwardBatch], None],
        run_model: Callable[[ForwardBatch], object],
        model_is_mrope: bool,
        execute_forward: Callable[[ForwardBatch], object] | None = None,
        req_to_token_pool=None,
        prefix_runtime=None,
    ) -> None:
        self.request = request
        self.device = torch.device(device)
        self.init_forward_metadata = init_forward_metadata
        self.run_model = run_model
        self.execute_forward = execute_forward
        self.model_is_mrope = model_is_mrope
        self.req_to_token_pool = req_to_token_pool
        self.prefix_runtime = prefix_runtime

    def recompute(
        self,
        *,
        start: ReplaySSMLogicalNodeId,
        end: ReplaySSMLogicalNodeId,
        active_slot: int,
    ) -> None:
        if active_slot != self.request.active_slot:
            raise ValueError("recompute active State slot changed after compilation")
        capture_edges = self._capture_edges_within(start, end)
        cursor = start
        index = 0
        while index < len(capture_edges):
            edge = capture_edges[index]
            if cursor.token_length < edge.parent.token_length:
                self._run_forward(cursor, edge.parent)
            run_end = index + 1
            while (
                run_end < len(capture_edges)
                and capture_edges[run_end].parent == capture_edges[run_end - 1].child
            ):
                run_end += 1
            run = capture_edges[index:run_end]
            if len(run) == 1:
                self._recompute_with_capture(edge.parent, edge.child)
            else:
                self._recompute_with_capture_run(run)
            cursor = run[-1].child
            index = run_end
        if cursor.token_length < end.token_length:
            self._run_forward(cursor, end)

    def capture_factor(self, edge: ReplaySSMLogicalEdgeId, *, active_slot: int) -> None:
        if getattr(self.prefix_runtime, "canonical_factor_groups", False):
            raise ValueError("canonical Factors require normal prefill window capture")
        if active_slot != self.request.active_slot:
            raise ValueError("Factor capture active State slot changed")
        if self.request.execution.program.target != edge.parent:
            raise ValueError("Factor capture does not start at the restored State")
        layout = self.request.desired_layout
        if layout is None or edge not in layout.factor_replicas:
            raise ValueError("Factor capture edge is not present in the desired layout")
        self._recompute_with_capture(edge.parent, edge.child)

    def _run_forward(
        self,
        start: ReplaySSMLogicalNodeId,
        end: ReplaySSMLogicalNodeId,
        *,
        capture_tokens: int | None = None,
        capture_page_indices: torch.Tensor | None = None,
        capture_update_state: bool = False,
    ) -> None:
        forward_batch = self.build_forward_batch(start=start, end=end)
        forward_batch.mamba_factor_capture_tokens = capture_tokens
        forward_batch.mamba_factor_capture_page_indices = capture_page_indices
        forward_batch.mamba_factor_capture_update_state = capture_update_state
        if self.execute_forward is not None:
            self.execute_forward(forward_batch)
        else:
            self.init_forward_metadata(forward_batch)
            self.run_model(forward_batch)

    def _capture_edges_within(self, start, end):
        if getattr(self.prefix_runtime, "canonical_factor_groups", False):
            return ()
        layout = self.request.desired_layout
        if (
            layout is None
            or self.req_to_token_pool is None
            or self.prefix_runtime is None
        ):
            return ()
        return tuple(
            edge
            for edge in sorted(
                layout.factor_replicas,
                key=lambda item: (item.parent.token_length, item.child.token_length),
            )
            if bool(layout.factor_replicas[edge])
            and start.token_length <= edge.parent.token_length
            and edge.child.token_length <= end.token_length
            and (
                edge.token_length == layout.block.block_size
                or edge in layout.endpoint_factors
            )
        )

    def _recompute_with_capture(self, start, end) -> None:
        pool = self.req_to_token_pool
        allocator = pool.replayssm_factor_page_allocator
        cache = pool.mamba_pool.mamba_cache
        page_size = cache.replayssm_d.shape[-2]
        spans = []
        old_page = int(
            pool.req_index_to_replayssm_factor_page_mapping[
                self.request.req_pool_index
            ].item()
        )
        try:
            position = start.token_length
            mutable_page = None
            while position < end.token_length:
                chunk_end = min(position + page_size, end.token_length)
                owner = (
                    "prefix-recompute",
                    self.request.req_pool_index,
                    position,
                    chunk_end,
                )
                pages = allocator.alloc(1, owner=owner)
                if pages is None:
                    self.prefix_runtime.evict_hbm_factor_replicas(min_pages=1)
                    pages = allocator.alloc(1, owner=owner)
                if pages is None:
                    for span in spans:
                        allocator.release_cache(span)
                    spans = []
                    fallback_start = ReplaySSMLogicalNodeId(
                        start.namespace, f"{start.prefix_hash}:{position}", position
                    )
                    self._run_forward(fallback_start, end)
                    return
                page = pages[0]
                mutable_page = page
                pool.req_index_to_replayssm_factor_page_mapping[
                    self.request.req_pool_index
                ] = page
                chunk_start_node = ReplaySSMLogicalNodeId(
                    start.namespace, f"{start.prefix_hash}:{position}", position
                )
                chunk_end_node = ReplaySSMLogicalNodeId(
                    start.namespace, f"{end.prefix_hash}:{chunk_end}", chunk_end
                )
                self._run_forward(
                    chunk_start_node,
                    chunk_end_node,
                    capture_tokens=chunk_end - position,
                )
                from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
                    recover_replayssm_factor_suffix_all_layers,
                )

                device = cache.replayssm_d.device
                recover_replayssm_factor_suffix_all_layers(
                    checkpoint_state=cache.temporal,
                    d_cache=cache.replayssm_d,
                    k_cache=cache.replayssm_k,
                    g_cache=cache.replayssm_g,
                    state_indices=torch.tensor(
                        [self.request.active_slot], dtype=torch.long, device=device
                    ),
                    factor_page_indices=torch.tensor(
                        [page], dtype=torch.int32, device=device
                    ),
                    factor_lengths=torch.tensor(
                        [chunk_end - position], dtype=torch.int32, device=device
                    ),
                    is_kda=False,
                    dot_dtype=torch.float32,
                )
                spans.append(
                    allocator.freeze(page, owner=owner, length=chunk_end - position)
                )
                mutable_page = None
                position = chunk_end
            self.prefix_runtime.offer_factor_block(
                edge=ReplaySSMLogicalEdgeId(start, end),
                compatibility=self.request.desired_layout.compatibility,
                spans=tuple(spans),
                adopt_cache_refs=True,
                endpoint=(
                    ReplaySSMLogicalEdgeId(start, end)
                    in self.request.desired_layout.endpoint_factors
                ),
            )
            spans = []
        except Exception:
            if mutable_page is not None:
                allocator.free([mutable_page])
            for span in spans:
                allocator.release_cache(span)
            raise
        finally:
            pool.req_index_to_replayssm_factor_page_mapping[
                self.request.req_pool_index
            ] = old_page

    def _recompute_with_capture_run(
        self, edges: tuple[ReplaySSMLogicalEdgeId, ...]
    ) -> None:
        pool = self.req_to_token_pool
        allocator = pool.replayssm_factor_page_allocator
        cache = pool.mamba_pool.mamba_cache
        page_size = cache.replayssm_d.shape[-2]
        if any(edge.token_length > page_size for edge in edges):
            for edge in edges:
                self._recompute_with_capture(edge.parent, edge.child)
            return

        layout = self.request.desired_layout
        assert layout is not None
        mutable_pages = []
        allocations = []
        for edge in edges:
            endpoint = edge in layout.endpoint_factors
            if endpoint:
                if (
                    not layout.block.is_boundary(edge.parent)
                    or edge.token_length >= layout.block.block_size
                ):
                    raise ValueError("invalid endpoint Factor in capture run")
            else:
                layout.block.validate_factor_block(edge)
            owner = (
                "prefix-recompute-run",
                self.request.req_pool_index,
                edge.parent.token_length,
                edge.child.token_length,
            )
            pages = allocator.alloc(1, owner=owner)
            if pages is None:
                self.prefix_runtime.evict_hbm_factor_replicas(min_pages=1)
                pages = allocator.alloc(1, owner=owner)
            if pages is None:
                if mutable_pages:
                    allocator.free(mutable_pages)
                self._run_forward(edges[0].parent, edges[-1].child)
                return
            page = pages[0]
            mutable_pages.append(page)
            allocations.append((edge, page, owner, endpoint))

        try:
            page_indices = torch.tensor(
                [[page for _edge, page, _owner, _endpoint in allocations]],
                dtype=torch.int32,
                device=cache.replayssm_d.device,
            )
            self._run_forward(
                edges[0].parent,
                edges[-1].child,
                capture_tokens=edges[-1].child.token_length
                - edges[0].parent.token_length,
                capture_page_indices=page_indices,
                capture_update_state=True,
            )
            for edge, page, owner, endpoint in allocations:
                span = allocator.freeze(page, owner=owner, length=edge.token_length)
                mutable_pages.remove(page)
                self.prefix_runtime.offer_factor_block(
                    edge=edge,
                    compatibility=layout.compatibility,
                    spans=(span,),
                    adopt_cache_refs=True,
                    endpoint=endpoint,
                )
        except Exception:
            if mutable_pages:
                allocator.free(mutable_pages)
            raise

    def build_forward_batch(
        self,
        *,
        start: ReplaySSMLogicalNodeId,
        end: ReplaySSMLogicalNodeId,
    ) -> ForwardBatch:
        if start.namespace != end.namespace:
            raise ValueError("recompute run crosses logical namespaces")
        start_pos = start.token_length
        end_pos = end.token_length
        if not 0 <= start_pos < end_pos <= self.request.token_ids.shape[0]:
            raise ValueError("recompute run is outside the retained prefix")
        token_count = end_pos - start_pos
        input_ids = self.request.token_ids[start_pos:end_pos].to(
            self.device, non_blocking=True
        )
        kv_indices = self.request.kv_indices[start_pos:end_pos].to(
            self.device, non_blocking=True
        )
        positions = torch.arange(
            start_pos, end_pos, dtype=torch.int64, device=self.device
        )
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=input_ids,
            req_pool_indices=torch.tensor(
                [self.request.req_pool_index], dtype=torch.int64, device=self.device
            ),
            seq_lens=torch.tensor([end_pos], dtype=torch.int64, device=self.device),
            out_cache_loc=kv_indices,
            seq_lens_sum=end_pos,
            seq_lens_cpu=torch.tensor([end_pos], dtype=torch.int64),
            orig_seq_lens=torch.tensor(
                [end_pos], dtype=torch.int32, device=self.device
            ),
            positions=positions,
            extend_num_tokens=token_count,
            extend_seq_lens=torch.tensor(
                [token_count], dtype=torch.int32, device=self.device
            ),
            extend_prefix_lens=torch.tensor(
                [start_pos], dtype=torch.int32, device=self.device
            ),
            extend_start_loc=torch.tensor([0], dtype=torch.int32, device=self.device),
            extend_prefix_lens_cpu=[start_pos],
            extend_seq_lens_cpu=[token_count],
            num_token_non_padded_cpu=token_count,
            is_prefill_only=True,
            global_forward_mode=ForwardMode.EXTEND,
            replayssm_prefix_recompute=True,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        if self.model_is_mrope:
            forward_batch.mrope_positions = positions.unsqueeze(0).expand(3, -1)
            forward_batch.replayssm_text_mrope_from_positions = True
        return forward_batch
