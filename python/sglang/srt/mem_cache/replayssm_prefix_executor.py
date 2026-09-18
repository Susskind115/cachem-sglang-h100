"""Execute mixed State/Factor/Recompute ReplaySSM restore programs."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMFactorBlockRef,
    ReplaySSMFactorBlockStore,
    ReplaySSMPrefixRestoreExecution,
    ReplaySSMStateReplicaPool,
    ReplaySSMStateReplicaRef,
    canonical_factor_groups,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMLogicalNodeId,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaRecord,
    ReplaySSMReplicaTier,
    ReplaySSMRestoreMode,
)
from sglang.srt.mem_cache.replayssm_virtual_state import (
    reconstruct_replayssm_conv_window,
)


class ReplaySSMRecomputeAdapter(Protocol):
    """Recompute one canonical token-block run into the active State slot."""

    def recompute(
        self,
        *,
        start: ReplaySSMLogicalNodeId,
        end: ReplaySSMLogicalNodeId,
        active_slot: int,
    ) -> None: ...


@dataclass(frozen=True)
class ReplaySSMMixedRestoreResult:
    target: ReplaySSMLogicalNodeId
    state_loads: int
    factor_blocks: int
    factor_tokens: int
    recompute_blocks: int
    recompute_tokens: int
    direct_factor_blocks: int = 0
    direct_factor_tokens: int = 0
    canonical_factor_groups: int = 0


class ReplaySSMMixedRestoreExecutor:
    """Execute a pinned restore program while preserving canonical step order."""

    def __init__(
        self,
        *,
        state_pool: ReplaySSMStateReplicaPool,
        active_conv: list[torch.Tensor],
        factor_d: torch.Tensor,
        factor_k: torch.Tensor,
        factor_g: torch.Tensor,
        conv_inputs: torch.Tensor,
        factor_store: ReplaySSMFactorBlockStore,
        dram_state_pool=None,
        dram_factor_pool=None,
        factor_fold: Callable | None = None,
    ) -> None:
        self.state_pool = state_pool
        self.active_conv = active_conv
        self.factor_d = factor_d
        self.factor_k = factor_k
        self.factor_g = factor_g
        self.conv_inputs = conv_inputs
        self.factor_store = factor_store
        self.dram_state_pool = dram_state_pool
        self.dram_factor_pool = dram_factor_pool
        self._factor_fold = factor_fold

    def warmup_factor_run(self) -> None:
        if self._factor_fold is not None or not self.state_pool.active_temporal.is_cuda:
            return
        from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
            recover_replayssm_factor_run_all_layers,
        )

        started = time.perf_counter()
        # Slot zero exits before any pool access. Use real strides and metadata
        # offsets to cover scalar-one and alignment specializations at startup.
        for count in range(1, 18):
            metadata = torch.zeros(1 + 3 * count, dtype=torch.int32, device=self.factor_d.device)
            recover_replayssm_factor_run_all_layers(
                checkpoint_state=self.state_pool.active_temporal,
                d_cache=self.factor_d, k_cache=self.factor_k, g_cache=self.factor_g,
                state_indices=metadata[:1],
                factor_page_indices=metadata[1:1+count],
                factor_offsets=metadata[1+count:1+2*count],
                factor_lengths=metadata[1+2*count:],
                dot_dtype=torch.float32,
            )
        torch.cuda.synchronize(self.factor_d.device)
        logging.getLogger(__name__).info(
            "ReplaySSM Factor run warmup: 17 metadata signatures, %.3f s, pool contents unchanged",
            time.perf_counter() - started,
        )

    def execute(
        self,
        execution: ReplaySSMPrefixRestoreExecution,
        *,
        active_slot: int,
        recompute: ReplaySSMRecomputeAdapter,
        dot_dtype: torch.dtype | None = None,
        defer_hbm_factors: bool = False,
    ) -> ReplaySSMMixedRestoreResult:
        records = {record.handle: record for record in execution.records}
        state_loads = 0
        factor_blocks = 0
        factor_tokens = 0
        recompute_blocks = 0
        recompute_tokens = 0
        direct_factor_blocks = 0
        direct_factor_tokens = 0
        canonical_groups = 0
        deferred_spans = []

        for step in execution.program.steps:
            if step.mode == ReplaySSMRestoreMode.ROOT_STATE:
                self.state_pool.active_temporal[:, active_slot].zero_()
                for conv in self.active_conv:
                    conv[:, active_slot].zero_()
                continue
            if step.mode == ReplaySSMRestoreMode.LOAD_STATE:
                if len(step.replicas) != 1:
                    raise ValueError("State load must reference exactly one replica")
                record = self._record(records, step.replicas[0])
                self._load_state(record, active_slot=active_slot)
                state_loads += 1
                continue
            if step.mode == ReplaySSMRestoreMode.FOLD_FACTORS:
                step_records = [
                    self._record(records, handle) for handle in step.replicas
                ]
                if defer_hbm_factors:
                    if any(
                        record.handle.tier != ReplaySSMReplicaTier.HBM
                        or not isinstance(record.payload, ReplaySSMFactorBlockRef)
                        or record.payload.canonical_origin is not None
                        for record in step_records
                    ):
                        raise ValueError("direct Factor initial State requires HBM Factors")
                    spans = [
                        span for record in step_records for span in record.payload.spans
                    ]
                    deferred_spans.extend(spans)
                    direct_factor_blocks += len(step_records)
                    direct_factor_tokens += sum(span.length for span in spans)
                    factor_blocks += len(step_records)
                    factor_tokens += sum(span.length for span in spans)
                    continue
                index = 0
                while index < len(step_records):
                    if step_records[index].handle.tier != ReplaySSMReplicaTier.DRAM:
                        run_end = index + 1
                        while (
                            run_end < len(step_records)
                            and step_records[run_end].handle.tier
                            == ReplaySSMReplicaTier.HBM
                        ):
                            run_end += 1
                        run = step_records[index:run_end]
                        factor_tokens += self._fold_hbm_factor_run(
                            run,
                            active_slot=active_slot,
                            dot_dtype=dot_dtype,
                        )
                        factor_blocks += len(run)
                        if getattr(run[0].payload, "canonical_origin", None) is not None:
                            canonical_groups += len(run) // 4
                        index = run_end
                        continue
                    run_end = index + 1
                    while (
                        run_end < len(step_records)
                        and step_records[run_end].handle.tier
                        == ReplaySSMReplicaTier.DRAM
                    ):
                        run_end += 1
                    run = step_records[index:run_end]
                    if len(run) == 1:
                        factor_tokens += self._fold_factor(
                            run[0], active_slot=active_slot, dot_dtype=dot_dtype
                        )
                    else:
                        factor_tokens += self._fold_dram_factor_run(
                            run, active_slot=active_slot, dot_dtype=dot_dtype
                        )
                    factor_blocks += len(run)
                    index = run_end
                continue
            if step.mode == ReplaySSMRestoreMode.RECOMPUTE:
                if step.edges:
                    recompute.recompute(
                        start=step.edges[0].parent,
                        end=step.edges[-1].child,
                        active_slot=active_slot,
                    )
                    recompute_blocks += len(step.edges)
                    recompute_tokens += sum(edge.token_length for edge in step.edges)
                else:
                    recompute.recompute(
                        start=step.start, end=step.end, active_slot=active_slot
                    )
                    recompute_blocks += 1
                    recompute_tokens += step.end.token_length - step.start.token_length
                continue
            raise ValueError(f"unsupported restore mode: {step.mode}")

        if deferred_spans:
            self._advance_conv_run(deferred_spans, active_slot=active_slot)

        return ReplaySSMMixedRestoreResult(
            target=execution.program.target,
            state_loads=state_loads,
            factor_blocks=factor_blocks,
            factor_tokens=factor_tokens,
            recompute_blocks=recompute_blocks,
            recompute_tokens=recompute_tokens,
            direct_factor_blocks=direct_factor_blocks,
            direct_factor_tokens=direct_factor_tokens,
            canonical_factor_groups=canonical_groups,
        )

    @staticmethod
    def _record(records, handle) -> ReplaySSMReplicaRecord:
        try:
            return records[handle]
        except KeyError as error:
            raise ValueError(
                "restore program references an unpinned replica"
            ) from error

    def _load_state(self, record: ReplaySSMReplicaRecord, *, active_slot: int) -> None:
        if record.handle.tier == ReplaySSMReplicaTier.DRAM:
            from sglang.srt.mem_cache.replayssm_prefix_dram import (
                ReplaySSMDRAMStateRef,
            )

            if self.dram_state_pool is None or not isinstance(
                record.payload, ReplaySSMDRAMStateRef
            ):
                raise ValueError("DRAM State load has no valid host payload")
            self.dram_state_pool.restore_to_active(
                record.payload, active_slot=active_slot
            )
            return
        if (
            record.handle.kind != ReplaySSMReplicaKind.STATE
            or record.handle.tier != ReplaySSMReplicaTier.HBM
            or not isinstance(record.payload, ReplaySSMStateReplicaRef)
        ):
            raise ValueError("State load requires a complete HBM State replica")
        self.state_pool.restore(record.payload, active_slot=active_slot)

    def _fold_factor(
        self,
        record: ReplaySSMReplicaRecord,
        *,
        active_slot: int,
        dot_dtype: torch.dtype | None,
    ) -> int:
        if record.handle.tier == ReplaySSMReplicaTier.DRAM:
            from sglang.srt.mem_cache.replayssm_prefix_dram import (
                ReplaySSMDRAMFactorBlockRef,
            )

            if self.dram_factor_pool is None or not isinstance(
                record.payload, ReplaySSMDRAMFactorBlockRef
            ):
                raise ValueError("DRAM Factor fold has no valid host payload")
            staged = self.dram_factor_pool.stage_to_hbm(record.payload)
            if staged is None:
                raise RuntimeError("HBM Factor staging pool is exhausted")
            try:
                return self._fold_factor_payload(
                    staged, active_slot=active_slot, dot_dtype=dot_dtype
                )
            finally:
                self.factor_store.release_cache(staged)
        if (
            record.handle.kind != ReplaySSMReplicaKind.FACTOR
            or record.handle.tier != ReplaySSMReplicaTier.HBM
            or not isinstance(record.payload, ReplaySSMFactorBlockRef)
        ):
            raise ValueError("Factor fold requires an HBM FactorBlock replica")
        return self._fold_factor_payload(
            record.payload, active_slot=active_slot, dot_dtype=dot_dtype
        )

    def _fold_dram_factor_run(
        self,
        records: list[ReplaySSMReplicaRecord],
        *,
        active_slot: int,
        dot_dtype: torch.dtype | None,
    ) -> int:
        if self.dram_factor_pool is None:
            raise ValueError("DRAM Factor run has no host pool")
        session = self.dram_factor_pool.begin_staging_session()
        if session is None:
            return sum(
                self._fold_factor(record, active_slot=active_slot, dot_dtype=dot_dtype)
                for record in records
            )
        from sglang.srt.mem_cache.replayssm_prefix_dram import (
            ReplaySSMDRAMFactorBlockRef,
        )

        payloads = []
        for record in records:
            if not isinstance(record.payload, ReplaySSMDRAMFactorBlockRef):
                session.close()
                raise TypeError("DRAM Factor run contains an invalid host payload")
            payloads.append(record.payload)
        total_tokens = 0
        try:
            for index, payload in enumerate(payloads[:2]):
                session.enqueue(payload, index)
            for index, payload in enumerate(payloads):
                buffer_index = index % 2
                staged = session.wait(payload, buffer_index)
                total_tokens += self._fold_factor_payload(
                    staged, active_slot=active_slot, dot_dtype=dot_dtype
                )
                session.mark_consumed(buffer_index)
                next_index = index + 2
                if next_index < len(payloads):
                    session.enqueue(payloads[next_index], buffer_index)
            self.dram_factor_pool.record_pipeline_blocks(len(payloads))
            return total_tokens
        finally:
            session.close()

    def _fold_factor_payload(
        self,
        payload: ReplaySSMFactorBlockRef,
        *,
        active_slot: int,
        dot_dtype: torch.dtype | None,
    ) -> int:
        if payload.canonical_origin is not None:
            raise ValueError("canonical Factors must be restored as complete groups")
        return self._fold_hbm_spans(
            payload.spans,
            active_slot=active_slot,
            dot_dtype=dot_dtype,
        )

    def _fold_hbm_factor_run(
        self,
        records: list[ReplaySSMReplicaRecord],
        *,
        active_slot: int,
        dot_dtype: torch.dtype | None,
    ) -> int:
        if any(
            getattr(record.payload, "canonical_origin", None) is not None
            for record in records
        ):
            groups = canonical_factor_groups(records[0].logical_id.parent, records)
            if groups is None:
                raise ValueError("incomplete or mixed-origin canonical Factor restore")
            from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
                recover_replayssm_canonical_group_all_layers,
            )

            for group in groups:
                spans = tuple(record.payload.spans[0] for record in group)
                device = self.factor_d.device
                recover_replayssm_canonical_group_all_layers(
                    checkpoint_state=self.state_pool.active_temporal,
                    d_cache=self.factor_d,
                    k_cache=self.factor_k,
                    g_cache=self.factor_g,
                    state_indices=torch.tensor(
                        [active_slot], device=device, dtype=torch.long
                    ),
                    factor_page_indices=torch.tensor(
                        [span.page_id for span in spans],
                        device=device,
                        dtype=torch.int32,
                    ),
                    factor_offsets=torch.tensor(
                        [span.offset for span in spans],
                        device=device,
                        dtype=torch.int32,
                    ),
                )
                self._advance_conv_run(spans, active_slot=active_slot)
            return len(groups) * 64
        spans = []
        token_length = 0
        for record in records:
            if not isinstance(record.payload, ReplaySSMFactorBlockRef):
                raise TypeError("HBM Factor run contains an invalid payload")
            spans.extend(record.payload.spans)
            token_length += record.payload.token_length
        folded = self._fold_hbm_spans(
            tuple(spans), active_slot=active_slot, dot_dtype=dot_dtype
        )
        if folded != token_length:
            raise RuntimeError("HBM Factor run folded the wrong token count")
        return folded

    def _fold_hbm_spans(
        self,
        spans,
        *,
        active_slot: int,
        dot_dtype: torch.dtype | None,
    ) -> int:
        if not spans:
            return 0
        device = self.factor_d.device
        if self._factor_fold is not None:
            fold = self._factor_fold
            for span in spans:
                state_indices = torch.tensor(
                    [active_slot], dtype=torch.long, device=device
                )
                pages = torch.tensor([span.page_id], dtype=torch.int32, device=device)
                offsets = torch.tensor([span.offset], dtype=torch.int32, device=device)
                lengths = torch.tensor([span.length], dtype=torch.int32, device=device)
                fold(
                    checkpoint_state=self.state_pool.active_temporal,
                    d_cache=self.factor_d,
                    k_cache=self.factor_k,
                    g_cache=self.factor_g,
                    state_indices=state_indices,
                    factor_page_indices=pages,
                    factor_offsets=offsets,
                    factor_lengths=lengths,
                    is_kda=False,
                    dot_dtype=dot_dtype,
                )
                self._advance_conv(span, active_slot=active_slot)
            return sum(span.length for span in spans)

        from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
            recover_replayssm_factor_run_all_layers,
        )

        # Upload one small metadata block; the views preserve the ordered run.
        count = len(spans)
        metadata = torch.tensor(
            [active_slot]
            + [span.page_id for span in spans]
            + [span.offset for span in spans]
            + [span.length for span in spans],
            dtype=torch.int32,
            device=device,
        )
        state_indices = metadata[:1]
        pages = metadata[1 : 1 + count]
        offsets = metadata[1 + count : 1 + 2 * count]
        lengths = metadata[1 + 2 * count :]
        recover_replayssm_factor_run_all_layers(
            checkpoint_state=self.state_pool.active_temporal,
            d_cache=self.factor_d,
            k_cache=self.factor_k,
            g_cache=self.factor_g,
            state_indices=state_indices,
            factor_page_indices=pages,
            factor_offsets=offsets,
            factor_lengths=lengths,
            is_kda=False,
            dot_dtype=dot_dtype,
        )
        self._advance_conv_run(spans, active_slot=active_slot)
        return sum(span.length for span in spans)

    def _fold_hbm_spans_legacy(
        self,
        spans,
        *,
        active_slot: int,
        dot_dtype: torch.dtype | None,
    ) -> int:
        from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
            recover_replayssm_factor_suffix_all_layers,
        )

        device = self.factor_d.device
        for span in spans:
            state_indices = torch.tensor([active_slot], dtype=torch.long, device=device)
            pages = torch.tensor([span.page_id], dtype=torch.int32, device=device)
            offsets = torch.tensor([span.offset], dtype=torch.int32, device=device)
            lengths = torch.tensor([span.length], dtype=torch.int32, device=device)
            recover_replayssm_factor_suffix_all_layers(
                checkpoint_state=self.state_pool.active_temporal,
                d_cache=self.factor_d,
                k_cache=self.factor_k,
                g_cache=self.factor_g,
                state_indices=state_indices,
                factor_page_indices=pages,
                factor_offsets=offsets,
                factor_lengths=lengths,
                is_kda=False,
                dot_dtype=dot_dtype,
            )
            self._advance_conv(span, active_slot=active_slot)
        return sum(span.length for span in spans)

    def _advance_conv(self, span, *, active_slot: int) -> None:
        if len(self.active_conv) != 1:
            raise ValueError(
                "GDN mixed restore currently expects one conv State tensor"
            )
        raw_inputs = self.conv_inputs[
            :, span.page_id, :, span.offset : span.offset + span.length
        ]
        base = self.active_conv[0][:, active_slot]
        recovered = reconstruct_replayssm_conv_window(
            base_conv=base,
            raw_inputs=raw_inputs,
            split_offset=raw_inputs.shape[-1],
        )
        base.copy_(recovered, non_blocking=True)

    def _advance_conv_run(self, spans, *, active_slot: int) -> None:
        if len(self.active_conv) != 1:
            raise ValueError(
                "GDN mixed restore currently expects one conv State tensor"
            )
        base = self.active_conv[0][:, active_slot]
        remaining = base.shape[-1]
        copy_tail = getattr(self.conv_inputs, "copy_tail_to", None)
        if copy_tail is not None and spans and spans[-1].length >= remaining:
            last = spans[-1]
            copy_tail(self.active_conv[0], page=last.page_id, active_slot=active_slot,
                      end=last.offset + last.length)
            return
        pieces = []
        for span in reversed(spans):
            take = min(span.length, remaining)
            end = span.offset + span.length
            pieces.append(self.conv_inputs[:, span.page_id, :, end - take : end])
            remaining -= take
            if remaining == 0:
                break
        pieces.reverse()
        if remaining:
            pieces.insert(0, base[..., -remaining:])
        recovered = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
        base.copy_(recovered, non_blocking=True)
