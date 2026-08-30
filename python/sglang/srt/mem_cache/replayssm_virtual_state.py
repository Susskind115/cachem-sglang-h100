"""Logical descriptors for factor-backed ReplaySSM prefix states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan
from sglang.srt.mem_cache.replayssm_recovery_bundle import (
    ReplaySSMCheckpointRef,
    ReplaySSMRecoveryBundle,
)


class ReplaySSMConvRecoveryKind(IntEnum):
    """Physical representation used to recover one logical conv window."""

    ENDPOINT_SNAPSHOT = 0
    BASE_WINDOW = 1


@dataclass(frozen=True)
class ReplaySSMConvRecoveryDescriptor:
    """Describe an exact conv state without tying the caller to one tensor.

    ``ENDPOINT_SNAPSHOT`` addresses the existing endpoint-conv pool directly.
    ``BASE_WINDOW`` composes ``base_tail_length`` entries from a checkpoint's
    conv snapshot with raw pre-convolution inputs addressed by ``input_spans``.
    The raw input payload is page-aligned with ReplaySSM factor pages.
    """

    kind: ReplaySSMConvRecoveryKind
    window_length: int
    snapshot_slot: int | None = None
    snapshot_generation: int | None = None
    base_conv_slot: int | None = None
    base_conv_generation: int | None = None
    base_tail_length: int = 0
    input_spans: tuple[ReplaySSMFactorSpan, ...] = ()

    def __post_init__(self) -> None:
        if self.window_length < 1:
            raise ValueError("conv recovery window length must be positive")
        if self.kind == ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT:
            if self.snapshot_slot is None or self.snapshot_generation is None:
                raise ValueError("endpoint conv recovery requires a snapshot handle")
            if self.snapshot_slot < 1 or self.snapshot_generation < 1:
                raise ValueError("endpoint conv snapshot handle must be positive")
            if self.base_tail_length or self.input_spans:
                raise ValueError(
                    "endpoint conv recovery cannot also carry a base window"
                )
            return

        if self.snapshot_slot is not None or self.snapshot_generation is not None:
            raise ValueError("base-window recovery cannot carry an endpoint snapshot")
        if not 0 <= self.base_tail_length <= self.window_length:
            raise ValueError("base conv tail length exceeds the recovery window")
        input_length = sum(span.length for span in self.input_spans)
        if self.base_tail_length + input_length != self.window_length:
            raise ValueError(
                "base conv tail and input spans must fill the recovery window"
            )
        if self.base_tail_length:
            if self.base_conv_slot is None or self.base_conv_generation is None:
                raise ValueError("base-window recovery requires a base conv handle")
            if self.base_conv_slot < 1 or self.base_conv_generation < 1:
                raise ValueError("base conv handle must be positive")


@dataclass(frozen=True)
class ReplaySSMVirtualStateDescriptor:
    """Immutable physical description of one reusable logical prefix state."""

    checkpoint: ReplaySSMCheckpointRef
    factor_spans: tuple[ReplaySSMFactorSpan, ...]
    conv_recovery: ReplaySSMConvRecoveryDescriptor
    pending_len: int
    logical_seq_len: int
    layout_version: int = 1

    def __post_init__(self) -> None:
        factor_length = sum(span.length for span in self.factor_spans)
        if factor_length != self.pending_len:
            raise ValueError(
                f"factor spans cover {factor_length} tokens, got pending_len="
                f"{self.pending_len}"
            )
        if self.pending_len < 0:
            raise ValueError("virtual state pending length must be non-negative")
        if self.logical_seq_len < self.pending_len:
            raise ValueError("logical sequence length is shorter than factor debt")
        if self.layout_version < 1:
            raise ValueError("virtual state layout version must be positive")


@dataclass(frozen=True)
class ReplaySSMLogicalStateHandle:
    """Stable generation-checked ID for a virtual state table row."""

    object_id: int
    generation: int


@dataclass(frozen=True)
class ReplaySSMVirtualStateRecord:
    """One immutable read-only row in a virtual-state table snapshot."""

    handle: ReplaySSMLogicalStateHandle
    descriptor: ReplaySSMVirtualStateDescriptor
    cache_refs: int
    reader_refs: int


@dataclass(frozen=True)
class ReplaySSMVirtualStateTelemetry:
    """Compact physical accounting for token-wise logical descriptors."""

    logical_states: int
    cache_refs: int
    reader_refs: int
    factor_span_refs: int
    shared_factor_span_refs: int
    unique_factor_pages: int
    logical_factor_tokens: int
    used_factor_slots: int
    physical_factor_slots: int
    factor_page_utilization: float
    partial_span_refs: int
    multi_span_states: int
    endpoint_snapshot_states: int
    base_window_states: int


@dataclass(frozen=True)
class ReplaySSMVirtualStateDeviceRows:
    """Fixed-width physical rows suitable for a future graph-resident table."""

    checkpoint_slots: torch.Tensor
    factor_page_ids: torch.Tensor
    factor_offsets: torch.Tensor
    factor_lengths: torch.Tensor
    factor_counts: torch.Tensor
    conv_kinds: torch.Tensor
    conv_snapshot_slots: torch.Tensor
    conv_base_slots: torch.Tensor
    conv_base_tail_lengths: torch.Tensor
    pending_lengths: torch.Tensor
    logical_seq_lengths: torch.Tensor


@dataclass(frozen=True)
class ReplaySSMVirtualStateSplit:
    """Descriptor-only split result; the child keeps its original endpoint."""

    prefix: ReplaySSMVirtualStateDescriptor
    child: ReplaySSMVirtualStateDescriptor
    factor_payload_copy_bytes: int = 0


class ReplaySSMVirtualStateTable:
    """Map stable logical IDs to generation-checked physical descriptors.

    The table owns descriptor metadata and its cache/reader references. Payload
    refs remain owned by their checkpoint, factor, and conv pools; integration
    code must acquire those components before publishing or reading a row. Stage
    6 will unify those component refs under one memory-policy object.
    """

    def __init__(self, *, capacity: int, max_factor_spans: int) -> None:
        if capacity < 1:
            raise ValueError("virtual state capacity must be at least one")
        if max_factor_spans < 1:
            raise ValueError("max factor spans must be at least one")
        self.capacity = capacity
        self.max_factor_spans = max_factor_spans
        self._generation = [0] * (capacity + 1)
        self.clear()

    def publish(
        self, descriptor: ReplaySSMVirtualStateDescriptor
    ) -> ReplaySSMLogicalStateHandle | None:
        if len(descriptor.factor_spans) > self.max_factor_spans:
            raise ValueError(
                f"virtual state requires {len(descriptor.factor_spans)} factor "
                f"spans, table supports {self.max_factor_spans}"
            )
        if not self._free_objects:
            return None
        object_id = self._free_objects.pop()
        self._generation[object_id] += 1
        handle = ReplaySSMLogicalStateHandle(
            object_id=object_id, generation=self._generation[object_id]
        )
        self._physical_table[object_id] = descriptor
        self._cache_refs[object_id] = 1
        self._reader_refs[object_id] = 0
        return handle

    def acquire(self, handle: ReplaySSMLogicalStateHandle) -> None:
        self._validate(handle)
        self._reader_refs[handle.object_id] += 1

    def release_reader(self, handle: ReplaySSMLogicalStateHandle) -> None:
        self._validate(handle, allow_orphan=True)
        object_id = handle.object_id
        if self._reader_refs[object_id] == 0:
            raise ValueError(f"virtual state {object_id} reader released twice")
        self._reader_refs[object_id] -= 1
        self._maybe_reclaim(object_id)

    def release_cache(self, handle: ReplaySSMLogicalStateHandle) -> None:
        self._validate(handle, allow_orphan=True)
        object_id = handle.object_id
        if self._cache_refs[object_id] == 0:
            raise ValueError(f"virtual state {object_id} cache ref released twice")
        self._cache_refs[object_id] -= 1
        self._maybe_reclaim(object_id)

    def resolve(
        self, handle: ReplaySSMLogicalStateHandle, *, allow_orphan: bool = False
    ) -> ReplaySSMVirtualStateDescriptor:
        self._validate(handle, allow_orphan=allow_orphan)
        descriptor = self._physical_table[handle.object_id]
        assert descriptor is not None
        return descriptor

    def ref_counts(self, handle: ReplaySSMLogicalStateHandle) -> tuple[int, int]:
        self._validate(handle, allow_orphan=True)
        object_id = handle.object_id
        return self._cache_refs[object_id], self._reader_refs[object_id]

    def is_live(self, handle: ReplaySSMLogicalStateHandle) -> bool:
        try:
            self._validate(handle, allow_orphan=True)
        except ValueError:
            return False
        return True

    def available_size(self) -> int:
        return len(self._free_objects)

    def snapshot(self) -> tuple[ReplaySSMVirtualStateRecord, ...]:
        """Return immutable records for every live descriptor row."""
        records = []
        for object_id in range(1, self.capacity + 1):
            descriptor = self._physical_table[object_id]
            if descriptor is None:
                continue
            records.append(
                ReplaySSMVirtualStateRecord(
                    handle=ReplaySSMLogicalStateHandle(
                        object_id=object_id,
                        generation=self._generation[object_id],
                    ),
                    descriptor=descriptor,
                    cache_refs=self._cache_refs[object_id],
                    reader_refs=self._reader_refs[object_id],
                )
            )
        return tuple(records)

    def describe_many(
        self,
        handles: list[ReplaySSMLogicalStateHandle],
        *,
        device: torch.device | str,
    ) -> ReplaySSMVirtualStateDeviceRows:
        descriptors = [self.resolve(handle, allow_orphan=True) for handle in handles]
        batch_size = len(descriptors)
        pages = torch.zeros(
            (batch_size, self.max_factor_spans), dtype=torch.int32, device=device
        )
        offsets = torch.zeros_like(pages)
        lengths = torch.zeros_like(pages)
        for row, descriptor in enumerate(descriptors):
            for column, span in enumerate(descriptor.factor_spans):
                pages[row, column] = span.page_id
                offsets[row, column] = span.offset
                lengths[row, column] = span.length

        def int_tensor(values: list[int], *, dtype: torch.dtype = torch.int32):
            return torch.tensor(values, dtype=dtype, device=device)

        return ReplaySSMVirtualStateDeviceRows(
            checkpoint_slots=int_tensor(
                [descriptor.checkpoint.slot_id for descriptor in descriptors]
            ),
            factor_page_ids=pages,
            factor_offsets=offsets,
            factor_lengths=lengths,
            factor_counts=int_tensor(
                [len(descriptor.factor_spans) for descriptor in descriptors]
            ),
            conv_kinds=int_tensor(
                [int(descriptor.conv_recovery.kind) for descriptor in descriptors]
            ),
            conv_snapshot_slots=int_tensor(
                [
                    descriptor.conv_recovery.snapshot_slot or 0
                    for descriptor in descriptors
                ]
            ),
            conv_base_slots=int_tensor(
                [
                    descriptor.conv_recovery.base_conv_slot or 0
                    for descriptor in descriptors
                ]
            ),
            conv_base_tail_lengths=int_tensor(
                [
                    descriptor.conv_recovery.base_tail_length
                    for descriptor in descriptors
                ]
            ),
            pending_lengths=int_tensor(
                [descriptor.pending_len for descriptor in descriptors]
            ),
            logical_seq_lengths=int_tensor(
                [descriptor.logical_seq_len for descriptor in descriptors],
                dtype=torch.int64,
            ),
        )

    def clear(self) -> None:
        for object_id in range(1, self.capacity + 1):
            self._generation[object_id] += 1
        self._free_objects = list(range(1, self.capacity + 1))
        self._physical_table: list[ReplaySSMVirtualStateDescriptor | None] = [None] * (
            self.capacity + 1
        )
        self._cache_refs = [0] * (self.capacity + 1)
        self._reader_refs = [0] * (self.capacity + 1)

    def _validate(
        self, handle: ReplaySSMLogicalStateHandle, *, allow_orphan: bool = False
    ) -> None:
        object_id = handle.object_id
        if not 1 <= object_id <= self.capacity:
            raise ValueError(f"virtual state object {object_id} is out of range")
        if self._generation[object_id] != handle.generation:
            raise ValueError(f"stale virtual state handle for object {object_id}")
        if self._physical_table[object_id] is None:
            raise ValueError(f"virtual state object {object_id} is not live")
        if not allow_orphan and self._cache_refs[object_id] == 0:
            raise ValueError(f"virtual state object {object_id} has no cache owner")

    def _maybe_reclaim(self, object_id: int) -> None:
        if self._cache_refs[object_id] or self._reader_refs[object_id]:
            return
        self._physical_table[object_id] = None
        self._free_objects.append(object_id)


class ReplaySSMVirtualStateStore:
    """Own cache/reader payload refs for cache-published virtual states.

    Stage 2 publishes only descriptor-split states backed by a checkpoint,
    immutable factor pages, and page-aligned base-window conv recovery. Exact
    endpoint snapshots continue to use ``ReplaySSMRecoveryBundle`` directly.
    """

    def __init__(
        self,
        *,
        capacity: int,
        max_factor_spans: int,
        bundle_pool,
        factor_allocator,
    ) -> None:
        self.table = ReplaySSMVirtualStateTable(
            capacity=capacity, max_factor_spans=max_factor_spans
        )
        self.bundle_pool = bundle_pool
        self.factor_allocator = factor_allocator

    @staticmethod
    def _unique_page_refs(
        descriptor: ReplaySSMVirtualStateDescriptor,
    ) -> tuple[ReplaySSMFactorSpan, ...]:
        unique = {}
        for span in descriptor.factor_spans:
            key = (span.page_id, span.generation)
            unique.setdefault(key, span)
        recovery = descriptor.conv_recovery
        if recovery.base_conv_slot is not None:
            key = (recovery.base_conv_slot, recovery.base_conv_generation)
            unique.setdefault(
                key,
                ReplaySSMFactorSpan(
                    page_id=recovery.base_conv_slot,
                    generation=recovery.base_conv_generation,
                    offset=0,
                    length=1,
                ),
            )
        return tuple(unique.values())

    def publish(
        self,
        descriptor: ReplaySSMVirtualStateDescriptor,
        *,
        adopted_spans: tuple[ReplaySSMFactorSpan, ...] = (),
    ) -> ReplaySSMLogicalStateHandle | None:
        """Publish a descriptor, optionally adopting existing cache ownership.

        An adopted page already carries the cache ref created when a request
        freezes its mutable tail. Successful publication transfers that ref to
        this store instead of incrementing it. Failure leaves ownership with the
        caller.
        """
        if descriptor.conv_recovery.kind != ReplaySSMConvRecoveryKind.BASE_WINDOW:
            raise ValueError(
                "cache-owned virtual state requires base-window conv recovery"
            )
        if self.table.available_size() == 0:
            return None
        self.bundle_pool.checkpoint_ref_count(descriptor.checkpoint)
        spans = self._unique_page_refs(descriptor)
        span_keys = {(span.page_id, span.generation) for span in spans}
        adopted_keys = {(span.page_id, span.generation) for span in adopted_spans}
        if len(adopted_keys) != len(adopted_spans):
            raise ValueError("adopted factor pages must be unique")
        if not adopted_keys.issubset(span_keys):
            raise ValueError("adopted factor page is absent from the descriptor")
        for span in spans:
            if not self.factor_allocator.is_live(span):
                raise ValueError("virtual state references a stale factor page")
            if (
                span.page_id,
                span.generation,
            ) in adopted_keys and self.factor_allocator.ref_counts(span)[0] == 0:
                raise ValueError("adopted factor page has no cache owner")

        self.bundle_pool.acquire_checkpoint(descriptor.checkpoint)
        acquired_spans = []
        try:
            for span in spans:
                if (span.page_id, span.generation) in adopted_keys:
                    continue
                self.factor_allocator.add_cache_ref(span)
                acquired_spans.append(span)
            handle = self.table.publish(descriptor)
            assert handle is not None
            return handle
        except Exception:
            for span in reversed(acquired_spans):
                self.factor_allocator.release_cache(span)
            self.bundle_pool.release_checkpoint(descriptor.checkpoint)
            raise

    def acquire(self, handle: ReplaySSMLogicalStateHandle) -> None:
        descriptor = self.table.resolve(handle)
        spans = self._unique_page_refs(descriptor)
        self.table.acquire(handle)
        checkpoint_acquired = False
        acquired_spans = []
        try:
            self.bundle_pool.acquire_checkpoint(descriptor.checkpoint)
            checkpoint_acquired = True
            for span in spans:
                self.factor_allocator.acquire(span)
                acquired_spans.append(span)
        except Exception:
            for span in reversed(acquired_spans):
                self.factor_allocator.release_reader(span)
            if checkpoint_acquired:
                self.bundle_pool.release_checkpoint(descriptor.checkpoint)
            self.table.release_reader(handle)
            raise

    def release_reader(self, handle: ReplaySSMLogicalStateHandle) -> None:
        descriptor = self.table.resolve(handle, allow_orphan=True)
        for span in self._unique_page_refs(descriptor):
            self.factor_allocator.release_reader(span)
        self.bundle_pool.release_checkpoint(descriptor.checkpoint)
        self.table.release_reader(handle)

    def release_cache(self, handle: ReplaySSMLogicalStateHandle) -> None:
        descriptor = self.table.resolve(handle, allow_orphan=True)
        for span in self._unique_page_refs(descriptor):
            self.factor_allocator.release_cache(span)
        self.bundle_pool.release_checkpoint(descriptor.checkpoint)
        self.table.release_cache(handle)

    def resolve(
        self, handle: ReplaySSMLogicalStateHandle, *, allow_orphan: bool = False
    ) -> ReplaySSMVirtualStateDescriptor:
        return self.table.resolve(handle, allow_orphan=allow_orphan)

    def clear(self) -> None:
        """Invalidate metadata during a coordinated reset of all payload pools."""
        self.table.clear()

    def physical_telemetry(
        self, *, factor_page_tokens: int
    ) -> ReplaySSMVirtualStateTelemetry:
        if factor_page_tokens < 1:
            raise ValueError("Factor page token capacity must be positive")
        records = self.table.snapshot()
        page_intervals: dict[tuple[int, int], list[tuple[int, int]]] = {}
        factor_span_refs = 0
        logical_factor_tokens = 0
        partial_span_refs = 0
        multi_span_states = 0
        endpoint_snapshot_states = 0
        for record in records:
            descriptor = record.descriptor
            spans = descriptor.factor_spans
            factor_span_refs += len(spans)
            logical_factor_tokens += sum(span.length for span in spans)
            multi_span_states += len(spans) > 1
            endpoint_snapshot_states += (
                descriptor.conv_recovery.kind
                == ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT
            )
            for span in spans:
                if span.offset < 0 or span.length < 1:
                    raise ValueError("virtual state contains an invalid Factor span")
                if span.offset + span.length > factor_page_tokens:
                    raise ValueError("virtual state Factor span exceeds its page")
                partial_span_refs += (
                    span.offset != 0 or span.length != factor_page_tokens
                )
                page_intervals.setdefault((span.page_id, span.generation), []).append(
                    (span.offset, span.offset + span.length)
                )

        used_factor_slots = 0
        for intervals in page_intervals.values():
            merged_end = -1
            for start, end in sorted(intervals):
                if start > merged_end:
                    used_factor_slots += end - start
                    merged_end = end
                elif end > merged_end:
                    used_factor_slots += end - merged_end
                    merged_end = end
        unique_pages = len(page_intervals)
        physical_slots = unique_pages * factor_page_tokens
        return ReplaySSMVirtualStateTelemetry(
            logical_states=len(records),
            cache_refs=sum(record.cache_refs for record in records),
            reader_refs=sum(record.reader_refs for record in records),
            factor_span_refs=factor_span_refs,
            shared_factor_span_refs=factor_span_refs - unique_pages,
            unique_factor_pages=unique_pages,
            logical_factor_tokens=logical_factor_tokens,
            used_factor_slots=used_factor_slots,
            physical_factor_slots=physical_slots,
            factor_page_utilization=(
                0.0 if not physical_slots else used_factor_slots / physical_slots
            ),
            partial_span_refs=partial_span_refs,
            multi_span_states=multi_span_states,
            endpoint_snapshot_states=endpoint_snapshot_states,
            base_window_states=len(records) - endpoint_snapshot_states,
        )


def slice_replayssm_factor_spans(
    spans: tuple[ReplaySSMFactorSpan, ...], *, start: int, length: int
) -> tuple[ReplaySSMFactorSpan, ...]:
    """Return a zero-copy logical slice over an immutable factor span chain."""
    total_length = sum(span.length for span in spans)
    if start < 0 or length < 0 or start + length > total_length:
        raise ValueError(
            f"factor slice [{start}, {start + length}) exceeds chain length "
            f"{total_length}"
        )
    if length == 0:
        return ()

    result = []
    remaining_start = start
    remaining_length = length
    for span in spans:
        if remaining_start >= span.length:
            remaining_start -= span.length
            continue
        take = min(span.length - remaining_start, remaining_length)
        result.append(
            ReplaySSMFactorSpan(
                page_id=span.page_id,
                generation=span.generation,
                offset=span.offset + remaining_start,
                length=take,
            )
        )
        remaining_length -= take
        remaining_start = 0
        if remaining_length == 0:
            break
    if remaining_length:
        raise AssertionError("factor chain slicing did not consume the request")
    return tuple(result)


def extend_replayssm_virtual_state(
    descriptor: ReplaySSMVirtualStateDescriptor,
    *,
    tail_span: ReplaySSMFactorSpan,
) -> ReplaySSMVirtualStateDescriptor:
    """Append one immutable factor tail and describe the exact new endpoint."""
    if tail_span.length < 1:
        raise ValueError("virtual-state extension requires a non-empty factor tail")
    factor_spans = descriptor.factor_spans + (tail_span,)
    pending_len = descriptor.pending_len + tail_span.length
    window_length = descriptor.conv_recovery.window_length
    input_length = min(pending_len, window_length)
    input_spans = slice_replayssm_factor_spans(
        factor_spans, start=pending_len - input_length, length=input_length
    )
    base_tail_length = window_length - input_length
    first_span = factor_spans[0]
    return ReplaySSMVirtualStateDescriptor(
        checkpoint=descriptor.checkpoint,
        factor_spans=factor_spans,
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.BASE_WINDOW,
            window_length=window_length,
            base_conv_slot=(first_span.page_id if base_tail_length else None),
            base_conv_generation=(first_span.generation if base_tail_length else None),
            base_tail_length=base_tail_length,
            input_spans=input_spans,
        ),
        pending_len=pending_len,
        logical_seq_len=descriptor.logical_seq_len + tail_span.length,
        layout_version=descriptor.layout_version,
    )


def virtual_state_from_recovery_bundle(
    bundle: ReplaySSMRecoveryBundle, *, conv_window_length: int
) -> ReplaySSMVirtualStateDescriptor:
    """Lift the exact-endpoint physical bundle into a logical descriptor."""
    logical_seq_len = bundle.logical_seq_len or (
        bundle.checkpoint_seq_len + bundle.factor_span.length
    )
    return ReplaySSMVirtualStateDescriptor(
        checkpoint=bundle.checkpoint,
        factor_spans=(bundle.factor_span,),
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT,
            window_length=conv_window_length,
            snapshot_slot=bundle.endpoint_id,
            snapshot_generation=bundle.generation,
        ),
        pending_len=bundle.factor_span.length,
        logical_seq_len=logical_seq_len,
    )


def split_replayssm_virtual_state(
    descriptor: ReplaySSMVirtualStateDescriptor, *, prefix_pending_len: int
) -> ReplaySSMVirtualStateSplit:
    """Split or normalize a logical endpoint without copying physical payload."""
    if not 0 <= prefix_pending_len <= descriptor.pending_len:
        raise ValueError(
            "virtual-state split must end within the pending factor chain"
        )

    prefix_spans = slice_replayssm_factor_spans(
        descriptor.factor_spans, start=0, length=prefix_pending_len
    )
    window_length = descriptor.conv_recovery.window_length
    input_length = min(prefix_pending_len, window_length)
    input_spans = slice_replayssm_factor_spans(
        descriptor.factor_spans,
        start=prefix_pending_len - input_length,
        length=input_length,
    )
    base_tail_length = window_length - input_length
    if descriptor.factor_spans:
        base_conv_slot = descriptor.factor_spans[0].page_id
        base_conv_generation = descriptor.factor_spans[0].generation
    else:
        base_conv_slot = descriptor.conv_recovery.base_conv_slot
        base_conv_generation = descriptor.conv_recovery.base_conv_generation
        if base_tail_length and base_conv_slot is None:
            raise ValueError("checkpoint-only split requires a base conv page")
    conv_recovery = ReplaySSMConvRecoveryDescriptor(
        kind=ReplaySSMConvRecoveryKind.BASE_WINDOW,
        window_length=window_length,
        base_conv_slot=(base_conv_slot if base_tail_length else None),
        base_conv_generation=(base_conv_generation if base_tail_length else None),
        base_tail_length=base_tail_length,
        input_spans=input_spans,
    )
    prefix = ReplaySSMVirtualStateDescriptor(
        checkpoint=descriptor.checkpoint,
        factor_spans=prefix_spans,
        conv_recovery=conv_recovery,
        pending_len=prefix_pending_len,
        logical_seq_len=(
            descriptor.logical_seq_len - descriptor.pending_len + prefix_pending_len
        ),
        layout_version=descriptor.layout_version,
    )
    return ReplaySSMVirtualStateSplit(prefix=prefix, child=descriptor)


def reconstruct_replayssm_conv_window(
    *,
    base_conv: torch.Tensor,
    raw_inputs: torch.Tensor,
    split_offset: int,
) -> torch.Tensor:
    """Recover the exact causal-conv window after ``split_offset`` inputs.

    Both tensors use the conv window as their last axis. ``base_conv`` contains
    the full window at checkpoint ``c`` and ``raw_inputs`` contains inputs after
    ``c``. The operation is a bounded gather/copy, not model recomputation.
    """
    if base_conv.ndim < 1 or raw_inputs.ndim != base_conv.ndim:
        raise ValueError("base conv and raw inputs must have matching ranks")
    if base_conv.shape[:-1] != raw_inputs.shape[:-1]:
        raise ValueError("base conv and raw inputs must have matching prefixes")
    window_length = base_conv.shape[-1]
    if window_length < 1:
        raise ValueError("base conv window cannot be empty")
    if not 0 <= split_offset <= raw_inputs.shape[-1]:
        raise ValueError("conv split offset is outside the raw input span")
    if split_offset >= window_length:
        return raw_inputs[..., split_offset - window_length : split_offset].clone()
    return torch.cat(
        (base_conv[..., split_offset:], raw_inputs[..., :split_offset]), dim=-1
    )
