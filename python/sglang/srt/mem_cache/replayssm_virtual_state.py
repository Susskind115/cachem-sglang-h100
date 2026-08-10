"""Logical descriptors for factor-backed ReplaySSM prefix states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan
from sglang.srt.mem_cache.replayssm_recovery_bundle import ReplaySSMCheckpointRef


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
        if not self.factor_spans:
            raise ValueError("a virtual state requires at least one factor span")
        factor_length = sum(span.length for span in self.factor_spans)
        if factor_length != self.pending_len:
            raise ValueError(
                f"factor spans cover {factor_length} tokens, got pending_len="
                f"{self.pending_len}"
            )
        if self.pending_len < 1:
            raise ValueError("virtual state pending length must be positive")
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
