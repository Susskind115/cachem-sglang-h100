"""HBM State and FactorBlock replicas for ReplaySSM prefix reconstruction."""

from __future__ import annotations

import hashlib
import os
import time
from array import array
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Self

import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMDesiredLayoutStore,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMPrefixStateBinding,
    ReplaySSMRadixBindingOwner,
    ReplaySSMRadixRetirementResult,
    ReplaySSMRealizationManager,
    ReplaySSMRealizationRequest,
    ReplaySSMRealizationResult,
    ReplaySSMReplicaCatalog,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaRecord,
    ReplaySSMReplicaSnapshot,
    ReplaySSMReplicaSpec,
    ReplaySSMReplicaTier,
    ReplaySSMReplicaUpdate,
    ReplaySSMRestoreCosts,
    ReplaySSMRestoreIndex,
    ReplaySSMRestoreMode,
    ReplaySSMRestoreProgram,
    ReplaySSMRestoreProgramCompiler,
    ReplaySSMRestoreStep,
)


@dataclass(frozen=True)
class ReplaySSMStateReplicaRef:
    slot_id: int
    generation: int


class ReplaySSMStateReplicaPool:
    """Immutable complete recurrent States, including temporal and conv tensors."""

    def __init__(
        self,
        *,
        capacity: int,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        shared_store=None,
    ) -> None:
        if capacity < 0:
            raise ValueError("State replica capacity must be non-negative")
        if active_temporal.ndim < 3:
            raise ValueError("active temporal State must include layer and slot axes")
        if not active_conv:
            raise ValueError("complete State requires at least one conv tensor")
        self.capacity = capacity
        self.active_temporal = active_temporal
        self.active_conv = active_conv
        self.shared_store = shared_store
        self.transfer_graph = None
        if shared_store is None:
            self.temporal = torch.empty(
                (active_temporal.shape[0], capacity) + tuple(active_temporal.shape[2:]),
                dtype=active_temporal.dtype,
                device=active_temporal.device,
            )
            self.conv = [
                torch.empty(
                    (tensor.shape[0], capacity) + tuple(tensor.shape[2:]),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                for tensor in active_conv
            ]
        else:
            if shared_store.state_capacity != capacity:
                raise ValueError("shared State capacity does not match the typed pool")
            self.temporal = shared_store.state_temporal
            self.conv = shared_store.state_conv
            if self.temporal.dtype != active_temporal.dtype:
                raise ValueError("shared State temporal dtype mismatch")
            if [tensor.dtype for tensor in self.conv] != [
                tensor.dtype for tensor in active_conv
            ]:
                raise ValueError("shared State conv dtype mismatch")
        self._generation = [0] * (capacity + 1)
        self.clear()

    def capture(self, active_slot: int) -> ReplaySSMStateReplicaRef | None:
        """Capture one canonical active State and create one cache owner."""
        return self.capture_from(
            temporal=self.active_temporal,
            conv=self.active_conv,
            source_slot=active_slot,
        )

    def capture_from(
        self,
        *,
        temporal: torch.Tensor,
        conv: list[torch.Tensor],
        source_slot: int,
    ) -> ReplaySSMStateReplicaRef | None:
        """Copy a complete State from another tier into this immutable pool."""
        if len(conv) != len(self.conv):
            raise ValueError("State source has the wrong conv tensor count")
        reserved = self.reserve()
        if reserved is None:
            return None
        try:
            self.copy_into_reserved(
                reserved, temporal=temporal, conv=conv, source_slot=source_slot
            )
            return self.publish_reserved(reserved)
        except Exception:
            self.discard_reserved(reserved)
            raise

    def copy_into_reserved(self, ref, *, temporal, conv, source_slot):
        """Fill a caller-owned reservation without allocating or publishing it."""
        self._validate(ref, allow_orphan=True)
        if self.ref_counts(ref) != (0, 0):
            raise ValueError("State copy requires an unpublished reservation")
        if len(conv) != len(self.conv):
            raise ValueError("State source has the wrong conv tensor count")
        storage_index = self.storage_index(ref)
        if self.transfer_graph is not None:
            if len(self.conv) != 1:
                raise ValueError("State transfer graph requires one conv component")
            self.transfer_graph.copy(temporal[:, source_slot], conv[0][:, source_slot],
                                     self.temporal, self.conv[0], [storage_index])
            return
        if getattr(self.shared_store, "layout", None) == "buddy_slab":
            from sglang.srt.mem_cache.replayssm_paged_tensor import copy_component_layers

            copy_component_layers(temporal, self.temporal, source_slot, storage_index)
            for destination, source in zip(self.conv, conv):
                copy_component_layers(source, destination, source_slot, storage_index)
            return
        self.temporal[:, storage_index].copy_(temporal[:, source_slot], non_blocking=True)
        for destination, source in zip(self.conv, conv):
            destination[:, storage_index].copy_(source[:, source_slot], non_blocking=True)

    def reserve(self) -> ReplaySSMStateReplicaRef | None:
        """Reserve an unpublished slot for a transactional transfer."""
        if not self._free_slots:
            return None
        slot = None
        if self.shared_store is None:
            slot = self._free_slots.pop()
        else:
            reserve_available = getattr(self.shared_store, "reserve_available_state", None)
            if reserve_available is not None:
                slot = reserve_available(self._free_slots)
            else:
                for candidate in sorted(self._free_slots, reverse=True):
                    if self.shared_store.reserve_state(candidate):
                        slot = candidate
                        break
            if slot is None:
                return None
            self._free_slots.remove(slot)
        self._generation[slot] += 1
        self._cache_refs[slot] = 0
        self._reader_refs[slot] = 0
        return ReplaySSMStateReplicaRef(slot, self._generation[slot])

    def publish_reserved(
        self, ref: ReplaySSMStateReplicaRef
    ) -> ReplaySSMStateReplicaRef:
        self._validate(ref, allow_orphan=True)
        if self._cache_refs[ref.slot_id] or self._reader_refs[ref.slot_id]:
            raise ValueError("reserved State slot already has owners")
        self._cache_refs[ref.slot_id] = 1
        return ref

    def discard_reserved(self, ref: ReplaySSMStateReplicaRef) -> None:
        self._validate(ref, allow_orphan=True)
        if self._cache_refs[ref.slot_id] or self._reader_refs[ref.slot_id]:
            raise ValueError("owned State slot cannot be discarded as reserved")
        if self.shared_store is not None:
            self.shared_store.release_state(ref.slot_id)
        self._free_slots.append(ref.slot_id)

    def restore(self, ref: ReplaySSMStateReplicaRef, *, active_slot: int) -> None:
        self._validate(ref, allow_orphan=True)
        storage_index = self.storage_index(ref)
        if self.transfer_graph is not None:
            if len(self.conv) != 1:
                raise ValueError("State transfer graph requires one conv component")
            self.transfer_graph.copy(self.temporal[:, storage_index], self.conv[0][:, storage_index],
                                     self.active_temporal, self.active_conv[0], [active_slot])
            return
        if getattr(self.shared_store, "layout", None) == "buddy_slab":
            from sglang.srt.mem_cache.replayssm_paged_tensor import (
                copy_component_layers,
            )

            copy_component_layers(
                self.temporal, self.active_temporal, storage_index, active_slot
            )
            for destination, source in zip(self.active_conv, self.conv):
                copy_component_layers(source, destination, storage_index, active_slot)
            return
        self.active_temporal[:, active_slot].copy_(
            self.temporal[:, storage_index], non_blocking=True
        )
        for destination, source in zip(self.active_conv, self.conv):
            destination[:, active_slot].copy_(
                source[:, storage_index], non_blocking=True
            )

    def restore_many(
        self, refs: Iterable[ReplaySSMStateReplicaRef], *, active_slots: Iterable[int]
    ) -> None:
        refs = tuple(refs)
        active_slots = tuple(int(slot) for slot in active_slots)
        if len(refs) != len(active_slots) or not refs:
            raise ValueError("batched State restore requires equal non-empty inputs")
        if len(set(active_slots)) != len(active_slots):
            raise ValueError("batched State restore destinations must be unique")
        for ref in refs:
            self._validate(ref, allow_orphan=True)
        if getattr(self.shared_store, "layout", None) == "buddy_slab":
            for ref, active_slot in zip(refs, active_slots):
                self.restore(ref, active_slot=active_slot)
            return
        device = self.active_temporal.device
        sources = torch.tensor(
            [self.storage_index(ref) for ref in refs],
            dtype=torch.long,
            device=device,
        )
        destinations = torch.tensor(active_slots, dtype=torch.long, device=device)
        self.active_temporal.index_copy_(
            1, destinations, self.temporal.index_select(1, sources)
        )
        for destination, source in zip(self.active_conv, self.conv):
            destination.index_copy_(1, destinations, source.index_select(1, sources))

    def acquire(self, ref: ReplaySSMStateReplicaRef) -> None:
        self._validate(ref)
        self._reader_refs[ref.slot_id] += 1

    def release_reader(self, ref: ReplaySSMStateReplicaRef) -> None:
        self._validate(ref, allow_orphan=True)
        slot = ref.slot_id
        if self._reader_refs[slot] == 0:
            raise ValueError("State replica reader released twice")
        self._reader_refs[slot] -= 1
        self._maybe_reclaim(slot)

    def add_cache_ref(self, ref: ReplaySSMStateReplicaRef) -> None:
        self._validate(ref)
        self._cache_refs[ref.slot_id] += 1

    def release_cache(self, ref: ReplaySSMStateReplicaRef) -> None:
        self._validate(ref, allow_orphan=True)
        slot = ref.slot_id
        if self._cache_refs[slot] == 0:
            raise ValueError("State replica cache ref released twice")
        self._cache_refs[slot] -= 1
        self._maybe_reclaim(slot)

    def is_live(self, ref: ReplaySSMStateReplicaRef) -> bool:
        try:
            self._validate(ref, allow_orphan=True)
        except ValueError:
            return False
        return True

    def ref_counts(self, ref: ReplaySSMStateReplicaRef) -> tuple[int, int]:
        self._validate(ref, allow_orphan=True)
        return self._cache_refs[ref.slot_id], self._reader_refs[ref.slot_id]

    def available_size(self) -> int:
        return len(self._free_slots)

    def discard_orphan_reserved(self) -> int:
        """Discard synchronous reserved slots with no transactional owner.

        The caller must ensure no concurrent State transfer is in flight. This
        repairs a host path that cleared request seed-tracking metadata before
        its originally reserved publication completed.
        """
        discarded = 0
        free_set = set(self._free_slots)
        for slot in range(1, self.capacity + 1):
            if (
                slot not in free_set
                and self._cache_refs[slot] == 0
                and self._reader_refs[slot] == 0
            ):
                if self.shared_store is not None:
                    self.shared_store.release_state(slot)
                self._free_slots.append(slot)
                free_set.add(slot)
                discarded += 1
        return discarded

    def storage_bytes(self) -> int:
        return self.temporal.numel() * self.temporal.element_size() + sum(
            tensor.numel() * tensor.element_size() for tensor in self.conv
        )

    def storage_index(self, ref: ReplaySSMStateReplicaRef) -> int:
        if not 1 <= ref.slot_id <= self.capacity:
            raise ValueError("State replica slot is out of range")
        return ref.slot_id - 1

    def clear(self) -> None:
        if self.shared_store is not None:
            self.shared_store.clear_state()
        for slot in range(1, self.capacity + 1):
            self._generation[slot] += 1
        self._free_slots = list(range(1, self.capacity + 1))
        self._cache_refs = [0] * (self.capacity + 1)
        self._reader_refs = [0] * (self.capacity + 1)

    def _validate(
        self, ref: ReplaySSMStateReplicaRef, *, allow_orphan: bool = False
    ) -> None:
        slot = ref.slot_id
        if not 1 <= slot <= self.capacity:
            raise ValueError("State replica slot is out of range")
        if self._generation[slot] != ref.generation or slot in self._free_slots:
            raise ValueError("stale State replica reference")
        if not allow_orphan and self._cache_refs[slot] == 0:
            raise ValueError("State replica has no cache owner")

    def _maybe_reclaim(self, slot: int) -> None:
        if self._cache_refs[slot] == 0 and self._reader_refs[slot] == 0:
            if self.shared_store is not None:
                self.shared_store.release_state(slot)
            self._free_slots.append(slot)


@dataclass(frozen=True)
class ReplaySSMFactorBlockRef:
    """One logical FactorBlock backed by one or more immutable HBM pages."""

    spans: tuple[ReplaySSMFactorSpan, ...]
    # A non-None origin tags BF16-native D/K with cumulative chunk-local gates.
    canonical_origin: ReplaySSMLogicalNodeId | None = None

    def __post_init__(self) -> None:
        if not self.spans or any(span.length < 1 for span in self.spans):
            raise ValueError("FactorBlock requires non-empty immutable spans")
        if self.canonical_origin is not None and (
            self.canonical_origin.token_length % 64
            or len(self.spans) != 1
            or self.spans[0].length != 16
            or self.spans[0].offset != 0
        ):
            raise ValueError(
                "canonical Factors require one 16-token span and an aligned origin"
            )

    @property
    def token_length(self) -> int:
        return sum(span.length for span in self.spans)


def canonical_factor_groups(source, records):
    """Validate tagged cumulative-gate runs before any GPU restore can consume them."""
    records = tuple(records)
    tagged = [
        getattr(record.payload, "canonical_origin", None) is not None
        for record in records
    ]
    if not any(tagged):
        return tuple((record,) for record in records)
    if not all(tagged) or source.token_length % 64 or len(records) % 4:
        return None
    groups = []
    cursor = source
    for index in range(0, len(records), 4):
        group = records[index : index + 4]
        origin = cursor
        for record in group:
            edge = record.logical_id
            if (
                record.handle.tier != ReplaySSMReplicaTier.HBM
                or record.handle.kind != ReplaySSMReplicaKind.FACTOR
                or not isinstance(record.payload, ReplaySSMFactorBlockRef)
                or record.payload.canonical_origin != origin
                or edge.parent != cursor
                or edge.token_length != 16
            ):
                return None
            cursor = edge.child
        if cursor.token_length != origin.token_length + 64:
            return None
        groups.append(group)
    return tuple(groups)


@dataclass(frozen=True)
class ReplaySSMPrefixRuntimeTelemetry:
    state_captures: int
    endpoint_state_captures: int
    factor_block_offers: int
    factor_tokens_offered: int
    factor_page_view_offers: int
    factor_page_view_misses: int
    reconciles: int
    incomplete_reconciles: int
    restore_compiles: int
    direct_state_restore_compiles: int
    restore_index_builds: int
    restore_index_hits: int
    restore_executes: int
    state_loads: int
    state_load_batches: int
    factor_blocks_folded: int
    factor_tokens_folded: int
    canonical_factor_groups_folded: int
    selected_recovery_requests: int
    selected_recovery_factor_tokens: int
    selected_recovery_recompute_tokens: int
    selected_recovery_last_source_tokens: int
    selected_recovery_last_restored_tokens: int
    selected_recovery_graph_replays: int
    selected_recovery_eager_forwards: int
    selected_recovery_last_graph_bucket: int
    selected_recovery_workspace_peak_tokens: int
    recompute_blocks: int
    recompute_tokens: int
    mixed_extend_forwards: int
    mixed_extend_replay_tokens: int
    direct_factor_initial_forwards: int
    direct_factor_initial_tokens: int
    async_factor_initial_forwards: int
    async_factor_initial_tokens: int
    factor_native_scan_forwards: int
    factor_native_scan_tokens: int
    replicas_hbm: int
    replicas_dram: int
    state_replicas_hbm: int
    state_replicas_dram: int
    factor_replicas_hbm: int
    factor_replicas_dram: int
    factor_spans_hbm: int
    unique_factor_pages_hbm: int
    factor_tokens_hbm: int
    dram_factor_pipeline_sessions: int
    dram_factor_pipeline_blocks: int
    dram_factor_pipeline_fallbacks: int


@dataclass(frozen=True)
class ReplaySSMRestoreMeasurement:
    predicted_ms: float
    actual_ms: float
    state_loads: int
    factor_blocks: int
    factor_tokens: int
    recompute_blocks: int
    recompute_tokens: int
    state_hbm_loads: int
    state_dram_loads: int
    factor_hbm_blocks: int
    factor_dram_blocks: int


@dataclass(frozen=True)
class _ReplaySSMBatchedStateLoadResult:
    state_loads: int
    factor_blocks: int = 0
    factor_tokens: int = 0
    recompute_blocks: int = 0
    recompute_tokens: int = 0


@dataclass
class _PendingRestoreMeasurement:
    predicted_ms: float
    start_event: object | None
    end_event: object | None
    wall_start: float
    state_hbm_loads: int
    state_dram_loads: int
    factor_hbm_blocks: int
    factor_dram_blocks: int
    wall_end: float | None = None
    result: object | None = None


class ReplaySSMFactorBlockStore:
    """Ownership operations for immutable FactorBlocks without payload copies."""

    def __init__(self, factor_allocator) -> None:
        self.factor_allocator = factor_allocator

    def publish(
        self,
        spans: Iterable[ReplaySSMFactorSpan],
        *,
        adopt_cache_refs: bool = False,
        canonical_origin: ReplaySSMLogicalNodeId | None = None,
    ) -> ReplaySSMFactorBlockRef:
        ref = ReplaySSMFactorBlockRef(tuple(spans), canonical_origin=canonical_origin)
        pages = self._unique_pages(ref)
        for span in pages:
            if not self.factor_allocator.is_live(span):
                raise ValueError("FactorBlock contains a stale page")
            if adopt_cache_refs:
                cache_refs, _ = self.factor_allocator.ref_counts(span)
                if cache_refs == 0:
                    raise ValueError("adopted FactorBlock page has no cache owner")
        if not adopt_cache_refs:
            acquired = []
            try:
                for span in pages:
                    self.factor_allocator.add_cache_ref(span)
                    acquired.append(span)
            except Exception:
                for span in acquired:
                    self.factor_allocator.release_cache(span)
                raise
        return ref

    def acquire(self, ref: ReplaySSMFactorBlockRef) -> None:
        acquired = []
        try:
            for span in self._unique_pages(ref):
                self.factor_allocator.acquire(span)
                acquired.append(span)
        except Exception:
            for span in acquired:
                self.factor_allocator.release_reader(span)
            raise

    def release_reader(self, ref: ReplaySSMFactorBlockRef) -> None:
        for span in self._unique_pages(ref):
            self.factor_allocator.release_reader(span)

    def release_cache(self, ref: ReplaySSMFactorBlockRef) -> None:
        for span in self._unique_pages(ref):
            self.factor_allocator.release_cache(span)

    def is_live(self, ref: ReplaySSMFactorBlockRef) -> bool:
        return all(
            self.factor_allocator.is_live(span) for span in self._unique_pages(ref)
        )

    @staticmethod
    def _unique_pages(
        ref: ReplaySSMFactorBlockRef,
    ) -> tuple[ReplaySSMFactorSpan, ...]:
        result = []
        seen = set()
        for span in ref.spans:
            key = span.page_id, span.generation
            if key not in seen:
                seen.add(key)
                result.append(span)
        return tuple(result)


class ReplaySSMHBMRealizationAdapter:
    """Transfer offered HBM payload ownership into the replica catalog."""

    def __init__(
        self,
        *,
        state_pool: ReplaySSMStateReplicaPool,
        factor_store: ReplaySSMFactorBlockStore,
    ) -> None:
        self.state_pool = state_pool
        self.factor_store = factor_store
        self._offers: dict[tuple, ReplaySSMReplicaSpec] = {}

    def offer_state(
        self,
        *,
        node: ReplaySSMLogicalNodeId,
        compatibility: ReplaySSMCompatibilityKey,
        payload: ReplaySSMStateReplicaRef,
    ) -> None:
        if not self.state_pool.is_live(payload):
            raise ValueError("offered State replica is stale")
        self._offer(
            ReplaySSMReplicaSpec(
                kind=ReplaySSMReplicaKind.STATE,
                logical_id=node,
                tier=ReplaySSMReplicaTier.HBM,
                compatibility=compatibility,
                payload=payload,
            )
        )

    def offer_factor(
        self,
        *,
        edge: ReplaySSMLogicalEdgeId,
        compatibility: ReplaySSMCompatibilityKey,
        payload: ReplaySSMFactorBlockRef,
    ) -> None:
        if payload.token_length != edge.token_length:
            raise ValueError("FactorBlock length does not match its logical edge")
        if not self.factor_store.is_live(payload):
            raise ValueError("offered FactorBlock is stale")
        self._offer(
            ReplaySSMReplicaSpec(
                kind=ReplaySSMReplicaKind.FACTOR,
                logical_id=edge,
                tier=ReplaySSMReplicaTier.HBM,
                compatibility=compatibility,
                payload=payload,
            )
        )

    def prepare(
        self,
        request: ReplaySSMRealizationRequest,
        snapshot: ReplaySSMReplicaSnapshot,
    ) -> ReplaySSMReplicaSpec | None:
        del snapshot
        if request.tier != ReplaySSMReplicaTier.HBM:
            return None
        return self._offers.pop(self._request_key(request), None)

    def peek(
        self,
        *,
        kind: ReplaySSMReplicaKind,
        logical_id,
        compatibility: ReplaySSMCompatibilityKey,
    ) -> ReplaySSMReplicaSpec | None:
        return self._offers.get(
            (kind, logical_id, ReplaySSMReplicaTier.HBM, compatibility)
        )

    def validate(self, spec: ReplaySSMReplicaSpec) -> bool:
        if spec.kind == ReplaySSMReplicaKind.STATE:
            return isinstance(
                spec.payload, ReplaySSMStateReplicaRef
            ) and self.state_pool.is_live(spec.payload)
        return isinstance(
            spec.payload, ReplaySSMFactorBlockRef
        ) and self.factor_store.is_live(spec.payload)

    def release(self, spec: ReplaySSMReplicaSpec) -> None:
        self._release_payload(spec.kind, spec.payload)

    def release_record(self, record: ReplaySSMReplicaRecord) -> None:
        if record.handle.tier != ReplaySSMReplicaTier.HBM:
            raise ValueError("HBM Adapter cannot release a non-HBM replica")
        self._release_payload(record.handle.kind, record.payload)

    def discard_offers(self) -> None:
        offers = tuple(self._offers.values())
        self._offers.clear()
        for spec in offers:
            self.release(spec)

    def _offer(self, spec: ReplaySSMReplicaSpec) -> None:
        key = self._spec_key(spec)
        previous = self._offers.get(key)
        if previous is not None:
            self.release(previous)
        self._offers[key] = spec

    @staticmethod
    def _spec_key(spec: ReplaySSMReplicaSpec) -> tuple:
        return spec.kind, spec.logical_id, spec.tier, spec.compatibility

    @staticmethod
    def _request_key(request: ReplaySSMRealizationRequest) -> tuple:
        return (
            request.kind,
            request.logical_id,
            request.tier,
            request.compatibility,
        )

    def _release_payload(self, kind, payload) -> None:
        if kind == ReplaySSMReplicaKind.STATE:
            if not isinstance(payload, ReplaySSMStateReplicaRef):
                raise TypeError("State replica payload has the wrong type")
            self.state_pool.release_cache(payload)
            return
        if not isinstance(payload, ReplaySSMFactorBlockRef):
            raise TypeError("Factor replica payload has the wrong type")
        self.factor_store.release_cache(payload)


class ReplaySSMPrefixRestoreExecution:
    """One compiled restore program with every referenced replica pinned."""

    def __init__(self, *, program: ReplaySSMRestoreProgram, lease) -> None:
        self.program = program
        self.lease = lease

    @property
    def records(self) -> tuple[ReplaySSMReplicaRecord, ...]:
        return self.lease.records

    def release(self) -> None:
        self.lease.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()


class ReplaySSMPrefixRuntime:
    """Own scheduler-independent prefix replicas and compile safe restore work."""

    def __init__(
        self,
        *,
        prefix_block_size: int,
        state_stride: int | None = None,
        state_capacity: int,
        factor_allocator,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        factor_d: torch.Tensor | None = None,
        factor_k: torch.Tensor | None = None,
        factor_g: torch.Tensor | None = None,
        conv_inputs: torch.Tensor | None = None,
        shared_store=None,
        dram_state_capacity: int = 0,
        dram_factor_capacity: int = 0,
        enable_dram_factor_pipeline: bool = True,
        physical_budget=None,
        dram_physical_budget=None,
    ) -> None:
        self.block = ReplaySSMPrefixBlockConfig(
            prefix_block_size, state_stride=state_stride
        )
        self.canonical_factor_groups = False
        self.physical_budget = physical_budget
        self.dram_physical_budget = dram_physical_budget
        self._state_pool = ReplaySSMStateReplicaPool(
            capacity=state_capacity,
            active_temporal=active_temporal,
            active_conv=active_conv,
            shared_store=shared_store,
        )
        self._factor_store = ReplaySSMFactorBlockStore(factor_allocator)
        self._hbm_adapter = ReplaySSMHBMRealizationAdapter(
            state_pool=self._state_pool,
            factor_store=self._factor_store,
        )
        self._dram_state_pool = None
        self._dram_factor_pool = None
        realization_adapter = self._hbm_adapter
        if dram_state_capacity or dram_factor_capacity:
            if dram_state_capacity < 1 or dram_factor_capacity < 1:
                raise ValueError(
                    "DRAM State and Factor capacities must both be positive"
                )
            if any(
                tensor is None for tensor in (factor_d, factor_k, factor_g, conv_inputs)
            ):
                raise ValueError("DRAM Factor replicas require factor tensor pools")
            from sglang.srt.mem_cache.replayssm_prefix_dram import (
                ReplaySSMDRAMFactorPool,
                ReplaySSMDRAMStatePool,
                ReplaySSMTieredRealizationAdapter,
            )

            self._dram_state_pool = ReplaySSMDRAMStatePool(
                capacity=dram_state_capacity, hbm_pool=self._state_pool
            )
            self._dram_factor_pool = ReplaySSMDRAMFactorPool(
                capacity=dram_factor_capacity,
                block_size=prefix_block_size,
                factor_store=self._factor_store,
                factor_d=factor_d,
                factor_k=factor_k,
                factor_g=factor_g,
                conv_inputs=conv_inputs,
                enable_pipeline=enable_dram_factor_pipeline,
            )
            realization_adapter = ReplaySSMTieredRealizationAdapter(
                hbm=self._hbm_adapter,
                dram_states=self._dram_state_pool,
                dram_factors=self._dram_factor_pool,
            )
        catalog_capacity = (
            state_capacity
            + factor_allocator.size
            # Each physical Factor page can expose one descriptor for every
            # token-wise prefix view; descriptors are metadata-only.
            + factor_allocator.size * prefix_block_size
            + dram_state_capacity
            + dram_factor_capacity
        )
        self._catalog = ReplaySSMReplicaCatalog(
            capacity=catalog_capacity,
            release_payload=realization_adapter.release_record,
        )
        self._realization = ReplaySSMRealizationManager(
            catalog=self._catalog,
            adapter=realization_adapter,
        )
        self._executor = None
        self.online_planner = None
        self._radix_binding_owner: ReplaySSMRadixBindingOwner | None = None
        self._state_binding_is_endpoint: dict[ReplaySSMPrefixStateBinding, bool] = {}
        self._next_plan_epoch = 1
        self._access_clock = 0
        self._last_access: dict[object, int] = {}
        self._restore_index_epoch = -1
        self._restore_indexes: dict[tuple, ReplaySSMRestoreIndex] = {}
        self._binding_path_epoch = -1
        self._binding_paths: dict[tuple, object] = {}
        self._pending_restore_measurements: list[_PendingRestoreMeasurement] = []
        self._telemetry = {
            "state_captures": 0,
            "endpoint_state_captures": 0,
            "factor_block_offers": 0,
            "factor_tokens_offered": 0,
            "factor_page_view_offers": 0,
            "factor_page_view_misses": 0,
            "reconciles": 0,
            "incomplete_reconciles": 0,
            "restore_compiles": 0,
            "direct_state_restore_compiles": 0,
            "restore_index_builds": 0,
            "restore_index_hits": 0,
            "restore_executes": 0,
            "state_loads": 0,
            "state_load_batches": 0,
            "factor_blocks_folded": 0,
            "factor_tokens_folded": 0,
            "canonical_factor_groups_folded": 0,
            "selected_recovery_requests": 0,
            "selected_recovery_factor_tokens": 0,
            "selected_recovery_recompute_tokens": 0,
            "selected_recovery_last_source_tokens": 0,
            "selected_recovery_last_restored_tokens": 0,
            "selected_recovery_graph_replays": 0,
            "selected_recovery_eager_forwards": 0,
            "selected_recovery_last_graph_bucket": 0,
            "selected_recovery_workspace_peak_tokens": 0,
            "recompute_blocks": 0,
            "recompute_tokens": 0,
            "mixed_extend_forwards": 0,
            "mixed_extend_replay_tokens": 0,
            "direct_factor_initial_forwards": 0,
            "direct_factor_initial_tokens": 0,
            "async_factor_initial_forwards": 0,
            "async_factor_initial_tokens": 0,
            "factor_native_scan_forwards": 0,
            "factor_native_scan_tokens": 0,
        }
        if all(
            tensor is not None for tensor in (factor_d, factor_k, factor_g, conv_inputs)
        ):
            from sglang.srt.mem_cache.replayssm_prefix_executor import (
                ReplaySSMMixedRestoreExecutor,
            )

            self._executor = ReplaySSMMixedRestoreExecutor(
                state_pool=self._state_pool,
                active_conv=active_conv,
                factor_d=factor_d,
                factor_k=factor_k,
                factor_g=factor_g,
                conv_inputs=conv_inputs,
                factor_store=self._factor_store,
                dram_state_pool=self._dram_state_pool,
                dram_factor_pool=self._dram_factor_pool,
            )
            if os.environ.get("SGLANG_REPLAYSSM_WARM_FACTOR_RUN") == "1":
                self._executor.warmup_factor_run()

    @property
    def state_capacity(self) -> int:
        return self._state_pool.capacity

    @property
    def catalog_capacity(self) -> int:
        return self._catalog.capacity

    @property
    def state_replica_bytes(self) -> int:
        return self._state_pool.active_temporal[:, 0].numel() * (
            self._state_pool.active_temporal.element_size()
        ) + sum(
            tensor[:, 0].numel() * tensor.element_size()
            for tensor in self._state_pool.active_conv
        )

    @property
    def factor_page_bytes(self) -> int:
        tensors = (
            getattr(self._executor, "factor_d", None),
            getattr(self._executor, "factor_k", None),
            getattr(self._executor, "factor_g", None),
            getattr(self._executor, "conv_inputs", None),
        )
        payload_bytes = sum(
            (tensor.numel() // tensor.shape[1]) * tensor.element_size()
            for tensor in tensors
            if tensor is not None
        )
        budget = self.physical_budget
        if budget is not None and budget.persistent_factor_pages:
            reserved_bytes = getattr(
                budget,
                "persistent_factor_reserved_bytes",
                None,
            )
            if reserved_bytes is not None:
                return reserved_bytes // budget.persistent_factor_pages
            # Older test doubles and lightweight callers provide only the page
            # count; derive the reserved-byte estimate from resident payloads.
            return payload_bytes
        return payload_bytes

    @property
    def factor_page_capacity(self) -> int:
        return self._factor_store.factor_allocator.size

    @property
    def persistent_factor_page_capacity(self) -> int:
        return (
            self.factor_page_capacity
            if self.physical_budget is None
            else self.physical_budget.persistent_factor_pages
        )

    @property
    def factor_block_bytes(self) -> int:
        if self._executor is None:
            return 0
        page_tokens = self._executor.factor_d.shape[-2]
        return self.factor_page_bytes * (self.block.factor_block_size // page_tokens)

    @property
    def planner_state_bytes(self) -> int:
        shared_store = self._state_pool.shared_store
        return (
            self.state_replica_bytes
            if shared_store is None
            else shared_store.state_frame_bytes
        )

    @property
    def planner_factor_block_bytes(self) -> int:
        shared_store = self._state_pool.shared_store
        return (
            self.factor_block_bytes
            if shared_store is None
            else shared_store.factor_frame_bytes
            * (self.block.factor_block_size // self._executor.factor_d.shape[-2])
        )

    @property
    def planner_memory_model(self):
        return getattr(self._state_pool.shared_store, "memory_model", None)

    @property
    def planner_hbm_capacity_bytes(self) -> int:
        shared_store = self._state_pool.shared_store
        if shared_store is not None:
            return shared_store.usage_counts()["persistent_budget_bytes"]
        return self.state_capacity * self.state_replica_bytes + (
            self.persistent_factor_page_capacity * self.factor_page_bytes
        )

    def shared_layout_fits(self, layouts) -> bool:
        """Account for retained addresses and unique physical owners at admission."""
        store = self._state_pool.shared_store
        if store is None:
            return True
        layouts = {
            (layout.namespace, layout.compatibility): layout for layout in layouts
        }
        needed_states = {
            (layout.namespace, layout.compatibility, node)
            for layout in layouts.values()
            for node, tiers in layout.state_replicas.items()
            if ReplaySSMReplicaTier.HBM in tiers
        }
        needed_factors = {
            (layout.namespace, layout.compatibility, edge)
            for layout in layouts.values()
            for edge, tiers in layout.factor_replicas.items()
            if ReplaySSMReplicaTier.HBM in tiers
        }
        retired_owners = {}
        for record in self.snapshot().records:
            if record.handle.tier != ReplaySSMReplicaTier.HBM:
                continue
            is_state = record.handle.kind == ReplaySSMReplicaKind.STATE
            logical = record.logical_id
            namespace = logical.namespace if is_state else logical.parent.namespace
            key = (namespace, record.compatibility, logical)
            needed = needed_states if is_state else needed_factors
            if key in needed:
                needed.discard(key)
                continue
            if (namespace, record.compatibility) not in layouts:
                continue
            if self._catalog.reader_count(record.handle):
                continue
            if is_state:
                label = ("state", record.payload.slot_id)
                entry = (record.payload, self._state_pool)
                retired_owners.setdefault(label, []).append(entry)
            else:
                for span in record.payload.spans:
                    label = ("factor", span.page_id)
                    entry = (span, self._factor_store.factor_allocator)
                    retired_owners.setdefault(label, []).append(entry)
        released = []
        for label, owners in retired_owners.items():
            ref, pool = owners[0]
            cache_refs, reader_refs = pool.ref_counts(ref)
            if cache_refs == len(owners) and reader_refs == 0:
                released.append(label)
        page_tokens = (
            self.block.factor_block_size
            if self._executor is None
            else self._executor.factor_d.shape[-2]
        )
        counted_keys = set()
        pages = 0
        for layout in layouts.values():
            for group in layout.factor_page_groups:
                keys = {
                    (layout.namespace, layout.compatibility, edge)
                    for edge in group
                    if (layout.namespace, layout.compatibility, edge) in needed_factors
                }
                if not keys:
                    continue
                counted_keys.update(keys)
                longest = max(edge.token_length for _ns, _compat, edge in keys)
                pages += (longest + page_tokens - 1) // page_tokens
        for key in needed_factors - counted_keys:
            edge = key[2]
            pages += (edge.token_length + page_tokens - 1) // page_tokens
        return store.can_fit(
            states=len(needed_states), factors=pages, released=released
        )

    @property
    def hbm_capacity_bytes(self) -> int:
        if self._state_pool.shared_store is not None:
            return self._state_pool.shared_store.backing.numel()
        return (
            self.state_capacity * self.state_replica_bytes
            + self._factor_store.factor_allocator.size * self.factor_page_bytes
        )

    @property
    def dram_capacity_bytes(self) -> int:
        return (
            self.dram_state_capacity * self.state_replica_bytes
            + self.dram_factor_capacity * self.factor_block_bytes
        )

    @property
    def desired_store(self) -> ReplaySSMDesiredLayoutStore:
        return self._realization.desired_store

    def attach_online_planner(self, planner) -> None:
        if self.online_planner is not None and self.online_planner is not planner:
            raise RuntimeError("ReplaySSM online planner is already attached")
        self.online_planner = planner

    def attach_radix_binding_owner(self, owner: ReplaySSMRadixBindingOwner) -> None:
        if (
            self._radix_binding_owner is not None
            and self._radix_binding_owner is not owner
        ):
            raise RuntimeError("ReplaySSM Radix binding owner is already attached")
        self._radix_binding_owner = owner

    def retire_radix_state_bindings(self, bindings) -> ReplaySSMRadixRetirementResult:
        bindings = tuple(dict.fromkeys(bindings))
        if not bindings:
            return ReplaySSMRadixRetirementResult()
        owner = self._radix_binding_owner
        if owner is None:
            return ReplaySSMRadixRetirementResult(blocked=bindings, supported=False)
        result = owner.detach_planner_state_bindings(bindings)
        if not result.complete:
            return result
        accounted = set(result.retired) | set(result.missing)
        if accounted != set(bindings):
            raise RuntimeError(
                "Radix retirement result did not account for every binding"
            )
        retired_nodes = {(binding.node, binding.compatibility) for binding in bindings}
        handles = tuple(
            record.handle
            for record in self._catalog.snapshot().records
            if record.handle.kind == ReplaySSMReplicaKind.STATE
            and (record.logical_id, record.compatibility) in retired_nodes
        )
        if handles:
            self._catalog.apply(
                ReplaySSMReplicaUpdate(retires=handles),
                expected_epoch=self._catalog.epoch,
            )
        for binding in bindings:
            self._state_binding_is_endpoint.pop(binding, None)
        return result

    def filter_planner_retirable_state_bindings(self, bindings, *, allow_regular=False):
        if (
            allow_regular
            and getattr(
                getattr(self.online_planner, "config", None),
                "milp_recovery_mode",
                "legacy",
            )
            == "selected"
        ):
            return tuple(bindings)
        return tuple(
            binding
            for binding in bindings
            if self._state_binding_is_endpoint.get(binding, False)
        )

    def allocate_plan_epoch(self) -> int:
        epoch = self._next_plan_epoch
        self._next_plan_epoch += 1
        return epoch

    @property
    def dram_state_capacity(self) -> int:
        return 0 if self._dram_state_pool is None else self._dram_state_pool.capacity

    @property
    def dram_factor_capacity(self) -> int:
        return 0 if self._dram_factor_pool is None else self._dram_factor_pool.capacity

    def attach_hicache(self, controller) -> bool:
        """Route prefix tier migration through an attached HiCache controller."""
        adapter = self._realization.adapter
        attach = getattr(adapter, "attach_hicache", None)
        if attach is None:
            return False
        attach(controller)
        return True

    def unavoidable_replay_capture_source(self, *, binding, token_ids, boundary):
        """Copy a checkpoint during an already-required replay, without discarding Factors."""
        if binding is None or not 0 < boundary <= binding.node.token_length:
            return None
        if self.has_state_binding(binding):
            return None
        candidate = self.ready_latency_candidate(binding, token_ids[:binding.node.token_length])
        if candidate is None or candidate.factor_edges:
            return None
        source = max((len(prefix) for prefix in candidate.state_prefixes), default=0)
        if not 0 < source < boundary or source % 64 or boundary % 64:
            return None
        return source

    def aligned_forward_capture_source(self, *, binding, token_ids, boundary):
        """Find a READY aligned ancestor for a strictly future State capture."""
        if binding is None or boundary <= binding.node.token_length:
            return None
        matches = []
        for record in self._catalog.snapshot().records:
            node = record.logical_id
            if (
                record.handle.kind == ReplaySSMReplicaKind.STATE
                and record.handle.tier == ReplaySSMReplicaTier.HBM
                and record.compatibility == binding.compatibility
                and node.namespace == binding.node.namespace
                and node.token_length <= binding.node.token_length
                and self.block.is_state_candidate(node)
                and node.prefix_hash
                == hashlib.sha256(
                    array("q", token_ids[: node.token_length]).tobytes()
                ).hexdigest()
            ):
                matches.append(node.token_length)
        return max(matches, default=None)

    def capture_state(
        self,
        *,
        node: ReplaySSMLogicalNodeId,
        compatibility: ReplaySSMCompatibilityKey,
        active_slot: int,
    ) -> ReplaySSMStateReplicaRef | None:
        if not self.block.is_state_candidate(node):
            raise ValueError("regular State capture must be State candidate aligned")
        payload = self._state_pool.capture(active_slot)
        if payload is not None:
            self._hbm_adapter.offer_state(
                node=node, compatibility=compatibility, payload=payload
            )
            self._state_binding_is_endpoint[
                ReplaySSMPrefixStateBinding(node, compatibility)
            ] = False
            self._telemetry["state_captures"] += 1
        return payload

    def capture_endpoint_state(
        self,
        *,
        node: ReplaySSMLogicalNodeId,
        compatibility: ReplaySSMCompatibilityKey,
        active_slot: int,
    ) -> ReplaySSMStateReplicaRef | None:
        payload = self._state_pool.capture(active_slot)
        if payload is not None:
            self._hbm_adapter.offer_state(
                node=node, compatibility=compatibility, payload=payload
            )
            binding = ReplaySSMPrefixStateBinding(node, compatibility)
            self._state_binding_is_endpoint.setdefault(binding, True)
            self._telemetry["endpoint_state_captures"] += 1
        return payload

    def capture_desired_state(
        self,
        *,
        layout: ReplaySSMDesiredLayout,
        node: ReplaySSMLogicalNodeId,
        active_slot: int,
    ) -> ReplaySSMStateReplicaRef | None:
        """Retain a useful scratch State only when its desired source is absent."""
        if layout.block != self.block:
            raise ValueError("desired layout uses a different prefix block size")
        if node not in layout.state_replicas:
            return None
        has_source = any(
            record.handle.kind == ReplaySSMReplicaKind.STATE
            and record.logical_id == node
            and record.compatibility == layout.compatibility
            for record in self._catalog.snapshot().records
        )
        if has_source:
            return None
        if node in layout.endpoint_states:
            payload = self.capture_endpoint_state(
                node=node,
                compatibility=layout.compatibility,
                active_slot=active_slot,
            )
        else:
            payload = self.capture_state(
                node=node,
                compatibility=layout.compatibility,
                active_slot=active_slot,
            )
        if payload is not None:
            return payload

        prepare_swap = getattr(self.online_planner, "prepare_state_swap", None)
        if prepare_swap is None:
            return None
        prepared = prepare_swap(layout=layout, node=node)
        if prepared is None:
            return self._capture_after_seed_pressure(layout, node, active_slot)
        revised_layout, victim = prepared
        victim_records = tuple(
            record
            for record in self._catalog.snapshot().records
            if record.handle.kind == ReplaySSMReplicaKind.STATE
            and record.logical_id == victim.node
            and record.compatibility == victim.compatibility
        )
        if not victim_records or any(
            self._catalog.reader_count(record.handle) for record in victim_records
        ):
            return None
        retirement = self.retire_radix_state_bindings((victim,))
        if not retirement.complete:
            return None
        self.reconcile(revised_layout)
        if node in revised_layout.endpoint_states:
            payload = self.capture_endpoint_state(
                node=node,
                compatibility=revised_layout.compatibility,
                active_slot=active_slot,
            )
        else:
            payload = self.capture_state(
                node=node,
                compatibility=revised_layout.compatibility,
                active_slot=active_slot,
            )
        if payload is None:
            raise RuntimeError("capture-gated State retirement did not free one slot")
        commit_swap = getattr(self.online_planner, "commit_state_swap", None)
        if commit_swap is not None:
            commit_swap(layout=revised_layout, victim=victim)
        return payload

    def _capture_after_seed_pressure(self, layout, node, active_slot):
        if os.environ.get("SGLANG_REPLAYSSM_SEED_PRESSURE_RECLAIM") != "1":
            return None
        planner = self.online_planner
        candidates = getattr(planner, "seed_pressure_candidates", None)
        if candidates is None:
            return None
        for old_layout, binding in candidates(layout.namespace):
            records = tuple(record for record in self.snapshot().records
                if record.handle.kind == ReplaySSMReplicaKind.STATE
                and record.handle.tier == ReplaySSMReplicaTier.HBM
                and record.logical_id == binding.node and record.compatibility == binding.compatibility)
            if len(records) != 1 or self._catalog.reader_count(records[0].handle):
                continue
            if self._state_pool.ref_counts(records[0].payload) != (1, 0):
                continue
            retirement = self.retire_radix_state_bindings((binding,))
            if not retirement.complete:
                continue
            states = dict(old_layout.state_replicas)
            states.pop(binding.node)
            revised = replace(old_layout, epoch=self.allocate_plan_epoch(), state_replicas=states,
                endpoint_states=frozenset(old_layout.endpoint_states - {binding.node}))
            self.reconcile(revised)
            planner.on_seed_pressure_retired(binding)
            capture = self.capture_endpoint_state if node in layout.endpoint_states else self.capture_state
            payload = capture(node=node, compatibility=layout.compatibility, active_slot=active_slot)
            if payload is None:
                raise RuntimeError("Unshared seed retirement did not free a State frame")
            return payload
        return None

    def capture_seed_state(
        self,
        *,
        token_ids,
        token_length: int,
        extra_key,
        active_slot: int,
        endpoint: bool = True,
    ) -> ReplaySSMPrefixStateBinding | None:
        """Capture the first exact endpoint under a local probationary SeedPlan."""
        planner = self.online_planner
        regular_tokens = token_length - token_length % self.block.factor_block_size
        if planner is None or regular_tokens < self.block.factor_block_size:
            return None
        tokens = tuple(int(token) for token in token_ids[:token_length])
        chain = planner.resolve_chain(tokens, regular_tokens, extra_key)
        prefix_hash = hashlib.sha256(array("q", tokens).tobytes()).hexdigest()
        node = ReplaySSMLogicalNodeId(chain.namespace, prefix_hash, token_length)
        binding = ReplaySSMPrefixStateBinding(node, planner.compatibility)
        layout = self.desired_store.get(chain.namespace, planner.compatibility)
        planner_desired = layout is not None and node in layout.state_replicas
        if self.has_state_binding(binding):
            if not planner_desired:
                register_seed = getattr(planner, "register_seed_plan", None)
                if register_seed is not None:
                    register_seed(chain=chain, node=node)
            return binding

        prepare_seed = getattr(planner, "prepare_seed_layout", None)
        if prepare_seed is not None:
            layout = prepare_seed(
                chain=chain,
                node=node,
                current=layout,
                endpoint=endpoint,
            )
            if layout is None or node not in layout.state_replicas:
                return None

        elif layout is None:
            layout = ReplaySSMDesiredLayout(
                epoch=self.allocate_plan_epoch(),
                namespace=chain.namespace,
                compatibility=planner.compatibility,
                block=self.block,
                state_replicas={node: frozenset({ReplaySSMReplicaTier.HBM})},
                factor_replicas={},
                endpoint_states=(frozenset({node}) if endpoint else frozenset()),
            )
        elif node not in layout.state_replicas:
            seed_only = (
                not layout.factor_replicas
                and len(layout.state_replicas) == 1
                and layout.endpoint_states == frozenset(layout.state_replicas)
            )
            if not seed_only:
                return None
            layout = ReplaySSMDesiredLayout(
                epoch=self.allocate_plan_epoch(),
                namespace=chain.namespace,
                compatibility=planner.compatibility,
                block=self.block,
                state_replicas={node: frozenset({ReplaySSMReplicaTier.HBM})},
                factor_replicas={},
                endpoint_states=(frozenset({node}) if endpoint else frozenset()),
            )
        self.reconcile(layout)
        self.capture_desired_state(
            layout=layout,
            node=node,
            active_slot=active_slot,
        )
        self.reconcile(layout)
        if not self.has_state_binding(binding):
            return None
        if not planner_desired:
            register_seed = getattr(planner, "register_seed_plan", None)
            if register_seed is not None:
                register_seed(chain=chain, node=node)
        return binding

    def match_desired_state_capture(
        self,
        *,
        token_ids,
        prefix_length: int,
        sequence_length: int,
        extra_key,
    ) -> int | None:
        """Return the deepest missing desired State crossed by this forward."""
        planner = self.online_planner
        if (
            planner is None
            or prefix_length < 0
            or sequence_length > len(token_ids)
            or prefix_length >= sequence_length
        ):
            return None
        regular_tokens = (
            sequence_length - sequence_length % self.block.factor_block_size
        )
        if regular_tokens < self.block.factor_block_size:
            return None
        tokens = tuple(int(token) for token in token_ids[:sequence_length])
        chain = planner.resolve_chain(tokens, regular_tokens, extra_key)
        layout = self.desired_store.get(chain.namespace, planner.compatibility)
        if layout is None:
            return None
        snapshot = self._catalog.snapshot()
        candidates = []
        for node in layout.state_replicas:
            length = node.token_length
            if not prefix_length < length < sequence_length:
                continue
            if any(
                snapshot.find(
                    ReplaySSMReplicaKind.STATE,
                    node,
                    tier,
                    planner.compatibility,
                )
                is not None
                for tier in ReplaySSMReplicaTier
            ):
                continue
            prefix_hash = hashlib.sha256(
                array("q", tokens[:length]).tobytes()
            ).hexdigest()
            if node.prefix_hash == prefix_hash:
                candidates.append(length)
        return max(candidates, default=None)

    def has_state_binding(self, binding: ReplaySSMPrefixStateBinding) -> bool:
        if self.canonical_factor_groups and binding.node.token_length % 64:
            return False
        snapshot = self._catalog.snapshot()
        if any(
            snapshot.find(
                ReplaySSMReplicaKind.STATE,
                binding.node,
                tier,
                binding.compatibility,
            )
            is not None
            for tier in ReplaySSMReplicaTier
        ):
            return True
        return self._get_binding_restore_path(snapshot, binding, None) is not None

    def _get_binding_restore_path(self, snapshot, binding, costs):
        if snapshot.epoch != self._binding_path_epoch:
            self._binding_paths.clear()
            self._binding_path_epoch = snapshot.epoch
        key = binding, costs
        if key not in self._binding_paths:
            path = self._binding_restore_path(snapshot, binding=binding, costs=costs)
            if path is not None:
                _, state_record, factor_records = path
                if (
                    (
                        canonical_factor_groups(state_record.logical_id, factor_records)
                        is None
                    )
                    or self.canonical_factor_groups
                    and any(
                        record.payload.canonical_origin is None
                        for record in factor_records
                    )
                ):
                    path = None
            self._binding_paths[key] = path
        return self._binding_paths[key]

    @staticmethod
    def _binding_restore_path(snapshot, *, binding, costs):
        records = tuple(
            record
            for record in snapshot.records
            if record.compatibility == binding.compatibility
        )
        memo = {}
        visiting = set()

        def state_cost(record):
            if costs is not None:
                return costs.state(record.handle.tier)
            return 0.0 if record.handle.tier == ReplaySSMReplicaTier.HBM else 1.0

        def factor_cost(record):
            if costs is not None:
                return costs.factor(record.handle.tier)
            return 0.0 if record.handle.tier == ReplaySSMReplicaTier.HBM else 1.0

        def resolve(node):
            if node in memo:
                return memo[node]
            if node in visiting:
                return None
            visiting.add(node)
            candidates = []
            for record in records:
                if (
                    record.handle.kind == ReplaySSMReplicaKind.STATE
                    and record.logical_id == node
                ):
                    candidates.append((state_cost(record), record, ()))
            for record in records:
                edge = record.logical_id
                if (
                    record.handle.kind != ReplaySSMReplicaKind.FACTOR
                    or edge.child != node
                ):
                    continue
                parent = resolve(edge.parent)
                if parent is None:
                    continue
                parent_cost, state_record, factor_records = parent
                candidates.append(
                    (
                        parent_cost + factor_cost(record),
                        state_record,
                        factor_records + (record,),
                    )
                )
            visiting.remove(node)
            result = min(
                candidates,
                key=lambda item: (
                    item[0],
                    len(item[2]),
                    tuple(record.handle.tier.value for record in item[2]),
                ),
                default=None,
            )
            memo[node] = result
            return result

        return resolve(binding.node)

    def match_desired_factor_capture(
        self,
        *,
        binding: ReplaySSMPrefixStateBinding,
        token_ids,
        target_length: int,
    ) -> ReplaySSMLogicalEdgeId | None:
        """Match one exact natural-forward span to a pending desired Factor."""
        if binding.compatibility is None or target_length <= binding.node.token_length:
            return None
        layout = self.desired_store.get(binding.node.namespace, binding.compatibility)
        if layout is None or layout.block != self.block:
            return None
        if target_length > len(token_ids):
            return None
        prefix_hash = hashlib.sha256(
            array("q", (int(token) for token in token_ids[:target_length])).tobytes()
        ).hexdigest()
        child = ReplaySSMLogicalNodeId(
            binding.node.namespace, prefix_hash, target_length
        )
        edge = ReplaySSMLogicalEdgeId(binding.node, child)
        if edge not in layout.factor_replicas:
            return None
        if edge.token_length > self.block.factor_block_size:
            return None
        if (
            edge.token_length < self.block.factor_block_size
            and edge not in layout.endpoint_factors
        ):
            return None
        if any(
            record.handle.kind == ReplaySSMReplicaKind.FACTOR
            and record.logical_id == edge
            and record.compatibility == binding.compatibility
            for record in self._catalog.snapshot().records
        ):
            return None
        return edge

    def match_desired_segmented_factor_capture(
        self,
        *,
        binding: ReplaySSMPrefixStateBinding,
        token_ids,
        prefix_length: int,
        sequence_length: int,
    ) -> ReplaySSMLogicalEdgeId | None:
        """Match a pending Factor contained in an extend from a bound State."""
        if (
            binding.compatibility is None
            or prefix_length != binding.node.token_length
            or sequence_length <= prefix_length
            or sequence_length > len(token_ids)
        ):
            return None
        layout = self.desired_store.get(binding.node.namespace, binding.compatibility)
        if layout is None or layout.block != self.block:
            return None
        realized = {
            (record.logical_id, record.compatibility)
            for record in self._catalog.snapshot().records
            if record.handle.kind == ReplaySSMReplicaKind.FACTOR
        }
        candidates = []
        for edge, tiers in layout.factor_replicas.items():
            if (
                not tiers
                or (
                    edge.parent != binding.node
                    and not (
                        self.canonical_factor_groups
                        and binding.node.token_length <= edge.parent.token_length
                        and binding.node.token_length % 64 == 0
                    )
                )
                or edge.child.token_length > sequence_length
                or edge.token_length > self.block.factor_block_size
                or (edge, binding.compatibility) in realized
            ):
                continue
            if self.canonical_factor_groups and edge.token_length != 16:
                continue
            if (
                edge.token_length < self.block.factor_block_size
                and edge not in layout.endpoint_factors
            ):
                continue
            prefix_hash = hashlib.sha256(
                array(
                    "q",
                    (int(token) for token in token_ids[: edge.child.token_length]),
                ).tobytes()
            ).hexdigest()
            if prefix_hash == edge.child.prefix_hash:
                candidates.append(edge)
        # Capture the deepest endpoint in this block so shorter prefix views can
        # reuse the same immutable page instead of forcing a second allocation.
        return max(candidates, key=lambda edge: edge.child.token_length, default=None)

    def prepare_factor_capture(self, req, edge, *, prefix_length, max_pages=1):
        """Attach the capture window and numerical provenance before batch creation."""
        origin = None
        start = 0
        if self.canonical_factor_groups:
            if prefix_length % 64 or edge.token_length != 16:
                raise ValueError(
                    "canonical capture requires an aligned source and Factor16"
                )
            start = edge.parent.token_length - prefix_length
            if start < 0 or start % 16:
                raise ValueError("canonical capture window is outside the forward")
            length = edge.parent.token_length // 64 * 64
            origin = ReplaySSMLogicalNodeId(
                edge.parent.namespace,
                hashlib.sha256(
                    array("q", req.get_fill_ids()[:length]).tobytes()
                ).hexdigest(),
                length,
            )
        req.replayssm_factor_capture_edge = edge
        req.replayssm_factor_capture_length = edge.token_length
        req.replayssm_factor_capture_start = start
        req.replayssm_factor_capture_origin = origin
        req.replayssm_factor_capture_run = None
        shared = self._state_pool.shared_store is not None
        if (max_pages > 1 or shared) and not self.canonical_factor_groups:
            from sglang.srt.mem_cache.replayssm_prefix_capture import plan_capture_run

            binding = req.replayssm_prefix_state_binding
            layout = self.desired_store.get(
                edge.parent.namespace, binding.compatibility
            )
            ready = {
                record.logical_id
                for record in self.snapshot().records
                if record.handle.kind == ReplaySSMReplicaKind.FACTOR
                and record.compatibility == binding.compatibility
            }
            run = plan_capture_run(
                layout,
                edge,
                req.get_fill_ids(),
                ready,
                max_pages,
                allow_single_page=shared,
            )
            if run is not None:
                req.replayssm_factor_capture_run = run
                req.replayssm_factor_capture_length = run.token_length

    def offer_factor_block(
        self,
        *,
        edge: ReplaySSMLogicalEdgeId,
        compatibility: ReplaySSMCompatibilityKey,
        spans: Iterable[ReplaySSMFactorSpan],
        adopt_cache_refs: bool = False,
        endpoint: bool = False,
        canonical_origin: ReplaySSMLogicalNodeId | None = None,
    ) -> ReplaySSMFactorBlockRef:
        spans = tuple(spans)
        shared = self._state_pool.shared_store
        if shared is not None and any(
            not shared.is_persistent_factor_page(span.page_id) for span in spans
        ):
            raise ValueError("prefix Factor must reside in the persistent arena")
        if self.canonical_factor_groups and canonical_origin is None:
            raise ValueError("canonical runtime cannot publish untagged Factors")
        if canonical_origin is not None and (
            canonical_origin.namespace != edge.parent.namespace
            or canonical_origin.token_length != edge.parent.token_length // 64 * 64
            or edge.child.token_length > canonical_origin.token_length + 64
        ):
            raise ValueError("Factor edge is outside its canonical origin chunk")
        if endpoint:
            if not self.block.is_boundary(edge.parent):
                raise ValueError("endpoint Factor must start at a block boundary")
            if edge.token_length >= self.block.block_size:
                raise ValueError("endpoint Factor must be shorter than one block")
        else:
            self.block.validate_factor_block(edge)
        payload = self._factor_store.publish(
            spans, adopt_cache_refs=adopt_cache_refs, canonical_origin=canonical_origin
        )
        try:
            self._hbm_adapter.offer_factor(
                edge=edge, compatibility=compatibility, payload=payload
            )
        except Exception:
            self._factor_store.release_cache(payload)
            raise
        if not self.canonical_factor_groups:
            layout = self.desired_store.get(edge.parent.namespace, compatibility)
            group = next(
                (
                    group
                    for group in (
                        layout.factor_page_groups if layout is not None else ()
                    )
                    if edge in group
                ),
                (),
            )
            if len(group) < 2:
                self._telemetry["factor_page_view_misses"] += 1
            for view_edge in group:
                if view_edge == edge or view_edge.parent != edge.parent:
                    continue
                if view_edge.token_length > payload.token_length:
                    continue
                if self._hbm_adapter.peek(
                    kind=ReplaySSMReplicaKind.FACTOR,
                    logical_id=view_edge,
                    compatibility=compatibility,
                ):
                    continue
                if len(payload.spans) != 1:
                    raise ValueError(
                        "a Factor page view must be backed by exactly one page"
                    )
                view_span = replace(payload.spans[0], length=view_edge.token_length)
                self._telemetry["factor_page_view_offers"] += 1
                self.offer_factor_block(
                    edge=view_edge,
                    compatibility=compatibility,
                    spans=(view_span,),
                    endpoint=view_edge in layout.endpoint_factors,
                )
        self._telemetry["factor_block_offers"] += 1
        self._telemetry["factor_tokens_offered"] += payload.token_length
        return payload

    def reconcile(self, layout: ReplaySSMDesiredLayout) -> ReplaySSMRealizationResult:
        if layout.block != self.block:
            raise ValueError("desired layout uses a different prefix block size")
        latest = self.desired_store.get(layout.namespace, layout.compatibility)
        if latest is not None and latest.epoch > layout.epoch:
            layout = latest
        result = self._realization.reconcile(layout)
        self._telemetry["reconciles"] += 1
        if not result.complete:
            self._telemetry["incomplete_reconciles"] += 1
        if result.complete:
            self._realization.adapter.discard_offers()
        return result

    def snapshot(self) -> ReplaySSMReplicaSnapshot:
        return self._catalog.snapshot()

    def compile_restore(
        self,
        *,
        root: ReplaySSMLogicalNodeId,
        edges: Iterable[ReplaySSMLogicalEdgeId],
        compatibility: ReplaySSMCompatibilityKey,
        costs: ReplaySSMRestoreCosts,
    ) -> ReplaySSMPrefixRestoreExecution:
        edges = tuple(edges)
        snapshot = self._catalog.snapshot()
        if self.canonical_factor_groups:
            snapshot = ReplaySSMReplicaSnapshot(
                epoch=snapshot.epoch,
                records=tuple(
                    record
                    for record in snapshot.records
                    if record.handle.kind == ReplaySSMReplicaKind.STATE
                    and record.logical_id.token_length % 64 == 0
                ),
            )
        if snapshot.epoch != self._restore_index_epoch:
            self._restore_indexes.clear()
            self._restore_index_epoch = snapshot.epoch
        key = root, edges, compatibility, costs
        compiler = ReplaySSMRestoreProgramCompiler(costs)
        index = self._restore_indexes.get(key)
        if index is None:
            index = compiler.build_index(
                snapshot=snapshot,
                root=root,
                edges=edges,
                compatibility=compatibility,
            )
            self._restore_indexes[key] = index
            self._telemetry["restore_index_builds"] += 1
        else:
            self._telemetry["restore_index_hits"] += 1
        program = compiler.compile(
            snapshot=snapshot,
            root=root,
            edges=edges,
            compatibility=compatibility,
            index=index,
        )
        self._telemetry["restore_compiles"] += 1
        lease = self._catalog.acquire_many(program.replica_handles)
        for handle in program.replica_handles:
            self._access_clock += 1
            self._last_access[handle] = self._access_clock
        return ReplaySSMPrefixRestoreExecution(program=program, lease=lease)

    def compile_state_binding_restore(
        self,
        binding: ReplaySSMPrefixStateBinding,
        *,
        costs: ReplaySSMRestoreCosts,
    ) -> ReplaySSMPrefixRestoreExecution | None:
        if self.canonical_factor_groups and binding.node.token_length % 64:
            return None
        snapshot = self._catalog.snapshot()
        path = self._get_binding_restore_path(snapshot, binding, costs)
        if path is None:
            return None
        expected_cost, state_record, factor_records = path
        steps = [
            ReplaySSMRestoreStep(
                mode=ReplaySSMRestoreMode.LOAD_STATE,
                start=state_record.logical_id,
                end=state_record.logical_id,
                tier=state_record.handle.tier,
                replicas=(state_record.handle,),
            )
        ]
        groups = canonical_factor_groups(state_record.logical_id, factor_records)
        if groups is None:
            return None
        steps.extend(
            ReplaySSMRestoreStep(
                mode=ReplaySSMRestoreMode.FOLD_FACTORS,
                start=group[0].logical_id.parent,
                end=group[-1].logical_id.child,
                tier=group[0].handle.tier,
                replicas=tuple(record.handle for record in group),
                edges=tuple(record.logical_id for record in group),
            )
            for group in groups
        )
        handles = tuple(handle for step in steps for handle in step.replicas)
        program = ReplaySSMRestoreProgram(
            catalog_epoch=snapshot.epoch,
            compatibility=binding.compatibility,
            target=binding.node,
            steps=tuple(steps),
            expected_cost=expected_cost,
        )
        lease = self._catalog.acquire_many(handles)
        for handle in handles:
            self._access_clock += 1
            self._last_access[handle] = self._access_clock
        self._telemetry["restore_compiles"] += 1
        if not factor_records:
            self._telemetry["direct_state_restore_compiles"] += 1
        return ReplaySSMPrefixRestoreExecution(program=program, lease=lease)

    def compile_selected_recovery(self, binding, *, option, token_ids, costs):
        """Pin exactly the READY HBM prefix chosen for this request, or decline."""
        if self.canonical_factor_groups:
            return None
        tokens = tuple(token_ids)
        source, stop = option.source_prefix, option.restored_prefix
        if (
            len(tokens) != binding.node.token_length
            or not 0 <= len(source) <= len(stop) <= len(tokens)
            or tokens[: len(source)] != source
            or tokens[: len(stop)] != stop
            or (not source and stop)
        ):
            return None

        def node(prefix):
            digest = (
                hashlib.sha256(array("q", prefix).tobytes()).hexdigest()
                if prefix
                else "root"
            )
            return ReplaySSMLogicalNodeId(binding.node.namespace, digest, len(prefix))

        if node(tokens) != binding.node:
            return None
        snapshot = self._catalog.snapshot()
        start_node, stop_node = node(source), node(stop)
        records = []
        if source:
            state = snapshot.find(
                ReplaySSMReplicaKind.STATE,
                start_node,
                ReplaySSMReplicaTier.HBM,
                binding.compatibility,
            )
            if state is None or not isinstance(state.payload, ReplaySSMStateReplicaRef):
                return None
            records.append(state)
            steps = [
                ReplaySSMRestoreStep(
                    mode=ReplaySSMRestoreMode.LOAD_STATE,
                    start=start_node,
                    end=start_node,
                    tier=ReplaySSMReplicaTier.HBM,
                    replicas=(state.handle,),
                )
            ]
        else:
            steps = [
                ReplaySSMRestoreStep(
                    mode=ReplaySSMRestoreMode.ROOT_STATE,
                    start=start_node,
                    end=start_node,
                )
            ]
        cursor = start_node
        factor_records = []
        factors_by_parent = {}
        for record in snapshot.records:
            if (
                record.handle.kind == ReplaySSMReplicaKind.FACTOR
                and record.handle.tier == ReplaySSMReplicaTier.HBM
                and record.compatibility == binding.compatibility
                and record.logical_id.parent.namespace == binding.node.namespace
            ):
                factors_by_parent.setdefault(record.logical_id.parent, []).append(record)
        while cursor != stop_node:
            candidates = [
                record
                for record in factors_by_parent.get(cursor, ())
                if record.handle.kind == ReplaySSMReplicaKind.FACTOR
                and record.handle.tier == ReplaySSMReplicaTier.HBM
                and record.compatibility == binding.compatibility
                and record.logical_id.parent == cursor
                and cursor.token_length
                < record.logical_id.child.token_length
                <= len(stop)
                and record.logical_id.child
                == node(tokens[: record.logical_id.child.token_length])
                and isinstance(record.payload, ReplaySSMFactorBlockRef)
                and record.payload.canonical_origin is None
            ]
            if not candidates:
                return None
            record = max(
                candidates, key=lambda item: item.logical_id.child.token_length
            )
            edge = record.logical_id
            records.append(record)
            factor_records.append(record)
            cursor = edge.child
        if factor_records:
            # Selected recovery admits one contiguous, compatible HBM run.
            # Keep it in one step so the executor can batch the existing fold.
            steps.append(
                ReplaySSMRestoreStep(
                    mode=ReplaySSMRestoreMode.FOLD_FACTORS,
                    start=start_node,
                    end=stop_node,
                    tier=ReplaySSMReplicaTier.HBM,
                    replicas=tuple(record.handle for record in factor_records),
                    edges=tuple(record.logical_id for record in factor_records),
                )
            )
        program = ReplaySSMRestoreProgram(
            catalog_epoch=snapshot.epoch,
            compatibility=binding.compatibility,
            target=stop_node,
            steps=tuple(steps),
            expected_cost=sum(
                costs.state(record.handle.tier)
                if record.handle.kind == ReplaySSMReplicaKind.STATE
                else costs.factor(record.handle.tier)
                for record in records
            ),
        )
        handles = tuple(record.handle for record in records)
        lease = self._catalog.acquire_many(handles)
        for handle in handles:
            self._access_clock += 1
            self._last_access[handle] = self._access_clock
        self._telemetry["restore_compiles"] += 1
        return ReplaySSMPrefixRestoreExecution(program=program, lease=lease)

    def ready_latency_candidate(self, binding, token_ids):
        """Build a bounded read-only candidate from physically READY HBM objects."""
        from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
            ReplaySSMMILPClusterCandidate,
        )

        snapshot = self._catalog.snapshot()
        if len(token_ids) > 32768:
            return None
        tokens = tuple(token_ids)
        if len(tokens) != binding.node.token_length:
            raise ValueError("recovery candidate tokens do not match the binding")
        records = []
        for record in snapshot.records:
            node = (
                record.logical_id.parent
                if record.handle.kind == ReplaySSMReplicaKind.FACTOR
                else record.logical_id
            )
            if (
                record.compatibility == binding.compatibility
                and record.handle.tier == ReplaySSMReplicaTier.HBM
                and node.namespace == binding.node.namespace
            ):
                records.append(record)
        nodes = set()
        for record in records:
            if record.handle.kind == ReplaySSMReplicaKind.STATE:
                nodes.add(record.logical_id)
            else:
                nodes.update((record.logical_id.parent, record.logical_id.child))
        payload = memoryview(array("q", tokens)).cast("B")
        hashes = {
            length: hashlib.sha256(payload[: length * 8]).hexdigest()
            for length in {node.token_length for node in nodes}
            if 0 < length <= len(tokens)
        }
        hashes[0] = "root"
        valid = {
            node for node in nodes if hashes.get(node.token_length) == node.prefix_hash
        }
        # Bound only this request's path; unrelated resident branches are harmless.
        if len(valid) > 256:
            return None
        states, factors = [], []
        for record in records:
            node = record.logical_id
            if record.handle.kind == ReplaySSMReplicaKind.STATE:
                if node in valid:
                    states.append(tokens[: node.token_length])
            elif node.parent in valid and node.child in valid:
                factors.append(
                    (
                        tokens[: node.parent.token_length],
                        tokens[: node.child.token_length],
                    )
                )
        return ReplaySSMMILPClusterCandidate(
            binding.node.namespace, tuple(states), tuple(factors)
        )

    def discard_unrealized_offers(self) -> None:
        self._realization.adapter.discard_offers()

    def evict_hbm_factor_replicas(self, *, min_pages: int = 1) -> int:
        if min_pages < 1:
            raise ValueError("factor eviction requires a positive page target")
        allocator = self._factor_store.factor_allocator
        before = allocator.available_size()
        candidates = sorted(
            (
                record
                for record in self._catalog.snapshot().records
                if record.handle.kind == ReplaySSMReplicaKind.FACTOR
                and record.handle.tier == ReplaySSMReplicaTier.HBM
            ),
            key=lambda record: self._last_access.get(record.handle, 0),
        )
        for record in candidates:
            self._catalog.apply(
                ReplaySSMReplicaUpdate(retires=(record.handle,)),
                expected_epoch=self._catalog.epoch,
            )
            self._last_access.pop(record.handle, None)
            if allocator.available_size() - before >= min_pages:
                break
        return allocator.available_size() - before

    def record_selected_recovery(self, request):
        program = request.execution.program
        source = program.steps[0].end.token_length
        stop = program.target.token_length
        self._telemetry["selected_recovery_requests"] += 1
        self._telemetry["selected_recovery_factor_tokens"] += stop - source
        self._telemetry["selected_recovery_recompute_tokens"] += (
            request.attention_prefix_length - stop
        )
        self._telemetry["selected_recovery_last_source_tokens"] = source
        self._telemetry["selected_recovery_last_restored_tokens"] = stop

    def record_selected_recovery_diagnostic(self, request):
        program = request.execution.program
        source = program.steps[0].end.token_length
        stop = program.target.token_length
        records = {record.handle: record for record in request.execution.records}
        factor_edges = []
        page_ids = []
        for step in program.steps:
            if step.mode != ReplaySSMRestoreMode.FOLD_FACTORS:
                continue
            for edge, handle in zip(step.edges, step.replicas, strict=True):
                record = records.get(handle)
                edge_pages = (
                    []
                    if record is None
                    or not isinstance(record.payload, ReplaySSMFactorBlockRef)
                    else [span.page_id for span in record.payload.spans]
                )
                page_ids.extend(edge_pages)
                factor_edges.append(
                    {
                        "parent_tokens": edge.parent.token_length,
                        "child_tokens": edge.child.token_length,
                        "view_tokens": edge.token_length,
                        "page_ids": edge_pages,
                    }
                )
        state_step = next(
            (
                step
                for step in program.steps
                if step.mode
                in (ReplaySSMRestoreMode.ROOT_STATE, ReplaySSMRestoreMode.LOAD_STATE)
            ),
            None,
        )
        state_mode = (
            "root"
            if state_step is None
            or state_step.mode == ReplaySSMRestoreMode.ROOT_STATE
            else "hbm_load"
        )
        info = {
            "restore_program_kind": "selected",
            "state_mode": state_mode,
            "state_id": None if state_step is None else state_step.end.prefix_hash,
            "source_tokens": source,
            "restored_tokens": stop,
            "factor_tokens": stop - source,
            "recompute_tokens": request.attention_prefix_length - stop,
            "prefix_tokens": int(request.token_ids.numel()),
            "factor_logical_replicas": len(factor_edges),
            "factor_page_ids": sorted(set(page_ids)),
            "factor_page_count": len(set(page_ids)),
            "factor_view_tokens": sum(item["view_tokens"] for item in factor_edges),
            "factor_edges": factor_edges,
            "graph_replay": False,
            "graph_bucket": 0,
            "workspace_tokens": 0,
        }
        recipient = request.selected_recovery_diagnostic_recipient
        if recipient is None:
            return
        info["state_capture_from_replay"] = bool(getattr(recipient, "replayssm_seed_from_replay", False))
        recipient.replayssm_selected_recovery_info = info
        if recipient.customized_info is None:
            recipient.customized_info = {}
        recipient.customized_info["replayssm_selected_recovery"] = [info]

    def record_selected_forward(
        self, *, graph, bucket, workspace_tokens, request=None
    ):
        key = (
            "selected_recovery_graph_replays"
            if graph
            else "selected_recovery_eager_forwards"
        )
        self._telemetry[key] += 1
        self._telemetry["selected_recovery_last_graph_bucket"] = bucket
        self._telemetry["selected_recovery_workspace_peak_tokens"] = max(
            self._telemetry["selected_recovery_workspace_peak_tokens"], workspace_tokens
        )
        if request is None:
            return
        recipient = getattr(request, "selected_recovery_diagnostic_recipient", None)
        info = (
            getattr(recipient, "replayssm_selected_recovery_info", None)
            if recipient is not None
            else None
        )
        if info is not None:
            info.update(
                {
                    "graph_replay": bool(graph),
                    "graph_bucket": bucket,
                    "workspace_tokens": workspace_tokens,
                }
            )

    def execute_restore(
        self,
        execution,
        *,
        active_slot: int,
        recompute,
        dot_dtype=None,
        defer_hbm_factors: bool = False,
        deferred_factor_kind: str = "direct",
    ):
        if self._executor is None:
            raise RuntimeError("ReplaySSM mixed restore executor is not configured")
        measurement = self._begin_restore_measurement(execution.program)
        try:
            result = self._executor.execute(
                execution,
                active_slot=active_slot,
                recompute=recompute,
                dot_dtype=dot_dtype,
                defer_hbm_factors=defer_hbm_factors,
            )
        except Exception:
            self._pending_restore_measurements.remove(measurement)
            raise
        self._finish_restore_measurement(measurement, result)
        self._telemetry["restore_executes"] += 1
        self._telemetry["state_loads"] += result.state_loads
        self._telemetry["factor_blocks_folded"] += result.factor_blocks
        self._telemetry["factor_tokens_folded"] += result.factor_tokens
        self._telemetry["canonical_factor_groups_folded"] += getattr(
            result, "canonical_factor_groups", 0
        )
        self._telemetry["recompute_blocks"] += result.recompute_blocks
        self._telemetry["recompute_tokens"] += result.recompute_tokens
        if result.direct_factor_tokens:
            if deferred_factor_kind == "native":
                self._telemetry["factor_native_scan_forwards"] += 1
                self._telemetry["factor_native_scan_tokens"] += (
                    result.direct_factor_tokens
                )
            elif deferred_factor_kind == "direct":
                self._telemetry["direct_factor_initial_forwards"] += 1
                self._telemetry["direct_factor_initial_tokens"] += (
                    result.direct_factor_tokens
                )
            else:
                raise ValueError("unsupported deferred Factor telemetry kind")
        return result

    def try_execute_hbm_state_load_batch(self, requests) -> bool:
        refs = []
        executions = []
        for request in requests:
            execution = request.execution
            steps = execution.program.steps
            if (
                len(steps) != 1
                or steps[0].mode != ReplaySSMRestoreMode.LOAD_STATE
                or steps[0].tier != ReplaySSMReplicaTier.HBM
                or len(steps[0].replicas) != 1
            ):
                return False
            handle = steps[0].replicas[0]
            record = next(
                (item for item in execution.records if item.handle == handle), None
            )
            if record is None or not isinstance(
                record.payload, ReplaySSMStateReplicaRef
            ):
                return False
            refs.append(record.payload)
            executions.append(execution)

        measurement = self._begin_hbm_state_batch_measurement(executions)
        try:
            self._state_pool.restore_many(
                refs,
                active_slots=(request.active_slot for request in requests),
            )
        except Exception:
            self._pending_restore_measurements.remove(measurement)
            raise
        result = _ReplaySSMBatchedStateLoadResult(state_loads=len(refs))
        self._finish_restore_measurement(measurement, result)
        self._telemetry["restore_executes"] += len(refs)
        self._telemetry["state_loads"] += len(refs)
        self._telemetry["state_load_batches"] += 1
        return True

    def _begin_hbm_state_batch_measurement(self, executions):
        tensor = self._state_pool.active_temporal
        start_event = end_event = None
        if tensor.is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        measurement = _PendingRestoreMeasurement(
            predicted_ms=sum(
                execution.program.expected_cost for execution in executions
            ),
            start_event=start_event,
            end_event=end_event,
            wall_start=time.perf_counter(),
            state_hbm_loads=len(executions),
            state_dram_loads=0,
            factor_hbm_blocks=0,
            factor_dram_blocks=0,
        )
        self._pending_restore_measurements.append(measurement)
        return measurement

    def _begin_restore_measurement(self, program):
        tensor = self._state_pool.active_temporal
        start_event = end_event = None
        if tensor.is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        state_hbm_loads = state_dram_loads = 0
        factor_hbm_blocks = factor_dram_blocks = 0
        for step in program.steps:
            if step.mode == ReplaySSMRestoreMode.LOAD_STATE:
                if step.tier == ReplaySSMReplicaTier.HBM:
                    state_hbm_loads += 1
                elif step.tier == ReplaySSMReplicaTier.DRAM:
                    state_dram_loads += 1
            elif step.mode == ReplaySSMRestoreMode.FOLD_FACTORS:
                if step.tier == ReplaySSMReplicaTier.HBM:
                    factor_hbm_blocks += len(step.replicas)
                elif step.tier == ReplaySSMReplicaTier.DRAM:
                    factor_dram_blocks += len(step.replicas)
        measurement = _PendingRestoreMeasurement(
            predicted_ms=program.expected_cost,
            start_event=start_event,
            end_event=end_event,
            wall_start=time.perf_counter(),
            state_hbm_loads=state_hbm_loads,
            state_dram_loads=state_dram_loads,
            factor_hbm_blocks=factor_hbm_blocks,
            factor_dram_blocks=factor_dram_blocks,
        )
        self._pending_restore_measurements.append(measurement)
        return measurement

    @staticmethod
    def _finish_restore_measurement(measurement, result) -> None:
        measurement.result = result
        measurement.wall_end = time.perf_counter()
        if measurement.end_event is not None:
            measurement.end_event.record()

    def drain_restore_measurements(self) -> tuple[ReplaySSMRestoreMeasurement, ...]:
        completed = []
        pending = []
        for measurement in self._pending_restore_measurements:
            if measurement.result is None:
                pending.append(measurement)
                continue
            if measurement.end_event is not None:
                if not measurement.end_event.query():
                    pending.append(measurement)
                    continue
                actual_ms = measurement.start_event.elapsed_time(measurement.end_event)
            else:
                assert measurement.wall_end is not None
                actual_ms = (measurement.wall_end - measurement.wall_start) * 1000
            result = measurement.result
            completed.append(
                ReplaySSMRestoreMeasurement(
                    predicted_ms=measurement.predicted_ms,
                    actual_ms=actual_ms,
                    state_loads=result.state_loads,
                    factor_blocks=result.factor_blocks,
                    factor_tokens=result.factor_tokens,
                    recompute_blocks=result.recompute_blocks,
                    recompute_tokens=result.recompute_tokens,
                    state_hbm_loads=measurement.state_hbm_loads,
                    state_dram_loads=measurement.state_dram_loads,
                    factor_hbm_blocks=measurement.factor_hbm_blocks,
                    factor_dram_blocks=measurement.factor_dram_blocks,
                )
            )
        self._pending_restore_measurements = pending
        return tuple(completed)

    def telemetry(self) -> ReplaySSMPrefixRuntimeTelemetry:
        snapshot = self._catalog.snapshot()
        state_hbm = sum(
            record.handle.kind == ReplaySSMReplicaKind.STATE
            and record.handle.tier == ReplaySSMReplicaTier.HBM
            for record in snapshot.records
        )
        state_dram = sum(
            record.handle.kind == ReplaySSMReplicaKind.STATE
            and record.handle.tier == ReplaySSMReplicaTier.DRAM
            for record in snapshot.records
        )
        factor_hbm_records = [
            record
            for record in snapshot.records
            if record.handle.kind == ReplaySSMReplicaKind.FACTOR
            and record.handle.tier == ReplaySSMReplicaTier.HBM
        ]
        factor_dram = sum(
            record.handle.kind == ReplaySSMReplicaKind.FACTOR
            and record.handle.tier == ReplaySSMReplicaTier.DRAM
            for record in snapshot.records
        )
        factor_hbm_spans = [
            span
            for record in factor_hbm_records
            if isinstance(record.payload, ReplaySSMFactorBlockRef)
            for span in record.payload.spans
        ]
        pipeline = (
            {"sessions": 0, "blocks": 0, "fallbacks": 0}
            if self._dram_factor_pool is None
            else self._dram_factor_pool.pipeline_telemetry()
        )
        return ReplaySSMPrefixRuntimeTelemetry(
            **self._telemetry,
            replicas_hbm=sum(
                record.handle.tier == ReplaySSMReplicaTier.HBM
                for record in snapshot.records
            ),
            replicas_dram=sum(
                record.handle.tier == ReplaySSMReplicaTier.DRAM
                for record in snapshot.records
            ),
            state_replicas_hbm=state_hbm,
            state_replicas_dram=state_dram,
            factor_replicas_hbm=len(factor_hbm_records),
            factor_replicas_dram=factor_dram,
            factor_spans_hbm=len(factor_hbm_spans),
            unique_factor_pages_hbm=len(
                {(span.page_id, span.generation) for span in factor_hbm_spans}
            ),
            factor_tokens_hbm=sum(span.length for span in factor_hbm_spans),
            dram_factor_pipeline_sessions=pipeline["sessions"],
            dram_factor_pipeline_blocks=pipeline["blocks"],
            dram_factor_pipeline_fallbacks=pipeline["fallbacks"],
        )

    def record_mixed_extend(self, *, replay_tokens: int) -> None:
        if replay_tokens < 1:
            raise ValueError("mixed extend must absorb at least one replay token")
        self._telemetry["mixed_extend_forwards"] += 1
        self._telemetry["mixed_extend_replay_tokens"] += replay_tokens

    def record_async_factor_initial(self, *, factor_tokens: int) -> None:
        if factor_tokens < 1:
            raise ValueError("async Factor initial State requires Factor tokens")
        self._telemetry["async_factor_initial_forwards"] += 1
        self._telemetry["async_factor_initial_tokens"] += factor_tokens

    def clear(self) -> None:
        if self.online_planner is not None:
            self.online_planner.clear()
        self._realization.adapter.discard_offers()
        self._catalog.clear()
        self._realization.clear()
        self._state_pool.clear()
        if self._dram_state_pool is not None:
            self._dram_state_pool.clear()
        if self._dram_factor_pool is not None:
            self._dram_factor_pool.clear()
        self._next_plan_epoch = 1
        self._access_clock = 0
        self._last_access.clear()
        self._restore_index_epoch = -1
        self._restore_indexes.clear()
        # Catalog clear restarts its epoch while replica generations advance.
        # A later snapshot with the same epoch must not reuse an old handle.
        self._binding_path_epoch = -1
        self._binding_paths.clear()
        self._pending_restore_measurements.clear()
        self._state_binding_is_endpoint.clear()
        for key in self._telemetry:
            self._telemetry[key] = 0
