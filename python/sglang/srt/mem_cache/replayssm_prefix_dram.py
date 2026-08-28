"""Pinned-DRAM replicas and HBM staging for ReplaySSM prefix reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool_host import PoolEntry
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMFactorBlockRef,
    ReplaySSMFactorBlockStore,
    ReplaySSMHBMRealizationAdapter,
    ReplaySSMStateReplicaPool,
    ReplaySSMStateReplicaRef,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMRealizationRequest,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaRecord,
    ReplaySSMReplicaSnapshot,
    ReplaySSMReplicaSpec,
    ReplaySSMReplicaTier,
)


def _synchronize_if_cuda(tensor: torch.Tensor) -> None:
    if tensor.is_cuda:
        torch.cuda.current_stream(tensor.device).synchronize()


@dataclass(frozen=True)
class ReplaySSMDRAMStateRef:
    slot_id: int
    generation: int


@dataclass(frozen=True)
class ReplaySSMStatePoolTransferContext:
    hbm: ReplaySSMStateReplicaRef
    dram: ReplaySSMDRAMStateRef


@dataclass(frozen=True)
class ReplaySSMFactorPoolTransferContext:
    hbm: ReplaySSMFactorBlockRef | None
    dram: ReplaySSMDRAMFactorBlockRef
    destination_pages: tuple[int, ...] = ()


class ReplaySSMDRAMStatePool:
    """Pinned host pool for complete temporal+conv State replicas."""

    def __init__(
        self,
        *,
        capacity: int,
        hbm_pool: ReplaySSMStateReplicaPool,
    ) -> None:
        if capacity < 1:
            raise ValueError("DRAM State capacity must be positive")
        self.capacity = capacity
        self.hbm_pool = hbm_pool
        pin = torch.cuda.is_available()
        self.temporal = torch.empty(
            (hbm_pool.temporal.shape[0], capacity)
            + tuple(hbm_pool.temporal.shape[2:]),
            dtype=hbm_pool.temporal.dtype,
            device="cpu",
            pin_memory=pin,
        )
        self.conv = [
            torch.empty(
                (tensor.shape[0], capacity) + tuple(tensor.shape[2:]),
                dtype=tensor.dtype,
                device="cpu",
                pin_memory=pin,
            )
            for tensor in hbm_pool.conv
        ]
        self._generation = [0] * (capacity + 1)
        self._hicache_controller = None
        self._hicache_entry = None
        self.clear()

    def attach_hicache(self, controller) -> None:
        if self._hicache_controller is controller:
            return
        if self._hicache_controller is not None:
            raise RuntimeError("DRAM State pool is already attached to HiCache")
        entry = PoolEntry(
            name=PoolName.REPLAYSSM_PREFIX_STATE,
            host_pool=self,
            device_pool=self.hbm_pool,
            layer_mapper=lambda _: None,
            direct_backup_fn=self._backup_from_hbm,
            direct_load_fn=self._load_to_hbm,
        )
        controller.register_direct_pool_entry(entry)
        self._hicache_controller = controller
        self._hicache_entry = entry

    def copy_from_hbm(
        self, source: ReplaySSMStateReplicaRef
    ) -> ReplaySSMDRAMStateRef | None:
        if not self.hbm_pool.is_live(source) or not self._free_slots:
            return None
        slot = self._free_slots.pop()
        self._generation[slot] += 1
        destination = ReplaySSMDRAMStateRef(slot, self._generation[slot])
        self._cache_refs[slot] = 0
        self._reader_refs[slot] = 0
        try:
            self._transfer(
                PoolTransfer(
                    name=PoolName.REPLAYSSM_PREFIX_STATE,
                    host_indices=torch.tensor(
                        [self.storage_index(destination)], dtype=torch.int64
                    ),
                    device_indices=torch.tensor(
                        [self.hbm_pool.storage_index(source)],
                        dtype=torch.int64,
                        device=self.hbm_pool.temporal.device,
                    ),
                    context=ReplaySSMStatePoolTransferContext(source, destination),
                ),
                to_host=True,
            )
        except Exception:
            self._free_slots.append(slot)
            raise
        self._cache_refs[slot] = 1
        return destination

    def copy_to_hbm(
        self, source: ReplaySSMDRAMStateRef
    ) -> ReplaySSMStateReplicaRef | None:
        self._validate(source)
        destination = self.hbm_pool.reserve()
        if destination is None:
            return None
        try:
            self._transfer(
                PoolTransfer(
                    name=PoolName.REPLAYSSM_PREFIX_STATE,
                    host_indices=torch.tensor(
                        [self.storage_index(source)], dtype=torch.int64
                    ),
                    device_indices=torch.tensor(
                        [self.hbm_pool.storage_index(destination)],
                        dtype=torch.int64,
                        device=self.hbm_pool.temporal.device,
                    ),
                    context=ReplaySSMStatePoolTransferContext(destination, source),
                ),
                to_host=False,
            )
            return self.hbm_pool.publish_reserved(destination)
        except Exception:
            self.hbm_pool.discard_reserved(destination)
            raise

    def _transfer(self, transfer: PoolTransfer, *, to_host: bool) -> None:
        if self._hicache_controller is not None:
            self._hicache_controller.transfer_registered_pool(
                self._hicache_entry, transfer, to_host=to_host, synchronize=True
            )
            return
        callback = self._backup_from_hbm if to_host else self._load_to_hbm
        callback(transfer)
        _synchronize_if_cuda(self.hbm_pool.temporal)

    def _backup_from_hbm(self, transfer: PoolTransfer) -> None:
        context = transfer.context
        if not isinstance(context, ReplaySSMStatePoolTransferContext):
            raise TypeError("ReplaySSM State transfer context has the wrong type")
        self.hbm_pool._validate(context.hbm)
        self._validate(context.dram, allow_orphan=True)
        dram_index = self.storage_index(context.dram)
        self.temporal[:, dram_index].copy_(
            self.hbm_pool.temporal[
                :, self.hbm_pool.storage_index(context.hbm)
            ],
            non_blocking=True,
        )
        for destination, source_tensor in zip(self.conv, self.hbm_pool.conv):
            destination[:, dram_index].copy_(
                source_tensor[:, self.hbm_pool.storage_index(context.hbm)],
                non_blocking=True,
            )

    def _load_to_hbm(self, transfer: PoolTransfer) -> None:
        context = transfer.context
        if not isinstance(context, ReplaySSMStatePoolTransferContext):
            raise TypeError("ReplaySSM State transfer context has the wrong type")
        self._validate(context.dram, allow_orphan=True)
        self.hbm_pool._validate(context.hbm, allow_orphan=True)
        hbm_index = self.hbm_pool.storage_index(context.hbm)
        self.hbm_pool.temporal[:, hbm_index].copy_(
            self.temporal[:, self.storage_index(context.dram)], non_blocking=True
        )
        for destination, source_tensor in zip(self.hbm_pool.conv, self.conv):
            destination[:, hbm_index].copy_(
                source_tensor[:, self.storage_index(context.dram)], non_blocking=True
            )

    def restore_to_active(
        self, source: ReplaySSMDRAMStateRef, *, active_slot: int
    ) -> None:
        self._validate(source, allow_orphan=True)
        storage_index = self.storage_index(source)
        self.hbm_pool.active_temporal[:, active_slot].copy_(
            self.temporal[:, storage_index], non_blocking=True
        )
        for destination, source_tensor in zip(self.hbm_pool.active_conv, self.conv):
            destination[:, active_slot].copy_(
                source_tensor[:, storage_index], non_blocking=True
            )

    def acquire(self, ref: ReplaySSMDRAMStateRef) -> None:
        self._validate(ref)
        self._reader_refs[ref.slot_id] += 1

    def release_reader(self, ref: ReplaySSMDRAMStateRef) -> None:
        self._validate(ref, allow_orphan=True)
        slot = ref.slot_id
        if self._reader_refs[slot] == 0:
            raise ValueError("DRAM State reader released twice")
        self._reader_refs[slot] -= 1
        self._maybe_reclaim(slot)

    def release_cache(self, ref: ReplaySSMDRAMStateRef) -> None:
        self._validate(ref, allow_orphan=True)
        slot = ref.slot_id
        if self._cache_refs[slot] == 0:
            raise ValueError("DRAM State cache ref released twice")
        self._cache_refs[slot] -= 1
        self._maybe_reclaim(slot)

    def is_live(self, ref: ReplaySSMDRAMStateRef) -> bool:
        try:
            self._validate(ref, allow_orphan=True)
        except ValueError:
            return False
        return True

    def available_size(self) -> int:
        return len(self._free_slots)

    def storage_bytes(self) -> int:
        return self.temporal.numel() * self.temporal.element_size() + sum(
            tensor.numel() * tensor.element_size() for tensor in self.conv
        )

    def storage_index(self, ref: ReplaySSMDRAMStateRef) -> int:
        if not 1 <= ref.slot_id <= self.capacity:
            raise ValueError("DRAM State slot is out of range")
        return ref.slot_id - 1

    def clear(self) -> None:
        for slot in range(1, self.capacity + 1):
            self._generation[slot] += 1
        self._free_slots = list(range(1, self.capacity + 1))
        self._cache_refs = [0] * (self.capacity + 1)
        self._reader_refs = [0] * (self.capacity + 1)

    def _validate(
        self, ref: ReplaySSMDRAMStateRef, *, allow_orphan: bool = False
    ) -> None:
        slot = ref.slot_id
        if not 1 <= slot <= self.capacity:
            raise ValueError("DRAM State slot is out of range")
        if self._generation[slot] != ref.generation or slot in self._free_slots:
            raise ValueError("stale DRAM State reference")
        if not allow_orphan and self._cache_refs[slot] == 0:
            raise ValueError("DRAM State has no cache owner")

    def _maybe_reclaim(self, slot: int) -> None:
        if self._cache_refs[slot] == 0 and self._reader_refs[slot] == 0:
            self._free_slots.append(slot)


@dataclass(frozen=True)
class ReplaySSMDRAMFactorBlockRef:
    slot_id: int
    generation: int
    token_length: int


@dataclass(frozen=True)
class ReplaySSMStagedFactorSpan:
    page_id: int
    offset: int
    length: int


@dataclass(frozen=True)
class ReplaySSMStagedFactorBlock:
    spans: tuple[ReplaySSMStagedFactorSpan, ...]
    token_length: int


class ReplaySSMDRAMFactorStagingSession:
    """Two reusable HBM buffers with stream-ordered copy/consume ownership."""

    def __init__(self, pool, page_groups, owner) -> None:
        self.pool = pool
        self.page_groups = page_groups
        self.owner = owner
        self.is_async = pool.factor_d_hbm.is_cuda
        self._ready_events = [None, None]
        self._consumed_events = [None, None]
        self._closed = False

    def enqueue(
        self, source: ReplaySSMDRAMFactorBlockRef, buffer_index: int
    ) -> None:
        if self._closed:
            raise RuntimeError("ReplaySSM staging session is closed")
        if buffer_index not in (0, 1):
            raise ValueError("ReplaySSM staging buffer index must be 0 or 1")
        self.pool._validate(source, allow_orphan=True)
        pages = self.page_groups[buffer_index]
        page_size = self.pool.factor_d_hbm.shape[-2]
        page_count = math.ceil(source.token_length / page_size)
        transfer = PoolTransfer(
            name=PoolName.REPLAYSSM_PREFIX_FACTOR,
            host_indices=torch.tensor(
                [self.pool.storage_index(source)], dtype=torch.int64
            ),
            device_indices=torch.tensor(
                pages[:page_count],
                dtype=torch.int64,
                device=self.pool.factor_d_hbm.device,
            ),
            context=ReplaySSMFactorPoolTransferContext(
                None, source, tuple(pages[:page_count])
            ),
        )
        if not self.is_async:
            self.pool._load_to_hbm(transfer)
            self._ready_events[buffer_index] = None
            return

        consumed = self._consumed_events[buffer_index]
        controller = self.pool._hicache_controller
        if controller is not None:
            if consumed is not None:
                controller.load_stream.wait_event(consumed)
            ack = controller.transfer_registered_pool(
                self.pool._hicache_entry,
                transfer,
                to_host=False,
                synchronize=False,
            )
            self._ready_events[buffer_index] = ack.finish_event
            return

        stream = self.pool._staging_copy_stream
        with torch.cuda.stream(stream):
            if consumed is not None:
                stream.wait_event(consumed)
            self.pool._load_to_hbm(transfer)
            ready = torch.cuda.Event()
            ready.record(stream)
        self._ready_events[buffer_index] = ready

    def wait(self, source, buffer_index: int) -> ReplaySSMStagedFactorBlock:
        ready = self._ready_events[buffer_index]
        if ready is not None:
            torch.cuda.current_stream(self.pool.factor_d_hbm.device).wait_event(ready)
        page_size = self.pool.factor_d_hbm.shape[-2]
        offset = 0
        spans = []
        for page in self.page_groups[buffer_index]:
            length = min(page_size, source.token_length - offset)
            if length <= 0:
                break
            spans.append(ReplaySSMStagedFactorSpan(page, 0, length))
            offset += length
        return ReplaySSMStagedFactorBlock(tuple(spans), source.token_length)

    def mark_consumed(self, buffer_index: int) -> None:
        if not self.is_async:
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.pool.factor_d_hbm.device))
        self._consumed_events[buffer_index] = event

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.is_async:
            current_stream = torch.cuda.current_stream(self.pool.factor_d_hbm.device)
            for ready in self._ready_events:
                if ready is not None:
                    current_stream.wait_event(ready)
            final_event = torch.cuda.Event()
            final_event.record(current_stream)
            final_event.synchronize()
        self.pool.factor_store.factor_allocator.free(
            page for group in self.page_groups for page in group
        )


class ReplaySSMDRAMFactorPool:
    """Contiguous pinned host FactorBlocks with temporary HBM staging."""

    def __init__(
        self,
        *,
        capacity: int,
        block_size: int,
        factor_store: ReplaySSMFactorBlockStore,
        factor_d: torch.Tensor,
        factor_k: torch.Tensor,
        factor_g: torch.Tensor,
        conv_inputs: torch.Tensor,
        enable_pipeline: bool = True,
    ) -> None:
        if capacity < 1 or block_size < 1:
            raise ValueError("DRAM Factor capacity and block size must be positive")
        self.capacity = capacity
        self.block_size = block_size
        self.factor_store = factor_store
        self.factor_d_hbm = factor_d
        self.factor_k_hbm = factor_k
        self.factor_g_hbm = factor_g
        self.conv_inputs_hbm = conv_inputs
        self.enable_pipeline = enable_pipeline
        pin = torch.cuda.is_available()
        self.factor_d = self._host_tensor(factor_d, capacity, block_size, pin)
        self.factor_k = self._host_tensor(factor_k, capacity, block_size, pin)
        self.factor_g = self._host_tensor(factor_g, capacity, block_size, pin)
        self.conv_inputs = self._host_tensor(conv_inputs, capacity, block_size, pin)
        self._generation = [0] * (capacity + 1)
        self._hicache_controller = None
        self._hicache_entry = None
        self._staging_session_generation = 0
        self._staging_copy_stream = (
            torch.cuda.Stream(device=factor_d.device) if factor_d.is_cuda else None
        )
        self._pipeline_sessions = 0
        self._pipeline_blocks = 0
        self._pipeline_fallbacks = 0
        self.clear()

    def attach_hicache(self, controller) -> None:
        if self._hicache_controller is controller:
            return
        if self._hicache_controller is not None:
            raise RuntimeError("DRAM Factor pool is already attached to HiCache")
        entry = PoolEntry(
            name=PoolName.REPLAYSSM_PREFIX_FACTOR,
            host_pool=self,
            device_pool=self.factor_store,
            layer_mapper=lambda _: None,
            direct_backup_fn=self._backup_from_hbm,
            direct_load_fn=self._load_to_hbm,
        )
        controller.register_direct_pool_entry(entry)
        self._hicache_controller = controller
        self._hicache_entry = entry

    @staticmethod
    def _host_tensor(template, capacity, block_size, pin):
        shape = list(template.shape)
        shape[1] = capacity
        shape[-2 if template.ndim == 5 else -1] = block_size
        return torch.empty(
            tuple(shape), dtype=template.dtype, device="cpu", pin_memory=pin
        )

    def copy_from_hbm(
        self, source: ReplaySSMFactorBlockRef
    ) -> ReplaySSMDRAMFactorBlockRef | None:
        if source.token_length > self.block_size or not self._free_slots:
            return None
        if not self.factor_store.is_live(source):
            return None
        slot = self._free_slots.pop()
        self._generation[slot] += 1
        destination_ref = ReplaySSMDRAMFactorBlockRef(
            slot, self._generation[slot], source.token_length
        )
        self._cache_refs[slot] = 0
        self._reader_refs[slot] = 0
        transfer = PoolTransfer(
            name=PoolName.REPLAYSSM_PREFIX_FACTOR,
            host_indices=torch.tensor(
                [self.storage_index(destination_ref)], dtype=torch.int64
            ),
            device_indices=torch.tensor(
                [span.page_id for span in source.spans],
                dtype=torch.int64,
                device=self.factor_d_hbm.device,
            ),
            context=ReplaySSMFactorPoolTransferContext(source, destination_ref),
        )
        try:
            self._transfer(transfer, to_host=True)
        except Exception:
            self._free_slots.append(slot)
            raise
        self._cache_refs[slot] = 1
        return destination_ref

    def _backup_from_hbm(self, transfer: PoolTransfer) -> None:
        context = transfer.context
        if not isinstance(context, ReplaySSMFactorPoolTransferContext):
            raise TypeError("ReplaySSM Factor transfer context has the wrong type")
        source = context.hbm
        if source is None or not self.factor_store.is_live(source):
            raise ValueError("ReplaySSM Factor transfer source is stale")
        self._validate(context.dram, allow_orphan=True)
        dram_index = self.storage_index(context.dram)
        offset = 0
        for span in source.spans:
            destination = slice(offset, offset + span.length)
            source_range = slice(span.offset, span.offset + span.length)
            self.factor_d[:, dram_index, :, destination].copy_(
                self.factor_d_hbm[:, span.page_id, :, source_range],
                non_blocking=True,
            )
            self.factor_k[:, dram_index, :, destination].copy_(
                self.factor_k_hbm[:, span.page_id, :, source_range],
                non_blocking=True,
            )
            self.factor_g[:, dram_index, :, destination].copy_(
                self.factor_g_hbm[:, span.page_id, :, source_range],
                non_blocking=True,
            )
            self.conv_inputs[:, dram_index, :, destination].copy_(
                self.conv_inputs_hbm[:, span.page_id, :, source_range],
                non_blocking=True,
            )
            offset += span.length

    def stage_to_hbm(
        self, source: ReplaySSMDRAMFactorBlockRef
    ) -> ReplaySSMFactorBlockRef | None:
        self._validate(source, allow_orphan=True)
        page_size = self.factor_d_hbm.shape[-2]
        page_count = math.ceil(source.token_length / page_size)
        owner = ("dram-stage", source.slot_id, source.generation)
        pages = self.factor_store.factor_allocator.alloc(page_count, owner=owner)
        if pages is None:
            return None
        spans = []
        offset = 0
        try:
            self._transfer(
                PoolTransfer(
                    name=PoolName.REPLAYSSM_PREFIX_FACTOR,
                    host_indices=torch.tensor(
                        [self.storage_index(source)], dtype=torch.int64
                    ),
                    device_indices=torch.tensor(
                        pages, dtype=torch.int64, device=self.factor_d_hbm.device
                    ),
                    context=ReplaySSMFactorPoolTransferContext(
                        None, source, tuple(pages)
                    ),
                ),
                to_host=False,
            )
            for page in pages:
                length = min(page_size, source.token_length - offset)
                spans.append(
                    self.factor_store.factor_allocator.freeze(
                        page, owner=owner, length=length
                    )
                )
                offset += length
            return self.factor_store.publish(spans, adopt_cache_refs=True)
        except Exception:
            frozen_pages = {span.page_id for span in spans}
            for span in spans:
                self.factor_store.factor_allocator.release_cache(span)
            self.factor_store.factor_allocator.free(
                page for page in pages if page not in frozen_pages
            )
            raise

    def begin_staging_session(self):
        if not self.enable_pipeline:
            self._pipeline_fallbacks += 1
            return None
        page_size = self.factor_d_hbm.shape[-2]
        pages_per_buffer = math.ceil(self.block_size / page_size)
        self._staging_session_generation += 1
        owner = ("dram-double-buffer", self._staging_session_generation)
        pages = self.factor_store.factor_allocator.alloc(
            2 * pages_per_buffer, owner=owner
        )
        if pages is None:
            self._pipeline_fallbacks += 1
            return None
        self._pipeline_sessions += 1
        return ReplaySSMDRAMFactorStagingSession(
            self,
            (
                tuple(pages[:pages_per_buffer]),
                tuple(pages[pages_per_buffer:]),
            ),
            owner,
        )

    def record_pipeline_blocks(self, count: int) -> None:
        self._pipeline_blocks += count

    def pipeline_telemetry(self) -> dict[str, int]:
        return {
            "sessions": self._pipeline_sessions,
            "blocks": self._pipeline_blocks,
            "fallbacks": self._pipeline_fallbacks,
        }

    def _load_to_hbm(self, transfer: PoolTransfer) -> None:
        context = transfer.context
        if not isinstance(context, ReplaySSMFactorPoolTransferContext):
            raise TypeError("ReplaySSM Factor transfer context has the wrong type")
        self._validate(context.dram, allow_orphan=True)
        dram_index = self.storage_index(context.dram)
        offset = 0
        for page in context.destination_pages:
            length = min(
                self.factor_d_hbm.shape[-2], context.dram.token_length - offset
            )
            source_range = slice(offset, offset + length)
            self.factor_d_hbm[:, page, :, :length].copy_(
                self.factor_d[:, dram_index, :, source_range],
                non_blocking=True,
            )
            self.factor_k_hbm[:, page, :, :length].copy_(
                self.factor_k[:, dram_index, :, source_range],
                non_blocking=True,
            )
            self.factor_g_hbm[:, page, :, :length].copy_(
                self.factor_g[:, dram_index, :, source_range],
                non_blocking=True,
            )
            self.conv_inputs_hbm[:, page, :, :length].copy_(
                self.conv_inputs[:, dram_index, :, source_range],
                non_blocking=True,
            )
            offset += length

    def _transfer(self, transfer: PoolTransfer, *, to_host: bool) -> None:
        if self._hicache_controller is not None:
            self._hicache_controller.transfer_registered_pool(
                self._hicache_entry, transfer, to_host=to_host, synchronize=True
            )
            return
        callback = self._backup_from_hbm if to_host else self._load_to_hbm
        callback(transfer)
        _synchronize_if_cuda(self.factor_d_hbm)

    def acquire(self, ref: ReplaySSMDRAMFactorBlockRef) -> None:
        self._validate(ref)
        self._reader_refs[ref.slot_id] += 1

    def release_reader(self, ref: ReplaySSMDRAMFactorBlockRef) -> None:
        self._validate(ref, allow_orphan=True)
        slot = ref.slot_id
        if self._reader_refs[slot] == 0:
            raise ValueError("DRAM Factor reader released twice")
        self._reader_refs[slot] -= 1
        self._maybe_reclaim(slot)

    def release_cache(self, ref: ReplaySSMDRAMFactorBlockRef) -> None:
        self._validate(ref, allow_orphan=True)
        slot = ref.slot_id
        if self._cache_refs[slot] == 0:
            raise ValueError("DRAM Factor cache ref released twice")
        self._cache_refs[slot] -= 1
        self._maybe_reclaim(slot)

    def is_live(self, ref: ReplaySSMDRAMFactorBlockRef) -> bool:
        try:
            self._validate(ref, allow_orphan=True)
        except ValueError:
            return False
        return True

    def available_size(self) -> int:
        return len(self._free_slots)

    def storage_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self.factor_d,
                self.factor_k,
                self.factor_g,
                self.conv_inputs,
            )
        )

    def storage_index(self, ref: ReplaySSMDRAMFactorBlockRef) -> int:
        if not 1 <= ref.slot_id <= self.capacity:
            raise ValueError("DRAM Factor slot is out of range")
        return ref.slot_id - 1

    def clear(self) -> None:
        for slot in range(1, self.capacity + 1):
            self._generation[slot] += 1
        self._free_slots = list(range(1, self.capacity + 1))
        self._cache_refs = [0] * (self.capacity + 1)
        self._reader_refs = [0] * (self.capacity + 1)
        self._pipeline_sessions = 0
        self._pipeline_blocks = 0
        self._pipeline_fallbacks = 0

    def _validate(
        self, ref: ReplaySSMDRAMFactorBlockRef, *, allow_orphan: bool = False
    ) -> None:
        slot = ref.slot_id
        if not 1 <= slot <= self.capacity:
            raise ValueError("DRAM Factor slot is out of range")
        if self._generation[slot] != ref.generation or slot in self._free_slots:
            raise ValueError("stale DRAM Factor reference")
        if not allow_orphan and self._cache_refs[slot] == 0:
            raise ValueError("DRAM Factor has no cache owner")

    def _maybe_reclaim(self, slot: int) -> None:
        if self._cache_refs[slot] == 0 and self._reader_refs[slot] == 0:
            self._free_slots.append(slot)


class ReplaySSMTieredRealizationAdapter:
    """Move replicas between HBM and DRAM before atomic catalog publication."""

    def __init__(
        self,
        *,
        hbm: ReplaySSMHBMRealizationAdapter,
        dram_states: ReplaySSMDRAMStatePool,
        dram_factors: ReplaySSMDRAMFactorPool,
    ) -> None:
        self.hbm = hbm
        self.dram_states = dram_states
        self.dram_factors = dram_factors

    def attach_hicache(self, controller) -> None:
        self.dram_states.attach_hicache(controller)
        self.dram_factors.attach_hicache(controller)

    def prepare(
        self,
        request: ReplaySSMRealizationRequest,
        snapshot: ReplaySSMReplicaSnapshot,
    ) -> ReplaySSMReplicaSpec | None:
        offered = self.hbm.prepare(request, snapshot)
        if offered is not None:
            return offered
        source = request.source
        if source is None and request.tier == ReplaySSMReplicaTier.DRAM:
            offered_source = self.hbm.peek(
                kind=request.kind,
                logical_id=request.logical_id,
                compatibility=request.compatibility,
            )
            if offered_source is not None:
                payload = self._copy_hbm_payload_to_dram(
                    offered_source.kind, offered_source.payload
                )
                if payload is None:
                    return None
                return ReplaySSMReplicaSpec(
                    kind=request.kind,
                    logical_id=request.logical_id,
                    tier=request.tier,
                    compatibility=request.compatibility,
                    payload=payload,
                )
        if source is None:
            return None
        if request.tier == ReplaySSMReplicaTier.DRAM:
            payload = self._copy_to_dram(source)
        else:
            payload = self._copy_to_hbm(source)
        if payload is None:
            return None
        return ReplaySSMReplicaSpec(
            kind=request.kind,
            logical_id=request.logical_id,
            tier=request.tier,
            compatibility=request.compatibility,
            payload=payload,
        )

    def validate(self, spec: ReplaySSMReplicaSpec) -> bool:
        if spec.tier == ReplaySSMReplicaTier.HBM:
            return self.hbm.validate(spec)
        if spec.kind == ReplaySSMReplicaKind.STATE:
            return isinstance(
                spec.payload, ReplaySSMDRAMStateRef
            ) and self.dram_states.is_live(spec.payload)
        return isinstance(
            spec.payload, ReplaySSMDRAMFactorBlockRef
        ) and self.dram_factors.is_live(spec.payload)

    def release(self, spec: ReplaySSMReplicaSpec) -> None:
        if spec.tier == ReplaySSMReplicaTier.HBM:
            self.hbm.release(spec)
        else:
            self._release_dram(spec.kind, spec.payload)

    def release_record(self, record: ReplaySSMReplicaRecord) -> None:
        if record.handle.tier == ReplaySSMReplicaTier.HBM:
            self.hbm.release_record(record)
        else:
            self._release_dram(record.handle.kind, record.payload)

    def discard_offers(self) -> None:
        self.hbm.discard_offers()

    def _copy_to_dram(self, source: ReplaySSMReplicaRecord):
        if source.handle.tier != ReplaySSMReplicaTier.HBM:
            return None
        return self._copy_hbm_payload_to_dram(source.handle.kind, source.payload)

    def _copy_hbm_payload_to_dram(self, kind, payload):
        if kind == ReplaySSMReplicaKind.STATE:
            if not isinstance(payload, ReplaySSMStateReplicaRef):
                raise TypeError("HBM State payload has the wrong type")
            return self.dram_states.copy_from_hbm(payload)
        if not isinstance(payload, ReplaySSMFactorBlockRef):
            raise TypeError("HBM Factor payload has the wrong type")
        return self.dram_factors.copy_from_hbm(payload)

    def _copy_to_hbm(self, source: ReplaySSMReplicaRecord):
        if source.handle.tier != ReplaySSMReplicaTier.DRAM:
            return None
        if source.handle.kind == ReplaySSMReplicaKind.STATE:
            if not isinstance(source.payload, ReplaySSMDRAMStateRef):
                raise TypeError("DRAM State payload has the wrong type")
            return self.dram_states.copy_to_hbm(source.payload)
        if not isinstance(source.payload, ReplaySSMDRAMFactorBlockRef):
            raise TypeError("DRAM Factor payload has the wrong type")
        return self.dram_factors.stage_to_hbm(source.payload)

    def _release_dram(self, kind, payload) -> None:
        if kind == ReplaySSMReplicaKind.STATE:
            if not isinstance(payload, ReplaySSMDRAMStateRef):
                raise TypeError("DRAM State payload has the wrong type")
            self.dram_states.release_cache(payload)
            return
        if not isinstance(payload, ReplaySSMDRAMFactorBlockRef):
            raise TypeError("DRAM Factor payload has the wrong type")
        self.dram_factors.release_cache(payload)
