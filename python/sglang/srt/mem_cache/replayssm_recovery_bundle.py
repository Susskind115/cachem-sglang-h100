"""Shared temporal checkpoints for exact-endpoint ReplaySSM recovery."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan


class _FactorPageAllocator(Protocol):
    def acquire(self, span: ReplaySSMFactorSpan) -> None: ...

    def release_reader(self, span: ReplaySSMFactorSpan) -> None: ...

    def release_cache(self, span: ReplaySSMFactorSpan) -> None: ...

    def is_live(self, span: ReplaySSMFactorSpan) -> bool: ...


@dataclass(frozen=True)
class ReplaySSMCheckpointRef:
    """Generation-checked reference to one shared temporal checkpoint."""

    slot_id: int
    generation: int


@dataclass(frozen=True)
class ReplaySSMRecoveryBundle:
    """Immutable exact-endpoint recovery descriptor.

    The endpoint id addresses its private conv snapshot. The checkpoint and
    factor span supply the older temporal state and the deferred suffix.
    """

    endpoint_id: int
    generation: int
    checkpoint: ReplaySSMCheckpointRef
    factor_span: ReplaySSMFactorSpan
    checkpoint_seq_len: int = 0
    logical_seq_len: int = 0


@dataclass(frozen=True)
class ReplaySSMLogicalStateCursor:
    """Generation-checked handle for one request-local logical state."""

    slot_id: int
    generation: int


class ReplaySSMRecoveryBundlePool:
    """Own shared temporal checkpoints and endpoint-private conv snapshots.

    One cache reference is created by ``commit``. Readers may outlive cache
    eviction; storage is reclaimed only after both reference classes reach zero.
    """

    def __init__(
        self,
        *,
        checkpoint_capacity: int,
        endpoint_capacity: int,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        factor_allocator: _FactorPageAllocator,
    ) -> None:
        if checkpoint_capacity < 1:
            raise ValueError("checkpoint capacity must be at least one")
        if endpoint_capacity < 1:
            raise ValueError("endpoint capacity must be at least one")
        if active_temporal.ndim < 3:
            raise ValueError("active temporal state must include layer and slot axes")
        if not active_conv:
            raise ValueError("at least one conv state tensor is required")

        self.checkpoint_capacity = checkpoint_capacity
        self.endpoint_capacity = endpoint_capacity
        self.factor_allocator = factor_allocator
        self.temporal = torch.empty(
            (active_temporal.shape[0], checkpoint_capacity + 1)
            + tuple(active_temporal.shape[2:]),
            dtype=active_temporal.dtype,
            device=active_temporal.device,
        )
        self.conv = [
            torch.empty(
                (tensor.shape[0], endpoint_capacity + 1) + tuple(tensor.shape[2:]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            for tensor in active_conv
        ]
        self._checkpoint_generation = [0] * (checkpoint_capacity + 1)
        self._endpoint_generation = [0] * (endpoint_capacity + 1)
        self.clear()

    def commit(
        self,
        *,
        source_key: Hashable,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        active_slot: int,
        factor_span: ReplaySSMFactorSpan,
        checkpoint_seq_len: int = 0,
        logical_seq_len: int | None = None,
    ) -> ReplaySSMRecoveryBundle | None:
        """Capture an endpoint, reusing its source checkpoint when possible.

        Returns ``None`` without changing ownership when either pool is full, so
        the caller can fall back to the existing full-state cache path.
        """
        if not self.factor_allocator.is_live(factor_span):
            raise ValueError("factor span is stale before recovery-bundle commit")
        if logical_seq_len is None:
            logical_seq_len = checkpoint_seq_len + factor_span.length
        if logical_seq_len - checkpoint_seq_len != factor_span.length:
            raise ValueError("recovery bundle sequence lengths do not match factors")
        if not self._free_endpoints:
            return None

        checkpoint = self._checkpoint_by_source.get(source_key)
        if checkpoint is not None:
            self._validate_checkpoint(checkpoint)
        elif not self._free_checkpoints:
            return None

        endpoint_id = self._free_endpoints.pop()
        self._endpoint_generation[endpoint_id] += 1
        if checkpoint is None:
            checkpoint_id = self._free_checkpoints.pop()
            self._checkpoint_generation[checkpoint_id] += 1
            checkpoint = ReplaySSMCheckpointRef(
                slot_id=checkpoint_id,
                generation=self._checkpoint_generation[checkpoint_id],
            )
            self.temporal[:, checkpoint_id].copy_(
                active_temporal[:, active_slot], non_blocking=True
            )
            self._checkpoint_by_source[source_key] = checkpoint
            self._checkpoint_source[checkpoint_id] = source_key
            self._checkpoint_refs[checkpoint_id] = 0

        if len(active_conv) != len(self.conv):
            raise ValueError("active conv tensor count does not match bundle pool")
        for dst, src in zip(self.conv, active_conv):
            dst[:, endpoint_id].copy_(src[:, active_slot], non_blocking=True)

        bundle = ReplaySSMRecoveryBundle(
            endpoint_id=endpoint_id,
            generation=self._endpoint_generation[endpoint_id],
            checkpoint=checkpoint,
            factor_span=factor_span,
            checkpoint_seq_len=checkpoint_seq_len,
            logical_seq_len=logical_seq_len,
        )
        self._endpoint_bundle[endpoint_id] = bundle
        self._endpoint_cache_refs[endpoint_id] = 1
        self._endpoint_reader_refs[endpoint_id] = 0
        self._checkpoint_refs[checkpoint.slot_id] += 1
        return bundle

    def acquire(self, bundle: ReplaySSMRecoveryBundle) -> None:
        self._validate_bundle(bundle)
        self.factor_allocator.acquire(bundle.factor_span)
        self._endpoint_reader_refs[bundle.endpoint_id] += 1

    def release_reader(self, bundle: ReplaySSMRecoveryBundle) -> None:
        self._validate_bundle(bundle, allow_orphan=True)
        endpoint_id = bundle.endpoint_id
        if self._endpoint_reader_refs[endpoint_id] == 0:
            raise ValueError(f"recovery endpoint {endpoint_id} reader released twice")
        self.factor_allocator.release_reader(bundle.factor_span)
        self._endpoint_reader_refs[endpoint_id] -= 1
        self._maybe_reclaim_endpoint(endpoint_id)

    def release_cache(self, bundle: ReplaySSMRecoveryBundle) -> None:
        self._validate_bundle(bundle, allow_orphan=True)
        endpoint_id = bundle.endpoint_id
        if self._endpoint_cache_refs[endpoint_id] == 0:
            raise ValueError(
                f"recovery endpoint {endpoint_id} cache ref released twice"
            )
        self.factor_allocator.release_cache(bundle.factor_span)
        self._endpoint_cache_refs[endpoint_id] -= 1
        self._maybe_reclaim_endpoint(endpoint_id)

    def restore(
        self,
        bundle: ReplaySSMRecoveryBundle,
        *,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        active_slot: int,
    ) -> None:
        """Restore the bundle's base checkpoint and endpoint conv snapshot."""
        self._validate_bundle(bundle, allow_orphan=True)
        checkpoint_id = bundle.checkpoint.slot_id
        active_temporal[:, active_slot].copy_(
            self.temporal[:, checkpoint_id], non_blocking=True
        )
        if len(active_conv) != len(self.conv):
            raise ValueError("active conv tensor count does not match bundle pool")
        for dst, src in zip(active_conv, self.conv):
            dst[:, active_slot].copy_(src[:, bundle.endpoint_id], non_blocking=True)

    def restore_many(
        self,
        bundles: list[ReplaySSMRecoveryBundle],
        *,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        active_slots: torch.Tensor,
    ) -> None:
        """Restore one request batch with one indexed copy per state tensor."""
        if not bundles:
            return
        for bundle in bundles:
            self._validate_bundle(bundle, allow_orphan=True)
        if len(active_conv) != len(self.conv):
            raise ValueError("active conv tensor count does not match bundle pool")
        if active_slots.ndim != 1 or active_slots.numel() != len(bundles):
            raise ValueError("active slots must be one-dimensional and match bundles")

        device = active_temporal.device
        checkpoint_ids = torch.tensor(
            [bundle.checkpoint.slot_id for bundle in bundles],
            dtype=torch.long,
            device=device,
        )
        endpoint_ids = torch.tensor(
            [bundle.endpoint_id for bundle in bundles],
            dtype=torch.long,
            device=device,
        )
        active_slots = active_slots.to(device=device, dtype=torch.long)
        active_temporal[:, active_slots] = self.temporal[:, checkpoint_ids]
        for dst, src in zip(active_conv, self.conv):
            dst[:, active_slots] = src[:, endpoint_ids]

    def is_live(self, bundle: ReplaySSMRecoveryBundle) -> bool:
        try:
            self._validate_bundle(bundle, allow_orphan=True)
        except ValueError:
            return False
        return True

    def ref_counts(self, bundle: ReplaySSMRecoveryBundle) -> tuple[int, int]:
        self._validate_bundle(bundle, allow_orphan=True)
        endpoint_id = bundle.endpoint_id
        return (
            self._endpoint_cache_refs[endpoint_id],
            self._endpoint_reader_refs[endpoint_id],
        )

    def checkpoint_ref_count(self, checkpoint: ReplaySSMCheckpointRef) -> int:
        self._validate_checkpoint(checkpoint)
        return self._checkpoint_refs[checkpoint.slot_id]

    def acquire_checkpoint(self, checkpoint: ReplaySSMCheckpointRef) -> None:
        self._validate_checkpoint(checkpoint)
        self._checkpoint_refs[checkpoint.slot_id] += 1

    def release_checkpoint(self, checkpoint: ReplaySSMCheckpointRef) -> None:
        self._validate_checkpoint(checkpoint)
        self._release_checkpoint_ref(checkpoint)

    def available_checkpoint_size(self) -> int:
        return len(self._free_checkpoints)

    def has_checkpoint_source(self, source_key: Hashable) -> bool:
        """Whether ``source_key`` anchors a currently shared checkpoint."""
        checkpoint = self._checkpoint_by_source.get(source_key)
        return checkpoint is not None and self._checkpoint_refs[checkpoint.slot_id] > 0

    def available_endpoint_size(self) -> int:
        return len(self._free_endpoints)

    def storage_bytes(self) -> int:
        return self.temporal.numel() * self.temporal.element_size() + sum(
            tensor.numel() * tensor.element_size() for tensor in self.conv
        )

    def clear(self) -> None:
        for slot in range(1, self.checkpoint_capacity + 1):
            self._checkpoint_generation[slot] += 1
        for slot in range(1, self.endpoint_capacity + 1):
            self._endpoint_generation[slot] += 1
        self._free_checkpoints = list(range(1, self.checkpoint_capacity + 1))
        self._free_endpoints = list(range(1, self.endpoint_capacity + 1))
        self._checkpoint_by_source: dict[Hashable, ReplaySSMCheckpointRef] = {}
        self._checkpoint_source: list[Hashable | None] = [None] * (
            self.checkpoint_capacity + 1
        )
        self._checkpoint_refs = [0] * (self.checkpoint_capacity + 1)
        self._endpoint_bundle: list[ReplaySSMRecoveryBundle | None] = [None] * (
            self.endpoint_capacity + 1
        )
        self._endpoint_cache_refs = [0] * (self.endpoint_capacity + 1)
        self._endpoint_reader_refs = [0] * (self.endpoint_capacity + 1)

    def _validate_checkpoint(self, checkpoint: ReplaySSMCheckpointRef) -> None:
        slot = checkpoint.slot_id
        if not 1 <= slot <= self.checkpoint_capacity:
            raise ValueError(f"checkpoint slot {slot} is out of range")
        if self._checkpoint_generation[slot] != checkpoint.generation:
            raise ValueError(f"stale recovery checkpoint reference for slot {slot}")
        if self._checkpoint_refs[slot] == 0:
            raise ValueError(f"recovery checkpoint slot {slot} is not live")

    def _validate_bundle(
        self, bundle: ReplaySSMRecoveryBundle, *, allow_orphan: bool = False
    ) -> None:
        endpoint_id = bundle.endpoint_id
        if not 1 <= endpoint_id <= self.endpoint_capacity:
            raise ValueError(f"recovery endpoint {endpoint_id} is out of range")
        if self._endpoint_generation[endpoint_id] != bundle.generation:
            raise ValueError(f"stale recovery bundle for endpoint {endpoint_id}")
        if self._endpoint_bundle[endpoint_id] != bundle:
            raise ValueError(f"recovery endpoint {endpoint_id} is not live")
        if not allow_orphan and self._endpoint_cache_refs[endpoint_id] == 0:
            raise ValueError(f"recovery endpoint {endpoint_id} has no cache owner")
        self._validate_checkpoint(bundle.checkpoint)

    def _maybe_reclaim_endpoint(self, endpoint_id: int) -> None:
        if (
            self._endpoint_cache_refs[endpoint_id] != 0
            or self._endpoint_reader_refs[endpoint_id] != 0
        ):
            return
        bundle = self._endpoint_bundle[endpoint_id]
        assert bundle is not None
        self._endpoint_bundle[endpoint_id] = None
        self._free_endpoints.append(endpoint_id)

        self._release_checkpoint_ref(bundle.checkpoint)

    def _release_checkpoint_ref(self, checkpoint: ReplaySSMCheckpointRef) -> None:
        checkpoint_id = checkpoint.slot_id
        self._checkpoint_refs[checkpoint_id] -= 1
        if self._checkpoint_refs[checkpoint_id] == 0:
            source_key = self._checkpoint_source[checkpoint_id]
            assert source_key is not None
            del self._checkpoint_by_source[source_key]
            self._checkpoint_source[checkpoint_id] = None
            self._free_checkpoints.append(checkpoint_id)


class ReplaySSMLogicalStatePool:
    """Own request-local state that has not materialized a temporal slot.

    A cursor keeps one recovery-bundle reader reference, a private mutable conv
    snapshot, and a bounded factor debt. The shared temporal checkpoint remains
    immutable until ``materialize_many`` copies it to an active state slot.
    """

    def __init__(
        self,
        *,
        capacity: int,
        cache_len: int,
        bundle_pool: ReplaySSMRecoveryBundlePool,
        active_conv: list[torch.Tensor],
        factor_d: torch.Tensor,
        factor_k: torch.Tensor,
        factor_g: torch.Tensor,
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
    ) -> None:
        if capacity < 1:
            raise ValueError("logical state capacity must be at least one")
        if cache_len < 2:
            raise ValueError("logical state cache length must be at least two")
        if not active_conv:
            raise ValueError("at least one conv state tensor is required")
        if factor_d.ndim != 5 or factor_k.ndim != 5:
            raise ValueError("ReplaySSM d/k factor pools must be five-dimensional")
        if factor_g.ndim not in (4, 5):
            raise ValueError(
                "ReplaySSM gate factor pool must be four- or five-dimensional"
            )
        if conv_inputs.ndim != 4 or base_conv.ndim != 4:
            raise ValueError("ReplaySSM conv recovery pools must be four-dimensional")
        if conv_inputs.shape[:2] != factor_d.shape[:2]:
            raise ValueError("conv input and factor pools must share layer/page axes")
        if base_conv.shape[:2] != factor_d.shape[:2]:
            raise ValueError("base conv and factor pools must share layer/page axes")

        self.capacity = capacity
        self.cache_len = cache_len
        self.bundle_pool = bundle_pool
        self.factor_d = factor_d
        self.factor_k = factor_k
        self.factor_g = factor_g
        self.conv_inputs = conv_inputs
        self.base_conv = base_conv
        from sglang.srt.mem_cache.replayssm_virtual_state import (
            ReplaySSMVirtualStateTable,
        )

        self.virtual_state_table = ReplaySSMVirtualStateTable(
            capacity=capacity, max_factor_spans=cache_len
        )
        self.conv_window_length = active_conv[0].shape[-1]
        self.conv = [
            torch.empty(
                (tensor.shape[0], capacity + 1) + tuple(tensor.shape[2:]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            for tensor in active_conv
        ]
        device = factor_d.device
        self.device_checkpoint_slots = torch.zeros(
            capacity + 1, dtype=torch.int32, device=device
        )
        self.device_conv_slots = torch.zeros(
            capacity + 1, dtype=torch.int32, device=device
        )
        self.device_factor_pages = torch.zeros(
            capacity + 1, dtype=torch.int32, device=device
        )
        self.device_pending_lengths = torch.zeros(
            capacity + 1, dtype=torch.int32, device=device
        )
        self._generation = [0] * (capacity + 1)
        self.clear()

    def acquire(
        self, bundle: ReplaySSMRecoveryBundle, *, logical_seq_len: int
    ) -> ReplaySSMLogicalStateCursor:
        if logical_seq_len < 0:
            raise ValueError("logical sequence length must be non-negative")
        if not self._free_slots:
            raise RuntimeError("ReplaySSM logical state cursor pool is exhausted")

        self.bundle_pool.acquire(bundle)
        from sglang.srt.mem_cache.replayssm_virtual_state import (
            ReplaySSMConvRecoveryDescriptor,
            ReplaySSMConvRecoveryKind,
            ReplaySSMVirtualStateDescriptor,
        )

        virtual_handle = self.virtual_state_table.publish(
            ReplaySSMVirtualStateDescriptor(
                checkpoint=bundle.checkpoint,
                factor_spans=(bundle.factor_span,),
                conv_recovery=ReplaySSMConvRecoveryDescriptor(
                    kind=ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT,
                    window_length=self.conv_window_length,
                    snapshot_slot=bundle.endpoint_id,
                    snapshot_generation=bundle.generation,
                ),
                pending_len=bundle.factor_span.length,
                logical_seq_len=logical_seq_len,
            )
        )
        if virtual_handle is None:
            self.bundle_pool.release_reader(bundle)
            raise RuntimeError("ReplaySSM virtual state table is exhausted")
        self.virtual_state_table.acquire(virtual_handle)
        self.virtual_state_table.release_cache(virtual_handle)
        slot = self._free_slots.pop()
        self._generation[slot] += 1
        cursor = ReplaySSMLogicalStateCursor(slot, self._generation[slot])
        self._bundle[slot] = bundle
        self._pending_len[slot] = bundle.factor_span.length
        self._logical_seq_len[slot] = logical_seq_len
        self._virtual_handle[slot] = virtual_handle
        self._cache_virtual_handle[slot] = None
        self._cache_virtual_table[slot] = None
        self._cache_virtual_release_reader[slot] = None
        self._factor_page[slot] = None
        self._conv_prepared[slot] = False
        return cursor

    def acquire_virtual(
        self,
        handle,
        *,
        virtual_table,
        logical_seq_len: int,
        release_reader: Callable[[object], None],
    ) -> ReplaySSMLogicalStateCursor:
        """Acquire a cache-owned virtual state whose payload refs are held."""
        if not self._free_slots:
            raise RuntimeError("ReplaySSM logical state cursor pool is exhausted")
        descriptor = virtual_table.resolve(handle, allow_orphan=True)
        if logical_seq_len != descriptor.logical_seq_len:
            raise ValueError(
                "logical cursor sequence length does not match virtual state: "
                f"{logical_seq_len} != {descriptor.logical_seq_len}"
            )
        slot = self._free_slots.pop()
        self._generation[slot] += 1
        cursor = ReplaySSMLogicalStateCursor(slot, self._generation[slot])
        self._bundle[slot] = None
        self._pending_len[slot] = descriptor.pending_len
        self._logical_seq_len[slot] = logical_seq_len
        self._virtual_handle[slot] = None
        self._cache_virtual_handle[slot] = handle
        self._cache_virtual_table[slot] = virtual_table
        self._cache_virtual_release_reader[slot] = release_reader
        self._factor_page[slot] = None
        self._conv_prepared[slot] = False
        return cursor

    def _descriptor(self, slot: int):
        cache_handle = self._cache_virtual_handle[slot]
        if cache_handle is not None:
            table = self._cache_virtual_table[slot]
            assert table is not None
            return table.resolve(cache_handle, allow_orphan=True)
        handle = self._virtual_handle[slot]
        assert handle is not None
        return self.virtual_state_table.resolve(handle, allow_orphan=True)

    def _prepare_conv(self, slot: int) -> None:
        if self._conv_prepared[slot]:
            return
        descriptor = self._descriptor(slot)
        recovery = descriptor.conv_recovery
        if recovery.snapshot_slot is not None:
            for dst, src in zip(self.conv, self.bundle_pool.conv):
                dst[:, slot].copy_(src[:, recovery.snapshot_slot], non_blocking=True)
        else:
            from sglang.srt.mem_cache.replayssm_virtual_state import (
                reconstruct_replayssm_conv_window,
            )

            base_page = (
                recovery.base_conv_slot
                if recovery.base_conv_slot is not None
                else recovery.input_spans[0].page_id
            )
            if recovery.input_spans:
                raw_inputs = torch.cat(
                    [
                        self.conv_inputs[
                            :,
                            span.page_id,
                            :,
                            span.offset : span.offset + span.length,
                        ]
                        for span in recovery.input_spans
                    ],
                    dim=-1,
                )
            else:
                raw_inputs = self.conv_inputs[:, base_page, :, :0]
            recovered = reconstruct_replayssm_conv_window(
                base_conv=self.base_conv[:, base_page],
                raw_inputs=raw_inputs,
                split_offset=raw_inputs.shape[-1],
            )
            if len(self.conv) != 1:
                raise ValueError(
                    "base-window conv recovery currently supports one conv state"
                )
            self.conv[0][:, slot].copy_(recovered, non_blocking=True)
        self._conv_prepared[slot] = True

    def prepare_many(
        self,
        cursors: list[ReplaySSMLogicalStateCursor],
        private_factor_pages: torch.Tensor | list[int],
    ) -> None:
        """Clone each immutable factor prefix into its request-owned page once."""
        if not cursors:
            return
        if isinstance(private_factor_pages, torch.Tensor):
            if private_factor_pages.ndim != 1 or private_factor_pages.numel() != len(
                cursors
            ):
                raise ValueError(
                    "private factor pages must be one-dimensional and match cursors"
                )
            pages = private_factor_pages.to(device="cpu", dtype=torch.long).tolist()
        else:
            pages = private_factor_pages
            if len(pages) != len(cursors):
                raise ValueError("private factor pages must match cursors")
        device_slots = []
        checkpoint_slots = []
        factor_pages = []
        pending_lengths = []
        for cursor, private_page in zip(cursors, pages):
            self._validate(cursor)
            slot = cursor.slot_id
            descriptor = self._descriptor(slot)
            self._prepare_conv(slot)

            prepared_page = self._factor_page[slot]
            if prepared_page is not None:
                if prepared_page != private_page:
                    raise ValueError(
                        f"logical cursor {slot} changed private factor page from "
                        f"{prepared_page} to {private_page}"
                    )
            else:
                if self._pending_len[slot] > self.cache_len:
                    raise ValueError(
                        "logical factor prefix exceeds the single-page bound"
                    )
                dst_offset = 0
                for span in descriptor.factor_spans:
                    src = slice(span.offset, span.offset + span.length)
                    dst = slice(dst_offset, dst_offset + span.length)
                    self.factor_d[:, private_page, :, dst].copy_(
                        self.factor_d[:, span.page_id, :, src], non_blocking=True
                    )
                    self.factor_k[:, private_page, :, dst].copy_(
                        self.factor_k[:, span.page_id, :, src], non_blocking=True
                    )
                    self.factor_g[:, private_page, :, dst].copy_(
                        self.factor_g[:, span.page_id, :, src], non_blocking=True
                    )
                    self.conv_inputs[:, private_page, :, dst].copy_(
                        self.conv_inputs[:, span.page_id, :, src], non_blocking=True
                    )
                    dst_offset += span.length
                base_page = (
                    descriptor.factor_spans[0].page_id
                    if descriptor.factor_spans
                    else descriptor.conv_recovery.base_conv_slot
                )
                if base_page is None:
                    raise ValueError("logical state has no base conv page")
                self.base_conv[:, private_page].copy_(
                    self.base_conv[:, base_page], non_blocking=True
                )
                self._factor_page[slot] = private_page

            if not self._device_prepared[slot]:
                device_slots.append(slot)
                checkpoint_slots.append(descriptor.checkpoint.slot_id)
                factor_pages.append(private_page)
                pending_lengths.append(self._pending_len[slot])

        if device_slots:
            slots_tensor = torch.tensor(
                device_slots, dtype=torch.long, device=self.factor_d.device
            )
            self.device_checkpoint_slots[slots_tensor] = torch.tensor(
                checkpoint_slots, dtype=torch.int32, device=self.factor_d.device
            )
            self.device_conv_slots[slots_tensor] = slots_tensor.to(torch.int32)
            self.device_factor_pages[slots_tensor] = torch.tensor(
                factor_pages, dtype=torch.int32, device=self.factor_d.device
            )
            self.device_pending_lengths[slots_tensor] = torch.tensor(
                pending_lengths, dtype=torch.int32, device=self.factor_d.device
            )
            for slot in device_slots:
                self._device_prepared[slot] = True

    def prepare_for_materialization_many(
        self,
        cursors: list[ReplaySSMLogicalStateCursor],
        private_factor_pages: torch.Tensor | list[int],
    ) -> None:
        """Flatten only logical prefixes that cannot be replayed in place."""
        if not cursors:
            return
        if isinstance(private_factor_pages, torch.Tensor):
            if private_factor_pages.ndim != 1 or private_factor_pages.numel() != len(
                cursors
            ):
                raise ValueError(
                    "private factor pages must be one-dimensional and match cursors"
                )
            pages = private_factor_pages.to(device="cpu", dtype=torch.long).tolist()
        else:
            pages = private_factor_pages
            if len(pages) != len(cursors):
                raise ValueError("private factor pages must match cursors")

        flatten_cursors = []
        flatten_pages = []
        for cursor, private_page in zip(cursors, pages):
            self._validate(cursor)
            slot = cursor.slot_id
            prepared_page = self._factor_page[slot]
            if prepared_page is not None:
                if prepared_page != private_page:
                    raise ValueError(
                        f"logical cursor {slot} changed private factor page from "
                        f"{prepared_page} to {private_page}"
                    )
                continue

            spans = self._descriptor(slot).factor_spans
            if len(spans) == 1 and spans[0].offset == 0:
                continue
            flatten_cursors.append(cursor)
            flatten_pages.append(private_page)

        self.prepare_many(flatten_cursors, flatten_pages)

    def describe_many(
        self, cursors: list[ReplaySSMLogicalStateCursor], *, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return conv, checkpoint, factor-page, and pending indices."""
        conv_slots = []
        checkpoint_slots = []
        factor_pages = []
        pending_lens = []
        for cursor in cursors:
            self._validate(cursor)
            slot = cursor.slot_id
            factor_page = self._factor_page[slot]
            descriptor = self._descriptor(slot)
            if factor_page is None:
                raise ValueError(
                    f"logical cursor {slot} has not prepared its factor page"
                )
            if not self._conv_prepared[slot]:
                raise ValueError(
                    f"logical cursor {slot} has not prepared its conv state"
                )
            conv_slots.append(slot)
            checkpoint_slots.append(descriptor.checkpoint.slot_id)
            factor_pages.append(factor_page)
            pending_lens.append(self._pending_len[slot])
        return (
            torch.tensor(conv_slots, dtype=torch.int32, device=device),
            torch.tensor(checkpoint_slots, dtype=torch.int32, device=device),
            torch.tensor(factor_pages, dtype=torch.int32, device=device),
            torch.tensor(pending_lens, dtype=torch.int32, device=device),
        )

    def advance_many(
        self,
        cursors: list[ReplaySSMLogicalStateCursor],
        token_count: int,
        *,
        sync_device: bool = True,
    ) -> None:
        if token_count < 0:
            raise ValueError("logical cursor token count must be non-negative")
        for cursor in cursors:
            self._validate(cursor)
            slot = cursor.slot_id
            next_pending = self._pending_len[slot] + token_count
            if next_pending >= self.cache_len:
                raise ValueError(
                    f"logical cursor {slot} crossed materialization bound: "
                    f"{self._pending_len[slot]} + {token_count} >= {self.cache_len}"
                )
            self._pending_len[slot] = next_pending
            self._logical_seq_len[slot] += token_count
        if sync_device and cursors:
            slots = torch.tensor(
                [cursor.slot_id for cursor in cursors],
                dtype=torch.long,
                device=self.factor_d.device,
            )
            self.device_pending_lengths[slots] = torch.tensor(
                [self._pending_len[cursor.slot_id] for cursor in cursors],
                dtype=torch.int32,
                device=self.factor_d.device,
            )

    def materialize_many(
        self,
        cursors: list[ReplaySSMLogicalStateCursor],
        *,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        active_slots: torch.Tensor,
        dot_dtype: torch.dtype | None = None,
    ) -> None:
        """Restore exact logical states into private active temporal slots."""
        if not cursors:
            return
        if active_slots.ndim != 1 or active_slots.numel() != len(cursors):
            raise ValueError("active slots must be one-dimensional and match cursors")
        if len(active_conv) != len(self.conv):
            raise ValueError("active conv tensor count does not match logical pool")

        checkpoint_slots = []
        conv_slots = []
        endpoint_slots = []
        conv_prepared = []
        factor_pages = []
        factor_lengths = []
        for cursor in cursors:
            self._validate(cursor)
            slot = cursor.slot_id
            descriptor = self._descriptor(slot)
            checkpoint_slots.append(descriptor.checkpoint.slot_id)
            conv_slots.append(slot)
            if (
                not self._conv_prepared[slot]
                and descriptor.conv_recovery.snapshot_slot is None
            ):
                self._prepare_conv(slot)
            endpoint_slot = descriptor.conv_recovery.snapshot_slot
            endpoint_slots.append(endpoint_slot or 0)
            conv_prepared.append(self._conv_prepared[slot])
            factor_page = self._factor_page[slot]
            if factor_page is None:
                if len(descriptor.factor_spans) != 1:
                    raise ValueError(
                        "multi-span logical state must prepare a private factor page "
                        "before materialization"
                    )
                span = descriptor.factor_spans[0]
                if span.offset != 0:
                    raise ValueError(
                        "offset logical state must prepare a private factor page "
                        "before materialization"
                    )
                factor_page = span.page_id
            factor_pages.append(factor_page)
            factor_lengths.append(self._pending_len[slot])

        device = active_temporal.device
        active_slots = active_slots.to(device=device, dtype=torch.long)
        checkpoint_slots_tensor = torch.tensor(
            checkpoint_slots, dtype=torch.long, device=device
        )
        conv_slots_tensor = torch.tensor(conv_slots, dtype=torch.long, device=device)
        endpoint_slots_tensor = torch.tensor(
            endpoint_slots, dtype=torch.long, device=device
        )
        factor_pages_tensor = torch.tensor(
            factor_pages, dtype=torch.int32, device=device
        )
        factor_lengths_tensor = torch.tensor(
            factor_lengths, dtype=torch.int32, device=device
        )
        active_temporal[:, active_slots] = self.bundle_pool.temporal[
            :, checkpoint_slots_tensor
        ]
        prepared_positions = torch.tensor(
            [index for index, prepared in enumerate(conv_prepared) if prepared],
            dtype=torch.long,
            device=device,
        )
        direct_positions = torch.tensor(
            [index for index, prepared in enumerate(conv_prepared) if not prepared],
            dtype=torch.long,
            device=device,
        )
        for dst, logical_src, bundle_src in zip(
            active_conv, self.conv, self.bundle_pool.conv
        ):
            if prepared_positions.numel() > 0:
                dst[:, active_slots[prepared_positions]] = logical_src[
                    :, conv_slots_tensor[prepared_positions]
                ]
            if direct_positions.numel() > 0:
                dst[:, active_slots[direct_positions]] = bundle_src[
                    :, endpoint_slots_tensor[direct_positions]
                ]

        from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
            recover_replayssm_factor_suffix_all_layers,
        )

        recover_replayssm_factor_suffix_all_layers(
            checkpoint_state=active_temporal,
            d_cache=self.factor_d,
            k_cache=self.factor_k,
            g_cache=self.factor_g,
            state_indices=active_slots,
            factor_page_indices=factor_pages_tensor,
            factor_lengths=factor_lengths_tensor,
            is_kda=False,
            dot_dtype=dot_dtype,
        )
        for cursor in cursors:
            self.release(cursor)

    def release(self, cursor: ReplaySSMLogicalStateCursor) -> None:
        self._validate(cursor)
        slot = cursor.slot_id
        bundle = self._bundle[slot]
        virtual_handle = self._virtual_handle[slot]
        cache_virtual_handle = self._cache_virtual_handle[slot]
        if bundle is not None:
            assert virtual_handle is not None
            self.bundle_pool.release_reader(bundle)
            self.virtual_state_table.release_reader(virtual_handle)
        else:
            assert cache_virtual_handle is not None
            release_reader = self._cache_virtual_release_reader[slot]
            assert release_reader is not None
            release_reader(cache_virtual_handle)
        self._bundle[slot] = None
        self._pending_len[slot] = 0
        self._logical_seq_len[slot] = 0
        self._virtual_handle[slot] = None
        self._cache_virtual_handle[slot] = None
        self._cache_virtual_table[slot] = None
        self._cache_virtual_release_reader[slot] = None
        self._factor_page[slot] = None
        self._conv_prepared[slot] = False
        self._device_prepared[slot] = False
        self._free_slots.append(slot)

    def is_live(self, cursor: ReplaySSMLogicalStateCursor) -> bool:
        try:
            self._validate(cursor)
        except ValueError:
            return False
        return True

    def pending_len(self, cursor: ReplaySSMLogicalStateCursor) -> int:
        self._validate(cursor)
        return self._pending_len[cursor.slot_id]

    def logical_seq_len(self, cursor: ReplaySSMLogicalStateCursor) -> int:
        self._validate(cursor)
        return self._logical_seq_len[cursor.slot_id]

    def logical_handle(self, cursor: ReplaySSMLogicalStateCursor):
        """Return a request-local handle; cache-owned cursors have no such ID."""
        self._validate(cursor)
        handle = self._virtual_handle[cursor.slot_id]
        if handle is None:
            raise ValueError("cache-owned logical cursor has no request-local handle")
        return handle

    def state_descriptor(self, cursor: ReplaySSMLogicalStateCursor):
        self._validate(cursor)
        return self._descriptor(cursor.slot_id)

    def factor_page(self, cursor: ReplaySSMLogicalStateCursor) -> int:
        self._validate(cursor)
        page = self._factor_page[cursor.slot_id]
        if page is None:
            raise ValueError("logical cursor has not prepared its private factor page")
        return page

    def available_size(self) -> int:
        return len(self._free_slots)

    def clear(self) -> None:
        for slot in range(1, self.capacity + 1):
            self._generation[slot] += 1
        self._free_slots = list(range(1, self.capacity + 1))
        self._bundle: list[ReplaySSMRecoveryBundle | None] = [None] * (
            self.capacity + 1
        )
        self._pending_len = [0] * (self.capacity + 1)
        self._logical_seq_len = [0] * (self.capacity + 1)
        self._virtual_handle = [None] * (self.capacity + 1)
        self._cache_virtual_handle = [None] * (self.capacity + 1)
        self._cache_virtual_table = [None] * (self.capacity + 1)
        self._cache_virtual_release_reader = [None] * (self.capacity + 1)
        self._factor_page: list[int | None] = [None] * (self.capacity + 1)
        self._conv_prepared = [False] * (self.capacity + 1)
        self._device_prepared = [False] * (self.capacity + 1)
        self.device_checkpoint_slots.zero_()
        self.device_conv_slots.zero_()
        self.device_factor_pages.zero_()
        self.device_pending_lengths.zero_()
        self.virtual_state_table.clear()

    def _validate(self, cursor: ReplaySSMLogicalStateCursor) -> None:
        slot = cursor.slot_id
        if not 1 <= slot <= self.capacity:
            raise ValueError(f"logical cursor slot {slot} is out of range")
        if self._generation[slot] != cursor.generation:
            raise ValueError(f"stale logical cursor reference for slot {slot}")
        if self._bundle[slot] is None and self._cache_virtual_handle[slot] is None:
            raise ValueError(f"logical cursor slot {slot} is not live")
