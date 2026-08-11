"""Resident-byte accounting and materialization policy for ReplaySSM."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


def _slot_bytes(tensor: torch.Tensor) -> int:
    return tensor[:, 0].numel() * tensor.element_size()


@dataclass(frozen=True)
class ReplaySSMPoolUsage:
    capacity_items: int
    live_items: int
    bytes_per_item: int

    @property
    def capacity_bytes(self) -> int:
        return self.capacity_items * self.bytes_per_item

    @property
    def live_bytes(self) -> int:
        return self.live_items * self.bytes_per_item


@dataclass(frozen=True)
class ReplaySSMResidentSnapshot:
    active_states: ReplaySSMPoolUsage
    factor_pages: ReplaySSMPoolUsage
    checkpoints: ReplaySSMPoolUsage
    endpoint_conv: ReplaySSMPoolUsage
    logical_cursors: ReplaySSMPoolUsage
    mutable_factor_pages: int
    frozen_factor_pages: int
    virtual_states: int
    auto_materialize_batches: int
    auto_materialize_rows: int
    auto_lazy_batches: int
    auto_lazy_rows: int
    last_auto_requested_rows: int
    last_auto_free_state_slots: int
    last_auto_reserved_state_slots: int
    last_auto_materialized: bool | None

    @property
    def managed_capacity_bytes(self) -> int:
        return sum(
            usage.capacity_bytes
            for usage in (
                self.active_states,
                self.factor_pages,
                self.checkpoints,
                self.endpoint_conv,
                self.logical_cursors,
            )
        )

    @property
    def live_bytes(self) -> int:
        return sum(
            usage.live_bytes
            for usage in (
                self.active_states,
                self.factor_pages,
                self.checkpoints,
                self.endpoint_conv,
                self.logical_cursors,
            )
        )

    @property
    def free_state_bytes(self) -> int:
        return (
            self.active_states.capacity_items - self.active_states.live_items
        ) * self.active_states.bytes_per_item

    def as_dict(self) -> dict:
        result = asdict(self)
        result.update(
            managed_capacity_bytes=self.managed_capacity_bytes,
            live_bytes=self.live_bytes,
            free_state_bytes=self.free_state_bytes,
        )
        return result


class ReplaySSMResidentBudget:
    """Account fixed pools in bytes and guard opportunistic materialization."""

    def __init__(
        self,
        *,
        mamba_allocator,
        factor_allocator,
        bundle_pool,
        logical_pool,
        virtual_state_store,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        factor_d: torch.Tensor,
        factor_k: torch.Tensor,
        factor_g: torch.Tensor,
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
    ) -> None:
        self.mamba_allocator = mamba_allocator
        self.factor_allocator = factor_allocator
        self.bundle_pool = bundle_pool
        self.logical_pool = logical_pool
        self.virtual_state_store = virtual_state_store
        self.state_bytes_per_slot = _slot_bytes(active_temporal) + sum(
            _slot_bytes(tensor) for tensor in active_conv
        )
        self.factor_bytes_per_page = sum(
            _slot_bytes(tensor)
            for tensor in (factor_d, factor_k, factor_g, conv_inputs, base_conv)
        )
        self.checkpoint_bytes_per_slot = _slot_bytes(bundle_pool.temporal)
        self.endpoint_conv_bytes_per_slot = sum(
            _slot_bytes(tensor) for tensor in bundle_pool.conv
        )
        self.logical_cursor_bytes_per_slot = (
            sum(_slot_bytes(tensor) for tensor in logical_pool.conv)
            + 4 * torch.tensor([], dtype=torch.int32).element_size()
        )
        self._auto_materialize_batches = 0
        self._auto_materialize_rows = 0
        self._auto_lazy_batches = 0
        self._auto_lazy_rows = 0
        self._last_auto_signature = None

    def can_materialize_without_eviction(
        self, rows: int, *, reserve_state_slots: int = 0
    ) -> bool:
        if rows < 0 or reserve_state_slots < 0:
            raise ValueError("materialization rows and reserve must be non-negative")
        return self.mamba_allocator.available_size() >= rows + reserve_state_slots

    def record_auto_decision(self, *, rows: int, materialize: bool) -> bool:
        """Record a decision and report whether its observable signature changed."""
        return self.record_auto_decision_with_reserve(
            rows=rows,
            reserve_state_slots=0,
            materialize=materialize,
        )

    def record_auto_decision_with_reserve(
        self, *, rows: int, reserve_state_slots: int, materialize: bool
    ) -> bool:
        """Record a decision including imminent allocations on the state pool."""
        if rows < 1:
            raise ValueError("an auto-policy decision requires at least one row")
        if reserve_state_slots < 0:
            raise ValueError("reserved state slots must be non-negative")
        signature = (
            rows,
            self.mamba_allocator.available_size(),
            reserve_state_slots,
            materialize,
        )
        changed = signature != self._last_auto_signature
        self._last_auto_signature = signature
        if materialize:
            self._auto_materialize_batches += 1
            self._auto_materialize_rows += rows
        else:
            self._auto_lazy_batches += 1
            self._auto_lazy_rows += rows
        return changed

    def snapshot(self) -> ReplaySSMResidentSnapshot:
        factor_counts = self.factor_allocator.usage_counts()
        active_capacity = self.mamba_allocator.size
        factor_capacity = self.factor_allocator.size
        checkpoint_capacity = self.bundle_pool.checkpoint_capacity
        endpoint_capacity = self.bundle_pool.endpoint_capacity
        logical_capacity = self.logical_pool.capacity
        return ReplaySSMResidentSnapshot(
            active_states=ReplaySSMPoolUsage(
                capacity_items=active_capacity,
                live_items=active_capacity - self.mamba_allocator.available_size(),
                bytes_per_item=self.state_bytes_per_slot,
            ),
            factor_pages=ReplaySSMPoolUsage(
                capacity_items=factor_capacity,
                live_items=factor_capacity - factor_counts["free"],
                bytes_per_item=self.factor_bytes_per_page,
            ),
            checkpoints=ReplaySSMPoolUsage(
                capacity_items=checkpoint_capacity,
                live_items=(
                    checkpoint_capacity - self.bundle_pool.available_checkpoint_size()
                ),
                bytes_per_item=self.checkpoint_bytes_per_slot,
            ),
            endpoint_conv=ReplaySSMPoolUsage(
                capacity_items=endpoint_capacity,
                live_items=(
                    endpoint_capacity - self.bundle_pool.available_endpoint_size()
                ),
                bytes_per_item=self.endpoint_conv_bytes_per_slot,
            ),
            logical_cursors=ReplaySSMPoolUsage(
                capacity_items=logical_capacity,
                live_items=logical_capacity - self.logical_pool.available_size(),
                bytes_per_item=self.logical_cursor_bytes_per_slot,
            ),
            mutable_factor_pages=factor_counts["mutable"],
            frozen_factor_pages=factor_counts["frozen"],
            virtual_states=(
                self.virtual_state_store.table.capacity
                - self.virtual_state_store.table.available_size()
            ),
            auto_materialize_batches=self._auto_materialize_batches,
            auto_materialize_rows=self._auto_materialize_rows,
            auto_lazy_batches=self._auto_lazy_batches,
            auto_lazy_rows=self._auto_lazy_rows,
            last_auto_requested_rows=(
                0 if self._last_auto_signature is None else self._last_auto_signature[0]
            ),
            last_auto_free_state_slots=(
                0 if self._last_auto_signature is None else self._last_auto_signature[1]
            ),
            last_auto_reserved_state_slots=(
                0 if self._last_auto_signature is None else self._last_auto_signature[2]
            ),
            last_auto_materialized=(
                None
                if self._last_auto_signature is None
                else self._last_auto_signature[3]
            ),
        )
