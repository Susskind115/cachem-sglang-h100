"""Shared HBM backing for persistent ReplaySSM State and Factor replicas."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import torch

BLOCK_ALIGN_BYTES = 64 * 1024


def _round_up(value: int, alignment: int) -> int:
    if value < 0 or alignment < 1:
        raise ValueError("value and alignment must be positive")
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class ReplaySSMSharedInterval:
    start: int
    end: int


class ReplaySSMSharedIntervalPool:
    """Exact interval ownership over one persistent byte arena."""

    def __init__(self, *, capacity_bytes: int) -> None:
        if capacity_bytes < 1:
            raise ValueError("shared prefix capacity must be positive")
        self.capacity_bytes = capacity_bytes
        self._intervals: dict[Hashable, ReplaySSMSharedInterval] = {}

    def reserve(self, label: Hashable, *, start: int, length: int) -> bool:
        if length < 1:
            raise ValueError("shared interval length must be positive")
        if start < 0 or start + length > self.capacity_bytes:
            return False
        if label in self._intervals:
            raise ValueError(f"shared interval label is already reserved: {label!r}")
        candidate = ReplaySSMSharedInterval(start, start + length)
        for interval in self._intervals.values():
            if candidate.start < interval.end and interval.start < candidate.end:
                return False
        self._intervals[label] = candidate
        return True

    def release(self, label: Hashable) -> None:
        if self._intervals.pop(label, None) is None:
            raise ValueError(f"shared interval label was not reserved: {label!r}")

    def release_prefix(self, prefix: tuple) -> None:
        labels = tuple(label for label in self._intervals if label[:1] == prefix)
        for label in labels:
            self.release(label)

    def clear(self) -> None:
        self._intervals.clear()

    def reserved_bytes(self) -> int:
        return sum(interval.end - interval.start for interval in self._intervals.values())

    def largest_free_interval_bytes(self) -> int:
        cursor = 0
        largest = 0
        for interval in sorted(self._intervals.values(), key=lambda item: item.start):
            if interval.start > cursor:
                largest = max(largest, interval.start - cursor)
            cursor = max(cursor, interval.end)
        return max(largest, self.capacity_bytes - cursor)

    def usage_counts(self) -> dict[str, object]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "reserved_bytes": self.reserved_bytes(),
            "free_bytes": self.capacity_bytes - self.reserved_bytes(),
            "largest_free_interval_bytes": self.largest_free_interval_bytes(),
            "allocation_count": len(self._intervals),
            "intervals": [
                {
                    "label": list(label),
                    "start": interval.start,
                    "length": interval.end - interval.start,
                }
                for label, interval in sorted(
                    self._intervals.items(), key=lambda item: str(item[0])
                )
            ],
        }


class ReplaySSMSharedPrefixStore:
    """Build stable typed views over one State/Factor shared byte arena.

    The layout uses object frames rather than arbitrary paging. A State frame
    contains temporal followed by conv data; a Factor frame contains D, K, G,
    raw conv inputs, and base conv. This preserves each object's component
    locality while allowing a released frame's bytes to be reused by either type.
    """

    def __init__(
        self,
        *,
        persistent_bytes: int,
        active_factor_reserve_pages: int,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        factor_d: torch.Tensor,
        factor_k: torch.Tensor,
        factor_g: torch.Tensor,
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
        block_align_bytes: int = BLOCK_ALIGN_BYTES,
    ) -> None:
        if persistent_bytes < 1:
            raise ValueError("shared persistent prefix budget must be positive")
        if active_factor_reserve_pages < 0:
            raise ValueError("active Factor reserve must be non-negative")
        if active_temporal.ndim < 3 or not active_conv:
            raise ValueError("complete State tensors are required")
        tensors = (factor_d, factor_k, factor_g, conv_inputs, base_conv)
        if any(tensor.ndim < 2 for tensor in tensors):
            raise ValueError("Factor tensors must include layer and page axes")

        state_temporal_bytes = _tensor_page_bytes(active_temporal)
        state_conv_bytes = sum(_tensor_page_bytes(tensor) for tensor in active_conv)
        self.state_frame_bytes = _round_up(
            state_temporal_bytes + state_conv_bytes, block_align_bytes
        )
        self.state_capacity = persistent_bytes // self.state_frame_bytes
        # Opposite growth directions avoid stranding a Factor frame between
        # State slots and the arena end. Live objects never move.
        self.state_base_bytes = persistent_bytes - self.state_capacity * self.state_frame_bytes

        factor_payload = sum(_tensor_page_bytes(tensor) for tensor in tensors)
        self.factor_frame_bytes = _round_up(factor_payload, block_align_bytes)
        self.persistent_factor_capacity = (
            persistent_bytes // self.factor_frame_bytes
        )
        if self.state_capacity < 1 or self.persistent_factor_capacity < 1:
            raise ValueError(
                "shared prefix budget is too small for State and Factor objects: "
                f"State={self.state_capacity}, "
                f"Factor={self.persistent_factor_capacity}"
            )

        # Page 0 is the masked Graph sentinel. Pages 1..reserve are private
        # active-request frames; persistent shared pages follow them.
        self.active_factor_reserve_pages = active_factor_reserve_pages
        self.first_persistent_factor_page = active_factor_reserve_pages + 1
        total_factor_pages = (
            1
            + active_factor_reserve_pages
            + self.persistent_factor_capacity
        )
        self.shared_base_bytes = (
            self.first_persistent_factor_page * self.factor_frame_bytes
        )
        total_bytes = self.shared_base_bytes + persistent_bytes
        self.backing = torch.empty(total_bytes, dtype=torch.uint8, device=factor_d.device)
        self.intervals = ReplaySSMSharedIntervalPool(capacity_bytes=persistent_bytes)

        self.state_temporal = self._make_state_tensor(
            reference=active_temporal,
            offset_bytes=self.shared_base_bytes + self.state_base_bytes,
            capacity=self.state_capacity,
        )
        self.state_conv = [
            self._make_state_tensor(
                reference=tensor,
                offset_bytes=self.shared_base_bytes + self.state_base_bytes + state_temporal_bytes,
                capacity=self.state_capacity,
            )
            for tensor in active_conv
        ]

        factor_offsets: list[tuple[torch.Tensor, int]] = []
        cursor = 0
        component_align_bytes = min(block_align_bytes, 256)
        for tensor in tensors:
            cursor = _round_up(cursor, component_align_bytes)
            factor_offsets.append((tensor, cursor))
            cursor += _tensor_page_bytes(tensor)
        if cursor > self.factor_frame_bytes:
            raise AssertionError("Factor component layout exceeds its frame")

        self.factor_d = self._factor_tensor(factor_d, factor_offsets[0][1], total_factor_pages)
        self.factor_k = self._factor_tensor(factor_k, factor_offsets[1][1], total_factor_pages)
        self.factor_g = self._factor_tensor(factor_g, factor_offsets[2][1], total_factor_pages)
        self.conv_inputs = self._factor_tensor(
            conv_inputs, factor_offsets[3][1], total_factor_pages
        )
        self.base_conv = self._factor_tensor(
            base_conv, factor_offsets[4][1], total_factor_pages
        )

    def _make_state_tensor(
        self,
        reference: torch.Tensor,
        *,
        offset_bytes: int,
        capacity: int,
    ) -> torch.Tensor:
        trailing_shape = tuple(reference.shape[2:])
        layer_numel = 1
        trailing_stride = []
        for extent in reversed(trailing_shape):
            trailing_stride.append(layer_numel)
            layer_numel *= extent
        trailing_stride.reverse()
        dtype_size = reference.element_size()
        if offset_bytes % dtype_size:
            raise ValueError("State storage offset is not dtype-aligned")
        typed_backing = self.backing.view(reference.dtype)
        stride = (
            layer_numel,
            self.state_frame_bytes // dtype_size,
            *trailing_stride,
        )
        return torch.as_strided(
            typed_backing,
            (reference.shape[0], capacity, *trailing_shape),
            stride,
            offset_bytes // dtype_size,
        )

    def _factor_tensor(
        self, reference: torch.Tensor, offset_bytes: int, total_pages: int
    ) -> torch.Tensor:
        trailing_shape = tuple(reference.shape[2:])
        layer_numel = 1
        trailing_stride = []
        for extent in reversed(trailing_shape):
            trailing_stride.append(layer_numel)
            layer_numel *= extent
        trailing_stride.reverse()
        dtype_size = reference.element_size()
        if offset_bytes % dtype_size:
            raise ValueError("Factor storage offset is not dtype-aligned")
        typed_backing = self.backing.view(reference.dtype)
        stride = (
            layer_numel,
            self.factor_frame_bytes // dtype_size,
            *trailing_stride,
        )
        return torch.as_strided(
            typed_backing,
            (reference.shape[0], total_pages, *trailing_shape),
            stride,
            offset_bytes // dtype_size,
        )

    def reserve_state(self, slot_id: int) -> bool:
        if not 1 <= slot_id <= self.state_capacity:
            raise ValueError("shared State slot is out of range")
        start = self.state_base_bytes + (slot_id - 1) * self.state_frame_bytes
        return self.intervals.reserve(
            ("state", slot_id), start=start, length=self.state_frame_bytes
        )

    def release_state(self, slot_id: int) -> None:
        if not 1 <= slot_id <= self.state_capacity:
            raise ValueError("shared State slot is out of range")
        self.intervals.release(("state", slot_id))

    def is_persistent_factor_page(self, page_id: int) -> bool:
        return page_id >= self.first_persistent_factor_page

    def reserve_factor(self, page_id: int) -> bool:
        if not self.is_persistent_factor_page(page_id):
            return True
        maximum = (
            self.first_persistent_factor_page
            + self.persistent_factor_capacity
            - 1
        )
        if not 1 <= page_id <= maximum:
            raise ValueError("shared Factor page is out of range")
        start = page_id * self.factor_frame_bytes - self.shared_base_bytes
        return self.intervals.reserve(
            ("factor", page_id), start=start, length=self.factor_frame_bytes
        )

    def release_factor(self, page_id: int) -> None:
        if not self.is_persistent_factor_page(page_id):
            return
        self.intervals.release(("factor", page_id))

    def clear_state(self) -> None:
        self.intervals.release_prefix(("state",))

    def clear_factor(self) -> None:
        self.intervals.release_prefix(("factor",))

    def can_fit(self, *, states: int, factors: int, released=()) -> bool:
        """Dry-run new objects while keeping live addresses fixed."""
        if min(states, factors) < 0:
            raise ValueError("object counts must be non-negative")
        trial = ReplaySSMSharedIntervalPool(capacity_bytes=self.intervals.capacity_bytes)
        released = set(released)
        trial._intervals = {
            label: interval for label, interval in self.intervals._intervals.items()
            if label not in released
        }
        for slot in range(self.state_capacity, 0, -1):
            if states == 0:
                break
            label = ("state", slot)
            if label not in trial._intervals and trial.reserve(
                label, start=self.state_base_bytes + (slot - 1) * self.state_frame_bytes,
                length=self.state_frame_bytes,
            ):
                states -= 1
        for offset in range(self.persistent_factor_capacity):
            if factors == 0:
                break
            label = ("factor", self.first_persistent_factor_page + offset)
            if label not in trial._intervals and trial.reserve(
                label, start=offset * self.factor_frame_bytes, length=self.factor_frame_bytes,
            ):
                factors -= 1
        return states == factors == 0

    def usage_counts(self) -> dict[str, object]:
        counts = {
            "state_capacity": self.state_capacity,
            "persistent_factor_capacity": self.persistent_factor_capacity,
            "state_frame_bytes": self.state_frame_bytes,
            "factor_frame_bytes": self.factor_frame_bytes,
            "persistent_budget_bytes": self.intervals.capacity_bytes,
            "backing_bytes": self.backing.numel(),
            "active_factor_reserve_pages": self.active_factor_reserve_pages,
            "first_persistent_factor_page": self.first_persistent_factor_page,
        }
        counts.update(self.intervals.usage_counts())
        return counts


def _tensor_page_bytes(tensor: torch.Tensor) -> int:
    if tensor.ndim < 2:
        raise ValueError("typed pool tensor must have layer and object axes")
    return tensor[:, 0].numel() * tensor.element_size()
