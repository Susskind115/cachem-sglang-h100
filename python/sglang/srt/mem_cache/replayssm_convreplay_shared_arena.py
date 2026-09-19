"""Shared byte arena for persistent Arm C States and Factor pages."""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.replayssm_shared_prefix_pool import (
    ReplaySSMSharedIntervalPool,
)


def _round_up(value: int, alignment: int) -> int:
    if value < 0 or alignment < 1:
        raise ValueError("arena sizes and alignment must be positive")
    return (value + alignment - 1) // alignment * alignment


def _object_bytes(tensor: torch.Tensor) -> int:
    if tensor.ndim < 2:
        raise ValueError("arena tensors must have layer and object axes")
    return tensor[:, 0].numel() * tensor.element_size()


class ReplaySSMConvReplaySharedArena:
    """Fixed-address State/Arm-C-Factor views over one persistent authority.

    State slots grow down from the end of the persistent interval while Factor
    pages grow up from its beginning. Objects never move. A released interval
    becomes available to either type through `ReplaySSMSharedIntervalPool`.
    """

    layout = "convreplay_frames"

    def __init__(
        self,
        *,
        persistent_bytes: int,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor] | tuple[torch.Tensor, ...],
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
        factor_g: torch.Tensor,
        factor_beta: torch.Tensor,
        block_align_bytes: int = 256,
    ) -> None:
        if persistent_bytes < 1:
            raise ValueError("persistent Arm C arena capacity must be positive")
        if not active_conv:
            raise ValueError("Arm C State requires a Conv component")

        state_components = (active_temporal, *active_conv)
        factor_components = {
            "conv_inputs": conv_inputs,
            "base_conv": base_conv,
            "factor_g": factor_g,
            "factor_beta": factor_beta,
        }
        for tensor in (*state_components, *factor_components.values()):
            if tensor.ndim < 2 or tensor.shape[1] != 1:
                raise ValueError("arena references must use one template object")

        state_payload = sum(_object_bytes(tensor) for tensor in state_components)
        self.state_frame_bytes = _round_up(state_payload, block_align_bytes)
        self.state_capacity = persistent_bytes // self.state_frame_bytes
        self.state_base_bytes = (
            persistent_bytes - self.state_capacity * self.state_frame_bytes
        )

        factor_cursor = 0
        factor_offsets: dict[str, int] = {}
        for name, tensor in factor_components.items():
            factor_cursor = _round_up(
                factor_cursor, min(block_align_bytes, 256)
            )
            factor_offsets[name] = factor_cursor
            factor_cursor += _object_bytes(tensor)
        self.factor_frame_bytes = _round_up(factor_cursor, block_align_bytes)
        self.persistent_factor_capacity = (
            persistent_bytes // self.factor_frame_bytes
        )
        if self.state_capacity < 1 or self.persistent_factor_capacity < 1:
            raise ValueError(
                "persistent Arm C arena cannot hold both object types: "
                f"states={self.state_capacity}, pages={self.persistent_factor_capacity}"
            )

        self.capacity_bytes = persistent_bytes
        self.backing = torch.empty(
            persistent_bytes,
            dtype=torch.uint8,
            device=active_temporal.device,
        )
        self.intervals = ReplaySSMSharedIntervalPool(
            capacity_bytes=persistent_bytes
        )
        self.state_temporal = self._object_view(
            active_temporal,
            offset_bytes=self.state_base_bytes,
            capacity=self.state_capacity,
            frame_bytes=self.state_frame_bytes,
        )
        state_offset = self.state_base_bytes + _object_bytes(active_temporal)
        self.state_conv = [
            self._object_view(
                tensor,
                offset_bytes=state_offset,
                capacity=self.state_capacity,
                frame_bytes=self.state_frame_bytes,
            )
            for tensor in active_conv
        ]
        state_offset += sum(_object_bytes(tensor) for tensor in active_conv)
        if state_offset > self.state_base_bytes + self.state_frame_bytes:
            raise AssertionError("Arm C State frame layout exceeded its frame")

        for name, tensor in factor_components.items():
            setattr(
                self,
                name,
                self._object_view(
                    tensor,
                    offset_bytes=factor_offsets[name],
                    capacity=self.persistent_factor_capacity,
                    frame_bytes=self.factor_frame_bytes,
                ),
            )

    def _object_view(
        self,
        reference: torch.Tensor,
        *,
        offset_bytes: int,
        capacity: int,
        frame_bytes: int,
    ) -> torch.Tensor:
        dtype_size = reference.element_size()
        if offset_bytes % dtype_size:
            raise ValueError("Arm C arena offset is not dtype-aligned")
        trailing_shape = tuple(reference.shape[2:])
        layer_numel = 1
        trailing_stride: list[int] = []
        for extent in reversed(trailing_shape):
            trailing_stride.append(layer_numel)
            layer_numel *= extent
        trailing_stride.reverse()
        return torch.as_strided(
            self.backing.view(reference.dtype),
            (reference.shape[0], capacity, *trailing_shape),
            (layer_numel, frame_bytes // dtype_size, *trailing_stride),
            storage_offset=offset_bytes // dtype_size,
        )

    def reserve_state(self, slot_id: int) -> bool:
        if not 1 <= slot_id <= self.state_capacity:
            raise ValueError("Arm C shared State slot is out of range")
        start = self.state_base_bytes + (slot_id - 1) * self.state_frame_bytes
        return self.intervals.reserve(
            ("state", slot_id), start=start, length=self.state_frame_bytes
        )

    def release_state(self, slot_id: int) -> None:
        if not 1 <= slot_id <= self.state_capacity:
            raise ValueError("Arm C shared State slot is out of range")
        self.intervals.release(("state", slot_id))

    def reserve_factor(self, page_id: int) -> bool:
        if not 0 <= page_id < self.persistent_factor_capacity:
            raise ValueError("Arm C shared Factor page is out of range")
        start = page_id * self.factor_frame_bytes
        return self.intervals.reserve(
            ("factor", page_id), start=start, length=self.factor_frame_bytes
        )

    def release_factor(self, page_id: int) -> None:
        if not 0 <= page_id < self.persistent_factor_capacity:
            raise ValueError("Arm C shared Factor page is out of range")
        self.intervals.release(("factor", page_id))

    def can_fit(self, *, states: int, factor_pages: int, released=()) -> bool:
        if min(states, factor_pages) < 0:
            raise ValueError("Arm C arena object counts must be non-negative")
        trial = ReplaySSMSharedIntervalPool(capacity_bytes=self.capacity_bytes)
        retained = set(released)
        trial._intervals = {
            label: interval
            for label, interval in self.intervals._intervals.items()
            if label not in retained
        }
        for slot in range(self.state_capacity, 0, -1):
            if states == 0:
                break
            if trial.reserve(
                ("state", slot),
                start=self.state_base_bytes + (slot - 1) * self.state_frame_bytes,
                length=self.state_frame_bytes,
            ):
                states -= 1
        for page in range(self.persistent_factor_capacity):
            if factor_pages == 0:
                break
            if trial.reserve(
                ("factor", page),
                start=page * self.factor_frame_bytes,
                length=self.factor_frame_bytes,
            ):
                factor_pages -= 1
        return states == factor_pages == 0

    def usage_counts(self) -> dict[str, object]:
        counts = {
            "layout": self.layout,
            "state_capacity": self.state_capacity,
            "persistent_factor_capacity": self.persistent_factor_capacity,
            "state_frame_bytes": self.state_frame_bytes,
            "factor_frame_bytes": self.factor_frame_bytes,
        }
        counts.update(self.intervals.usage_counts())
        return counts
