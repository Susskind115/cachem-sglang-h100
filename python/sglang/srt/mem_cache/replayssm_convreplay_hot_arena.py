"""Hot-byte arena shared by Arm C State temporal and Factor conv inputs."""

from __future__ import annotations

from dataclasses import dataclass

import torch


STATE_HOT_FRAMES = 8


class ConvReplayCapacityError(RuntimeError):
    """Insufficient Factor page capacity, with machine-readable admission data.

    required/available count pages or their corresponding individual hot frames.
    The message remains the legacy RuntimeError text.
    """

    def __init__(
        self, message: str, *, reason: str, required: int, available: int
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.required = required
        self.available = available


def state_hot_frame_count(spec) -> int:
    """Return the aligned Factor-frame count that can hold one State."""
    frame_bytes = (
        spec.layers
        * spec.conv_dim
        * spec.page_tokens
        * spec.conv_dtype.itemsize
    )
    state_bytes = (
        spec.layers
        * spec.heads_v
        * spec.head_dim
        * spec.head_dim
        * spec.gate_dtype.itemsize
    )
    return max(1, (state_bytes + frame_bytes - 1) // frame_bytes)


@dataclass(frozen=True)
class ReplaySSMConvReplayHotArenaReport:
    frame_capacity: int
    frame_bytes: int
    state_capacity: int
    state_frames: int
    reserved_hot_frames: int
    free_hot_frames: int
    reserved_state_slots: int
    free_state_slots: int
    largest_state_aligned_free_group: int
    backing_bytes: int


class ReplaySSMConvReplayHotArena:
    """Fixed-address typed views over one dominant-payload byte arena.

    State temporal occupies one aligned group of hot frames sized from the
    model geometry. Factor conv_inputs pages occupy individual hot frames. A
    frame is never owned by both representations at the same time.
    """

    def __init__(
        self,
        *,
        frame_capacity: int,
        spec,
        device: torch.device | str,
        protected_state_slots: int | None = None,
    ) -> None:
        if frame_capacity < 1:
            raise ValueError("HotArena frame capacity must be positive")
        self.spec = spec
        self.frame_capacity = frame_capacity
        self.frame_bytes = (
            spec.layers
            * spec.conv_dim
            * spec.page_tokens
            * spec.conv_dtype.itemsize
        )
        state_bytes = (
            spec.layers
            * spec.heads_v
            * spec.head_dim
            * spec.head_dim
            * spec.gate_dtype.itemsize
        )
        self.state_frames = state_hot_frame_count(spec)
        self.state_capacity = frame_capacity // self.state_frames
        self.protected_state_slots = (
            self.state_capacity
            if protected_state_slots is None
            else int(protected_state_slots)
        )
        if not 0 <= self.protected_state_slots <= self.state_capacity:
            raise ValueError("HotArena protected State capacity is out of range")
        self.backing = torch.empty(
            frame_capacity * self.frame_bytes,
            dtype=torch.uint8,
            device=device,
        )
        self._frame_owners: dict[int, tuple[str, int]] = {}
        self._full_group_mask = (1 << self.state_frames) - 1
        self._group_free_masks = [
            (1 << min(self.state_frames, frame_capacity - start)) - 1
            for start in range(0, frame_capacity, self.state_frames)
        ]
        self._available_state_slot_mask = (1 << self.state_capacity) - 1

        conv_shape = (
            frame_capacity,
            spec.layers,
            spec.conv_dim,
            spec.page_tokens,
        )
        conv_stride_elements = (
            spec.layers * spec.conv_dim * spec.page_tokens,
            spec.conv_dim * spec.page_tokens,
            spec.page_tokens,
            1,
        )
        self.factor_conv_inputs = torch.as_strided(
            self.backing.view(spec.conv_dtype),
            conv_shape,
            conv_stride_elements,
        )

        state_shape = (
            spec.layers,
            self.state_capacity,
            spec.heads_v,
            spec.head_dim,
            spec.head_dim,
        )
        one_state_floats = (
            spec.heads_v * spec.head_dim * spec.head_dim
        )
        state_stride = (
            one_state_floats,
            self.state_frames * self.frame_bytes // spec.gate_dtype.itemsize,
            spec.head_dim * spec.head_dim,
            spec.head_dim,
            1,
        )
        self.state_temporal = torch.as_strided(
            self.backing.view(spec.gate_dtype),
            state_shape,
            state_stride,
        )

    def reserve_state(self, slot_id: int) -> bool:
        if not 0 <= slot_id < self.state_capacity:
            raise ValueError("HotArena State slot is out of range")
        frames = self._state_frames(slot_id)
        if not self.state_slot_available(slot_id):
            return False
        for frame in frames:
            self._occupy_frame(frame, ("state", slot_id))
        return True

    def release_state(self, slot_id: int) -> None:
        if not 0 <= slot_id < self.state_capacity:
            raise ValueError("HotArena State slot is out of range")
        expected = ("state", slot_id)
        frames = self._state_frames(slot_id)
        if any(self._frame_owners.get(frame) != expected for frame in frames):
            raise ValueError("HotArena State slot is not fully reserved")
        for frame in frames:
            self._free_frame(frame)

    def clear_states(self) -> None:
        """Release State-owned frames after their ConvWindow borrowers drain."""
        state_frames = [
            frame
            for frame, owner in self._frame_owners.items()
            if owner[0] == "state"
        ]
        for frame in state_frames:
            self._free_frame(frame)

    def reserve_factor_pages(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            raise ValueError("HotArena Factor page count must be positive")
        # Fill fragmented State groups before consuming another aligned group.
        # This preserves as many complete State frame groups as possible.
        free_count = self.frame_capacity - len(self._frame_owners)
        if count > free_count:
            raise ConvReplayCapacityError(
                "HotArena has insufficient free Factor frames",
                reason="hot_frames",
                required=count,
                available=free_count,
            )

        selected: list[int] = []
        # Disjoint aligned groups sort by first frame exactly as by group id.
        partial_groups = sorted(
            (mask.bit_count(), group)
            for group, mask in enumerate(self._group_free_masks)
            if mask and mask != self._full_group_mask
        )
        groups = [group for _, group in partial_groups]
        groups.extend(
            group for group, mask in enumerate(self._group_free_masks)
            if mask == self._full_group_mask and group >= self.protected_state_slots
        )
        for group in groups:
            mask = self._group_free_masks[group]
            while mask and len(selected) < count:
                bit = mask & -mask
                selected.append(group * self.state_frames + bit.bit_length() - 1)
                mask ^= bit
            if len(selected) == count:
                break

        if len(selected) != count:
            raise ConvReplayCapacityError(
                "HotArena Factor allocation would consume an eligible State slot",
                reason="protected_state_slots",
                required=count,
                available=len(selected),
            )
        for frame in selected:
            self._occupy_frame(frame, ("factor", frame))
        return tuple(selected)

    def release_factor_pages(self, frames) -> None:
        for frame in frames:
            frame = int(frame)
            if self._frame_owners.get(frame) != ("factor", frame):
                raise ValueError("HotArena Factor frame is not reserved")
        for frame in frames:
            self._free_frame(int(frame))

    def largest_state_aligned_free_group(self) -> int:
        return self._available_state_slot_mask.bit_count()

    @property
    def available_state_slot_mask(self) -> int:
        """Zero-based complete free groups, updated by frame ownership events."""
        return self._available_state_slot_mask

    def state_slot_available(self, slot_id: int) -> bool:
        """Check one zero-based aligned State group without reserving it."""
        if not 0 <= slot_id < self.state_capacity:
            raise ValueError("HotArena State slot is out of range")
        return bool(self._available_state_slot_mask & (1 << slot_id))

    def factor_available_frames(self) -> int:
        """Count free frames eligible under the existing Factor reserve policy."""
        free_frames = self.frame_capacity - len(self._frame_owners)
        protected_free_groups = (
            self._available_state_slot_mask & ((1 << self.protected_state_slots) - 1)
        ).bit_count()
        return free_frames - protected_free_groups * self.state_frames

    def _occupy_frame(self, frame: int, owner: tuple[str, int]) -> None:
        self._frame_owners[frame] = owner
        group, offset = divmod(frame, self.state_frames)
        self._group_free_masks[group] &= ~(1 << offset)
        self._available_state_slot_mask &= ~(1 << group)

    def _free_frame(self, frame: int) -> None:
        del self._frame_owners[frame]
        group, offset = divmod(frame, self.state_frames)
        self._group_free_masks[group] |= 1 << offset
        if group < self.state_capacity and self._group_free_masks[group] == self._full_group_mask:
            self._available_state_slot_mask |= 1 << group

    def report(self) -> ReplaySSMConvReplayHotArenaReport:
        reserved_states = sum(
            owner[0] == "state" for owner in self._frame_owners.values()
        ) // self.state_frames
        return ReplaySSMConvReplayHotArenaReport(
            frame_capacity=self.frame_capacity,
            frame_bytes=self.frame_bytes,
            state_capacity=self.state_capacity,
            state_frames=self.state_frames,
            reserved_hot_frames=len(self._frame_owners),
            free_hot_frames=self.frame_capacity - len(self._frame_owners),
            reserved_state_slots=reserved_states,
            free_state_slots=self.state_capacity - reserved_states,
            largest_state_aligned_free_group=(
                self.largest_state_aligned_free_group()
            ),
            backing_bytes=self.backing.numel(),
        )

    def _state_frames(self, slot_id: int) -> range:
        start = slot_id * self.state_frames
        return range(start, start + self.state_frames)
