"""Hot-byte arena shared by Arm C State temporal and Factor conv inputs."""

from __future__ import annotations

from dataclasses import dataclass

import torch


STATE_HOT_FRAMES = 8


@dataclass(frozen=True)
class ReplaySSMConvReplayHotArenaReport:
    frame_capacity: int
    frame_bytes: int
    state_capacity: int
    reserved_hot_frames: int
    free_hot_frames: int
    reserved_state_slots: int
    free_state_slots: int
    largest_state_aligned_free_group: int
    backing_bytes: int


class ReplaySSMConvReplayHotArena:
    """Fixed-address typed views over one dominant-payload byte arena.

    State temporal occupies one aligned group of eight hot frames. Factor
    conv_inputs pages occupy individual hot frames. A frame is never owned by
    both representations at the same time.
    """

    def __init__(
        self,
        *,
        frame_capacity: int,
        spec,
        device: torch.device | str,
    ) -> None:
        if frame_capacity % STATE_HOT_FRAMES or frame_capacity < STATE_HOT_FRAMES:
            raise ValueError(
                "HotArena frame capacity must be a positive multiple of eight"
            )
        self.spec = spec
        self.frame_capacity = frame_capacity
        self.state_capacity = frame_capacity // STATE_HOT_FRAMES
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
        if STATE_HOT_FRAMES * self.frame_bytes != state_bytes:
            raise ValueError("HotArena State and Factor payloads are not byte-equal")
        self.backing = torch.empty(
            frame_capacity * self.frame_bytes,
            dtype=torch.uint8,
            device=device,
        )
        self._frame_owners: dict[int, tuple[str, int]] = {}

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
            STATE_HOT_FRAMES * self.frame_bytes // spec.gate_dtype.itemsize,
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
        if any(frame in self._frame_owners for frame in frames):
            return False
        for frame in frames:
            self._frame_owners[frame] = ("state", slot_id)
        return True

    def release_state(self, slot_id: int) -> None:
        if not 0 <= slot_id < self.state_capacity:
            raise ValueError("HotArena State slot is out of range")
        expected = ("state", slot_id)
        frames = self._state_frames(slot_id)
        if any(self._frame_owners.get(frame) != expected for frame in frames):
            raise ValueError("HotArena State slot is not fully reserved")
        for frame in frames:
            del self._frame_owners[frame]

    def reserve_factor_pages(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            raise ValueError("HotArena Factor page count must be positive")
        free = tuple(
            frame
            for frame in range(self.frame_capacity)
            if frame not in self._frame_owners
        )
        if count > len(free):
            raise RuntimeError("HotArena has insufficient free Factor frames")
        selected = free[:count]
        for frame in selected:
            self._frame_owners[frame] = ("factor", frame)
        return selected

    def release_factor_pages(self, frames) -> None:
        for frame in frames:
            frame = int(frame)
            if self._frame_owners.get(frame) != ("factor", frame):
                raise ValueError("HotArena Factor frame is not reserved")
        for frame in frames:
            del self._frame_owners[int(frame)]

    def largest_state_aligned_free_group(self) -> int:
        free_groups = 0
        for slot in range(self.state_capacity):
            if all(
                frame not in self._frame_owners
                for frame in self._state_frames(slot)
            ):
                free_groups += 1
        return free_groups

    def report(self) -> ReplaySSMConvReplayHotArenaReport:
        reserved_states = sum(
            owner[0] == "state" for owner in self._frame_owners.values()
        ) // STATE_HOT_FRAMES
        return ReplaySSMConvReplayHotArenaReport(
            frame_capacity=self.frame_capacity,
            frame_bytes=self.frame_bytes,
            state_capacity=self.state_capacity,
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
        start = slot_id * STATE_HOT_FRAMES
        return range(start, start + STATE_HOT_FRAMES)
