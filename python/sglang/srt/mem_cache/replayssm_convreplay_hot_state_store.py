"""Shared-store adapter for Arm C HotArena State replicas."""

from __future__ import annotations

from sglang.srt.mem_cache.replayssm_convreplay_conv_window import (
    ReplaySSMConvReplayConvWindowPool,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ReplaySSMConvReplayHotArena,
)


class ReplaySSMConvReplayHotStateStore:
    """Expose HotArena temporal and ConvWindow slots to StateReplicaPool."""

    layout = "convreplay_hot"

    def __init__(
        self,
        *,
        arena: ReplaySSMConvReplayHotArena,
        windows: ReplaySSMConvReplayConvWindowPool,
    ) -> None:
        capacity = min(arena.state_capacity, windows.capacity)
        if capacity < 1:
            raise ValueError("Arm C hot State store capacity must be positive")
        self.arena = arena
        self.windows = windows
        self.state_capacity = capacity
        self.state_temporal = arena.state_temporal[:, :capacity]
        self.state_conv = [windows.windows.permute(1, 0, 2, 3)[:, :capacity]]

    def reserve_available_state(self, free_slots) -> int | None:
        """Reserve the same highest eligible typed slot without failed probes."""
        available = self.arena.available_state_slot_mask
        if not available:
            return None
        slot = max((slot for slot in free_slots if available & (1 << (slot - 1))), default=None)
        if slot is not None and self.reserve_state(slot):
            return slot
        return None

    def reserve_state(self, slot_id: int) -> bool:
        if not 1 <= slot_id <= self.state_capacity:
            raise ValueError("Arm C hot State slot is out of range")
        hot_slot = slot_id - 1
        if not self.arena.reserve_state(hot_slot):
            return False
        try:
            self.windows.reserve_state_slot(slot_id)
        except Exception:
            self.arena.release_state(hot_slot)
            raise
        return True

    def release_state(self, slot_id: int) -> None:
        if not 1 <= slot_id <= self.state_capacity:
            raise ValueError("Arm C hot State slot is out of range")
        hot_slot = slot_id - 1
        self.windows.release_state_slot(slot_id)
        self.arena.release_state(hot_slot)

    def clear_state(self) -> None:
        self.windows.clear_state_windows()
        self.arena.clear_states()
