"""Typed State/Factor storage construction and physical admission queries."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from sglang.srt.mem_cache.replayssm_convreplay_conv_window import (
    ReplaySSMConvReplayConvWindowPool,
)
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayPhysicalFactorPool,
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ReplaySSMConvReplayHotArena,
    state_hot_frame_count,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_state_store import (
    ReplaySSMConvReplayHotStateStore,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMStateReplicaPool


@dataclass(frozen=True)
class SharedStorageConfig:
    frame_capacity: int
    state_capacity: int
    factor_page_capacity: int
    protected_state_slots: int = 0

    def __post_init__(self) -> None:
        for name, minimum in (
            ("frame_capacity", 1),
            ("state_capacity", 1),
            ("factor_page_capacity", 0),
            ("protected_state_slots", 0),
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.protected_state_slots > self.state_capacity:
            raise ValueError("protected State capacity exceeds the State window capacity")


class ConvReplaySharedStorage:
    """Own fixed-address typed pools over one shared dominant-payload arena.

    The requested State capacity sizes ConvWindows; the typed State pool keeps
    HotStateStore's existing min(window capacity, physical State capacity).
    Factor page capacity sizes auxiliary tensors and may exceed the arena's
    physical availability. Admission queries never reserve or evict objects.
    """

    def __init__(
        self,
        config: SharedStorageConfig,
        *,
        spec: ReplaySSMConvReplayTensorSpec,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
    ) -> None:
        if not isinstance(config, SharedStorageConfig):
            raise TypeError("config must be a SharedStorageConfig")
        if spec.head_dim < 1:
            raise ValueError("State head dimension must be positive")
        physical_states = config.frame_capacity // state_hot_frame_count(spec)
        if physical_states < 1:
            raise ValueError("shared storage must fit at least one complete State")
        if config.protected_state_slots > min(config.state_capacity, physical_states):
            raise ValueError("protected State capacity exceeds physical State capacity")
        temporal_shape = (spec.layers, spec.heads_v, spec.head_dim, spec.head_dim)
        if (
            active_temporal.ndim != 5
            or (active_temporal.shape[0], *active_temporal.shape[2:]) != temporal_shape
        ):
            raise ValueError("active State temporal geometry mismatch")
        if active_temporal.dtype != spec.gate_dtype:
            raise ValueError("active State temporal dtype mismatch")
        if len(active_conv) != 1:
            raise ValueError("ConvReplay shared State requires one conv tensor")
        conv = active_conv[0]
        if conv.shape != (
            spec.layers,
            active_temporal.shape[1],
            spec.conv_dim,
            spec.conv_window,
        ):
            raise ValueError("active State conv geometry mismatch")
        if conv.device != active_temporal.device:
            raise ValueError("active State conv device mismatch")

        self.config = config
        self.spec = spec
        device = active_temporal.device
        self.arena = ReplaySSMConvReplayHotArena(
            frame_capacity=config.frame_capacity,
            spec=spec,
            device=device,
            protected_state_slots=config.protected_state_slots,
        )
        self.windows = ReplaySSMConvReplayConvWindowPool(
            capacity=config.state_capacity,
            layers=spec.layers,
            conv_dim=spec.conv_dim,
            conv_window=spec.conv_window,
            dtype=conv.dtype,
            device=device,
        )
        self.state_store = ReplaySSMConvReplayHotStateStore(
            arena=self.arena, windows=self.windows
        )
        self.states = ReplaySSMStateReplicaPool(
            capacity=self.state_store.state_capacity,
            active_temporal=active_temporal,
            active_conv=active_conv,
            shared_store=self.state_store,
        )
        self.factors = ReplaySSMConvReplayPhysicalFactorPool(
            page_capacity=config.factor_page_capacity,
            spec=spec,
            device=device,
            conv_window_pool=self.windows,
            hot_arena=self.arena,
        )

    def factor_available_pages(self) -> int:
        """Return pages backed by both free auxiliary slots and eligible frames."""
        return min(self.factors.available_pages, self.arena.factor_available_frames())

    def state_available_slots(self) -> int:
        """Count free typed slots with their complete frame group and window."""
        # Neither legacy pool exposes per-slot availability publicly. Keep this
        # read-only dependency here, without changing their allocation contracts.
        available = self.arena.available_state_slot_mask
        if not available:
            return 0
        window_slots = set(self.windows._free_slots)
        return sum(
            bool(available & (1 << (slot - 1))) and slot - 1 in window_slots
            for slot in self.states._free_slots
        )

    def snapshot(self) -> dict:
        """Report physical occupancy and allocated tensor bytes as JSON values.

        Auxiliary bytes include ConvWindows and Factor gate/beta tensors.
        Active request tensors and Python control-plane metadata are excluded;
        shared temporal/conv views are not charged a second time.
        """
        arena = asdict(self.arena.report())
        windows = asdict(self.windows.report())
        factor_auxiliary_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self.factors.base_conv,
                self.factors.factor_g,
                self.factors.factor_beta,
            )
        )
        auxiliary_bytes = windows["window_bytes"] + factor_auxiliary_bytes
        state_frames = arena["reserved_state_slots"] * arena["state_frames"]
        factor_frames = arena["reserved_hot_frames"] - state_frames
        return {
            "config": asdict(self.config),
            "arena": arena,
            "windows": windows,
            "states": {
                "capacity": self.states.capacity,
                "reserved_slots": self.states.capacity - self.states.available_size(),
                "logical_free_slots": self.states.available_size(),
                "available_slots": self.state_available_slots(),
                "reserved_hot_frames": state_frames,
            },
            "factors": {
                "page_capacity": self.factors.page_capacity,
                "reserved_pages": (
                    self.factors.page_capacity - self.factors.available_pages
                ),
                "logical_free_pages": self.factors.available_pages,
                "available_pages": self.factor_available_pages(),
                "reserved_hot_frames": factor_frames,
                "memory_report": asdict(self.factors.memory_report()),
            },
            "hot_backing_bytes": arena["backing_bytes"],
            "occupied_hot_bytes": arena["reserved_hot_frames"] * arena["frame_bytes"],
            "conv_window_bytes": windows["window_bytes"],
            "factor_auxiliary_bytes": factor_auxiliary_bytes,
            "auxiliary_bytes": auxiliary_bytes,
            "total_allocated_bytes": arena["backing_bytes"] + auxiliary_bytes,
        }
