"""Shared Conv windows for persistent Arm C States and Factor chains."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import torch


@dataclass(frozen=True, order=True)
class ReplaySSMConvReplayWindowId:
    namespace: str
    token_length: int
    slot: int
    generation: int


@dataclass(frozen=True)
class ReplaySSMConvReplayWindowReport:
    capacity: int
    live_windows: int
    free_slots: int
    borrowers: int
    window_bytes: int


class ReplaySSMConvReplayConvWindowPool:
    """Own one immutable source Conv window per logical State position.

    A State owns Wp. Every Factor[p,q] borrows the same Wp instead of storing
    one base_conv tensor per physical page.
    """

    def __init__(
        self,
        *,
        capacity: int,
        layers: int,
        conv_dim: int,
        conv_window: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        if capacity < 1:
            raise ValueError("ConvWindowPool capacity must be positive")
        if min(layers, conv_dim, conv_window) < 1:
            raise ValueError("ConvWindowPool dimensions must be positive")
        self.capacity = capacity
        self.windows = torch.zeros(
            (capacity, layers, conv_dim, conv_window),
            dtype=dtype,
            device=device,
        )
        self._free_slots = list(range(capacity))
        self._generation_counters: dict[tuple[str, int], int] = {}
        self._live: dict[ReplaySSMConvReplayWindowId, None] = {}
        self._by_logical_key: dict[tuple[str, int], ReplaySSMConvReplayWindowId] = {}
        self._borrowers: dict[ReplaySSMConvReplayWindowId, int] = {}

    def publish_state_window(
        self,
        *,
        namespace: str,
        token_length: int,
        window: torch.Tensor,
    ) -> ReplaySSMConvReplayWindowId:
        key = namespace, token_length
        existing = self._by_logical_key.get(key)
        if existing is not None:
            if not torch.equal(self.window(existing), window):
                raise ValueError("ConvWindow content changed at the same State")
            return existing
        if not self._free_slots:
            raise RuntimeError("ConvWindowPool is exhausted")
        if window.shape != self.windows.shape[1:]:
            raise ValueError("ConvWindow shape mismatch")
        if window.dtype != self.windows.dtype or window.device != self.windows.device:
            raise ValueError("ConvWindow dtype or device mismatch")

        slot = self._free_slots.pop(0)
        generation = self._generation_counters.get(key, 0) + 1
        self._generation_counters[key] = generation
        ref = ReplaySSMConvReplayWindowId(*key, slot, generation)
        self.windows[slot].copy_(window)
        self._live[ref] = None
        self._by_logical_key[key] = ref
        self._borrowers[ref] = 0
        return ref

    def reserve_state_slot(self, state_slot_id: int) -> None:
        if not 1 <= state_slot_id <= self.capacity:
            raise ValueError("ConvWindow State slot is out of range")
        slot = state_slot_id - 1
        if slot not in self._free_slots:
            raise RuntimeError("ConvWindow State slot is already reserved")
        self._free_slots.remove(slot)

    def publish_state_window_at_state_slot(
        self,
        *,
        namespace: str,
        token_length: int,
        state_slot_id: int,
        window: torch.Tensor,
    ) -> ReplaySSMConvReplayWindowId:
        if not 1 <= state_slot_id <= self.capacity:
            raise ValueError("ConvWindow State slot is out of range")
        slot = state_slot_id - 1
        key = namespace, token_length
        existing = self._by_logical_key.get(key)
        if existing is not None:
            if existing.slot != slot or not torch.equal(self.window(existing), window):
                raise ValueError("ConvWindow State publication conflicts")
            return existing
        if slot in self._free_slots:
            self._free_slots.remove(slot)
        elif any(ref.slot == slot for ref in self._live):
            raise RuntimeError("ConvWindow State slot is already reserved")
        if window.shape != self.windows.shape[1:]:
            raise ValueError("ConvWindow shape mismatch")
        if window.dtype != self.windows.dtype or window.device != self.windows.device:
            raise ValueError("ConvWindow dtype or device mismatch")
        generation = self._generation_counters.get(key, 0) + 1
        self._generation_counters[key] = generation
        ref = ReplaySSMConvReplayWindowId(*key, slot, generation)
        self.windows[slot].copy_(window)
        self._live[ref] = None
        self._by_logical_key[key] = ref
        self._borrowers[ref] = 0
        return ref

    def release_state_slot(self, state_slot_id: int) -> None:
        if not 1 <= state_slot_id <= self.capacity:
            raise ValueError("ConvWindow State slot is out of range")
        slot = state_slot_id - 1
        ref = next((item for item in self._live if item.slot == slot), None)
        if ref is None:
            # A reserved State can be cancelled, or used without publishing
            # a logical window for Factor borrowers (State-only mode).
            if slot not in self._free_slots:
                self._free_slots.append(slot)
            return
        if self._borrowers[ref]:
            raise RuntimeError("cannot release a State ConvWindow with borrowers")
        self.retire_window(ref)

    def clear_state_windows(self) -> None:
        """Clear State windows after all Factor borrowers have been retired."""
        if any(self._borrowers.values()):
            raise RuntimeError("cannot clear ConvWindows with borrowers")
        self._live.clear()
        self._by_logical_key.clear()
        self._borrowers.clear()
        self._free_slots = list(range(self.capacity))

    def borrow_source_window(
        self,
        *,
        namespace: str,
        token_length: int,
    ) -> ReplaySSMConvReplayWindowId:
        ref = self._by_logical_key.get((namespace, token_length))
        if ref is None:
            raise KeyError(
                f"ConvWindow source State {namespace}@{token_length} is not live"
            )
        self._borrowers[ref] += 1
        return ref

    def release_borrower(self, ref: ReplaySSMConvReplayWindowId) -> None:
        self._validate(ref)
        if self._borrowers[ref] == 0:
            raise ValueError("ConvWindow borrower released twice")
        self._borrowers[ref] -= 1

    def retire_window(self, ref: ReplaySSMConvReplayWindowId) -> None:
        self._validate(ref)
        if self._borrowers[ref]:
            raise RuntimeError("cannot retire a ConvWindow with borrowers")
        del self._live[ref]
        del self._by_logical_key[(ref.namespace, ref.token_length)]
        del self._borrowers[ref]
        self._free_slots.append(ref.slot)

    def window(self, ref: ReplaySSMConvReplayWindowId) -> torch.Tensor:
        self._validate(ref)
        return self.windows[ref.slot]

    def is_live(self, ref: Hashable) -> bool:
        return ref in self._live

    def borrower_count(self, ref: ReplaySSMConvReplayWindowId) -> int:
        self._validate(ref)
        return self._borrowers[ref]

    def report(self) -> ReplaySSMConvReplayWindowReport:
        return ReplaySSMConvReplayWindowReport(
            capacity=self.capacity,
            live_windows=len(self._live),
            free_slots=len(self._free_slots),
            borrowers=sum(self._borrowers.values()),
            window_bytes=self.windows.numel() * self.windows.element_size(),
        )

    def _validate(self, ref: ReplaySSMConvReplayWindowId) -> None:
        if ref not in self._live:
            raise ValueError("stale or retired ConvWindow reference")
