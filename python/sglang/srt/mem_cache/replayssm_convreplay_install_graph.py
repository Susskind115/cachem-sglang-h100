"""Fixed storage and device metadata for Arm C installation graphs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayTensorSpec,
)


@dataclass
class ReplaySSMConvReplayInstallGraphState:
    """Capture-stable staging and mutable metadata for one pending install."""

    spec: ReplaySSMConvReplayTensorSpec
    max_tokens: int
    max_pages: int
    capture_enabled: torch.Tensor
    valid_tokens: torch.Tensor
    page_count: torch.Tensor
    destination_slots: torch.Tensor
    generation: torch.Tensor
    source_state_slot: torch.Tensor
    conv_inputs: torch.Tensor
    base_conv: torch.Tensor
    factor_g: torch.Tensor
    factor_beta: torch.Tensor
    prepared: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        spec: ReplaySSMConvReplayTensorSpec,
        max_tokens: int,
        device: torch.device | str,
    ) -> ReplaySSMConvReplayInstallGraphState:
        if not 0 < max_tokens <= 128:
            raise ValueError("ConvReplay install Graph supports 1-128 tokens")
        max_pages = (max_tokens + spec.page_tokens - 1) // spec.page_tokens
        device = torch.device(device)
        return cls(
            spec=spec,
            max_tokens=max_tokens,
            max_pages=max_pages,
            capture_enabled=torch.zeros(1, dtype=torch.int32, device=device),
            valid_tokens=torch.zeros(1, dtype=torch.int32, device=device),
            page_count=torch.zeros(1, dtype=torch.int32, device=device),
            destination_slots=torch.full(
                (max_pages,), -1, dtype=torch.int64, device=device
            ),
            generation=torch.full((1,), -1, dtype=torch.int64, device=device),
            source_state_slot=torch.full(
                (1,), -1, dtype=torch.int64, device=device
            ),
            conv_inputs=torch.zeros(
                (spec.layers, spec.conv_dim, max_tokens),
                dtype=spec.conv_dtype,
                device=device,
            ),
            base_conv=torch.zeros(
                (spec.layers, spec.conv_dim, spec.conv_window),
                dtype=spec.conv_dtype,
                device=device,
            ),
            factor_g=torch.zeros(
                (spec.layers, spec.heads_v, max_tokens),
                dtype=spec.gate_dtype,
                device=device,
            ),
            factor_beta=torch.zeros(
                (spec.layers, spec.heads_v, max_tokens),
                dtype=spec.beta_dtype,
                device=device,
            ),
        )

    @property
    def staging_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self.conv_inputs,
                self.base_conv,
                self.factor_g,
                self.factor_beta,
            )
        )

    @property
    def metadata_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                self.capture_enabled,
                self.valid_tokens,
                self.page_count,
                self.destination_slots,
                self.generation,
                self.source_state_slot,
            )
        )

    def prepare(
        self,
        *,
        valid_tokens: int,
        destination_slots: list[int] | tuple[int, ...] | torch.Tensor,
        generation: int,
        source_state_slot: int,
    ) -> None:
        if self.prepared:
            raise RuntimeError("ConvReplay install Graph already has a pending install")
        if not 0 < valid_tokens <= self.max_tokens:
            raise ValueError("ConvReplay install length exceeds Graph capacity")
        slots = torch.as_tensor(
            destination_slots,
            dtype=torch.int64,
            device=self.destination_slots.device,
        ).flatten()
        expected_pages = (
            valid_tokens + self.spec.page_tokens - 1
        ) // self.spec.page_tokens
        if slots.numel() != expected_pages:
            raise ValueError("ConvReplay destination page count does not match span")
        if bool((slots < 0).any()):
            raise ValueError("ConvReplay destination slots must be non-negative")

        self.conv_inputs.zero_()
        self.base_conv.zero_()
        self.factor_g.zero_()
        self.factor_beta.zero_()
        self.destination_slots.fill_(-1)
        self.destination_slots[:expected_pages].copy_(slots)
        self.valid_tokens.fill_(valid_tokens)
        self.page_count.fill_(expected_pages)
        self.generation.fill_(generation)
        self.source_state_slot.fill_(source_state_slot)
        self.capture_enabled.fill_(1)
        self.prepared = True

    def reset(self) -> None:
        self.capture_enabled.zero_()
        self.valid_tokens.zero_()
        self.page_count.zero_()
        self.destination_slots.fill_(-1)
        self.generation.fill_(-1)
        self.source_state_slot.fill_(-1)
        self.prepared = False
