"""Fixed storage and device metadata for Arm C installation graphs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorRef,
    ReplaySSMConvReplayPhysicalFactorPool,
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
    capture_offset: torch.Tensor
    page_count: torch.Tensor
    destination_slots: torch.Tensor
    gate_destination_slots: torch.Tensor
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
        if not 0 < max_tokens <= 256:
            raise ValueError("ConvReplay install Graph supports 1-256 tokens")
        max_pages = (max_tokens + spec.page_tokens - 1) // spec.page_tokens
        device = torch.device(device)
        return cls(
            spec=spec,
            max_tokens=max_tokens,
            max_pages=max_pages,
            capture_enabled=torch.zeros(1, dtype=torch.int32, device=device),
            valid_tokens=torch.zeros(1, dtype=torch.int32, device=device),
            capture_offset=torch.zeros(1, dtype=torch.int32, device=device),
            page_count=torch.zeros(1, dtype=torch.int32, device=device),
            destination_slots=torch.full(
                (max_pages,), -1, dtype=torch.int64, device=device
            ),
            gate_destination_slots=torch.full(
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
                self.capture_offset,
                self.page_count,
                self.destination_slots,
                self.gate_destination_slots,
                self.generation,
                self.source_state_slot,
            )
        )

    def prepare(
        self,
        *,
        valid_tokens: int,
        destination_slots: list[int] | tuple[int, ...] | torch.Tensor,
        gate_destination_slots: list[int] | tuple[int, ...] | torch.Tensor | None = None,
        generation: int,
        source_state_slot: int,
        capture_offset: int = 0,
    ) -> None:
        if self.prepared:
            raise RuntimeError("ConvReplay install Graph already has a pending install")
        if not 0 < valid_tokens <= self.max_tokens:
            raise ValueError("ConvReplay install length exceeds Graph capacity")
        if capture_offset < 0:
            raise ValueError("ConvReplay capture offset must be non-negative")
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
        gate_slots = (
            slots
            if gate_destination_slots is None
            else torch.as_tensor(
                gate_destination_slots,
                dtype=torch.int64,
                device=self.destination_slots.device,
            ).flatten()
        )
        if gate_slots.shape != slots.shape or bool((gate_slots < 0).any()):
            raise ValueError("ConvReplay gate destination slots are invalid")

        self.conv_inputs.zero_()
        self.base_conv.zero_()
        self.factor_g.zero_()
        self.factor_beta.zero_()
        self.destination_slots.fill_(-1)
        self.gate_destination_slots.fill_(-1)
        self.destination_slots[:expected_pages].copy_(slots)
        self.gate_destination_slots[:expected_pages].copy_(gate_slots)
        self.valid_tokens.fill_(valid_tokens)
        self.capture_offset.fill_(capture_offset)
        self.page_count.fill_(expected_pages)
        self.generation.fill_(generation)
        self.source_state_slot.fill_(source_state_slot)
        self.capture_enabled.fill_(1)
        self.prepared = True

    def reset(self) -> None:
        self.capture_enabled.zero_()
        self.valid_tokens.zero_()
        self.capture_offset.zero_()
        self.page_count.zero_()
        self.destination_slots.fill_(-1)
        self.gate_destination_slots.fill_(-1)
        self.generation.fill_(-1)
        self.source_state_slot.fill_(-1)
        self.prepared = False


@triton.jit
def _scatter_conv_pages(
    staging,
    pool,
    capture_enabled,
    valid_tokens,
    page_count,
    destination_slots,
    staging_s0: tl.constexpr,
    staging_s1: tl.constexpr,
    staging_s2: tl.constexpr,
    pool_s0: tl.constexpr,
    pool_s1: tl.constexpr,
    pool_s2: tl.constexpr,
    pool_s3: tl.constexpr,
    LAYERS: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = index % MAX_TOKENS
    channel = (index // MAX_TOKENS) % WIDTH
    layer = index // (MAX_TOKENS * WIDTH)
    page = token // PAGE_TOKENS
    within_page = token % PAGE_TOKENS
    enabled = tl.load(capture_enabled) != 0
    valid = tl.load(valid_tokens)
    pages = tl.load(page_count)
    mask = (
        enabled
        & (layer < LAYERS)
        & (channel < WIDTH)
        & (token < valid)
        & (page < pages)
    )
    slot = tl.load(destination_slots + page, mask=mask, other=0).to(tl.int64)
    value = tl.load(
        staging
        + layer * staging_s0
        + channel * staging_s1
        + token * staging_s2,
        mask=mask,
        other=0,
    )
    tl.store(
        pool
        + slot * pool_s0
        + layer * pool_s1
        + channel * pool_s2
        + within_page * pool_s3,
        value,
        mask=mask,
    )


@triton.jit
def _scatter_gate_pages(
    staging_g,
    staging_beta,
    pool_g,
    pool_beta,
    capture_enabled,
    valid_tokens,
    page_count,
    destination_slots,
    staging_g_s0: tl.constexpr,
    staging_g_s1: tl.constexpr,
    staging_g_s2: tl.constexpr,
    staging_beta_s0: tl.constexpr,
    staging_beta_s1: tl.constexpr,
    staging_beta_s2: tl.constexpr,
    pool_g_s0: tl.constexpr,
    pool_g_s1: tl.constexpr,
    pool_g_s2: tl.constexpr,
    pool_g_s3: tl.constexpr,
    pool_beta_s0: tl.constexpr,
    pool_beta_s1: tl.constexpr,
    pool_beta_s2: tl.constexpr,
    pool_beta_s3: tl.constexpr,
    LAYERS: tl.constexpr,
    HEADS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = index % MAX_TOKENS
    head = (index // MAX_TOKENS) % HEADS
    layer = index // (MAX_TOKENS * HEADS)
    page = token // PAGE_TOKENS
    within_page = token % PAGE_TOKENS
    enabled = tl.load(capture_enabled) != 0
    valid = tl.load(valid_tokens)
    pages = tl.load(page_count)
    mask = (
        enabled
        & (layer < LAYERS)
        & (head < HEADS)
        & (token < valid)
        & (page < pages)
    )
    slot = tl.load(destination_slots + page, mask=mask, other=0).to(tl.int64)
    g_value = tl.load(
        staging_g
        + layer * staging_g_s0
        + head * staging_g_s1
        + token * staging_g_s2,
        mask=mask,
        other=0,
    )
    beta_value = tl.load(
        staging_beta
        + layer * staging_beta_s0
        + head * staging_beta_s1
        + token * staging_beta_s2,
        mask=mask,
        other=0,
    )
    tl.store(
        pool_g
        + slot * pool_g_s0
        + layer * pool_g_s1
        + head * pool_g_s2
        + within_page * pool_g_s3,
        g_value,
        mask=mask,
    )
    tl.store(
        pool_beta
        + slot * pool_beta_s0
        + layer * pool_beta_s1
        + head * pool_beta_s2
        + within_page * pool_beta_s3,
        beta_value,
        mask=mask,
    )


@triton.jit
def _scatter_base_pages(
    staging_conv,
    staging_base,
    pool_base,
    capture_enabled,
    page_count,
    destination_slots,
    staging_conv_s0: tl.constexpr,
    staging_conv_s1: tl.constexpr,
    staging_conv_s2: tl.constexpr,
    staging_base_s0: tl.constexpr,
    staging_base_s1: tl.constexpr,
    staging_base_s2: tl.constexpr,
    pool_s0: tl.constexpr,
    pool_s1: tl.constexpr,
    pool_s2: tl.constexpr,
    pool_s3: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    LAYERS: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    window_index = index % WINDOW
    channel = (index // WINDOW) % WIDTH
    layer = (index // (WINDOW * WIDTH)) % LAYERS
    page = index // (WINDOW * WIDTH * LAYERS)
    enabled = tl.load(capture_enabled) != 0
    pages = tl.load(page_count)
    mask = (
        enabled
        & (page < pages)
        & (layer < LAYERS)
        & (channel < WIDTH)
    )
    slot = tl.load(destination_slots + page, mask=mask, other=0).to(tl.int64)
    predecessor = page * PAGE_TOKENS - WINDOW + window_index
    first_value = tl.load(
        staging_base
        + layer * staging_base_s0
        + channel * staging_base_s1
        + window_index * staging_base_s2,
        mask=mask & (page == 0),
        other=0,
    )
    later_value = tl.load(
        staging_conv
        + layer * staging_conv_s0
        + channel * staging_conv_s1
        + predecessor * staging_conv_s2,
        mask=mask & (page > 0),
        other=0,
    )
    value = tl.where(page == 0, first_value, later_value)
    tl.store(
        pool_base
        + slot * pool_s0
        + layer * pool_s1
        + channel * pool_s2
        + window_index * pool_s3,
        value,
        mask=mask,
    )


def scatter_staging_to_pool(
    *,
    state: ReplaySSMConvReplayInstallGraphState,
    pool: ReplaySSMConvReplayPhysicalFactorPool,
) -> None:
    """Scatter fixed staging into device-selected shared-pool page slots."""
    spec = state.spec
    _scatter_conv_pages[
        (triton.cdiv(spec.layers * spec.conv_dim * state.max_tokens, 256),)
    ](
        state.conv_inputs,
        pool.conv_inputs,
        state.capture_enabled,
        state.valid_tokens,
        state.page_count,
        state.destination_slots,
        *state.conv_inputs.stride(),
        *pool.conv_inputs.stride(),
        spec.layers,
        spec.conv_dim,
        state.max_tokens,
        spec.page_tokens,
        256,
    )
    _scatter_gate_pages[
        (triton.cdiv(spec.layers * spec.heads_v * state.max_tokens, 256),)
    ](
        state.factor_g,
        state.factor_beta,
        pool.factor_g,
        pool.factor_beta,
        state.capture_enabled,
        state.valid_tokens,
        state.page_count,
        state.gate_destination_slots,
        *state.factor_g.stride(),
        *state.factor_beta.stride(),
        *pool.factor_g.stride(),
        *pool.factor_beta.stride(),
        spec.layers,
        spec.heads_v,
        state.max_tokens,
        spec.page_tokens,
        256,
    )
    if not pool.uses_shared_conv_windows:
        _scatter_base_pages[
            (
                triton.cdiv(
                    state.max_pages
                    * spec.layers
                    * spec.conv_dim
                    * spec.conv_window,
                    256,
                ),
            )
        ](
            state.conv_inputs,
            state.base_conv,
            pool.base_conv,
            state.capture_enabled,
            state.page_count,
            state.destination_slots,
            *state.conv_inputs.stride(),
            *state.base_conv.stride(),
            *pool.base_conv.stride(),
            state.max_pages,
            spec.layers,
            spec.conv_dim,
            spec.conv_window,
            spec.page_tokens,
            256,
        )


def capture_staging_scatter_graph(
    *,
    state: ReplaySSMConvReplayInstallGraphState,
    pool: ReplaySSMConvReplayPhysicalFactorPool,
) -> torch.cuda.CUDAGraph:
    """Pre-capture the fixed staging-to-shared-pool data path."""
    scatter_staging_to_pool(state=state, pool=pool)
    torch.cuda.synchronize(device=state.conv_inputs.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scatter_staging_to_pool(state=state, pool=pool)
    torch.cuda.synchronize(device=state.conv_inputs.device)
    return graph


def install_staging_to_pool(
    *,
    state: ReplaySSMConvReplayInstallGraphState,
    pool: ReplaySSMConvReplayPhysicalFactorPool,
    ref: ReplaySSMConvReplayFactorRef,
) -> None:
    """Pack fixed token-major staging into reserved shared-pool pages."""
    if not state.prepared:
        raise RuntimeError("ConvReplay install staging is not prepared")
    if pool.spec != state.spec:
        raise ValueError("ConvReplay staging and shared-pool specs differ")
    page_count = len(ref.pages)
    if not 0 < page_count <= state.max_pages:
        raise ValueError("ConvReplay reserved page count is outside staging capacity")
    if ref.token_length > state.max_tokens:
        raise ValueError("ConvReplay Factor span exceeds staging capacity")

    slots = state.destination_slots[:page_count]
    gate_slots = state.gate_destination_slots[:page_count]
    padded_tokens = page_count * state.spec.page_tokens
    conv_pages = (
        state.conv_inputs[:, :, :padded_tokens]
        .reshape(
            state.spec.layers,
            state.spec.conv_dim,
            page_count,
            state.spec.page_tokens,
        )
        .permute(2, 0, 1, 3)
        .contiguous()
    )
    g_pages = (
        state.factor_g[:, :, :padded_tokens]
        .reshape(
            state.spec.layers,
            state.spec.heads_v,
            page_count,
            state.spec.page_tokens,
        )
        .permute(2, 0, 1, 3)
        .contiguous()
    )
    beta_pages = (
        state.factor_beta[:, :, :padded_tokens]
        .reshape(
            state.spec.layers,
            state.spec.heads_v,
            page_count,
            state.spec.page_tokens,
        )
        .permute(2, 0, 1, 3)
        .contiguous()
    )
    pool.conv_inputs.index_copy_(0, slots, conv_pages)
    pool.factor_g.index_copy_(0, gate_slots, g_pages)
    pool.factor_beta.index_copy_(0, gate_slots, beta_pages)

    if not pool.uses_shared_conv_windows:
        pool.base_conv.index_copy_(0, slots[:1], state.base_conv.unsqueeze(0))
        for page_index in range(1, page_count):
            start = page_index * state.spec.page_tokens
            pool.base_conv.index_copy_(
                0,
                slots[page_index : page_index + 1],
                state.conv_inputs[
                    :, :, start - state.spec.conv_window : start
                ].unsqueeze(0),
            )
