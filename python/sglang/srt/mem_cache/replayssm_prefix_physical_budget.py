"""Startup partitioning for byte-accounted ReplaySSM typed prefix pools."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ReplaySSMPrefixObjectBytes:
    state: int
    factor_replica: int
    factor_physical_page: int

    def __post_init__(self) -> None:
        if min(self.state, self.factor_replica, self.factor_physical_page) < 1:
            raise ValueError("ReplaySSM prefix object bytes must be positive")
        if self.factor_physical_page < self.factor_replica:
            raise ValueError("physical Factor page cannot be smaller than its replica")


@dataclass(frozen=True)
class ReplaySSMPrefixPhysicalBudget:
    requested_bytes: int
    state_ratio: float
    state_capacity: int
    persistent_factor_pages: int
    active_factor_reserve_pages: int
    staging_factor_reserve_pages: int
    state_reserved_bytes: int
    persistent_factor_reserved_bytes: int
    active_factor_reserved_bytes: int
    staging_factor_reserved_bytes: int
    factor_sentinel_reserved_bytes: int
    prefix_reserved_bytes: int
    total_factor_pool_pages: int
    unallocated_prefix_bytes: int
    shared_capacity: bool = False

    @property
    def total_device_reserved_bytes(self) -> int:
        return (
            self.prefix_reserved_bytes
            + self.active_factor_reserved_bytes
            + self.staging_factor_reserved_bytes
            + self.factor_sentinel_reserved_bytes
        )


@dataclass(frozen=True)
class ReplaySSMDRAMPhysicalBudget:
    requested_bytes: int
    state_ratio: float
    state_capacity: int
    factor_capacity: int
    state_reserved_bytes: int
    factor_reserved_bytes: int
    reserved_bytes: int
    unallocated_bytes: int


def gdn_replayssm_prefix_object_bytes(
    *, cache_params, factor_page_tokens: int
) -> ReplaySSMPrefixObjectBytes:
    if factor_page_tokens < 1:
        raise ValueError("Factor page token count must be positive")
    if cache_params.is_kda:
        raise ValueError("Planner V2 physical budget currently supports GDN only")
    layers = len(cache_params.layers)
    hv, value_dim, key_dim = cache_params.shape.temporal
    key_heads = cache_params.shape.num_k_heads_per_tp
    state_bytes = cache_params.mamba_cache_per_req
    temporal_bytes = cache_params.dtype.temporal.itemsize
    conv_bytes = cache_params.dtype.conv.itemsize
    conv_channels = sum(shape[0] for shape in cache_params.shape.conv)
    conv_snapshot_numel = sum(math.prod(shape) for shape in cache_params.shape.conv)
    factor_replica = layers * (
        hv * factor_page_tokens * value_dim * temporal_bytes
        + key_heads * factor_page_tokens * key_dim * temporal_bytes
        + hv * factor_page_tokens * 4
        + conv_channels * factor_page_tokens * conv_bytes
    )
    base_conv = layers * conv_snapshot_numel * conv_bytes
    return ReplaySSMPrefixObjectBytes(
        state=state_bytes,
        factor_replica=factor_replica,
        factor_physical_page=factor_replica + base_conv,
    )


def partition_replayssm_prefix_budget(
    *,
    requested_bytes: int,
    state_ratio: float,
    object_bytes: ReplaySSMPrefixObjectBytes,
    active_factor_reserve_pages: int,
    staging_factor_reserve_pages: int,
) -> ReplaySSMPrefixPhysicalBudget:
    if requested_bytes < 0:
        raise ValueError("ReplaySSM prefix budget must be non-negative")
    if not math.isfinite(state_ratio) or not 0 <= state_ratio <= 1:
        raise ValueError("ReplaySSM State budget ratio must be within [0, 1]")
    if active_factor_reserve_pages < 0 or staging_factor_reserve_pages < 0:
        raise ValueError("ReplaySSM Factor reserve pages must be non-negative")

    candidates = []
    max_states = requested_bytes // object_bytes.state
    for state_capacity in range(max_states + 1):
        state_reserved = state_capacity * object_bytes.state
        factor_pages = (
            requested_bytes - state_reserved
        ) // object_bytes.factor_physical_page
        factor_reserved = factor_pages * object_bytes.factor_physical_page
        used = state_reserved + factor_reserved
        actual_ratio = state_reserved / used if used else 0.0
        candidates.append(
            (
                abs(actual_ratio - state_ratio),
                -used,
                state_capacity,
                factor_pages,
            )
        )
    _error, _negative_used, state_capacity, factor_pages = min(candidates)
    state_reserved = state_capacity * object_bytes.state
    factor_reserved = factor_pages * object_bytes.factor_physical_page
    prefix_reserved = state_reserved + factor_reserved
    active_reserved = active_factor_reserve_pages * object_bytes.factor_physical_page
    staging_reserved = staging_factor_reserve_pages * object_bytes.factor_physical_page
    return ReplaySSMPrefixPhysicalBudget(
        requested_bytes=requested_bytes,
        state_ratio=state_ratio,
        state_capacity=state_capacity,
        persistent_factor_pages=factor_pages,
        active_factor_reserve_pages=active_factor_reserve_pages,
        staging_factor_reserve_pages=staging_factor_reserve_pages,
        state_reserved_bytes=state_reserved,
        persistent_factor_reserved_bytes=factor_reserved,
        active_factor_reserved_bytes=active_reserved,
        staging_factor_reserved_bytes=staging_reserved,
        factor_sentinel_reserved_bytes=object_bytes.factor_physical_page,
        prefix_reserved_bytes=prefix_reserved,
        total_factor_pool_pages=(
            factor_pages + active_factor_reserve_pages + staging_factor_reserve_pages
        ),
        unallocated_prefix_bytes=requested_bytes - prefix_reserved,
    )


def partition_replayssm_shared_prefix_budget(
    *,
    requested_bytes: int,
    state_ratio: float = 1.0,
    object_bytes: ReplaySSMPrefixObjectBytes,
    active_factor_reserve_pages: int,
    staging_factor_reserve_pages: int,
) -> ReplaySSMPrefixPhysicalBudget:
    """Capacity-partition a shared arena without fixing a State/Factor ratio.

    Both category capacities are upper bounds. Runtime interval ownership and
    the planner's total-byte constraint decide how many objects coexist.
    """
    if requested_bytes < 0:
        raise ValueError("ReplaySSM shared prefix budget must be non-negative")
    if active_factor_reserve_pages < 0 or staging_factor_reserve_pages < 0:
        raise ValueError("ReplaySSM Factor reserve pages must be non-negative")
    state_frame = ((object_bytes.state + 65535) // 65536) * 65536
    factor_frame = (
        (object_bytes.factor_physical_page + 65535) // 65536
    ) * 65536
    state_capacity = requested_bytes // state_frame
    factor_pages = requested_bytes // factor_frame
    state_reserved = state_capacity * state_frame
    factor_reserved = factor_pages * factor_frame
    return ReplaySSMPrefixPhysicalBudget(
        requested_bytes=requested_bytes,
        state_ratio=1.0,
        state_capacity=state_capacity,
        persistent_factor_pages=factor_pages,
        active_factor_reserve_pages=active_factor_reserve_pages,
        staging_factor_reserve_pages=staging_factor_reserve_pages,
        state_reserved_bytes=state_reserved,
        persistent_factor_reserved_bytes=factor_reserved,
        active_factor_reserved_bytes=(
            active_factor_reserve_pages * object_bytes.factor_physical_page
        ),
        staging_factor_reserved_bytes=(
            staging_factor_reserve_pages * object_bytes.factor_physical_page
        ),
        factor_sentinel_reserved_bytes=object_bytes.factor_physical_page,
        prefix_reserved_bytes=requested_bytes,
        total_factor_pool_pages=(
            factor_pages + active_factor_reserve_pages + staging_factor_reserve_pages
        ),
        unallocated_prefix_bytes=0,
        shared_capacity=True,
    )


def partition_replayssm_seed_only_budget(
    *, requested_bytes: int, state_bytes: int
) -> ReplaySSMPrefixPhysicalBudget:
    if requested_bytes < 0 or state_bytes < 1:
        raise ValueError("ReplaySSM Seed-only budget requires valid byte counts")
    state_capacity = requested_bytes // state_bytes
    state_reserved = state_capacity * state_bytes
    return ReplaySSMPrefixPhysicalBudget(
        requested_bytes=requested_bytes,
        state_ratio=1.0,
        state_capacity=state_capacity,
        persistent_factor_pages=0,
        active_factor_reserve_pages=0,
        staging_factor_reserve_pages=0,
        state_reserved_bytes=state_reserved,
        persistent_factor_reserved_bytes=0,
        active_factor_reserved_bytes=0,
        staging_factor_reserved_bytes=0,
        factor_sentinel_reserved_bytes=0,
        prefix_reserved_bytes=state_reserved,
        total_factor_pool_pages=0,
        unallocated_prefix_bytes=requested_bytes - state_reserved,
    )


def partition_replayssm_dram_budget(
    *,
    requested_bytes: int,
    state_ratio: float,
    state_bytes: int,
    factor_bytes: int,
) -> ReplaySSMDRAMPhysicalBudget:
    if requested_bytes < 0:
        raise ValueError("ReplaySSM DRAM budget must be non-negative")
    if not math.isfinite(state_ratio) or not 0 <= state_ratio <= 1:
        raise ValueError("ReplaySSM DRAM State ratio must be within [0, 1]")
    if state_bytes < 1 or factor_bytes < 1:
        raise ValueError("ReplaySSM DRAM object bytes must be positive")

    candidates = []
    for state_capacity in range(requested_bytes // state_bytes + 1):
        state_reserved = state_capacity * state_bytes
        factor_capacity = (requested_bytes - state_reserved) // factor_bytes
        factor_reserved = factor_capacity * factor_bytes
        used = state_reserved + factor_reserved
        actual_ratio = state_reserved / used if used else 0.0
        candidates.append(
            (
                abs(actual_ratio - state_ratio),
                -used,
                state_capacity,
                factor_capacity,
            )
        )
    _error, _negative_used, state_capacity, factor_capacity = min(candidates)
    state_reserved = state_capacity * state_bytes
    factor_reserved = factor_capacity * factor_bytes
    reserved = state_reserved + factor_reserved
    return ReplaySSMDRAMPhysicalBudget(
        requested_bytes=requested_bytes,
        state_ratio=state_ratio,
        state_capacity=state_capacity,
        factor_capacity=factor_capacity,
        state_reserved_bytes=state_reserved,
        factor_reserved_bytes=factor_reserved,
        reserved_bytes=reserved,
        unallocated_bytes=requested_bytes - reserved,
    )
