import pytest
import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.mem_cache.replayssm_prefix_physical_budget import (
    ReplaySSMPrefixObjectBytes,
    gdn_replayssm_prefix_object_bytes,
    partition_replayssm_dram_budget,
    partition_replayssm_prefix_budget,
    partition_replayssm_seed_only_budget,
)


def test_qwen_shape_bytes_include_physical_base_conv_page():
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=4096,
        n_groups=16,
        num_heads=32,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
    )
    params = Mamba2CacheParams(
        shape=shape,
        layers=list(range(24)),
        dtype=type("DType", (), {"conv": torch.bfloat16, "temporal": torch.float32})(),
    )
    sizes = gdn_replayssm_prefix_object_bytes(
        cache_params=params, factor_page_tokens=16
    )
    assert sizes.state == 49.125 * 1024**2
    assert sizes.factor_replica == 15.046875 * 1024**2
    assert sizes.factor_physical_page == 16.171875 * 1024**2


def test_partition_never_exceeds_prefix_budget_and_separates_reserves():
    sizes = ReplaySSMPrefixObjectBytes(49, 15, 16)
    partition = partition_replayssm_prefix_budget(
        requested_bytes=128,
        state_ratio=0.5,
        object_bytes=sizes,
        active_factor_reserve_pages=8,
        staging_factor_reserve_pages=2,
    )
    assert partition.state_capacity == 1
    assert partition.persistent_factor_pages == 4
    assert partition.prefix_reserved_bytes == 113
    assert partition.unallocated_prefix_bytes == 15
    assert partition.total_factor_pool_pages == 14
    assert partition.factor_sentinel_reserved_bytes == 16
    assert partition.total_device_reserved_bytes == 289


def test_seed_only_budget_allocates_only_complete_states():
    partition = partition_replayssm_seed_only_budget(
        requested_bytes=128,
        state_bytes=49,
    )
    assert partition.state_capacity == 2
    assert partition.state_reserved_bytes == 98
    assert partition.persistent_factor_pages == 0
    assert partition.active_factor_reserve_pages == 0
    assert partition.total_factor_pool_pages == 0
    assert partition.factor_sentinel_reserved_bytes == 0
    assert partition.total_device_reserved_bytes == 98


@pytest.mark.parametrize(
    ("ratio", "expected_states", "expected_factors"),
    [(0.25, 0, 4), (0.5, 0, 4), (0.75, 1, 0)],
)
def test_small_budget_selects_nearest_feasible_typed_partition(
    ratio, expected_states, expected_factors
):
    partition = partition_replayssm_prefix_budget(
        requested_bytes=64,
        state_ratio=ratio,
        object_bytes=ReplaySSMPrefixObjectBytes(49, 15, 16),
        active_factor_reserve_pages=0,
        staging_factor_reserve_pages=0,
    )
    assert partition.state_capacity == expected_states
    assert partition.persistent_factor_pages == expected_factors


def test_dram_partition_uses_replica_bytes_without_hbm_base_conv():
    mib = 1024**2
    partition = partition_replayssm_dram_budget(
        requested_bytes=256 * mib,
        state_ratio=0.5,
        state_bytes=int(49.125 * mib),
        factor_bytes=int(15.046875 * mib),
    )
    assert partition.state_capacity == 3
    assert partition.factor_capacity == 7
    assert partition.reserved_bytes <= partition.requested_bytes
    assert partition.unallocated_bytes == (
        partition.requested_bytes - partition.reserved_bytes
    )
