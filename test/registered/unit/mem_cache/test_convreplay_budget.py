"""The bounded online experiment must not obtain unaccounted native States."""

from array import array
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    MatchPrefixParams,
    PrefixMatchEvidence,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ReplaySSMConvReplayHotArena,
)
from sglang.srt.mem_cache.replayssm_convreplay_conv_window import (
    ReplaySSMConvReplayConvWindowPool,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_state_store import (
    ReplaySSMConvReplayHotStateStore,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMStateReplicaPool
from sglang.srt.mem_cache.unified_cache.components import mamba_component
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType
from test_convreplay_plan_transition import runtime_fixture
import test_unified_radix_cache_unittest as fixtures


def test_bounded_cache_publishes_full_kv_without_donating_working_state():
    tree, allocator, pool = fixtures.build_fixture(
        fixtures.TestUnifiedMambaPreserveFullKv.cfg
    )
    free = pool.mamba_allocator.available_size()
    req = fixtures.TestUnifiedMambaPreserveFullKv._make_req(pool)
    params = InsertParams(key=RadixKey(array("q", range(8))), value=allocator.alloc(8))
    component = tree.components[ComponentType.MAMBA]
    with mock.patch.object(
        mamba_component,
        "get_server_args",
        return_value=SimpleNamespace(convreplay_online_cache_budget=18),
    ):
        length = component.prepare_for_caching_req(req, params, 8, True)
    assert length == 8 and params.mamba_planner_managed and params.mamba_value is None
    result = tree.insert(params)
    component.cleanup_after_caching_req(req, True, result, params)
    assert pool.mamba_allocator.available_size() == free
    match = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(8)))))
    assert match.prefix_match_evidence.matched_tokens == 8
    assert len(match.device_indices) == 0
    assert tree.tree_core.component_evictable_size_[ComponentType.MAMBA] == 0


def test_full_kv_demand_does_not_invent_an_external_native_checkpoint():
    manager, _, _ = runtime_fixture()
    manager.model_runner.server_args.convreplay_online_cache_budget = 18
    evidence = PrefixMatchEvidence(320, "tree_end")
    with mock.patch.object(
        manager._online_planner, "observe", return_value=None
    ) as observe:
        manager._observe_online_request(
            list(range(448)), evidence=evidence, native_depth=320
        )
    assert observe.call_args.kwargs["native_depth"] == 0
    assert observe.call_args.kwargs["evidence"] is evidence


def test_eighteen_state_arena_is_shared_and_cannot_overallocate():
    spec = ReplaySSMConvReplayTensorSpec(
        layers=1,
        conv_dim=64,
        heads_v=4,
        head_dim=32,
        conv_window=3,
        beta_dtype=torch.float32,
    )
    arena = ReplaySSMConvReplayHotArena(
        frame_capacity=18 * 8, spec=spec, device="cpu", protected_state_slots=0
    )
    assert arena.state_frames == 8
    for slot in range(10):
        assert arena.reserve_state(slot)
    pages = arena.reserve_factor_pages(64)
    assert arena.report().reserved_hot_frames == 144
    assert not arena.reserve_state(10)
    with pytest.raises(RuntimeError):
        arena.reserve_factor_pages(1)
    arena.release_factor_pages(pages[:8])
    assert arena.reserve_state(10)
    assert arena.report().reserved_hot_frames == 144


@pytest.mark.parametrize("captured", [False, True])
def test_shared_state_slot_without_factor_window_can_be_released(captured):
    spec = ReplaySSMConvReplayTensorSpec(
        layers=1,
        conv_dim=64,
        heads_v=4,
        head_dim=32,
        conv_window=3,
        beta_dtype=torch.float32,
    )
    arena = ReplaySSMConvReplayHotArena(
        frame_capacity=16, spec=spec, device="cpu", protected_state_slots=0
    )
    windows = ReplaySSMConvReplayConvWindowPool(
        capacity=2,
        layers=1,
        conv_dim=64,
        conv_window=3,
        dtype=torch.bfloat16,
        device="cpu",
    )
    store = ReplaySSMConvReplayHotStateStore(arena=arena, windows=windows)
    pool = ReplaySSMStateReplicaPool(
        capacity=2,
        active_temporal=torch.zeros(1, 1, 4, 32, 32),
        active_conv=[torch.zeros(1, 1, 64, 3, dtype=torch.bfloat16)],
        shared_store=store,
    )
    ref = pool.capture(0) if captured else pool.reserve()
    assert ref is not None and arena.report().reserved_hot_frames == 8
    if captured:
        pool.release_cache(ref)
    else:
        pool.discard_reserved(ref)
    assert pool.available_size() == 2 and arena.report().reserved_hot_frames == 0
    assert windows.report().free_slots == 2
