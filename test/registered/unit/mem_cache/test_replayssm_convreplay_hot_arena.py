"""Tests for the typed ConvReplay HotArena allocator."""

import pytest

from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    STATE_HOT_FRAMES,
    ReplaySSMConvReplayHotArena,
)


def _spec():
    return ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=4,
        heads_v=1,
        head_dim=16,
    )


def test_factor_pages_preserve_eligible_state_slots():
    arena = ReplaySSMConvReplayHotArena(
        frame_capacity=6 * STATE_HOT_FRAMES,
        spec=_spec(),
        device="cpu",
        protected_state_slots=4,
    )
    for slot_id in (3, 2, 1):
        assert arena.reserve_state(slot_id)

    factor_frames = arena.reserve_factor_pages(4)

    assert len(factor_frames) == 4
    assert arena.reserve_state(0)
    # The spare physical group outside the protected State window may remain
    # aligned, but the logical State pool of four slots cannot address it.
    assert arena.largest_state_aligned_free_group() == 1


def test_non_byte_equal_state_uses_padded_frame_group():
    spec = ReplaySSMConvReplayTensorSpec(
        layers=36,
        conv_dim=1536,
        heads_v=8,
        head_dim=128,
    )
    arena = ReplaySSMConvReplayHotArena(
        frame_capacity=24,
        spec=spec,
        device="cpu",
        protected_state_slots=2,
    )

    assert arena.state_frames == 11
    assert arena.state_capacity == 2
    assert arena.reserve_state(0)
    assert arena.reserve_state(1)


def test_runtime_capacity_uses_model_specific_state_frames():
    from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
        state_hot_frame_count,
    )

    spec = ReplaySSMConvReplayTensorSpec(
        layers=36,
        conv_dim=1536,
        heads_v=8,
        head_dim=128,
    )

    assert state_hot_frame_count(spec) == 11
