from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers import schedule_batch
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    replayssm_planner_seed_boundary,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_batch_info import ForwardMode


class _Planner:
    def __init__(self):
        self.observations = []

    def observe_request(self, **kwargs):
        self.observations.append(kwargs)


def _req(rid="request", *, matched=16, lexical=None, inflight=0):
    tokens = tuple(range(64))
    return SimpleNamespace(
        rid=rid,
        replayssm_planner_observed=False,
        is_retracted=False,
        inflight_middle_chunks=inflight,
        prefix_indices=tuple(range(matched)),
        replayssm_planner_lexical_matched_tokens=(
            matched if lexical is None else lexical
        ),
        get_fill_ids=lambda: tokens,
        extra_key=None,
    )


def _scheduler():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.replayssm_online_planner = _Planner()
    return scheduler


def test_planner_seed_boundary_is_strictly_before_prompt_end():
    assert replayssm_planner_seed_boundary(410, 64) == 384
    assert replayssm_planner_seed_boundary(256, 64) == 192
    assert replayssm_planner_seed_boundary(257, 64) == 256
    assert replayssm_planner_seed_boundary(63, 64) is None


def test_planner_tracks_pending_desired_state_before_default_seed_boundary():
    calls = []
    runtime = SimpleNamespace(
        match_desired_state_capture=lambda **kwargs: calls.append(kwargs) or 64
    )
    batch = ScheduleBatch.__new__(ScheduleBatch)
    batch.req_to_token_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        alloc_replayssm_seed_track_slot=lambda req: torch.tensor(7),
    )
    req = SimpleNamespace(
        mamba_pool_idx=torch.tensor(3),
        replayssm_prefix_state_binding=None,
        replayssm_planner_lexical_matched_tokens=0,
        replayssm_seed_track_length=None,
        get_fill_ids=lambda: tuple(range(130)),
        extra_key=None,
    )
    args = SimpleNamespace(
        linear_replayssm_prefix_state_stride=64,
        mamba_cache_chunk_size=256,
    )

    with mock.patch.object(schedule_batch, "get_server_args", return_value=args):
        entry = batch._replayssm_planner_seed_prepare_for_extend(
            req, seq_len=130, prefix_len=0
        )

    assert entry.track_mask
    assert entry.track_index == 7
    assert entry.track_seqlen == 65
    assert req.replayssm_seed_track_length == 64
    assert calls == [
        {
            "token_ids": tuple(range(130)),
            "prefix_length": 0,
            "sequence_length": 130,
            "extra_key": None,
        }
    ]


def test_planner_tracks_aligned_lexical_branch_before_default_endpoint_seed():
    runtime = SimpleNamespace(match_desired_state_capture=lambda **kwargs: None)
    batch = ScheduleBatch.__new__(ScheduleBatch)
    batch.req_to_token_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        alloc_replayssm_seed_track_slot=lambda req: torch.tensor(9),
    )
    req = SimpleNamespace(
        mamba_pool_idx=torch.tensor(3),
        replayssm_prefix_state_binding=None,
        replayssm_planner_lexical_matched_tokens=100,
        replayssm_seed_track_length=None,
        get_fill_ids=lambda: tuple(range(130)),
        extra_key=None,
    )
    args = SimpleNamespace(
        linear_replayssm_prefix_state_stride=64,
        mamba_cache_chunk_size=256,
    )

    with mock.patch.object(schedule_batch, "get_server_args", return_value=args):
        entry = batch._replayssm_planner_seed_prepare_for_extend(
            req, seq_len=130, prefix_len=0
        )

    assert entry.track_seqlen == 65
    assert req.replayssm_seed_track_length == 64


def test_mamba_track_routes_convreplay_source_inside_long_extend():
    batch = ScheduleBatch.__new__(ScheduleBatch)
    req = SimpleNamespace(
        prefix_indices=(),
        extend_range=SimpleNamespace(length=1024),
        mamba_ping_pong_track_buffer=[torch.tensor(11)],
        mamba_next_track_idx=0,
        mamba_branching_seqlen=None,
        mamba_last_track_seqlen=None,
        sampling_params=SimpleNamespace(
            custom_params={
                "convreplay_capture_endpoint": 448,
                "convreplay_capture_group": "group-a",
            }
        ),
    )
    args = SimpleNamespace(
        mamba_cache_chunk_size=64,
        enable_mamba_extra_buffer_lazy=lambda: True,
    )

    with mock.patch.object(schedule_batch, "get_server_args", return_value=args):
        entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req)

    assert entry.track_mask
    assert entry.track_index == 11
    assert entry.track_seqlen == 449
    assert req.mamba_last_track_seqlen == 448


def test_planner_captures_factor_crossed_inside_long_extend_in_band():
    from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMPrefixRuntime

    binding = SimpleNamespace(node=SimpleNamespace(token_length=64))
    edge = SimpleNamespace(token_length=7)
    calls = []
    runtime = SimpleNamespace(
        canonical_factor_groups=False,
        match_desired_state_capture=lambda **kwargs: None,
        match_desired_segmented_factor_capture=lambda **kwargs: (
            calls.append(kwargs) or edge
        ),
    )
    runtime.prepare_factor_capture = lambda req, edge, **kwargs: (
        ReplaySSMPrefixRuntime.prepare_factor_capture(runtime, req, edge, **kwargs)
    )
    batch = ScheduleBatch.__new__(ScheduleBatch)

    def alloc_scratch(req):
        req.replayssm_seed_track_idx = torch.tensor(11)
        return req.replayssm_seed_track_idx

    batch.req_to_token_pool = SimpleNamespace(
        replayssm_prefix_runtime=runtime,
        alloc_replayssm_seed_track_slot=alloc_scratch,
    )
    req = SimpleNamespace(
        mamba_pool_idx=torch.tensor(3),
        replayssm_prefix_state_binding=binding,
        replayssm_planner_lexical_matched_tokens=64,
        replayssm_seed_track_idx=None,
        replayssm_seed_track_length=None,
        replayssm_segmented_factor_capture_edge=None,
        get_fill_ids=lambda: tuple(range(130)),
        extra_key=None,
    )
    args = SimpleNamespace(
        linear_replayssm_prefix_state_stride=64,
        linear_replayssm_prefix_block_size=16,
        linear_replayssm_cache_len=16,
        linear_attn_prefill_backend="triton",
        mamba_cache_chunk_size=256,
    )

    with mock.patch.object(schedule_batch, "get_server_args", return_value=args):
        entry = batch._replayssm_planner_seed_prepare_for_extend(
            req, seq_len=130, prefix_len=64
        )

    assert not entry.track_mask
    assert entry.track_index == 3
    assert req.replayssm_seed_track_idx is None
    assert req.replayssm_seed_track_length is None
    assert req.replayssm_segmented_factor_capture_edge is None
    assert req.replayssm_factor_capture_edge is edge
    assert req.replayssm_factor_capture_length == edge.token_length
    assert calls == [
        {
            "binding": binding,
            "token_ids": tuple(range(130)),
            "prefix_length": 64,
            "sequence_length": 130,
        }
    ]


def test_scheduler_observes_completed_extend_once():
    scheduler = _scheduler()
    req = _req()
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[req],
        decoding_reqs=None,
    )
    observations = scheduler._snapshot_replayssm_planner_observations(batch)
    scheduler._commit_replayssm_planner_observations(observations)
    scheduler._commit_replayssm_planner_observations(
        scheduler._snapshot_replayssm_planner_observations(batch)
    )
    assert scheduler.replayssm_online_planner.observations == [
        {
            "token_ids": tuple(range(64)),
            "lexical_matched_tokens": 16,
            "physical_recoverable_tokens": 16,
            "extra_key": None,
        }
    ]


def test_scheduler_waits_for_final_chunk_before_observing():
    scheduler = _scheduler()
    req = _req(inflight=1)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[req],
        decoding_reqs=None,
    )
    observations = scheduler._snapshot_replayssm_planner_observations(batch)
    scheduler._commit_replayssm_planner_observations(observations)
    assert scheduler.replayssm_online_planner.observations == []
    req.inflight_middle_chunks = 0
    scheduler._commit_replayssm_planner_observations(observations)
    assert len(scheduler.replayssm_online_planner.observations) == 1


def test_scheduler_counts_no_hit_opportunity_and_skips_decode_and_health():
    scheduler = _scheduler()
    no_hit = _req("normal", matched=0)
    decode = _req("decode")
    health = _req("HEALTH_CHECK_planner")
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[no_hit, decode, health],
        decoding_reqs=[decode],
    )
    observations = scheduler._snapshot_replayssm_planner_observations(batch)
    scheduler._commit_replayssm_planner_observations(observations)
    assert scheduler.replayssm_online_planner.observations == [
        {
            "token_ids": tuple(range(64)),
            "lexical_matched_tokens": 0,
            "physical_recoverable_tokens": 0,
            "extra_key": None,
        }
    ]


def test_scheduler_preserves_lexical_overlap_beyond_physical_boundary():
    scheduler = _scheduler()
    req = _req(matched=16, lexical=48)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[req],
        decoding_reqs=None,
    )

    scheduler._commit_replayssm_planner_observations(
        scheduler._snapshot_replayssm_planner_observations(batch)
    )

    assert scheduler.replayssm_online_planner.observations == [
        {
            "token_ids": tuple(range(64)),
            "lexical_matched_tokens": 48,
            "physical_recoverable_tokens": 16,
            "extra_key": None,
        }
    ]
