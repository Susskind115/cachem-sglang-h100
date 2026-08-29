from types import SimpleNamespace

from sglang.srt.managers.schedule_batch import replayssm_planner_seed_boundary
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
