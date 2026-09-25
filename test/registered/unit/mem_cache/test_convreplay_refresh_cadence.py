"""Observation is per arrival; layout refresh is deterministic per group."""

from unittest import mock

import pytest

from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import UnifiedRuntimeFamily


def prompt(group=0):
    return [10000 + group] + list(range(1, 512))


def observe(planner, group=0, **kwargs):
    return planner.observe(
        prompt(group),
        evidence=PrefixMatchEvidence(320, "token_divergence"),
        native_depth=0,
        **kwargs,
    )


@pytest.mark.parametrize("interval", [1, 4, 8, 16])
def test_refresh_schedule_does_not_drop_demand_samples(interval):
    planner = ConvReplayOnlinePlanner(
        policy="unified", min_join_tokens=256, refresh_interval=interval
    )
    reference = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    selected = []
    with (
        mock.patch.object(
            planner._unified_planner, "build_family_options", return_value=[]
        ),
        mock.patch.object(
            reference._unified_planner, "build_family_options", return_value=[]
        ),
    ):
        for count in range(1, 41):
            evidence = PrefixMatchEvidence(
                (320, 336, 368, 448)[count % 4], "token_divergence"
            )
            if planner.observe(prompt(), evidence=evidence, native_depth=0) is not None:
                selected.append(count)
            reference.observe(prompt(), evidence=evidence, native_depth=0)
    assert selected == [n for n in range(1, 41) if n <= 8 or (n - 8) % interval == 0]
    group = planner.last_event["family_id"]
    assert (
        planner.families[group].demand_profile.snapshot()
        == reference.families[group].demand_profile.snapshot()
    )
    assert planner.refresh_count == len(
        selected
    ) and planner.deferred_count == 40 - len(selected)


def test_other_group_does_not_advance_clock_or_consume_unpublished_histogram():
    planner = ConvReplayOnlinePlanner(
        policy="unified",
        min_join_tokens=256,
        refresh_interval=8,
        refresh_warmup_requests=2,
    )
    with mock.patch.object(
        planner._unified_planner, "build_family_options", return_value=[]
    ) as build:
        observe(planner, 0)
        observe(planner, 0)
        group = planner.last_event["family_id"]
        snapshot = planner._refresh_inputs[group].demand_snapshot
        assert observe(planner, 0) is None
        inventory = {group: UnifiedRuntimeFamily(group, states={320: 0})}
        build.reset_mock()
        observe(planner, 1, runtimes=inventory)
        original = [
            c.args[0]
            for c in build.call_args_list
            if c.args[0].family.family_id == group
        ]
        assert original and original[0].demand_snapshot is snapshot
        assert planner.families[group].demand_profile.snapshot().arrivals == 3
        assert planner._last_refresh_counts[group] == 2


def test_deferral_preserves_layout_generation_and_capture_identity():
    planner = ConvReplayOnlinePlanner(
        policy="unified",
        min_join_tokens=256,
        refresh_interval=8,
        refresh_warmup_requests=2,
    )
    observe(planner)
    envelope = observe(planner)
    generation = planner.generation
    source = planner.last_event["source"]
    assert envelope.plans
    with mock.patch.object(
        planner._unified_planner,
        "build_family_options",
        side_effect=AssertionError("unexpected solve"),
    ):
        assert observe(planner) is None
    assert planner.generation == generation and planner.last_event["source"] == source
    assert planner.last_event["producer_group"] == planner.last_event["family_id"]


def test_missing_install_retries_on_deferred_request():
    from test_convreplay_plan_transition import runtime_fixture, request

    manager, pool, _ = runtime_fixture()
    manager._online_planner = ConvReplayOnlinePlanner(
        policy="unified",
        min_join_tokens=256,
        refresh_interval=8,
        refresh_warmup_requests=2,
        enable_factors=False,
    )
    manager._state_transition = None
    for _ in range(2):
        manager._observe_online_request(
            prompt(),
            evidence=PrefixMatchEvidence(320, "token_divergence"),
            native_depth=0,
        )
    event = manager._online_planner.last_event
    req = request("first", group=event["family_id"])
    req.origin_input_ids = prompt()
    manager.prepare_state_only_batch([req])
    assert manager._state_transition.entries
    manager.finish_state_installs("first")
    assert not manager._state_transition.entries
    generation = manager._runtime_plan_catalog.generation
    manager._observe_online_request(
        prompt(), evidence=PrefixMatchEvidence(320, "token_divergence"), native_depth=0
    )
    assert manager._runtime_plan_catalog.generation == generation
    req.rid = "retry"
    manager.prepare_state_only_batch([req])
    assert manager._state_transition.entries


@pytest.mark.parametrize(
    "kwargs",
    [
        {"refresh_interval": 0},
        {"refresh_warmup_requests": -1},
        {"refresh_interval": 8, "policy": "conservative"},
    ],
)
def test_invalid_cadence_rejected(kwargs):
    config = {"policy": "unified", **kwargs}
    with pytest.raises(ValueError):
        ConvReplayOnlinePlanner(**config)
