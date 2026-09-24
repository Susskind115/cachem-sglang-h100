"""Unit tests for the strict-online ConvReplay planner."""

import os
from types import SimpleNamespace
from unittest import mock

from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_runtime_plan import ConvReplayPlanCatalog
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
    _token_prefix_identity,
)


def tokens(length: int, seed: int = 100):
    return [seed + index for index in range(length)]


def observe_stable_family(planner, fork_endpoint=576):
    seed = tokens(512)
    long_consumer = tokens(640)
    fork_consumer = tokens(640)
    fork_consumer[fork_endpoint] = 999999
    planner.observe(seed)
    planner.observe(long_consumer)
    for _ in range(4):
        envelope = planner.observe(fork_consumer)
    return next(iter(planner.families.values())), envelope


def test_stable_family_creates_factor():
    planner = ConvReplayOnlinePlanner()
    _family, envelope = observe_stable_family(planner)
    assert envelope.plans[0].factors
    assert [(view.endpoint, view.suffix_tokens) for view in envelope.plans[0].endpoint_views] == [
        (576, 64),
        (512, 128),
    ]


def test_state_only_mode_suppresses_factors():
    planner = ConvReplayOnlinePlanner(enable_factors=False)
    family, envelope = observe_stable_family(planner)
    assert family.observed_endpoint == 576
    assert not envelope.plans[0].factors
    assert envelope.plans[0].selected_lattice_states


def test_configurable_family_threshold_recognizes_short_family_b():
    base = tokens(512)
    prompts = [base[:320], base[:448], base[:336] + [900000] * 64,
               base[:416] + [900001] * 64]
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    default = ConvReplayOnlinePlanner(policy="unified")
    family_ids = []
    for prompt in prompts:
        planner.observe(prompt)
        default.observe(prompt)
        family_ids.append(planner.last_event["family_id"])
    assert len(set(family_ids)) == 1
    assert len(planner.families) == 1
    assert len(default.families) > 1
    assert planner.budget_state_equivalents == default.budget_state_equivalents == 96
    other = base[:255] + [900002] * 65
    planner.observe(other)
    assert len(planner.families) == 2


def test_runtime_forwards_family_recognition_threshold():
    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_online_planner=True,
            convreplay_online_min_join_tokens=256,
        ),
    ))
    assert manager._online_planner.min_join_tokens == 256
    assert manager._online_planner.budget_state_equivalents == 96


def test_family_history_is_not_evicted_by_cache_budget():
    planner = ConvReplayOnlinePlanner(
        enable_factors=False, budget_state_equivalents=2, min_join_tokens=256,
    )
    first_prompt = tokens(320)
    first_family = None
    for i in range(128):
        planner.observe(tokens(320, seed=100 + 1000 * i))
        if i == 0:
            first_family = planner.last_event["family_id"]
    assert len(planner.families) == 128
    assert first_family in planner.families
    planner.observe(first_prompt)
    assert planner.last_event["family_id"] == first_family
    assert planner.families[first_family].request_count == 2
    assert len(planner.families) == 128


def test_unified_memory_budget_still_limits_placements_without_group_cap():
    planner = ConvReplayOnlinePlanner(
        policy="unified", budget_state_equivalents=2, min_join_tokens=256,
    )
    for i in range(8):
        envelope = planner.observe(tokens(320, seed=100 + 1000 * i))
        if envelope is not None:
            assert sum(p.used_memory_state_equivalents for p in envelope.plans) <= 2
    assert len(planner.families) == 8


def test_unified_policy_promotes_factor_at_nonlattice_endpoint():
    planner = ConvReplayOnlinePlanner(policy="unified")
    family, envelope = observe_stable_family(planner, fork_endpoint=568)
    assert family.observed_endpoint == 568
    plan = next(item for item in envelope.plans if item.group_id == family.family_id)
    assert plan.objective_mode == "strict-online-unified"
    assert plan.factors
    assert all(
        view.factor_stop is None
        or view.factor_stop <= plan.factors[0].stop
        for view in plan.endpoint_views
    )


def test_aligned_endpoint_can_choose_states_without_factors():
    planner = ConvReplayOnlinePlanner(policy="unified")
    family, envelope = observe_stable_family(planner)
    plan = next(item for item in envelope.plans if item.group_id == family.family_id)
    assert 576 in plan.selected_lattice_states
    assert not plan.factors


def test_unified_state_only_mode_suppresses_factors():
    planner = ConvReplayOnlinePlanner(
        enable_factors=False,
        policy="unified",
    )
    family, envelope = observe_stable_family(planner)
    plan = next(item for item in envelope.plans if item.group_id == family.family_id)
    assert plan.selected_lattice_states
    assert not plan.factors


def _state_only_frontier_request():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    manager.model_runner = SimpleNamespace(
        server_args=SimpleNamespace(convreplay_multi_state_capture_kmax=4)
    )
    manager._online_planner = ConvReplayOnlinePlanner(
        enable_factors=False, policy="unified"
    )
    manager._runtime_plan_catalog = ConvReplayPlanCatalog()
    manager._states = {}
    manager._state_replica_refs = {}
    manager.natural_route_count = 0

    first = tokens(789)
    sibling = first[:704] + [1000000 + index for index in range(85)]
    cross_family = first[:350] + [2000000 + index for index in range(439)]
    for prompt in (first, sibling):
        req = SimpleNamespace(
            origin_input_ids=prompt,
            sampling_params=SimpleNamespace(custom_params={}),
        )
        manager.prepare_natural_route(req)

    req = SimpleNamespace(
        origin_input_ids=cross_family,
        sampling_params=SimpleNamespace(custom_params={}),
        replayssm_planner_lexical_matched_tokens=0,
    )
    manager.prepare_natural_route(req)
    return manager, req


def test_online_state_only_intents_include_current_family_and_frontier():
    manager, req = _state_only_frontier_request()
    custom = req.sampling_params.custom_params
    intents = custom["convreplay_multi_state_captures"]
    assert len(intents) == 2
    frontier_group = manager._online_planner.last_event["producer_group"]
    frontier_boundary = next(
        item["boundary"] for item in intents if item["group"] == frontier_group
    )
    assert {item["group"] for item in intents} == {
        manager._online_planner.last_event["family_id"],
        manager._online_planner.last_event["producer_group"],
    }
    for item in intents:
        plan = manager._runtime_plan_catalog.plans[item["group"]]
        assert item["boundary"] in plan.selected_lattice_states
        assert not plan.factors

    manager.maybe_route_request(req, prefix_len=0)
    assert len(custom["convreplay_multi_state_captures"]) == 1
    assert custom["convreplay_capture_endpoint"] == frontier_boundary
    assert custom["convreplay_multi_state_captures"][0]["boundary"] > 320

    manager.maybe_route_request(req, prefix_len=320)
    assert len(custom["convreplay_multi_state_captures"]) == 1
    assert custom["convreplay_multi_state_captures"][0]["boundary"] > 320


def test_state_only_frontier_prefers_exact_tail():
    manager, req = _state_only_frontier_request()
    frontier = manager._online_planner.last_event["producer_group"]
    assert (
        next(
            item["boundary"]
            for item in req.sampling_params.custom_params[
                "convreplay_multi_state_captures"
            ]
            if item["group"] == frontier
        )
        == 320
    )


def test_factor_enabled_plans_keep_selected_state_intents():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    manager.model_runner = SimpleNamespace(
        server_args=SimpleNamespace(convreplay_multi_state_capture_kmax=4)
    )
    manager._online_planner = ConvReplayOnlinePlanner(enable_factors=True)
    prompt = tokens(789)
    family = "online-family"
    frontier = "online-frontier-example"
    manager._runtime_plan_catalog = SimpleNamespace(plans={
        group: SimpleNamespace(
            factors=("planned-factor",),
            anchor=boundary,
            prefix_identity=_token_prefix_identity(prompt[:boundary]),
            selected_lattice_states=(boundary,),
            expected_benefit=SimpleNamespace(planned_value_ms=value),
        )
        for group, boundary, value in (
            (family, 704, 2.0), (frontier, 320, 1.0)
        )
    })
    manager._states = {}
    event = {"family_id": family, "producer_group": frontier}
    intents = manager._online_state_capture_intents(prompt, event)
    assert {(item["group"], item["boundary"]) for item in intents} == {
        (family, 704), (frontier, 320)
    }

    custom = {
        "convreplay_multi_state_captures": intents,
        "convreplay_capture_endpoint": 704,
        "convreplay_capture_group": family,
    }
    manager._filter_online_state_capture_intents(custom, 0, len(prompt))
    assert custom["convreplay_multi_state_captures"] == [
        {"group": frontier, "boundary": 320}
    ]
    assert custom["convreplay_capture_endpoint"] == 704
    manager._filter_online_state_capture_intents(custom, 320, len(prompt))
    assert custom["convreplay_multi_state_captures"] == []


def test_online_factor_kv_keep_end_requires_same_prefix_and_producer():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    manager._online_planner = None
    prompt = tokens(784)
    group = "online-family"
    manager._runtime_plan_catalog = SimpleNamespace(plans={
        group: SimpleNamespace(
            anchor=732,
            prefix_identity=_token_prefix_identity(prompt[:732]),
            factors=(SimpleNamespace(source=640, stop=732),),
        )
    })
    event = {"family_id": group, "producer_group": group}
    assert manager._online_factor_kv_keep_end(prompt, event) == 732
    assert manager._online_factor_kv_keep_end(prompt, {"family_id": group}) == 732
    assert manager._online_factor_kv_keep_end(
        prompt, {"family_id": group, "producer_group": "online-frontier"}
    ) is None
    wrong_prefix = list(prompt)
    wrong_prefix[700] += 1
    assert manager._online_factor_kv_keep_end(wrong_prefix, event) is None


def test_frontier_does_not_hide_ready_factor_route_candidate():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    group = "online-family"
    endpoint = 732
    prompt = tokens(784)
    view = SimpleNamespace(
        route_method=SimpleNamespace(value="CONVREPLAY_THEN_RECOMPUTE"),
        endpoint=endpoint,
        suffix_tokens=len(prompt) - endpoint,
        factor_stop=endpoint,
    )
    manager._runtime_plan_catalog = SimpleNamespace(plans={
        "online-frontier-example": SimpleNamespace(
            group_id="online-frontier-example", endpoint_views=()
        ),
        group: SimpleNamespace(
            plan_id="candidate",
            group_id=group,
            anchor=640,
            objective_mode="strict-online-unified",
            prefix_identity=_token_prefix_identity(prompt[:640]),
            factors=(),
            endpoint_views=(view,),
        ),
    })
    manager._online_planner = None
    manager._factors = {(group, endpoint): object()}
    manager._states = {}
    manager._group_access_tick = 0
    manager._group_access = {}
    manager.natural_route_count = 0
    req = SimpleNamespace(
        origin_input_ids=prompt,
        sampling_params=SimpleNamespace(custom_params={}),
    )

    assert manager.prepare_natural_route(req)
    assert req.sampling_params.custom_params["convreplay_restore_endpoint"] == endpoint
    assert manager.natural_route_count == 0

    late_req = SimpleNamespace(
        origin_input_ids=prompt,
        sampling_params=SimpleNamespace(custom_params={}),
    )
    assert manager.maybe_route_request(late_req, prefix_len=endpoint)
    assert late_req.sampling_params.custom_params["convreplay_restore_endpoint"] == endpoint


def test_frontier_factor_install_requires_same_source_prefix_not_kv_hint():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    group = "online-family"
    factor = SimpleNamespace(factor_id="factor", source=640, stop=732, length=92)
    manager._runtime_plan_catalog = SimpleNamespace(plans={
        "online-frontier-example": SimpleNamespace(
            group_id="online-frontier-example", factors=()
        ),
        group: SimpleNamespace(
            plan_id="candidate", group_id=group, factors=(factor,),
            endpoint_views=(SimpleNamespace(factor_id="factor", factor_stop=732),),
        ),
    })
    manager._mixed_row_capture_enabled = False
    manager._states = {(group, 640): object()}
    manager._state_replica_refs = {(group, 640): object()}
    prompt = tokens(784)
    manager._state_prefix_identities = {
        (group, 640): _token_prefix_identity(prompt[:640])
    }
    manager._factors = {}
    manager.install_graph_states = [object()]
    manager._planned_install_attempts_by_group = {}
    manager._planned_install_attempts = 0
    manager._planned_install_inflight = False

    def forward_batch(keep_end, input_ids=prompt):
        return SimpleNamespace(
            batch_size=1,
            extend_seq_lens=[784],
            extend_prefix_lens_cpu=[0],
            convreplay_online_groups=[group],
            convreplay_restore_groups=None,
            convreplay_kv_keep_ends=[keep_end] if keep_end else None,
            convreplay_prefix_tokens=[input_ids],
        )

    wrong_prefix = list(prompt)
    wrong_prefix[500] += 1
    batch = forward_batch(732, wrong_prefix)
    manager._maybe_begin_planned_capture(batch)
    assert not hasattr(batch, "convreplay_capture_stop")

    batch = forward_batch(0)
    manager._maybe_begin_planned_capture(batch)
    assert batch.convreplay_capture_stop == 732
    assert batch.convreplay_capture_row == 0

    with mock.patch.dict(os.environ, {"CONVREPLAY_SKIP_FACTOR_INSTALL": "1"}):
        ablation = forward_batch(0)
        manager._maybe_begin_planned_capture(ablation)
        assert not hasattr(ablation, "convreplay_capture_stop")


def test_tree_managed_factor_skips_legacy_preselection():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    group = "online-family"
    prompt = tokens(784)
    factor = SimpleNamespace(source=640, stop=732)
    view = SimpleNamespace(
        route_method=SimpleNamespace(value="CONVREPLAY_THEN_RECOMPUTE"),
        endpoint=732, suffix_tokens=52, factor_stop=732,
    )
    manager._runtime_plan_catalog = SimpleNamespace(plans={
        group: SimpleNamespace(
            group_id=group, anchor=640, objective_mode="strict-online-unified",
            prefix_identity=_token_prefix_identity(prompt[:640]),
            endpoint_views=(view,), factors=(factor,),
        )
    })
    manager._online_planner = None
    page = SimpleNamespace(generation=1)
    manager._factors = {(group, 732): SimpleNamespace(
        ref=SimpleNamespace(pages=(page,)),
        pool=SimpleNamespace(is_live=lambda ref: True),
    )}
    manager._states = {(group, 640): object()}
    manager._state_replica_refs = {(group, 640): SimpleNamespace(generation=2)}
    manager.materialized_state_pool = SimpleNamespace(is_live=lambda ref: True)
    manager._tree_registered_factor_routes = {(group, 732, 1)}
    manager.natural_route_count = 0
    req = SimpleNamespace(
        origin_input_ids=prompt,
        sampling_params=SimpleNamespace(custom_params={}),
    )

    assert manager._tree_manages_endpoint(group, 732)
    assert not manager.prepare_natural_route(req)
    assert not manager.maybe_route_request(req, prefix_len=732)
    assert "convreplay_restore_endpoint" not in req.sampling_params.custom_params


def test_tree_logical_route_reader_prevents_factor_retirement():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    group = "family"
    source = SimpleNamespace(token_length=640)
    ref = SimpleNamespace(
        source=source,
        stop=SimpleNamespace(token_length=732),
        pages=("page",),
    )
    pool = mock.Mock()
    pool.is_live.return_value = True
    pool.has_readers.return_value = True
    manager._factors = {(group, 732): SimpleNamespace(
        pool=pool, ref=ref, ready_event=None,
    )}
    state_ref = object()
    state_pool = mock.Mock()
    manager._state_replica_refs = {(group, 640): state_ref}
    manager.materialized_state_pool = state_pool
    manager._active_route_leases = {}

    assert manager.acquire_route_lease("request", group, 732)
    pool.acquire.assert_called_once_with(ref)
    state_pool.acquire.assert_called_once_with(state_ref)
    assert not manager._retire_factor_family(
        pool=pool, group=group, source=640, stop=732
    )

    manager.release_route_lease("request")
    manager.release_route_lease("request")
    pool.release_reader.assert_called_once_with(ref)
    state_pool.release_reader.assert_called_once_with(state_ref)


def test_tree_routes_observe_and_capture_without_preselecting_state():
    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_online_planner=True,
            convreplay_online_planner_policy="unified",
            convreplay_multi_state_capture_kmax=4,
        ),
    ))
    for prompt in (tokens(784), tokens(732) + [900000] * 34):
        req = SimpleNamespace(
            origin_input_ids=prompt,
            sampling_params=SimpleNamespace(custom_params={}),
            replayssm_planner_lexical_matched_tokens=0,
        )
        assert not manager.prepare_natural_route(req)
        custom = req.sampling_params.custom_params
        assert "convreplay_restore_endpoint" not in custom
        assert custom["convreplay_online_group"]
        assert custom["convreplay_kv_keep_end"] >= custom["convreplay_capture_endpoint"]
        source = custom["convreplay_capture_endpoint"]
        group = custom["convreplay_capture_group"]
        manager._states[(group, source)] = object()
        assert not manager.maybe_route_request(req, source)
        assert "convreplay_restore_endpoint" not in custom


def test_tree_publication_includes_standalone_and_frontier_states():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    manager._online_planner = SimpleNamespace()
    manager._tree_registered_state_routes = set()
    manager._runtime_plan_catalog = SimpleNamespace(plans={})
    prompt = tokens(784)
    routes = (("family", 640), ("frontier", 320))
    manager._states = {route: object() for route in routes}
    manager._state_replica_refs = {
        route: SimpleNamespace(generation=3) for route in routes
    }
    manager.materialized_state_pool = SimpleNamespace(is_live=lambda ref: True)
    manager._state_prefix_identities = {
        route: _token_prefix_identity(prompt[:route[1]]) for route in routes
    }
    cache = mock.Mock()
    cache.register_convreplay_source_state.return_value = True
    req = SimpleNamespace(extra_key=None, sampling_params=SimpleNamespace(custom_params={
        "convreplay_online_group": "family",
        "convreplay_capture_group": "family", "convreplay_capture_endpoint": 640,
        "convreplay_multi_state_captures": [{"group": "frontier", "boundary": 320}],
    }))
    wrong = prompt.copy()
    wrong[10] += 1
    manager.register_tree_spans_for_request(cache, req, wrong)
    cache.register_convreplay_source_state.assert_not_called()
    manager.register_tree_spans_for_request(cache, req, prompt)
    assert cache.register_convreplay_source_state.call_count == 2
    assert manager._tree_registered_state_routes == {
        ("family", 640, 3), ("frontier", 320, 3)
    }
    manager.register_tree_spans_for_request(cache, req, prompt)
    assert cache.register_convreplay_source_state.call_count == 2
