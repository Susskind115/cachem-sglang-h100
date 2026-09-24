"""Real tree walks supply online demand, independently of hybrid restore depth."""

from array import array
from types import SimpleNamespace
from unittest import mock

import torch

import test_unified_radix_cache_unittest as fixtures
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    MatchPrefixParams,
    MatchResult,
    PrefixMatchEvidence,
    zero_match_result,
)
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_runtime_plan import ConvReplayPlanCatalog
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
)
from sglang.srt.mem_cache.unified_cache.components.tree_component import ComponentType


def make_tree(page_size=1, mamba=False):
    components = (
        (ComponentType.FULL, ComponentType.MAMBA) if mamba else (ComponentType.FULL,)
    )
    cfg = fixtures.CacheConfig(page_size=page_size, kv_size=4096, components=components)
    with mock.patch.object(fixtures, "get_device", return_value="cpu"):
        cache, allocator, pool = fixtures.build_fixture(cfg)
    return cache, allocator, pool


def insert(cache, allocator, tokens):
    cache.insert(
        InsertParams(
            key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens))
        )
    )


def match(cache, tokens, limit=None):
    return cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", tokens), limit=limit))
    )


def test_tree_distinguishes_fork_query_limit_and_tree_end():
    cache, allocator, _ = make_tree()
    trunk = list(range(448))
    insert(cache, allocator, trunk)
    result = match(cache, trunk[:368] + [999999] * 64)
    assert result.prefix_match_evidence == PrefixMatchEvidence(368, "token_divergence")
    # This second request stops at an existing branch node, not inside an edge.
    result = match(cache, trunk[:368] + [999998] * 64)
    assert result.prefix_match_evidence == PrefixMatchEvidence(368, "token_divergence")
    assert match(cache, trunk, limit=367).prefix_match_evidence == PrefixMatchEvidence(
        367, "query_limit"
    )
    assert match(cache, trunk + [777]).prefix_match_evidence == PrefixMatchEvidence(
        448, "tree_end"
    )
    assert zero_match_result(cache, result).prefix_match_evidence is None


def test_page_rounding_does_not_claim_an_exact_token_fork():
    cache, allocator, _ = make_tree(page_size=16)
    insert(cache, allocator, list(range(448)))
    evidence = match(cache, list(range(369)) + [99999] * 63).prefix_match_evidence
    assert evidence.matched_tokens == 368
    assert not evidence.exact


def test_evicted_tail_is_a_lower_bound():
    cache, allocator, _ = make_tree()
    trunk = list(range(448))
    insert(cache, allocator, trunk)
    prefix = match(cache, trunk, limit=320)
    node = cache.resolve_node_handle(prefix.last_device_node)
    tail = next(iter(node.children.values()))
    tail.component_data[ComponentType.FULL].value = None
    evidence = match(cache, trunk[:368] + [999] * 64).prefix_match_evidence
    assert evidence == PrefixMatchEvidence(320, "evicted")
    assert not evidence.exact


def test_full_kv_evidence_survives_absent_mamba_state():
    cache, allocator, _ = make_tree(mamba=True)
    cache.insert(
        InsertParams(
            key=RadixKey(array("q", range(448))),
            value=allocator.alloc(448),
            mamba_value=torch.tensor([0]),
        )
    )
    result = match(cache, list(range(368)) + [99999] * 64)
    assert len(result.device_indices) == 0
    assert result.prefix_match_evidence == PrefixMatchEvidence(368, "token_divergence")


def test_family_b_keeps_eight_endpoints_and_backbone():
    cache, allocator, _ = make_tree()
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    trunk = list(range(512))
    for length in (320, 448):
        prompt = trunk[:length]
        evidence = match(cache, prompt, limit=length - 1).prefix_match_evidence
        planner.observe(prompt, evidence=evidence)
        insert(cache, allocator, prompt)
    group = planner.last_event["family_id"]
    for i in range(2):
        for endpoint in range(336, 449, 16):
            prompt = trunk[:endpoint] + [100000 + i * 512 + endpoint] * 64
            evidence = match(cache, prompt).prefix_match_evidence
            reason = "tree_end" if endpoint == 448 and i == 0 else "token_divergence"
            assert evidence == PrefixMatchEvidence(endpoint, reason)
            planner.observe(prompt, evidence=evidence)
            insert(cache, allocator, prompt)
    family = planner.families[group]
    assert len(planner.families) == 1
    assert len(family.common_prefix) == 320
    assert len(family.planning_prefix) >= 448
    assert family.endpoint_suffix_counts == {
        (e, 64): 1 if e == 448 else 2 for e in range(336, 449, 16)
    }
    assert sum(family.censored_endpoint_suffix_counts.values()) == 3
    assert planner.capture_prefix_matches(group, trunk, 448)
    assert not planner.capture_prefix_matches(group, trunk[:336] + [999] * 128, 384)


def test_censored_match_does_not_erase_history_or_invent_demand():
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    trunk = list(range(512))
    planner.observe(trunk[:448], evidence=PrefixMatchEvidence(0, "tree_end"))
    planner.observe(
        trunk[:416] + [999] * 64, evidence=PrefixMatchEvidence(416, "token_divergence")
    )
    group = planner.last_event["family_id"]
    planner.observe(
        trunk[:368] + [888] * 64, evidence=PrefixMatchEvidence(320, "tree_end")
    )
    family = planner.families[group]
    assert family.endpoint_suffix_counts == {(416, 64): 1}
    assert (320, 112) in family.censored_endpoint_suffix_counts
    assert len(family.planning_prefix) == 448


def test_deeper_fork_on_another_branch_has_separate_identity():
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    trunk = list(range(448))
    planner.observe(trunk, evidence=PrefixMatchEvidence(0, "tree_end"))
    first = planner.last_event["family_id"]
    sibling = trunk[:336] + [999] * 112
    planner.observe(
        sibling[:416] + [888] * 64,
        evidence=PrefixMatchEvidence(416, "token_divergence"),
    )
    second = planner.last_event["family_id"]
    assert first != second
    assert planner.families[first].endpoint_suffix_counts == {}
    assert planner.families[second].endpoint_suffix_counts == {(416, 64): 1}
    assert not planner.capture_prefix_matches(first, sibling, 416)
    assert planner.capture_prefix_matches(second, sibling, 416)


def test_request_rematch_is_not_another_arrival():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    manager.model_runner = SimpleNamespace(
        server_args=SimpleNamespace(convreplay_multi_state_capture_kmax=4)
    )
    manager._online_planner = ConvReplayOnlinePlanner(
        policy="unified", min_join_tokens=256
    )
    manager._runtime_plan_catalog = ConvReplayPlanCatalog()
    manager._states = {}
    request = SimpleNamespace(
        origin_input_ids=list(range(448)),
        sampling_params=SimpleNamespace(custom_params={}),
    )
    result = MatchResult(
        device_indices=torch.empty(0, dtype=torch.int64),
        last_device_node=0,
        last_host_node=0,
        best_match_node=0,
        prefix_match_evidence=PrefixMatchEvidence(0, "tree_end"),
    )
    manager.prepare_natural_route(request, match_result=result)
    generation = manager._online_planner.generation
    manager.prepare_natural_route(request, match_result=result)
    assert manager._online_planner.generation == generation
    family = next(iter(manager._online_planner.families.values()))
    assert family.request_count == 1
    assert family.native_history == [0]


def test_real_request_consumes_one_tree_walk_before_observation():
    cache, allocator, pool = make_tree()
    trunk = list(range(448))
    insert(cache, allocator, trunk)
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    manager.model_runner = SimpleNamespace(
        server_args=SimpleNamespace(convreplay_multi_state_capture_kmax=4)
    )
    manager._online_planner = ConvReplayOnlinePlanner(
        policy="unified", min_join_tokens=256
    )
    manager._runtime_plan_catalog = ConvReplayPlanCatalog()
    manager._states = {}
    pool._convreplay_runtime_manager = manager
    req = fixtures.Req(
        rid="observation",
        origin_input_text="",
        origin_input_ids=array("q", trunk[:368] + [999] * 64),
        sampling_params=fixtures.SamplingParams(temperature=0, max_new_tokens=1),
    )
    with mock.patch.object(cache, "match_prefix", wraps=cache.match_prefix) as walk:
        req.init_next_round_input(cache)
        assert walk.call_count == 1
    family = next(iter(manager._online_planner.families.values()))
    assert family.endpoint_suffix_counts == {(368, 64): 1}
    assert family.native_history == [368]
    req.init_next_round_input(cache)
    # Internal tree queries do not count as arrivals either.
    match(cache, trunk[:320])
    assert family.request_count == 1
    assert family.native_history == [368]
