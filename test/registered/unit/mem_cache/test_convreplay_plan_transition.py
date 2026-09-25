"""State-only installation, Full-KV publication, retry and reader-drained retirement."""

from array import array
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    ConvReplaySourceStateBinding,
    InsertParams,
    MatchPrefixParams,
    PrefixMatchEvidence,
)
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
    _token_prefix_identity,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMStateReplicaPool
from sglang.srt.mem_cache.radix_cache import RadixKey


def pool_fixture(capacity=4):
    return ReplaySSMStateReplicaPool(
        capacity=capacity,
        active_temporal=torch.zeros(1, 8, 2, 2),
        active_conv=[torch.zeros(1, 8, 2, 4)],
    )


def coordinator(capacity=4, budget=None):
    pool = pool_fixture(capacity)
    events = []
    transition = StatePlanTransition(
        pool,
        capacity if budget is None else budget,
        detach=lambda t: events.append(("detach", t.route)),
        release=lambda t: events.append(("release", t.route)),
    )
    return transition, pool, events


def complete(transition, ticket, *, bind=True):
    transition.pool.publish_reserved(ticket.ref)
    assert transition.captured(ticket)
    if bind:
        assert transition.publish(ticket)


def test_same_plan_retries_cancelled_install_without_duplicate_reservation():
    t, pool, _ = coordinator()
    t.update(0, {("g", 320): "a"})
    first = t.reserve(("g", 320), "a", "r1")
    assert first
    assert t.reserve(("g", 320), "a", "r2") is None
    t.cancel_owner("r1")
    second = t.reserve(("g", 320), "a", "r2")
    assert second is not first and second.ref != first.ref
    assert not t.captured(first)
    complete(t, second)
    assert pool.available_size() == 3


def test_keep_survives_new_plan_and_does_not_repeat_capture():
    t, pool, _ = coordinator()
    t.update(0, {("g", 320): "a"})
    ticket = t.reserve(("g", 320), "a", "r")
    t.update(10, {("g", 320): "a", ("g", 448): "b"})
    complete(t, ticket)
    assert ticket.phase == "ready"
    assert t.reserve(("g", 320), "a", "r2") is None
    assert pool.available_size() == 3


def test_room_preserves_old_until_replacement_has_kv_binding():
    t, pool, events = coordinator(2)
    t.update(0, {("g", 320): "a"})
    old = t.reserve(("g", 320), "a", "r1")
    complete(t, old)
    t.update(1, {("g", 448): "b"})
    new = t.reserve(("g", 448), "b", "r2")
    complete(t, new, bind=False)
    assert old.phase == "ready" and pool.available_size() == 0
    assert not events
    assert t.publish(new)
    assert events == [("detach", ("g", 320)), ("release", ("g", 320))]
    assert pool.available_size() == 1


@pytest.mark.parametrize("with_reader", [False, True])
def test_pressure_respects_budget_and_readers(with_reader):
    t, pool, _ = coordinator(3, budget=1)
    t.update(0, {("g", 320): "a"})
    old = t.reserve(("g", 320), "a", "r1")
    complete(t, old)
    if with_reader:
        pool.acquire(old.ref)
    t.update(1, {("g", 448): "b"})
    new = t.reserve(("g", 448), "b", "r2")
    if with_reader:
        assert new is None and old.phase == "retiring"
        pool.restore(old.ref, active_slot=1)
        assert pool.ref_counts(old.ref) == (1, 1)
        pool.release_reader(old.ref)
        new = t.reserve(("g", 448), "b", "r2")
    assert new and not pool.is_live(old.ref)
    assert pool.available_size() == 2


def test_content_change_rejects_old_completion_and_empty_retires_all():
    t, pool, _ = coordinator()
    t.update(0, {("g", 320): "a"})
    old = t.reserve(("g", 320), "a", "r")
    t.update(1, {("g", 320): "different branch"})
    new = t.reserve(("g", 320), "different branch", "r")
    assert not t.publish(old) and not t.captured(old)
    complete(t, new)
    t.update(2, {})
    assert not t.entries and pool.available_size() == 4


def runtime_fixture(capacity=4, kmax=4):
    pool = pool_fixture(capacity)
    cache = NS(temporal=pool.active_temporal, conv=pool.active_conv)
    manager = ReplaySSMConvReplayRuntimeManager(NS())
    manager.model_runner = NS(
        req_to_token_pool=NS(mamba_pool=NS(mamba_cache=cache)),
        server_args=NS(
            convreplay_multi_state_capture_kmax=kmax, mamba_cache_chunk_size=64
        ),
    )
    manager._online_planner = ConvReplayOnlinePlanner(
        enable_factors=False, policy="unified", min_join_tokens=64
    )
    manager.materialized_state_pool = pool
    manager._get_state_transition()
    manager._restore_slots = lambda fb: torch.arange(fb.batch_size)
    manager._capture_slots = lambda fb: torch.arange(fb.batch_size) + 4
    return manager, pool, cache


def request(rid="r", *, prefix=0, end=512, group="g"):
    return NS(
        rid=rid,
        prefix_indices=list(range(prefix)),
        origin_input_ids=list(range(end)),
        extra_key=None,
        extend_range=NS(length=end - prefix),
        sampling_params=NS(custom_params={"convreplay_online_group": group}),
    )


def desire(manager, boundaries, generation=0, group="g"):
    manager._state_transition.update(
        generation,
        {
            (group, boundary): _token_prefix_identity(range(boundary))
            for boundary in boundaries
        },
    )


def forward_batch(reqs, *, queue=(), rows=()):
    return NS(
        rids=[r.rid for r in reqs],
        batch_size=len(reqs),
        extend_prefix_lens_cpu=[len(r.prefix_indices) for r in reqs],
        extend_seq_lens_cpu=[r.extend_range.length for r in reqs],
        extend_seq_lens=torch.tensor([r.extend_range.length for r in reqs]),
        extend_prefix_lens=torch.tensor([len(r.prefix_indices) for r in reqs]),
        convreplay_state_capture_queue_host=queue,
        convreplay_state_capture_queue_host_rows=rows,
    )


def test_post_forward_checkpoint_waits_for_kv_then_publishes_once():
    manager, pool, cache = runtime_fixture()
    desire(manager, [320, 448])
    req = request()
    manager.prepare_state_only_batch([req])
    assert pool.available_size() == 2
    assert manager.planner_inventory()["g"].pending_states == {320, 448}
    fb = forward_batch([req], queue=(("g", 320, 2), ("g", 448, 3)), rows=(0, 0))
    manager.begin_capture(fb)
    manager.capture_restored_prefix_states(fb)
    assert not manager._states
    cache.temporal[:, 2].fill_(320)
    cache.conv[0][:, 2].fill_(32)
    cache.temporal[:, 3].fill_(448)
    manager.capture(fb)
    assert manager.planner_inventory()["g"].pending_states == {320, 448}
    tree = mock.Mock()
    tree.register_convreplay_source_state.return_value = False
    manager.register_tree_spans_for_request(tree, req, req.origin_input_ids)
    assert not manager.planner_inventory()["g"].states
    tree.register_convreplay_source_state.return_value = True
    manager.register_tree_spans_for_request(tree, req, req.origin_input_ids)
    assert set(manager.planner_inventory()["g"].states) == {320, 448}
    assert torch.all(manager._states[("g", 320)][0] == 320)
    assert torch.all(manager._states[("g", 320)][1] == 32)
    manager.capture(fb)
    manager.finish_state_installs(req.rid)
    assert manager.capture_count == 2 and pool.available_size() == 2


def test_capture_prefix_after_restore_and_final_after_forward():
    manager, pool, cache = runtime_fixture()
    desire(manager, [320, 512])
    req = request(prefix=320)
    manager.prepare_state_only_batch([req])
    fb = forward_batch([req])
    manager.begin_capture(fb)
    cache.temporal[:, 0].fill_(320)
    manager.capture_restored_prefix_states(fb)
    cache.temporal[:, 0].fill_(512)
    manager.capture(fb)
    assert torch.all(manager._states[("g", 320)][0] == 320)
    assert torch.all(manager._states[("g", 512)][0] == 512)


def test_batch_kmax_dedup_cancel_and_no_shallower_recompute():
    manager, pool, _ = runtime_fixture(kmax=1)
    desire(manager, [256, 320, 448])
    req = request(prefix=320)
    duplicate = request("duplicate", prefix=320)
    manager.prepare_state_only_batch([req, duplicate])
    assert list(manager._state_transition.entries) == [("g", 320), ("g", 448)]
    assert (
        len(req.sampling_params.custom_params["convreplay_multi_state_captures"]) == 1
    )
    assert (
        "convreplay_multi_state_captures" not in duplicate.sampling_params.custom_params
    )
    assert len(req.prefix_indices) == 320
    manager.finish_state_installs(req.rid)
    assert pool.available_size() == 4
    manager.prepare_state_only_batch([duplicate])
    assert len(manager._state_transition.entries) == 2


def test_missed_queue_drops_reservation_and_identical_plan_can_retry():
    manager, pool, _ = runtime_fixture()
    desire(manager, [320])
    req = request()
    manager.prepare_state_only_batch([req])
    manager.begin_capture(forward_batch([req]))
    assert not manager._state_transition.entries
    assert pool.available_size() == 4
    manager.prepare_state_only_batch([request("next")])
    assert len(manager._state_transition.entries) == 1


def test_unaligned_relative_checkpoint_is_deferred():
    manager, pool, _ = runtime_fixture()
    desire(manager, [320])
    manager.prepare_state_only_batch([request(prefix=257)])
    assert not manager._state_transition.entries
    assert pool.available_size() == 4


def test_captured_but_unbound_owner_cancel_releases_memory():
    manager, pool, _ = runtime_fixture()
    desire(manager, [320])
    req = request()
    manager.prepare_state_only_batch([req])
    fb = forward_batch([req], queue=(("g", 320, 2),), rows=(0,))
    manager.begin_capture(fb)
    manager.capture(fb)
    manager.finish_state_installs(req.rid)
    assert not manager._states and not manager._state_replica_refs
    assert pool.available_size() == 4


@pytest.mark.parametrize("evict_kv", [False, True])
def test_real_tree_binding_retirement_and_reader_protection(evict_kv):
    from test_unified_radix_cache_unittest import (
        build_fixture,
        TestUnifiedMambaPreserveFullKv,
    )

    tree, allocator, tree_pool = build_fixture(TestUnifiedMambaPreserveFullKv.cfg)
    manager, pool, _ = runtime_fixture()
    tree_pool._convreplay_runtime_manager = manager
    # Fixture capacities are small; lifecycle does not depend on 64-token spacing.
    tokens = array("q", range(8))
    native = tree_pool.mamba_allocator.alloc(1)
    tree.insert(
        InsertParams(
            key=RadixKey(tokens[:3]), value=allocator.alloc(3), mamba_value=native
        )
    )
    spare = tree_pool.mamba_allocator.alloc(1)
    inserted = tree.insert(
        InsertParams(
            key=RadixKey(tokens),
            value=allocator.alloc(8),
            mamba_value=spare,
            mamba_prefix_len=3,
        )
    )
    if inserted.mamba_exist:
        tree_pool.mamba_allocator.free(spare)
    desire(manager, [8])
    req = request(end=8)
    manager.prepare_state_only_batch([req])
    fb = forward_batch([req])
    manager.begin_capture(fb)
    manager.capture(fb)
    manager.register_tree_spans_for_request(tree, req, tokens)
    ticket = manager._state_transition.entries[("g", 8)]
    binding = ConvReplaySourceStateBinding("g", 8, ticket.ref.generation)
    assert manager.has_source_state(binding)
    assert (
        len(tree.match_prefix(MatchPrefixParams(key=RadixKey(tokens))).device_indices)
        == 8
    )
    consumer = TestUnifiedMambaPreserveFullKv._make_req(tree_pool)
    consumer.origin_input_ids = array("q", list(range(8)) + [99])
    consumer.sampling_params.custom_params = {}

    def replan(request, **kwargs):
        assert pool.ref_counts(ticket.ref) == (1, 1)
        if evict_kv:
            node = tree.resolve_node_handle(kwargs["match_result"].last_device_node)
            tree._invalidate_convreplay_logical_span(node)
        else:
            desire(manager, [], generation=1)

    with mock.patch.object(manager, "prepare_natural_route", side_effect=replan):
        consumer.init_next_round_input(tree)
    assert len(consumer.prefix_indices) == 8
    assert not manager.has_source_state(binding)
    assert not manager.acquire_route_lease("late", "g", 8)
    assert (
        len(tree.match_prefix(MatchPrefixParams(key=RadixKey(tokens))).device_indices)
        == 3
    )
    assert pool.is_live(ticket.ref) and ("g", 8) in manager._states
    manager.release_route_lease(consumer.rid)
    assert not pool.is_live(ticket.ref) and not manager._states


def test_single_tracking_slot_remains_available_when_kmax_is_zero():
    manager, pool, cache = runtime_fixture(kmax=0)
    desire(manager, [320, 448])
    req = request()
    manager.prepare_state_only_batch([req])
    assert req.sampling_params.custom_params["convreplay_capture_endpoint"] == 320
    fb = forward_batch([req])
    manager.begin_capture(fb)
    cache.temporal[:, 4].fill_(320)
    manager.capture(fb)
    assert torch.all(manager._states[("g", 320)][0] == 320)
    assert ("g", 448) not in manager._states


def test_old_forward_completion_cannot_overwrite_new_ticket():
    manager, pool, cache = runtime_fixture()
    desire(manager, [320])
    req = request()
    manager.prepare_state_only_batch([req])
    fb = forward_batch([req], queue=(("g", 320, 2),), rows=(0,))
    manager.begin_capture(fb)
    old_ref = manager._state_replica_refs[("g", 320)]
    desire(manager, [], generation=1)
    desire(manager, [320], generation=2)
    manager.prepare_state_only_batch([request("new")])
    manager.capture(fb)
    assert not manager._states
    assert manager._state_replica_refs[("g", 320)] != old_ref


def test_real_observer_updates_desired_for_family_and_frontier():
    manager, pool, _ = runtime_fixture()
    observations = (
        (list(range(320)), PrefixMatchEvidence(0, "tree_end")),
        (list(range(448)), PrefixMatchEvidence(320, "tree_end")),
        (list(range(320)) + [999] * 192, PrefixMatchEvidence(320, "token_divergence")),
    )
    for tokens, evidence in observations:
        manager._observe_online_request(tokens, evidence=evidence)
    transition = manager._state_transition
    assert transition.generation == manager._runtime_plan_catalog.generation
    assert transition.desired
    assert all(isinstance(identity, str) for identity in transition.desired.values())


def test_empty_state_only_plan_is_an_explicit_envelope():
    planner = ConvReplayOnlinePlanner(
        enable_factors=False,
        policy="unified",
        budget_state_equivalents=0,
        min_join_tokens=64,
    )
    envelope = planner.observe(
        list(range(512)), evidence=PrefixMatchEvidence(0, "miss")
    )
    assert envelope is not None and envelope.plans == ()
