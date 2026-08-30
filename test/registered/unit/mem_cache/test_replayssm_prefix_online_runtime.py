import time
from dataclasses import replace
from types import SimpleNamespace

from sglang.srt.mem_cache.replayssm_prefix_online_runtime import (
    ReplaySSMOnlinePlannerRuntime,
    ReplaySSMOnlinePlannerRuntimeConfig,
)
from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMEdgeMode,
    ReplaySSMStateTier,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayoutStore,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMPrefixStateBinding,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaTier,
    ReplaySSMRadixRetirementResult,
)


def _compat():
    return ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )


class _Runtime:
    block = ReplaySSMPrefixBlockConfig(16, state_stride=64)
    desired_store = ReplaySSMDesiredLayoutStore()

    def __init__(self):
        self.desired_store = ReplaySSMDesiredLayoutStore()
        self.layouts = []
        self.epoch = 0
        self.records = ()
        self.radix_retirement_supported = False
        self.radix_retirement_calls = []

    def allocate_plan_epoch(self):
        self.epoch += 1
        return self.epoch

    def reconcile(self, layout):
        self.desired_store.publish(layout)
        self.layouts.append(layout)
        return SimpleNamespace(complete=False)

    def snapshot(self):
        return SimpleNamespace(records=self.records)

    def retire_radix_state_bindings(self, bindings):
        bindings = tuple(bindings)
        self.radix_retirement_calls.append(bindings)
        if not self.radix_retirement_supported:
            return ReplaySSMRadixRetirementResult(
                blocked=bindings, supported=False
            )
        retired_nodes = {
            (binding.node, binding.compatibility) for binding in bindings
        }
        self.records = tuple(
            record
            for record in self.records
            if (record.logical_id, record.compatibility) not in retired_nodes
        )
        return ReplaySSMRadixRetirementResult(retired=bindings)

    state_capacity = 0


def _config(**overrides):
    values = {
        "epoch_opportunities": 4,
        "estimator_decay": 0.0,
        "confidence_prior_mass": 1.0,
        "min_sample_mass": 1.0,
        "hbm_budget_bytes": 16,
        "dram_budget_bytes": 0,
        "state_bytes": 64,
        "factor_bytes": 16,
        "hbm_state_budget_bytes": 0,
        "hbm_factor_budget_bytes": 16,
        "dram_state_budget_bytes": 0,
        "dram_factor_budget_bytes": 0,
        "state_hbm_ms": 0.1,
        "state_dram_ms": 10.0,
        "factor_hbm_ms": 0.2,
        "factor_dram_ms": 2.0,
        "recompute_ms": 10.0,
        "cost_decay": 0.5,
        "lambda_hbm_values": (0.0, 0.1, 0.25, 1.0),
        "lambda_dram_values": (0.0,),
        "min_relative_gain": 0.0,
        "min_net_benefit": 0.0,
        "max_migration_bytes_per_epoch": 1024,
        "min_plan_lifetime_epochs": 0,
        "horizon_hits": 32.0,
    }
    values.update(overrides)
    return ReplaySSMOnlinePlannerRuntimeConfig(**values)


def _tokens(seed):
    return [seed + index for index in range(64)]


def test_no_hit_registers_full_chain_without_fabricating_reuse():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(epoch_opportunities=1),
    )
    tokens = _tokens(50)

    service.observe_request(token_ids=tokens, matched_tokens=0, extra_key=None)

    assert len(service._chains) == 1
    chain = next(iter(service._chains.values()))
    assert chain.token_ids == tuple(tokens)
    assert chain.estimator.num_edges == 4
    assert chain.estimator.sample_mass == 0
    assert service.telemetry.entries == 0
    assert service.telemetry.replans == 0
    assert runtime.layouts == []


def test_registry_counts_repeat_without_fabricating_first_request_hit():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(epoch_opportunities=32, min_sample_mass=4),
    )
    tokens = _tokens(60)

    for _ in range(2):
        service.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )

    chain = next(iter(service._chains.values()))
    assert chain.observed_requests == 2
    assert chain.estimator.sample_mass == 1
    assert service.telemetry.entries == 1
    assert service.telemetry.physical_entries == 0
    assert service.telemetry.lexical_only_entries == 1


def test_observation_separates_lexical_and_physical_overlap():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(epoch_opportunities=32, min_sample_mass=4),
    )

    service.observe_request(
        token_ids=_tokens(65),
        lexical_matched_tokens=48,
        physical_recoverable_tokens=16,
        extra_key=None,
    )

    chain = next(iter(service._chains.values()))
    assert chain.estimator.sample_mass == 1
    assert chain.estimator._pending[3] == 1
    assert service.telemetry.entries == 1
    assert service.telemetry.physical_entries == 1
    assert service.telemetry.lexical_only_entries == 1


def test_typed_observations_preview_each_entry_and_replan_at_sample_threshold():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(epoch_opportunities=32, min_sample_mass=4),
    )
    tokens = _tokens(68)
    service.observe_request(
        token_ids=tokens,
        lexical_matched_tokens=0,
        physical_recoverable_tokens=0,
        extra_key=None,
    )
    for _ in range(2):
        service.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )

    chain = next(iter(service._chains.values()))
    assert service.telemetry.epochs == 0
    assert service.telemetry.profile_updates == 2
    assert chain.latest_profile.hit_intensity == 2 / 3

    for _ in range(2):
        service.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )

    assert service.telemetry.opportunities == 5
    assert service.telemetry.epochs == 1
    assert service.telemetry.sample_triggered_epochs == 1
    assert service.telemetry.last_epoch_trigger == "sample"
    assert service.telemetry.replans == 1
    assert chain.latest_profile.hit_intensity == 4 / 5


def test_full_state_pool_triggers_pressure_replan_after_two_logical_samples():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=32,
            min_sample_mass=8,
            hbm_budget_bytes=64,
            hbm_state_budget_bytes=64,
            hbm_factor_budget_bytes=0,
        ),
    )
    service._hbm_state_pool_full = lambda: True
    tokens = _tokens(69)
    service.observe_request(
        token_ids=tokens,
        lexical_matched_tokens=0,
        physical_recoverable_tokens=0,
        extra_key=None,
    )
    for _ in range(2):
        service.observe_request(
            token_ids=tokens,
            lexical_matched_tokens=0,
            physical_recoverable_tokens=0,
            extra_key=None,
        )

    assert service.telemetry.opportunities == 3
    assert service.telemetry.epochs == 1
    assert service.telemetry.pressure_triggered_epochs == 1
    assert service.telemetry.last_epoch_trigger == "pressure"
    assert service.telemetry.replans == 1
    assert service.telemetry.accepted_plans == 1


def test_realized_seed_is_accounted_as_current_hbm_placement():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(hbm_budget_bytes=64, hbm_state_budget_bytes=64),
    )
    tokens = _tokens(75)
    chain = service.resolve_chain(tokens, len(tokens), None)
    node = ReplaySSMLogicalNodeId(chain.namespace, "seed", len(tokens))

    service.register_seed_plan(chain=chain, node=node)

    plan = service._current_plans[chain.namespace]
    assert plan.node_state[-1].value == "hbm"
    assert plan.edge_mode[-1] is None
    assert plan.usage.hbm_state_bytes == 64
    assert service.telemetry.bootstrap_plans_registered == 1


def test_immature_probationary_resident_defers_global_replan():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=2,
            min_sample_mass=4,
            hbm_budget_bytes=64,
            hbm_state_budget_bytes=64,
        ),
    )
    tokens = _tokens(76)
    chain = service.resolve_chain(tokens, len(tokens), None)
    state = service._chains[chain.namespace]
    node = service._logical_chain(state)[0][-1]
    service.register_seed_plan(chain=chain, node=node)

    for _ in range(2):
        service.observe_request(token_ids=tokens, matched_tokens=16, extra_key=None)

    assert service.telemetry.epochs == 1
    assert service.telemetry.replans == 0
    assert service.telemetry.immature_resident_deferrals == 1
    assert service.telemetry.last_acceptance_reason == "insufficient_resident_samples"


def test_probationary_resident_deferral_is_bounded():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=2,
            min_sample_mass=4,
            hbm_budget_bytes=64,
            hbm_state_budget_bytes=64,
            resident_refresh_epochs=2,
        ),
    )
    tokens = _tokens(77)
    chain = service.resolve_chain(tokens, len(tokens), None)
    state = service._chains[chain.namespace]
    node = service._logical_chain(state)[0][-1]
    service.register_seed_plan(chain=chain, node=node)

    for _ in range(4):
        service.observe_request(token_ids=tokens, matched_tokens=16, extra_key=None)

    assert service.telemetry.epochs == 2
    assert service.telemetry.immature_resident_deferrals == 1
    assert service.telemetry.replans == 1
    assert service.telemetry.last_acceptance_reason != "insufficient_resident_samples"


def test_plan_transition_must_retain_current_objects_until_replacements_exist():
    state = ReplaySSMStateTier.HBM
    factor = ReplaySSMEdgeMode.FACTOR_HBM
    recompute = ReplaySSMEdgeMode.RECOMPUTE
    current = SimpleNamespace(
        node_state=(None, state, None),
        edge_mode=(None, None, recompute),
    )
    moved_state = SimpleNamespace(
        node_state=(None, None, state),
        edge_mode=(None, recompute, None),
    )
    additive_factor = SimpleNamespace(
        node_state=(None, state, None),
        edge_mode=(None, None, factor),
    )

    assert not ReplaySSMOnlinePlannerRuntime._preserves_persistent_objects(
        current, moved_state
    )
    assert ReplaySSMOnlinePlannerRuntime._preserves_persistent_objects(
        current, additive_factor
    )


def test_online_transition_rejects_retirement_of_realized_seed_state():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(hbm_budget_bytes=64, hbm_state_budget_bytes=64),
    )
    tokens = _tokens(75)
    chain = service.resolve_chain(tokens, len(tokens), None)
    state = service._chains[chain.namespace]
    node = service._logical_chain(state)[0][-1]
    service.register_seed_plan(chain=chain, node=node)
    current = service._current_plans[chain.namespace]
    moved_states = list(current.node_state)
    moved_states[-1] = None
    moved_states[1] = ReplaySSMStateTier.HBM
    candidate = replace(current, node_state=tuple(moved_states))
    record = SimpleNamespace(
        handle=SimpleNamespace(
            kind=ReplaySSMReplicaKind.STATE,
            tier=ReplaySSMReplicaTier.HBM,
        ),
        logical_id=node,
        compatibility=_compat(),
    )
    runtime.snapshot = lambda: SimpleNamespace(records=(record,))

    assert service._retires_realized_objects(
        chain.namespace, state, current, candidate
    )


def test_online_transition_authorizes_realized_state_retirement_through_radix():
    runtime = _Runtime()
    runtime.radix_retirement_supported = True
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(hbm_budget_bytes=64, hbm_state_budget_bytes=64),
    )
    tokens = _tokens(78)
    chain = service.resolve_chain(tokens, len(tokens), None)
    state = service._chains[chain.namespace]
    nodes, _edges = service._logical_chain(state)
    service.register_seed_plan(chain=chain, node=nodes[-1])
    current = service._current_plans[chain.namespace]
    moved_states = list(current.node_state)
    moved_states[-1] = None
    moved_states[1] = ReplaySSMStateTier.HBM
    candidate = replace(current, node_state=tuple(moved_states))
    runtime.records = (
        SimpleNamespace(
            handle=SimpleNamespace(
                kind=ReplaySSMReplicaKind.STATE,
                tier=ReplaySSMReplicaTier.HBM,
            ),
            logical_id=nodes[-1],
            compatibility=_compat(),
        ),
    )
    active = ((chain.namespace, state, SimpleNamespace()),)

    assert service._authorize_candidate_transition(active, (candidate,))
    assert runtime.radix_retirement_calls == [
        (ReplaySSMPrefixStateBinding(nodes[-1], _compat()),)
    ]
    assert runtime.records == ()
    assert service.telemetry.radix_retirement_attempts == 1
    assert service.telemetry.radix_state_bindings_retired == 1
    assert service.telemetry.radix_retirement_deferrals == 0


def test_online_transition_does_not_retire_shared_branch_state():
    runtime = _Runtime()
    runtime.radix_retirement_supported = True
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(hbm_budget_bytes=64, hbm_state_budget_bytes=64),
    )
    tokens = _tokens(79)
    chain = service.resolve_chain(tokens, len(tokens), None)
    state = service._chains[chain.namespace]
    nodes, _edges = service._logical_chain(state)
    service.register_seed_plan(chain=chain, node=nodes[-1])
    current = service._current_plans[chain.namespace]
    moved_states = list(current.node_state)
    moved_states[-1] = None
    moved_states[1] = ReplaySSMStateTier.HBM
    candidate = replace(current, node_state=tuple(moved_states))
    runtime.records = (
        SimpleNamespace(
            handle=SimpleNamespace(
                kind=ReplaySSMReplicaKind.STATE,
                tier=ReplaySSMReplicaTier.HBM,
            ),
            logical_id=nodes[-1],
            compatibility=_compat(),
        ),
    )
    runtime.filter_planner_retirable_state_bindings = lambda bindings: ()
    active = ((chain.namespace, state, SimpleNamespace()),)

    assert not service._authorize_candidate_transition(active, (candidate,))
    assert runtime.radix_retirement_calls == []
    assert runtime.records
    assert service.telemetry.shared_state_retirement_rejections == 1
    assert service.telemetry.last_acceptance_reason == "shared_state_retirement_protected"


def test_hot_and_cold_chains_with_same_conditional_depth_get_different_layouts():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime, compatibility=_compat(), config=_config()
    )
    hot = _tokens(100)
    cold = _tokens(1000)
    for index in range(4):
        service.observe_request(
            token_ids=hot if index < 3 else cold,
            matched_tokens=16,
            extra_key=None,
        )
    assert service.telemetry.replans == 1
    assert service.telemetry.accepted_plans == 1
    assert len(runtime.layouts) == 1
    assert set(runtime.layouts[0].factor_replicas.values()) == {
        frozenset({ReplaySSMReplicaTier.HBM})
    }
    internal = service.internal_state()
    hot_state = next(
        chain for chain in internal["chains"] if chain["generation"] is not None
    )
    assert hot_state["hit_intensity"] == 0.75
    assert hot_state["desired_objects"] == 1
    assert hot_state["pending_objects"] == 1
    cold_namespace = service.resolve_chain(cold, 16, None).namespace
    assert runtime.desired_store.get(cold_namespace, _compat()) is None


def test_online_planner_can_target_dram_factor_tier():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=1,
            hbm_budget_bytes=0,
            dram_budget_bytes=16,
            hbm_factor_budget_bytes=0,
            dram_factor_budget_bytes=16,
            lambda_hbm_values=(0.0,),
            lambda_dram_values=(0.0, 0.1, 1.0),
        ),
    )
    service.observe_request(token_ids=_tokens(150), matched_tokens=16, extra_key=None)
    assert set(runtime.layouts[0].factor_replicas.values()) == {
        frozenset({ReplaySSMReplicaTier.DRAM})
    }


def test_online_planner_bounds_new_dirty_chains_per_epoch():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=4,
            estimator_decay=0.9,
            max_hot_chains=2,
            max_dirty_chains_per_epoch=2,
        ),
    )
    for seed in (100, 1000, 2000, 3000):
        service.observe_request(
            token_ids=_tokens(seed), matched_tokens=16, extra_key=None
        )
    assert service.telemetry.tracked_chains == 4
    assert service.telemetry.eligible_chains == 4
    assert service.telemetry.planned_chains == 2
    assert service.telemetry.deferred_dirty_chains == 2
    assert sum(state.dirty for state in service._chains.values()) == 2


def test_online_planner_discards_candidate_after_hard_deadline(monkeypatch):
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=1,
            replan_soft_deadline_ms=1.0,
            replan_hard_deadline_ms=2.0,
        ),
    )
    original = service._coordinator.replan

    def delayed_replan(**kwargs):
        time.sleep(0.01)
        return original(**kwargs)

    monkeypatch.setattr(service._coordinator, "replan", delayed_replan)
    service.observe_request(token_ids=_tokens(100), matched_tokens=16, extra_key=None)
    assert service.telemetry.replans == 1
    assert service.telemetry.replan_soft_overruns == 1
    assert service.telemetry.replan_hard_rejections == 1
    assert service.telemetry.last_acceptance_reason == "replan_deadline"
    assert service.telemetry.accepted_plans == 0
    assert service._current_plans == {}
    assert all(state.dirty for state in service._chains.values())


def test_clean_resident_skips_empty_epochs_until_refresh_interval():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=1,
            estimator_decay=0.9,
            resident_refresh_epochs=4,
        ),
    )
    service.observe_request(token_ids=_tokens(100), matched_tokens=16, extra_key=None)
    assert service.telemetry.replans == 1
    assert service._current_plans

    for _ in range(3):
        service.observe_request(token_ids=(), matched_tokens=0, extra_key=None)
    assert service.telemetry.epochs == 4
    assert service.telemetry.replans == 1

    service.observe_request(token_ids=(), matched_tokens=0, extra_key=None)
    assert service.telemetry.epochs == 5
    assert service.telemetry.replans == 2


def test_workload_drift_replaces_factor_with_recompute_generation():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            estimator_decay=0.5,
            epoch_opportunities=2,
            min_relative_gain=0.0,
        ),
    )
    tokens = _tokens(200)
    for _ in range(2):
        service.observe_request(token_ids=tokens, matched_tokens=16, extra_key=None)
    first = runtime.layouts[-1]
    assert first.factor_replicas

    replacement = _tokens(3000)
    for _ in range(2):
        service.observe_request(
            token_ids=replacement, matched_tokens=16, extra_key=None
        )
    old_namespace = service.resolve_chain(tokens, 16, None).namespace
    new_namespace = service.resolve_chain(replacement, 16, None).namespace
    old_layout = runtime.desired_store.get(old_namespace, _compat())
    new_layout = runtime.desired_store.get(new_namespace, _compat())
    assert old_layout.epoch > first.epoch
    assert old_layout.factor_replicas == {}
    assert new_layout.factor_replicas


def test_fully_cold_chain_reclaims_previous_factor_layout():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(epoch_opportunities=1, estimator_decay=0.0),
    )
    tokens = _tokens(250)
    service.observe_request(token_ids=tokens, matched_tokens=16, extra_key=None)
    namespace = service.resolve_chain(tokens, 16, None).namespace
    assert runtime.desired_store.get(namespace, _compat()).factor_replicas

    service.observe_request(token_ids=_tokens(9000), matched_tokens=0, extra_key=None)
    reclaimed = runtime.desired_store.get(namespace, _compat())
    assert reclaimed.factor_replicas == {}
    assert service.telemetry.last_acceptance_reason == "resource_reclaim"
    assert service.telemetry.fast_cold_reclaims == 1


def test_cold_seed_reclaim_skips_price_controller():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=1,
            hbm_budget_bytes=128,
            hbm_state_budget_bytes=128,
            min_plan_lifetime_epochs=0,
        ),
    )
    for seed in (270, 370):
        tokens = _tokens(seed)
        chain = service.resolve_chain(tokens, len(tokens), None)
        service.register_seed_plan(
            chain=chain,
            node=ReplaySSMLogicalNodeId(chain.namespace, "seed", len(tokens)),
        )

    service.observe_request(token_ids=(), matched_tokens=0, extra_key=None)

    assert service.telemetry.replans == 1
    assert service.telemetry.fast_cold_reclaims == 1
    assert service.telemetry.accepted_plans == 1
    assert service.telemetry.last_selection_mode == "cold_reclaim"
    assert service.telemetry.last_hbm_bytes == 0
    assert len(runtime.layouts) == 2
    assert all(not layout.state_replicas for layout in runtime.layouts)


def test_cold_realized_seed_reclaim_routes_through_radix():
    runtime = _Runtime()
    runtime.radix_retirement_supported = True
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(
            epoch_opportunities=1,
            estimator_decay=0.0,
            hbm_budget_bytes=64,
            hbm_state_budget_bytes=64,
            min_plan_lifetime_epochs=0,
        ),
    )
    tokens = _tokens(275)
    chain = service.resolve_chain(tokens, len(tokens), None)
    state = service._chains[chain.namespace]
    node = service._logical_chain(state)[0][-1]
    service.register_seed_plan(chain=chain, node=node)
    runtime.records = (
        SimpleNamespace(
            handle=SimpleNamespace(
                kind=ReplaySSMReplicaKind.STATE,
                tier=ReplaySSMReplicaTier.HBM,
            ),
            logical_id=node,
            compatibility=_compat(),
        ),
    )

    service.observe_request(token_ids=(), matched_tokens=0, extra_key=None)

    binding = ReplaySSMPrefixStateBinding(node, _compat())
    assert runtime.radix_retirement_calls == [(binding,)]
    assert runtime.records == ()
    assert service.telemetry.fast_cold_reclaims == 1
    assert service.telemetry.accepted_plans == 1
    assert service.telemetry.radix_state_bindings_retired == 1
    assert runtime.layouts[-1].state_replicas == {}


def test_first_plan_bypasses_lifetime_then_churn_is_rejected():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(min_plan_lifetime_epochs=3),
    )
    tokens = _tokens(400)
    for _ in range(4):
        service.observe_request(token_ids=tokens, matched_tokens=16, extra_key=None)
    assert runtime.layouts

    replacement = _tokens(4000)
    for _ in range(4):
        service.observe_request(
            token_ids=replacement, matched_tokens=16, extra_key=None
        )
    assert service.telemetry.rejected_plans >= 1
    assert service.telemetry.last_acceptance_reason == "minimum_lifetime"


def test_chain_registry_splits_divergent_lineages_and_extends_compatible_one():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime, compatibility=_compat(), config=_config()
    )
    base = _tokens(500)
    first = service.resolve_chain(base[:32], 32, None)
    extended = service.resolve_chain(base, 64, None)
    assert extended.namespace == first.namespace
    divergent = base[:16] + _tokens(900)[:16]
    branch = service.resolve_chain(divergent, 32, None)
    assert branch.namespace != first.namespace


def test_chain_extension_preserves_seed_placement_and_adds_recompute_tail():
    runtime = _Runtime()
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(hbm_budget_bytes=64, hbm_state_budget_bytes=64),
    )
    tokens = _tokens(550)
    initial = service.resolve_chain(tokens[:32], 32, None)
    service.register_seed_plan(
        chain=initial,
        node=ReplaySSMLogicalNodeId(initial.namespace, "seed", 32),
    )

    extended = service.resolve_chain(tokens, 64, None)

    plan = service._current_plans[extended.namespace]
    assert len(plan.node_state) == 5
    assert plan.node_state[2] == ReplaySSMStateTier.HBM
    assert plan.edge_mode[3:] == (
        ReplaySSMEdgeMode.RECOMPUTE,
        ReplaySSMEdgeMode.RECOMPUTE,
    )


def test_completed_restore_samples_update_only_next_epoch_cost_snapshot():
    runtime = _Runtime()
    sample = SimpleNamespace(
        predicted_ms=10.0,
        actual_ms=8.0,
        state_hbm_loads=0,
        state_dram_loads=0,
        factor_hbm_blocks=0,
        factor_dram_blocks=0,
        recompute_blocks=2,
    )
    runtime.samples = [sample]

    def drain():
        samples, runtime.samples = tuple(runtime.samples), []
        return samples

    runtime.drain_restore_measurements = drain
    service = ReplaySSMOnlinePlannerRuntime(
        runtime=runtime,
        compatibility=_compat(),
        config=_config(epoch_opportunities=1, cost_decay=0.5),
    )
    assert service.telemetry.calibrated_recompute_ms == 10.0
    service.observe_request(token_ids=(), matched_tokens=0, extra_key=None)
    assert service.telemetry.calibration_samples == 1
    assert service.telemetry.calibrated_recompute_ms == 7.0
    assert service.telemetry.last_predicted_restore_ms == 10.0
    assert service.telemetry.last_actual_restore_ms == 8.0
