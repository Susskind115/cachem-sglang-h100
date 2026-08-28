from types import SimpleNamespace

from sglang.srt.mem_cache.replayssm_prefix_online_runtime import (
    ReplaySSMOnlinePlannerRuntime,
    ReplaySSMOnlinePlannerRuntimeConfig,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayoutStore,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMReplicaTier,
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

    def allocate_plan_epoch(self):
        self.epoch += 1
        return self.epoch

    def reconcile(self, layout):
        self.desired_store.publish(layout)
        self.layouts.append(layout)
        return SimpleNamespace(complete=False)

    def snapshot(self):
        return SimpleNamespace(records=())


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
