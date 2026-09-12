"""Foreground online Planner V2 control service for ReplaySSM prefix chains."""

from __future__ import annotations

import hashlib
import math
import time
from array import array
from dataclasses import asdict, dataclass, replace

from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMLatencyProfilePoint,
    ReplaySSMLatencyV3Model,
    ReplaySSMMILPMemoryModel,
    validate_latency_v3_profile,
)
from sglang.srt.mem_cache.replayssm_prefix_online_control import (
    ReplaySSMChainWorkloadEstimator,
    ReplaySSMOnlineReplanCoordinator,
    ReplaySSMPlanAcceptance,
    ReplaySSMPlanAcceptanceConfig,
    ReplaySSMPlanMigrationEstimate,
)
from sglang.srt.mem_cache.replayssm_prefix_plan_adapter import (
    desired_plan_to_layout,
)
from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMDesiredPlan,
    ReplaySSMEdgeMode,
    ReplaySSMPlannerConfig,
    ReplaySSMPlannerCosts,
    ReplaySSMPlannerResourceUsage,
    ReplaySSMPricedChainPlanner,
    ReplaySSMStateTier,
    ReplaySSMWorkloadProfile,
)
from sglang.srt.mem_cache.replayssm_prefix_price_controller import (
    ReplaySSMChainPlanningProblem,
    ReplaySSMGridPriceController,
    ReplaySSMPriceControllerResult,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixStateBinding,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaTier,
)


def _prefix_hash(token_ids: tuple[int, ...], length: int) -> str:
    if length == 0:
        return "root"
    return hashlib.sha256(array("q", token_ids[:length]).tobytes()).hexdigest()


@dataclass(frozen=True)
class ReplaySSMOnlinePlannerRuntimeConfig:
    epoch_opportunities: int
    estimator_decay: float
    confidence_prior_mass: float
    min_sample_mass: float
    hbm_budget_bytes: int
    dram_budget_bytes: int
    state_bytes: int
    factor_bytes: int
    hbm_state_budget_bytes: int
    hbm_factor_budget_bytes: int
    dram_state_budget_bytes: int
    dram_factor_budget_bytes: int
    state_hbm_ms: float
    state_dram_ms: float
    factor_hbm_ms: float
    factor_dram_ms: float
    recompute_ms: float
    cost_decay: float
    lambda_hbm_values: tuple[float, ...]
    lambda_dram_values: tuple[float, ...]
    min_relative_gain: float
    min_net_benefit: float
    max_migration_bytes_per_epoch: int
    min_plan_lifetime_epochs: int
    horizon_hits: float
    max_restore_tokens: int | None = None
    max_hot_chains: int = 1024
    max_dirty_chains_per_epoch: int = 2
    max_candidates_per_chain: int = 8
    max_exact_candidates_per_chain: int = 32
    exact_global_chain_limit: int = 6
    global_repair_passes: int = 2
    max_price_pairs: int = 28
    resident_refresh_epochs: int = 4
    probationary_grace_epochs: int = 1
    replan_soft_deadline_ms: float = 20.0
    replan_hard_deadline_ms: float = 50.0
    sample_replan_thresholds: tuple[int, ...] = (1, 2, 4, 8)
    pressure_min_sample_mass: float = 2.0
    milp_thread_count: int = 8
    milp_idle_grace_seconds: float = 0.0
    milp_small_problem_limit: int = 256
    milp_small_time_limit_seconds: float = 0.5
    milp_medium_time_limit_seconds: float = 3.5
    milp_max_snapshot_age_epochs: int = 4
    milp_reprice_stale_results: bool = False
    milp_shutdown_timeout_seconds: float = 1.0
    milp_factor_min_observations: int = 8
    milp_partial_factor_min_horizon_hits: float = 128.0
    milp_partial_factor_min_observations: int = 8
    milp_objective_mode: str = "cost_v1"
    milp_recovery_mode: str = "legacy"
    history_max_trajectories: int = 128
    history_max_shapes: int = 128
    milp_latency_profile: tuple[ReplaySSMLatencyProfilePoint, ...] = ()
    milp_latency_v3_model: ReplaySSMLatencyV3Model | None = None
    milp_state_retirement_ms: float = 0.0
    milp_factor_retirement_ms: float = 0.0
    milp_joint_recompute_ms_per_token: float = 0.0
    milp_deferred_min_tokens: int = 1024
    milp_memory_model: ReplaySSMMILPMemoryModel | None = None

    def __post_init__(self) -> None:
        if self.epoch_opportunities < 1:
            raise ValueError("online planner epoch opportunities must be positive")
        if not math.isfinite(self.min_sample_mass) or self.min_sample_mass < 0:
            raise ValueError("minimum estimator sample mass must be non-negative")
        if self.hbm_budget_bytes < 0 or self.dram_budget_bytes < 0:
            raise ValueError("online planner budgets must be non-negative")
        if self.state_bytes < 1 or self.factor_bytes < 1:
            raise ValueError("online planner object bytes must be positive")
        if min(
            self.hbm_state_budget_bytes,
            self.hbm_factor_budget_bytes,
            self.dram_state_budget_bytes,
            self.dram_factor_budget_bytes,
        ) < 0:
            raise ValueError("online planner typed budgets must be non-negative")
        if self.max_restore_tokens is not None and self.max_restore_tokens < 0:
            raise ValueError("maximum restore tokens must be non-negative")
        if self.probationary_grace_epochs < 0:
            raise ValueError("probationary grace epochs must be non-negative")
        if min(
            self.max_hot_chains,
            self.max_dirty_chains_per_epoch,
            self.max_candidates_per_chain,
            self.max_exact_candidates_per_chain,
            self.exact_global_chain_limit,
            self.global_repair_passes,
            self.max_price_pairs,
            self.resident_refresh_epochs,
        ) < 1:
            raise ValueError("online planner chain limits must be positive")
        if (
            not math.isfinite(self.replan_soft_deadline_ms)
            or not math.isfinite(self.replan_hard_deadline_ms)
            or self.replan_soft_deadline_ms <= 0
            or self.replan_hard_deadline_ms < self.replan_soft_deadline_ms
        ):
            raise ValueError("online planner deadlines must satisfy 0 < soft <= hard")
        if not math.isfinite(self.cost_decay) or not 0 <= self.cost_decay < 1:
            raise ValueError("online cost EWMA decay must be within [0, 1)")
        if (
            not self.sample_replan_thresholds
            or any(value < 1 for value in self.sample_replan_thresholds)
            or tuple(sorted(set(self.sample_replan_thresholds)))
            != self.sample_replan_thresholds
        ):
            raise ValueError(
                "sample replan thresholds must be positive and strictly increasing"
            )
        if (
            not math.isfinite(self.pressure_min_sample_mass)
            or self.pressure_min_sample_mass < 1
        ):
            raise ValueError("pressure sample mass must be finite and positive")
        if min(
            self.milp_thread_count,
            self.milp_small_problem_limit,
            self.milp_max_snapshot_age_epochs,
        ) < 1:
            raise ValueError("MILP worker limits must be positive")
        if (
            not math.isfinite(self.milp_idle_grace_seconds)
            or self.milp_idle_grace_seconds < 0
        ):
            raise ValueError("MILP idle grace must be finite and non-negative")
        if (
            not math.isfinite(self.milp_small_time_limit_seconds)
            or not math.isfinite(self.milp_medium_time_limit_seconds)
            or not math.isfinite(self.milp_shutdown_timeout_seconds)
            or min(
                self.milp_small_time_limit_seconds,
                self.milp_medium_time_limit_seconds,
                self.milp_shutdown_timeout_seconds,
            )
            <= 0
        ):
            raise ValueError("MILP worker timeouts must be finite and positive")
        if (
            not math.isfinite(self.milp_partial_factor_min_horizon_hits)
            or self.milp_partial_factor_min_horizon_hits < 1
        ):
            raise ValueError("partial Factor horizon must be finite and positive")
        if min(
            self.milp_factor_min_observations,
            self.milp_partial_factor_min_observations,
        ) < 1:
            raise ValueError("Factor observations must be positive")
        if self.milp_recovery_mode not in ("legacy", "shadow", "selected"):
            raise ValueError("request recovery mode must be legacy, shadow or selected")
        if min(self.history_max_trajectories, self.history_max_shapes) < 1:
            raise ValueError("selected history limits must be positive")
        if self.milp_recovery_mode == "selected" and self.horizon_hits <= 0:
            raise ValueError("selected recovery requires a positive forecast horizon")
        if (
            self.milp_recovery_mode != "legacy"
            and self.milp_objective_mode == "cost_v1"
        ):
            raise ValueError("request recovery shadow requires a latency objective")
        if self.milp_objective_mode not in (
            "cost_v1",
            "latency_v2",
            "latency_v3",
        ):
            raise ValueError(
                "MILP objective must be cost_v1, latency_v2, or latency_v3"
            )
        if self.milp_objective_mode in ("latency_v2", "latency_v3"):
            if not self.milp_latency_profile:
                raise ValueError(
                    f"{self.milp_objective_mode} requires a measured latency profile"
                )
            if self.milp_objective_mode == "latency_v3":
                validate_latency_v3_profile(self.milp_latency_profile)
                if self.milp_latency_v3_model is None:
                    raise ValueError(
                        "latency_v3 requires a compact State-backed model"
                    )
        if min(
            self.milp_state_retirement_ms,
            self.milp_factor_retirement_ms,
            self.milp_joint_recompute_ms_per_token,
        ) < 0:
            raise ValueError("MILP retirement costs must be non-negative")
        if self.milp_deferred_min_tokens < 1:
            raise ValueError("MILP deferred minimum must be positive")


@dataclass(frozen=True)
class ReplaySSMResolvedChain:
    namespace: str
    token_ids: tuple[int, ...]
    num_edges: int
    registry_matched_tokens: int = 0
    trajectory_id: str | None = None


@dataclass
class _ChainState:
    namespace: str
    token_ids: tuple[int, ...]
    estimator: ReplaySSMChainWorkloadEstimator
    latest_profile: ReplaySSMWorkloadProfile | None = None
    dirty: bool = False
    last_planned_epoch: int = 0
    observed_requests: int = 0
    lexical_entries: int = 0
    pressure_triggered: bool = False
    probationary_seed_epoch: int | None = None


@dataclass
class ReplaySSMOnlinePlannerTelemetry:
    opportunities: int = 0
    entries: int = 0
    physical_entries: int = 0
    lexical_only_entries: int = 0
    profile_updates: int = 0
    epochs: int = 0
    sample_triggered_epochs: int = 0
    pressure_triggered_epochs: int = 0
    last_epoch_trigger: str = "none"
    replans: int = 0
    fast_cold_reclaims: int = 0
    accepted_plans: int = 0
    rejected_plans: int = 0
    unchanged_plans: int = 0
    layouts_published: int = 0
    bootstrap_plans_registered: int = 0
    last_lambda_hbm: float = 0.0
    last_lambda_dram: float = 0.0
    last_hbm_bytes: int = 0
    last_dram_bytes: int = 0
    last_selection_mode: str = "none"
    last_candidate_count: int = 0
    tracked_chains: int = 0
    eligible_chains: int = 0
    planned_chains: int = 0
    deferred_dirty_chains: int = 0
    last_replan_ms: float = 0.0
    replan_soft_overruns: int = 0
    replan_hard_rejections: int = 0
    unsafe_transition_rejections: int = 0
    radix_retirement_attempts: int = 0
    radix_state_bindings_retired: int = 0
    radix_retirement_deferrals: int = 0
    shared_state_retirement_rejections: int = 0
    immature_resident_deferrals: int = 0
    last_acceptance_reason: str = "none"
    calibration_samples: int = 0
    mixed_calibration_samples: int = 0
    last_predicted_restore_ms: float = 0.0
    last_actual_restore_ms: float = 0.0
    last_prediction_relative_error: float = 0.0
    calibrated_state_hbm_ms: float = 0.0
    calibrated_state_dram_ms: float = 0.0
    calibrated_factor_hbm_ms: float = 0.0
    calibrated_factor_dram_ms: float = 0.0
    calibrated_recompute_ms: float = 0.0


class ReplaySSMOnlinePlannerRuntime:
    """Observe completed extends and synchronously replan at epoch boundaries."""

    def __init__(self, *, runtime, compatibility, config) -> None:
        self.runtime = runtime
        self.compatibility: ReplaySSMCompatibilityKey = compatibility
        self.config: ReplaySSMOnlinePlannerRuntimeConfig = config
        self.telemetry = ReplaySSMOnlinePlannerTelemetry()
        self._chains: dict[str, _ChainState] = {}
        self._base_lineages: dict[tuple, list[str]] = {}
        self._epoch_opportunities = 0
        self._control_epoch = 0
        self._last_switch_epoch = 0
        self._has_accepted_plan = False
        self._current_plans: dict[str, ReplaySSMDesiredPlan] = {}
        self._price_controller = ReplaySSMGridPriceController(
            config.lambda_hbm_values,
            config.lambda_dram_values,
            usage_validator=self._usage_fits_typed_pools,
            max_candidates_per_chain=config.max_candidates_per_chain,
            max_exact_candidates_per_chain=config.max_exact_candidates_per_chain,
            exact_chain_limit=config.exact_global_chain_limit,
            greedy_repair_passes=config.global_repair_passes,
            max_price_pairs=config.max_price_pairs,
        )
        self._coordinator = ReplaySSMOnlineReplanCoordinator(
            price_controller=self._price_controller,
            plan_acceptance=ReplaySSMPlanAcceptance(
                ReplaySSMPlanAcceptanceConfig(
                    min_relative_gain=config.min_relative_gain,
                    min_net_benefit=config.min_net_benefit,
                    max_migration_bytes_per_epoch=(
                        config.max_migration_bytes_per_epoch
                    ),
                    min_plan_lifetime_epochs=config.min_plan_lifetime_epochs,
                )
            ),
        )
        self._costs = ReplaySSMPlannerCosts(
            state_hbm_load=config.state_hbm_ms,
            state_dram_load=config.state_dram_ms,
            factor_hbm=config.factor_hbm_ms,
            factor_dram=config.factor_dram_ms,
            recompute=config.recompute_ms,
            state_hbm_usage=ReplaySSMPlannerResourceUsage(
                hbm_bytes=config.state_bytes,
                hbm_state_bytes=config.state_bytes,
            ),
            state_dram_usage=ReplaySSMPlannerResourceUsage(
                dram_bytes=config.state_bytes,
                dram_state_bytes=config.state_bytes,
            ),
            factor_hbm_usage=ReplaySSMPlannerResourceUsage(
                hbm_bytes=config.factor_bytes,
                hbm_factor_bytes=config.factor_bytes,
            ),
            factor_dram_usage=ReplaySSMPlannerResourceUsage(
                dram_bytes=config.factor_bytes,
                dram_factor_bytes=config.factor_bytes,
            ),
            allow_state_hbm=config.hbm_state_budget_bytes >= config.state_bytes,
            allow_state_dram=config.dram_state_budget_bytes >= config.state_bytes,
            allow_factor_hbm=config.hbm_factor_budget_bytes >= config.factor_bytes,
            allow_factor_dram=config.dram_factor_budget_bytes >= config.factor_bytes,
        )
        self._publish_calibrated_costs()

    def clear(self) -> None:
        self.telemetry = ReplaySSMOnlinePlannerTelemetry()
        self._chains.clear()
        self._base_lineages.clear()
        self._epoch_opportunities = 0
        self._control_epoch = 0
        self._last_switch_epoch = 0
        self._has_accepted_plan = False
        self._current_plans.clear()

    def internal_state(self) -> dict:
        catalog = self.runtime.snapshot()
        chains = []
        for namespace in sorted(self._chains):
            state = self._chains[namespace]
            profile = state.latest_profile
            plan = self._current_plans.get(namespace)
            layout = self.runtime.desired_store.get(namespace, self.compatibility)
            desired_keys = set()
            if layout is not None:
                desired_keys.update(
                    (ReplaySSMReplicaKind.STATE, node, tier)
                    for node, tiers in layout.state_replicas.items()
                    for tier in tiers
                )
                desired_keys.update(
                    (ReplaySSMReplicaKind.FACTOR, edge, tier)
                    for edge, tiers in layout.factor_replicas.items()
                    for tier in tiers
                )
            realized_keys = {
                (record.handle.kind, record.logical_id, record.handle.tier)
                for record in catalog.records
                if self._logical_namespace(record.logical_id) == namespace
                and record.compatibility == self.compatibility
            }
            chains.append(
                {
                    "namespace": namespace,
                    "num_edges": state.estimator.num_edges,
                    "sample_mass": state.estimator.sample_mass,
                    "probabilities": (
                        None if profile is None else profile.probabilities
                    ),
                    "hit_intensity": (
                        None if profile is None else profile.hit_intensity
                    ),
                    "confidence": None if profile is None else profile.confidence,
                    "generation": None if layout is None else layout.epoch,
                    "node_state": (
                        None
                        if plan is None
                        else [
                            None if tier is None else tier.value
                            for tier in plan.node_state
                        ]
                    ),
                    "edge_mode": (
                        None
                        if plan is None
                        else [
                            None if mode is None else mode.value
                            for mode in plan.edge_mode
                        ]
                    ),
                    "predicted_restore_cost": (
                        None
                        if plan is None
                        or profile is None
                        or len(plan.node_state) != len(profile.probabilities)
                        else self._evaluate_plan(profile, plan)
                    ),
                    "desired_objects": len(desired_keys),
                    "realized_desired_objects": len(desired_keys & realized_keys),
                    "pending_objects": len(desired_keys - realized_keys),
                    "obsolete_realized_objects": len(realized_keys - desired_keys),
                }
            )
        physical_budget = getattr(self.runtime, "physical_budget", None)
        dram_physical_budget = getattr(self.runtime, "dram_physical_budget", None)
        runtime_telemetry = getattr(self.runtime, "telemetry", None)
        return {
            **asdict(self.telemetry),
            "runtime_telemetry": (
                None if runtime_telemetry is None else asdict(runtime_telemetry())
            ),
            "physical_budget": (
                None if physical_budget is None else asdict(physical_budget)
            ),
            "dram_physical_budget": (
                None
                if dram_physical_budget is None
                else asdict(dram_physical_budget)
            ),
            "chains": chains,
        }

    def resolve_chain(
        self, token_ids, matched_tokens: int, extra_key
    ) -> ReplaySSMResolvedChain:
        block_size = self.runtime.block.factor_block_size
        regular_tokens = matched_tokens - matched_tokens % block_size
        if regular_tokens < block_size:
            raise ValueError("online planner chain requires one complete Factor edge")
        tokens = tuple(int(token) for token in token_ids[:regular_tokens])
        base_key = (
            self.compatibility,
            extra_key,
            _prefix_hash(tokens, block_size),
        )
        candidates = []
        for namespace in self._base_lineages.get(base_key, ()):
            state = self._chains[namespace]
            shared = min(len(state.token_ids), len(tokens))
            if state.token_ids[:shared] == tokens[:shared]:
                candidates.append(state)
        registry_matched_tokens = 0
        if candidates:
            state = max(candidates, key=lambda item: len(item.token_ids))
            registry_matched_tokens = min(len(state.token_ids), len(tokens))
            if len(tokens) > len(state.token_ids):
                state.token_ids = tokens
                state.estimator.extend_num_edges(regular_tokens // block_size)
                self._extend_current_plan(
                    state.namespace, state.estimator.num_edges
                )
        else:
            namespace_seed = (
                f"{self.compatibility!r}:{extra_key!r}:"
                f"{_prefix_hash(tokens, len(tokens))}:{len(self._chains)}"
            )
            namespace = hashlib.sha256(namespace_seed.encode("utf-8")).hexdigest()
            state = _ChainState(
                namespace=namespace,
                token_ids=tokens,
                estimator=ReplaySSMChainWorkloadEstimator(
                    num_edges=regular_tokens // block_size,
                    decay=self.config.estimator_decay,
                    confidence_prior_mass=self.config.confidence_prior_mass,
                ),
            )
            self._chains[namespace] = state
            self._base_lineages.setdefault(base_key, []).append(namespace)
        return ReplaySSMResolvedChain(
            namespace=state.namespace,
            token_ids=state.token_ids,
            num_edges=len(state.token_ids) // block_size,
            registry_matched_tokens=registry_matched_tokens,
        )

    def _extend_current_plan(self, namespace: str, num_edges: int) -> None:
        plan = self._current_plans.get(namespace)
        if plan is None or len(plan.node_state) >= num_edges + 1:
            return
        extension = num_edges + 1 - len(plan.node_state)
        self._current_plans[namespace] = replace(
            plan,
            node_state=plan.node_state + (None,) * extension,
            edge_mode=(
                plan.edge_mode
                + (ReplaySSMEdgeMode.RECOMPUTE,) * extension
            ),
        )

    def register_seed_plan(
        self, *, chain: ReplaySSMResolvedChain, node: ReplaySSMLogicalNodeId
    ) -> None:
        """Account for one realized probationary State in global planning."""
        state = self._chains.get(chain.namespace)
        if state is None or node.namespace != chain.namespace:
            raise ValueError("seed State must belong to a tracked planner chain")
        block_size = self.runtime.block.factor_block_size
        if node.token_length % block_size:
            raise ValueError("seed State must end on a Factor boundary")
        boundary = node.token_length // block_size
        num_edges = state.estimator.num_edges
        if not 0 < boundary <= num_edges:
            raise ValueError("seed State boundary is outside the planner chain")

        node_state = [None] * (num_edges + 1)
        edge_mode = [None] + [ReplaySSMEdgeMode.RECOMPUTE] * num_edges
        node_state[boundary] = ReplaySSMStateTier.HBM
        edge_mode[boundary] = None
        previous = self._current_plans.get(chain.namespace)
        plan = ReplaySSMDesiredPlan(
            generation=0,
            node_state=tuple(node_state),
            edge_mode=tuple(edge_mode),
            segments=(),
            predicted_restore_cost=0.0,
            priced_objective=0.0,
            usage=self._costs.state_hbm_usage,
            lambda_hbm=0.0,
            lambda_dram=0.0,
            workload_confidence=0.0,
        )
        self._current_plans[chain.namespace] = plan
        state.probationary_seed_epoch = self._control_epoch
        if previous is None or not self._same_placement(previous, plan):
            self.telemetry.bootstrap_plans_registered += 1

    def observe_request(
        self,
        *,
        token_ids,
        lexical_matched_tokens: int | None = None,
        physical_recoverable_tokens: int | None = None,
        extra_key,
        matched_tokens: int | None = None,
    ) -> None:
        infer_registry_overlap = matched_tokens is None
        if matched_tokens is not None:
            if (
                lexical_matched_tokens is not None
                or physical_recoverable_tokens is not None
            ):
                raise ValueError(
                    "legacy matched_tokens cannot be mixed with typed overlap"
                )
            lexical_matched_tokens = matched_tokens
            physical_recoverable_tokens = matched_tokens
        if lexical_matched_tokens is None or physical_recoverable_tokens is None:
            raise ValueError(
                "planner observations require lexical and physical overlap"
            )
        if lexical_matched_tokens < 0 or physical_recoverable_tokens < 0:
            raise ValueError("planner overlap lengths must be non-negative")
        self.telemetry.opportunities += 1
        self._epoch_opportunities += 1
        block_size = self.runtime.block.factor_block_size
        chain_tokens = len(token_ids) - len(token_ids) % block_size
        if chain_tokens >= block_size:
            chain = self.resolve_chain(token_ids, chain_tokens, extra_key)
        else:
            chain = None
        if chain is not None:
            state = self._chains[chain.namespace]
            registry_matched_tokens = (
                chain.registry_matched_tokens
                if infer_registry_overlap and state.observed_requests > 0
                else 0
            )
            state.observed_requests += 1
            lexical_matched_tokens = max(
                lexical_matched_tokens,
                physical_recoverable_tokens,
                registry_matched_tokens,
            )
            regular_lexical_tokens = (
                lexical_matched_tokens - lexical_matched_tokens % block_size
            )
            regular_physical_tokens = (
                physical_recoverable_tokens
                - physical_recoverable_tokens % block_size
            )
        else:
            regular_lexical_tokens = 0
            regular_physical_tokens = 0
        if chain is not None and regular_lexical_tokens >= block_size:
            overlap_edges = min(
                regular_lexical_tokens // block_size, chain.num_edges
            )
            state.estimator.observe_overlap(overlap_edges)
            state.dirty = True
            state.lexical_entries += 1
            state.latest_profile = state.estimator.preview_epoch(
                entry_opportunities=self._epoch_opportunities
            )
            self.telemetry.entries += 1
            self.telemetry.profile_updates += 1
            if regular_physical_tokens >= block_size:
                self.telemetry.physical_entries += 1
            if regular_lexical_tokens > regular_physical_tokens:
                self.telemetry.lexical_only_entries += 1
            if (
                infer_registry_overlap
                and not state.pressure_triggered
                and regular_lexical_tokens > regular_physical_tokens
                and state.estimator.sample_mass
                >= self.config.pressure_min_sample_mass
                and self._hbm_state_pool_full()
            ):
                state.pressure_triggered = True
                self._finish_epoch(trigger="pressure")
                return
            if (
                infer_registry_overlap
                and state.lexical_entries in self.config.sample_replan_thresholds
                and state.estimator.sample_mass >= self.config.min_sample_mass
            ):
                self._finish_epoch(trigger="sample")
                return
        if self._epoch_opportunities >= self.config.epoch_opportunities:
            self._finish_epoch(trigger="interval")

    def _finish_epoch(self, *, trigger: str) -> None:
        if trigger not in ("interval", "sample", "drift", "pressure"):
            raise ValueError(f"unsupported planner epoch trigger: {trigger}")
        self._control_epoch += 1
        self.telemetry.epochs += 1
        self.telemetry.last_epoch_trigger = trigger
        if trigger == "sample":
            self.telemetry.sample_triggered_epochs += 1
        elif trigger == "pressure":
            self.telemetry.pressure_triggered_epochs += 1
        self._calibrate_cost_snapshot()
        opportunities = self._epoch_opportunities
        self._epoch_opportunities = 0
        resident = []
        dirty_eligible = []
        for namespace in sorted(self._chains):
            state = self._chains[namespace]
            profile = state.estimator.advance_epoch(entry_opportunities=opportunities)
            state.latest_profile = profile
            plan = self._current_plans.get(namespace)
            if plan is not None and self._has_persistent_objects(plan):
                resident.append((namespace, state, profile))
            eligible_sample_mass = (
                min(
                    self.config.min_sample_mass,
                    self.config.pressure_min_sample_mass,
                )
                if trigger == "pressure"
                else self.config.min_sample_mass
            )
            if state.dirty and state.estimator.sample_mass >= eligible_sample_mass:
                dirty_eligible.append((namespace, state, profile))
            state.dirty = False
        resident_names = {namespace for namespace, _state, _profile in resident}
        new_dirty = [
            item for item in dirty_eligible if item[0] not in resident_names
        ]
        new_dirty.sort(
            key=lambda item: (
                -(item[2].hit_intensity * item[2].confidence),
                -item[1].estimator.sample_mass,
                item[0],
            )
        )
        available_hot = max(0, self.config.max_hot_chains - len(resident))
        selected_dirty = new_dirty[
            : min(self.config.max_dirty_chains_per_epoch, available_hot)
        ]
        deferred = new_dirty[len(selected_dirty) :]
        for _namespace, state, _profile in deferred:
            state.dirty = True
        if resident and any(
            state.probationary_seed_epoch is not None
            and self._control_epoch - state.probationary_seed_epoch
            <= self.config.probationary_grace_epochs
            and profile.hit_intensity > 1e-12
            and state.estimator.sample_mass < self.config.min_sample_mass
            for _namespace, state, profile in resident
        ):
            self.telemetry.tracked_chains = len(self._chains)
            self.telemetry.eligible_chains = len(
                resident_names | {item[0] for item in new_dirty}
            )
            self.telemetry.planned_chains = 0
            self.telemetry.deferred_dirty_chains = len(deferred)
            self.telemetry.immature_resident_deferrals += 1
            self.telemetry.last_acceptance_reason = "insufficient_resident_samples"
            return
        refresh_residents = any(
            profile.hit_intensity <= 1e-12
            or self._control_epoch - state.last_planned_epoch
            >= self.config.resident_refresh_epochs
            for _namespace, state, profile in resident
        )
        active_residents = resident if selected_dirty or refresh_residents else []
        active_by_namespace = {
            item[0]: item for item in (*active_residents, *selected_dirty)
        }
        active = tuple(
            active_by_namespace[namespace]
            for namespace in sorted(active_by_namespace)
        )
        self.telemetry.tracked_chains = len(self._chains)
        self.telemetry.eligible_chains = len(
            resident_names | {item[0] for item in new_dirty}
        )
        self.telemetry.planned_chains = len(active)
        self.telemetry.deferred_dirty_chains = len(deferred)
        if not active:
            return
        if not selected_dirty and all(
            profile.hit_intensity <= 1e-12
            for _namespace, _state, profile in active
        ):
            self._reclaim_cold_residents(active)
            return
        self._replan(active)

    def _hbm_state_pool_full(self) -> bool:
        capacity = self.runtime.state_capacity
        if capacity < 1:
            return False
        resident = sum(
            record.handle.kind == ReplaySSMReplicaKind.STATE
            and record.handle.tier == ReplaySSMReplicaTier.HBM
            for record in self.runtime.snapshot().records
        )
        return resident >= capacity

    def _reclaim_cold_residents(self, active) -> None:
        replan_start = time.perf_counter()
        self.telemetry.replans += 1
        self.telemetry.fast_cold_reclaims += 1
        self.telemetry.last_lambda_hbm = 0.0
        self.telemetry.last_lambda_dram = 0.0
        self.telemetry.last_hbm_bytes = 0
        self.telemetry.last_dram_bytes = 0
        self.telemetry.last_selection_mode = "cold_reclaim"
        self.telemetry.last_candidate_count = 0
        for _namespace, state, _profile in active:
            state.last_planned_epoch = self._control_epoch

        if (
            self._has_accepted_plan
            and self._control_epoch - self._last_switch_epoch
            < self.config.min_plan_lifetime_epochs
        ):
            self.telemetry.rejected_plans += 1
            self.telemetry.last_acceptance_reason = "minimum_lifetime"
            self.telemetry.last_replan_ms = (
                time.perf_counter() - replan_start
            ) * 1000
            return

        replacements = tuple(
            self._recompute_plan(profile, state.estimator.num_edges)
            for _namespace, state, profile in active
        )
        if not self._authorize_candidate_transition(active, replacements):
            self.telemetry.rejected_plans += 1
            self.telemetry.last_replan_ms = (
                time.perf_counter() - replan_start
            ) * 1000
            return
        generation = self.runtime.allocate_plan_epoch()
        for (namespace, state, _profile), plan in zip(
            active, replacements, strict=True
        ):
            previous = self._current_plans.get(namespace)
            self._current_plans[namespace] = plan
            if previous is not None and self._same_placement(previous, plan):
                continue
            published = replace(plan, generation=generation)
            nodes, edges = self._logical_chain(state)
            layout = desired_plan_to_layout(
                plan=published,
                nodes=nodes,
                edges=edges,
                block=self.runtime.block,
                compatibility=self.compatibility,
            )
            self.runtime.reconcile(layout)
            self.telemetry.layouts_published += 1
        self._last_switch_epoch = self._control_epoch
        self._has_accepted_plan = True
        self.telemetry.accepted_plans += 1
        for _namespace, state, _profile in active:
            state.probationary_seed_epoch = None
        self.telemetry.last_acceptance_reason = "resource_reclaim"
        self.telemetry.last_replan_ms = (
            time.perf_counter() - replan_start
        ) * 1000

    def _calibrate_cost_snapshot(self) -> None:
        drain = getattr(self.runtime, "drain_restore_measurements", None)
        if drain is None:
            return
        for sample in drain():
            self.telemetry.calibration_samples += 1
            self.telemetry.last_predicted_restore_ms = sample.predicted_ms
            self.telemetry.last_actual_restore_ms = sample.actual_ms
            self.telemetry.last_prediction_relative_error = (
                abs(sample.actual_ms - sample.predicted_ms) / sample.actual_ms
                if sample.actual_ms > 0
                else 0.0
            )
            categories = [
                ("state_hbm_load", sample.state_hbm_loads),
                ("state_dram_load", sample.state_dram_loads),
                ("factor_hbm", sample.factor_hbm_blocks),
                ("factor_dram", sample.factor_dram_blocks),
                ("recompute", sample.recompute_blocks),
            ]
            active = [(field, count) for field, count in categories if count]
            if len(active) != 1:
                self.telemetry.mixed_calibration_samples += 1
                continue
            field, count = active[0]
            observed = sample.actual_ms / count
            previous = getattr(self._costs, field)
            calibrated = (
                self.config.cost_decay * previous
                + (1 - self.config.cost_decay) * observed
            )
            self._costs = replace(self._costs, **{field: calibrated})
        self._publish_calibrated_costs()

    def _publish_calibrated_costs(self) -> None:
        self.telemetry.calibrated_state_hbm_ms = self._costs.state_hbm_load
        self.telemetry.calibrated_state_dram_ms = self._costs.state_dram_load
        self.telemetry.calibrated_factor_hbm_ms = self._costs.factor_hbm
        self.telemetry.calibrated_factor_dram_ms = self._costs.factor_dram
        self.telemetry.calibrated_recompute_ms = self._costs.recompute

    def _usage_fits_typed_pools(self, usage) -> bool:
        return (
            usage.hbm_state_bytes <= self.config.hbm_state_budget_bytes
            and usage.hbm_factor_bytes <= self.config.hbm_factor_budget_bytes
            and usage.dram_state_bytes <= self.config.dram_state_budget_bytes
            and usage.dram_factor_bytes <= self.config.dram_factor_budget_bytes
        )

    def _planner_config(self, num_edges: int) -> ReplaySSMPlannerConfig:
        block_size = self.runtime.block.factor_block_size
        max_restore_distance = (
            None
            if self.config.max_restore_tokens is None
            else self.config.max_restore_tokens // block_size
        )
        assert self.runtime.block.state_stride is not None
        return ReplaySSMPlannerConfig(
            search_window=num_edges + 1,
            lambda_hbm=0.0,
            lambda_dram=0.0,
            state_candidate_stride=(self.runtime.block.state_stride // block_size),
            max_restore_distance=max_restore_distance,
            generation=0,
        )

    def _replan(self, active) -> None:
        replan_start = time.perf_counter()
        max_edges = max(state.estimator.num_edges for _, state, _ in active)
        planner_config = self._planner_config(max_edges)
        problems = tuple(
            ReplaySSMChainPlanningProblem(profile=profile, costs=self._costs)
            for _namespace, _state, profile in active
        )
        current = self._current_result(active, planner_config)
        result = self._coordinator.replan(
            problems=problems,
            planner_config=planner_config,
            hbm_budget_bytes=self.config.hbm_budget_bytes,
            dram_budget_bytes=self.config.dram_budget_bytes,
            current=current,
            migration_estimator=lambda old, new: self._estimate_migration(old, new),
            horizon_multiplier=self.config.horizon_hits,
            current_epoch=self._control_epoch,
            last_switch_epoch=self._last_switch_epoch,
            bypass_minimum_lifetime=not self._has_accepted_plan,
        )
        replan_ms = (time.perf_counter() - replan_start) * 1000
        self.telemetry.replans += 1
        self.telemetry.last_replan_ms = replan_ms
        if replan_ms > self.config.replan_soft_deadline_ms:
            self.telemetry.replan_soft_overruns += 1
        self.telemetry.last_lambda_hbm = result.candidate.lambda_hbm
        self.telemetry.last_lambda_dram = result.candidate.lambda_dram
        self.telemetry.last_hbm_bytes = result.candidate.usage.hbm_bytes
        self.telemetry.last_dram_bytes = result.candidate.usage.dram_bytes
        self.telemetry.last_selection_mode = result.candidate.selection_mode
        self.telemetry.last_candidate_count = result.candidate.candidate_count
        self.telemetry.last_acceptance_reason = result.acceptance.reason
        if replan_ms > self.config.replan_hard_deadline_ms:
            self.telemetry.replan_hard_rejections += 1
            self.telemetry.rejected_plans += 1
            self.telemetry.last_acceptance_reason = "replan_deadline"
            for _namespace, state, _profile in active:
                state.dirty = True
            return
        for _namespace, state, _profile in active:
            state.last_planned_epoch = self._control_epoch
        if result.acceptance.reason == "unchanged":
            self.telemetry.unchanged_plans += 1
            return
        if not result.acceptance.accepted:
            self.telemetry.rejected_plans += 1
            return
        if not self._authorize_candidate_transition(active, result.candidate.plans):
            self.telemetry.rejected_plans += 1
            return
        self.telemetry.accepted_plans += 1
        for _namespace, state, _profile in active:
            state.probationary_seed_epoch = None
        generation = self.runtime.allocate_plan_epoch()
        for (namespace, state, _profile), plan in zip(
            active, result.candidate.plans, strict=True
        ):
            previous = self._current_plans.get(namespace)
            self._current_plans[namespace] = plan
            if previous is not None and self._same_placement(previous, plan):
                continue
            if previous is None and not self._has_persistent_objects(plan):
                continue
            published = replace(plan, generation=generation)
            nodes, edges = self._logical_chain(state)
            layout = desired_plan_to_layout(
                plan=published,
                nodes=nodes,
                edges=edges,
                block=self.runtime.block,
                compatibility=self.compatibility,
            )
            self.runtime.reconcile(layout)
            self.telemetry.layouts_published += 1
        self._last_switch_epoch = self._control_epoch
        self._has_accepted_plan = True

    def _current_result(self, active, planner_config):
        plans = []
        predicted = 0.0
        usage = ReplaySSMPlannerResourceUsage()
        for namespace, state, profile in active:
            plan = self._current_plans.get(namespace)
            if plan is None or len(plan.node_state) != state.estimator.num_edges + 1:
                plan = self._recompute_plan(profile, state.estimator.num_edges)
            plans.append(plan)
            predicted += self._evaluate_plan(profile, plan)
            usage += plan.usage
        return ReplaySSMPriceControllerResult(
            plans=tuple(plans),
            usage=usage,
            predicted_restore_cost=predicted,
            priced_objective=predicted + planner_config.price(usage),
            lambda_hbm=planner_config.lambda_hbm,
            lambda_dram=planner_config.lambda_dram,
            feasible=(
                usage.hbm_bytes <= self.config.hbm_budget_bytes
                and usage.dram_bytes <= self.config.dram_budget_bytes
                and self._usage_fits_typed_pools(usage)
            ),
            iterations=0,
            history=(),
        )

    def _recompute_plan(self, profile, num_edges):
        costs = replace(
            self._costs,
            allow_state_hbm=False,
            allow_state_dram=False,
            allow_factor_hbm=False,
            allow_factor_dram=False,
        )
        return ReplaySSMPricedChainPlanner(
            costs=costs, config=self._planner_config(num_edges)
        ).solve(profile)

    def _evaluate_plan(self, profile, plan) -> float:
        total = 0.0
        for target, probability in enumerate(profile.probabilities):
            source = max(
                boundary
                for boundary in range(target + 1)
                if boundary == 0 or plan.node_state[boundary] is not None
            )
            tier = plan.node_state[source]
            if tier == ReplaySSMStateTier.HBM:
                restore = self._costs.state_hbm_load
            elif tier == ReplaySSMStateTier.DRAM:
                restore = self._costs.state_dram_load
            else:
                restore = 0.0
            for edge in range(source + 1, target + 1):
                restore += self._costs.edge_cost(plan.edge_mode[edge])
            total += profile.hit_intensity * probability * restore
        return total

    def _estimate_migration(self, old_plans, new_plans):
        migration_bytes = 0
        migration_cost = 0.0
        for old, new in zip(old_plans, new_plans, strict=True):
            for old_state, new_state in zip(
                old.node_state, new.node_state, strict=True
            ):
                if (
                    old_state is not None
                    and new_state is not None
                    and old_state != new_state
                ):
                    migration_bytes += self.config.state_bytes
                    migration_cost += (
                        self.config.state_hbm_ms
                        if new_state == ReplaySSMStateTier.HBM
                        else self.config.state_dram_ms
                    )
            for old_mode, new_mode in zip(old.edge_mode, new.edge_mode, strict=True):
                old_factor = old_mode in (
                    ReplaySSMEdgeMode.FACTOR_HBM,
                    ReplaySSMEdgeMode.FACTOR_DRAM,
                )
                new_factor = new_mode in (
                    ReplaySSMEdgeMode.FACTOR_HBM,
                    ReplaySSMEdgeMode.FACTOR_DRAM,
                )
                if old_factor and new_factor and old_mode != new_mode:
                    migration_bytes += self.config.factor_bytes
                    migration_cost += (
                        self.config.factor_hbm_ms
                        if new_mode == ReplaySSMEdgeMode.FACTOR_HBM
                        else self.config.factor_dram_ms
                    )
        return ReplaySSMPlanMigrationEstimate(migration_cost, migration_bytes)

    def _logical_chain(self, state):
        block_size = self.runtime.block.factor_block_size
        nodes = tuple(
            ReplaySSMLogicalNodeId(
                namespace=state.namespace,
                prefix_hash=_prefix_hash(state.token_ids, length),
                token_length=length,
            )
            for length in range(0, len(state.token_ids) + 1, block_size)
        )
        edges = tuple(
            ReplaySSMLogicalEdgeId(nodes[index], nodes[index + 1])
            for index in range(len(nodes) - 1)
        )
        return nodes, edges

    @staticmethod
    def _same_placement(first, second):
        return (
            first.node_state == second.node_state
            and first.edge_mode == second.edge_mode
        )

    @staticmethod
    def _has_persistent_objects(plan):
        return any(tier is not None for tier in plan.node_state) or any(
            mode
            in (
                ReplaySSMEdgeMode.FACTOR_HBM,
                ReplaySSMEdgeMode.FACTOR_DRAM,
            )
            for mode in plan.edge_mode
        )

    @staticmethod
    def _preserves_persistent_objects(current, candidate):
        if (
            len(current.node_state) != len(candidate.node_state)
            or len(current.edge_mode) != len(candidate.edge_mode)
        ):
            return False
        for old, new in zip(current.node_state, candidate.node_state, strict=True):
            if old is not None and new != old:
                return False
        factor_modes = (ReplaySSMEdgeMode.FACTOR_HBM, ReplaySSMEdgeMode.FACTOR_DRAM)
        for old, new in zip(current.edge_mode, candidate.edge_mode, strict=True):
            if old in factor_modes and new != old:
                return False
        return True

    def _authorize_candidate_transition(self, active, candidate_plans) -> bool:
        requested_bindings = self._candidate_radix_state_bindings(
            active, candidate_plans
        )
        filter_retirable = getattr(
            self.runtime, "filter_planner_retirable_state_bindings", None
        )
        bindings = (
            requested_bindings
            if filter_retirable is None
            else tuple(filter_retirable(requested_bindings))
        )
        if set(bindings) != set(requested_bindings):
            self.telemetry.shared_state_retirement_rejections += 1
            self.telemetry.last_acceptance_reason = (
                "shared_state_retirement_protected"
            )
            return False
        allowed_state_nodes = {binding.node for binding in bindings}
        if any(
            (previous := self._current_plans.get(namespace)) is not None
            and self._retires_realized_objects(
                namespace,
                state,
                previous,
                plan,
                allowed_state_nodes=allowed_state_nodes,
            )
            for (namespace, state, _profile), plan in zip(
                active, candidate_plans, strict=True
            )
        ):
            self.telemetry.unsafe_transition_rejections += 1
            self.telemetry.last_acceptance_reason = "unsafe_unrealized_transition"
            return False
        if not bindings:
            return True
        self.telemetry.radix_retirement_attempts += 1
        retire = getattr(self.runtime, "retire_radix_state_bindings", None)
        if retire is None:
            self.telemetry.radix_retirement_deferrals += 1
            self.telemetry.last_acceptance_reason = "radix_retirement_unsupported"
            return False
        result = retire(bindings)
        if not result.complete:
            self.telemetry.radix_retirement_deferrals += 1
            self.telemetry.last_acceptance_reason = (
                "radix_retirement_blocked"
                if result.supported
                else "radix_retirement_unsupported"
            )
            return False
        self.telemetry.radix_state_bindings_retired += len(result.retired)
        return True

    def _candidate_radix_state_bindings(self, active, candidate_plans):
        realized = {
            (record.logical_id, record.handle.tier, record.compatibility)
            for record in self.runtime.snapshot().records
            if record.handle.kind == ReplaySSMReplicaKind.STATE
        }
        bindings = []
        for (namespace, state, _profile), candidate in zip(
            active, candidate_plans, strict=True
        ):
            current = self._current_plans.get(namespace)
            if current is None or len(current.node_state) != len(candidate.node_state):
                continue
            nodes, _edges = self._logical_chain(state)
            for index, (old, new) in enumerate(
                zip(current.node_state, candidate.node_state, strict=True)
            ):
                if old is None or new is not None:
                    continue
                tier = ReplaySSMReplicaTier(old.value)
                node = nodes[index]
                if (node, tier, self.compatibility) in realized:
                    bindings.append(
                        ReplaySSMPrefixStateBinding(node, self.compatibility)
                    )
        return tuple(
            sorted(
                set(bindings),
                key=lambda binding: (
                    binding.node.namespace,
                    binding.node.token_length,
                    binding.node.prefix_hash,
                ),
            )
        )

    def _retires_realized_objects(
        self,
        namespace,
        state,
        current,
        candidate,
        *,
        allowed_state_nodes=frozenset(),
    ):
        if self._preserves_persistent_objects(current, candidate):
            return False
        records = {
            (record.handle.kind, record.logical_id, record.handle.tier)
            for record in self.runtime.snapshot().records
            if self._logical_namespace(record.logical_id) == namespace
            and record.compatibility == self.compatibility
        }
        nodes, edges = self._logical_chain(state)
        if len(current.node_state) != len(candidate.node_state):
            return bool(records)
        for index, (old, new) in enumerate(
            zip(current.node_state, candidate.node_state, strict=True)
        ):
            if old is None or new == old:
                continue
            tier = ReplaySSMReplicaTier(old.value)
            if (
                nodes[index] not in allowed_state_nodes
                and (ReplaySSMReplicaKind.STATE, nodes[index], tier) in records
            ):
                return True
        if len(current.edge_mode) != len(candidate.edge_mode):
            return bool(records)
        factor_tiers = {
            ReplaySSMEdgeMode.FACTOR_HBM: ReplaySSMReplicaTier.HBM,
            ReplaySSMEdgeMode.FACTOR_DRAM: ReplaySSMReplicaTier.DRAM,
        }
        for index, (old, new) in enumerate(
            zip(current.edge_mode, candidate.edge_mode, strict=True)
        ):
            if old not in factor_tiers or new == old:
                continue
            if (
                ReplaySSMReplicaKind.FACTOR,
                edges[index - 1],
                factor_tiers[old],
            ) in records:
                return True
        return False

    @staticmethod
    def _logical_namespace(logical_id):
        return (
            logical_id.parent.namespace
            if isinstance(logical_id, ReplaySSMLogicalEdgeId)
            else logical_id.namespace
        )
