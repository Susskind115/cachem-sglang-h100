"""Foreground cluster-aware Online Planner for ReplaySSM prefix layouts."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from array import array
from sglang.srt.utils.nvtx_utils import scheduler_nvtx_method
from dataclasses import asdict, dataclass, field, replace

from sglang.srt.mem_cache.replayssm_prefix_cluster_planner import (
    ReplaySSMClusterPath,
    ReplaySSMClusterPlacementCosts,
    ReplaySSMClusterPlannerConfig,
    solve_cluster_placement,
)
from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMMILPClusterCandidate,
    ReplaySSMMILPClusterSnapshot,
    ReplaySSMMILPPartialTarget,
    ReplaySSMMILPPlanningSnapshot,
    ReplaySSMMILPPreparationRequest,
    ReplaySSMMILPPreparedResult,
    ReplaySSMMILPRequestTarget,
    ReplaySSMMILPWorkerConfig,
    _request_targets,
    compact_latency_cluster,
    evaluate_latency_candidate,
    evaluate_milp_candidate,
    normalize_milp_forecast,
    latency_planning_structure,
    physical_factor_page_churn,
    physical_factor_page_groups,
    preparation_geometry,
    prune_unused_latency_factor_views,
    select_latency_recovery,
    state_needs_backfill,
    weighted_latency_quantile,
)
from sglang.srt.mem_cache.replayssm_prefix_milp_worker import (
    ReplaySSMMILPWorkerClient,
)
from sglang.srt.mem_cache.replayssm_prefix_online_runtime import (
    ReplaySSMOnlinePlannerRuntimeConfig,
    ReplaySSMResolvedChain,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDeferredPrefixBinding,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixStateBinding,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaTier,
)

logger = logging.getLogger(__name__)


def _prefix_hash(token_ids: tuple[int, ...]) -> str:
    if not token_ids:
        return "root"
    return hashlib.sha256(array("q", token_ids).tobytes()).hexdigest()


@dataclass
class ReplaySSMClusterOnlineTelemetry:
    seed_pressure_reclaims: int = 0
    seed_pressure_last_namespace: str = ""
    seed_pressure_last_tokens: int = 0
    trajectory_lookup_fast_queries: int = 0
    trajectory_token_encodes: int = 0
    trajectory_token_cache_hits: int = 0
    history_requirement_rebuilds: int = 0
    history_requirement_reuses: int = 0
    history_requirement_input_hits: int = 0
    milp_direct_snapshot_builds: int = 0
    milp_direct_snapshot_fallbacks: int = 0
    milp_preparations_submitted: int = 0
    milp_preparations_received: int = 0
    milp_preparations_revalidated: int = 0
    milp_preparations_invalidated: int = 0
    milp_preparation_sync_fallbacks: int = 0
    milp_preparation_last_ms: float = 0.0
    milp_preparation_target_skips: int = 0
    milp_preparation_invalidations_by_reason: dict[str, int] = field(default_factory=dict)
    milp_forecast_scope_resets: int = 0
    milp_last_candidate_factor_pages_added: int = 0
    milp_last_candidate_factor_pages_removed: int = 0
    milp_unused_factor_views_pruned: int = 0
    milp_unchanged_candidate_skips: int = 0
    milp_semantic_refresh_skips: int = 0
    shared_transition_states_retired: int = 0
    shared_transition_waits: int = 0
    milp_predicted_tail_guard_rejections: int = 0
    milp_tail_candidate_repairs_attempted: int = 0
    milp_tail_candidate_repairs_succeeded: int = 0
    milp_tail_candidate_repairs_rejected: int = 0
    milp_last_current_p95_ms: float = 0.0
    milp_last_candidate_p95_ms: float = 0.0
    milp_last_current_state_lengths: tuple[int, ...] = ()
    milp_last_candidate_state_lengths: tuple[int, ...] = ()
    milp_last_p95_samples: tuple[dict, ...] = ()
    milp_last_tail_repair_anchor_state_lengths: tuple[int, ...] = ()
    milp_last_tail_repair_dropped_state_lengths: tuple[int, ...] = ()
    opportunities: int = 0
    entries: int = 0
    lexical_only_entries: int = 0
    epochs: int = 0
    replans: int = 0
    accepted_plans: int = 0
    rejected_plans: int = 0
    unchanged_plans: int = 0
    layouts_published: int = 0
    bootstrap_plans_registered: int = 0
    tracked_clusters: int = 0
    tracked_trajectories: int = 0
    branch_nodes: int = 0
    exact_windows: int = 0
    heuristic_windows: int = 0
    target_states: int = 0
    target_factors: int = 0
    pending_objects: int = 0
    last_replan_ms: float = 0.0
    replan_soft_overruns: int = 0
    replan_hard_rejections: int = 0
    last_acceptance_reason: str = "none"
    milp_snapshots_submitted: int = 0
    milp_last_placement_variables: int = 0
    milp_last_exact_memory_model: bool = False
    milp_results: int = 0
    milp_optimal_results: int = 0
    milp_limited_results: int = 0
    milp_failed_results: int = 0
    milp_stale_rejections: int = 0
    milp_topology_rejections: int = 0
    milp_cost_rejections: int = 0
    milp_poll_calls: int = 0
    milp_poll_total_ms: float = 0.0
    milp_poll_max_ms: float = 0.0
    milp_last_snapshot_epoch: int = 0
    milp_last_result_age_epochs: int = 0
    milp_last_fast_objective_ms: float = 0.0
    milp_last_candidate_objective_ms: float = 0.0
    milp_last_relative_gain: float = 0.0
    milp_last_net_benefit_ms: float = 0.0
    milp_last_guard_reason: str = "none"
    milp_relative_gain_guard_rejections: int = 0
    milp_net_benefit_guard_rejections: int = 0
    milp_v3_nonoptimal_guard_rejections: int = 0
    milp_bounded_limit_incumbent_accepts: int = 0
    milp_model_error_guard_rejections: int = 0
    milp_last_model_uncertainty_ms: float = 0.0
    milp_last_candidate_states_added: int = 0
    milp_last_candidate_states_removed: int = 0
    milp_last_candidate_factors_added: int = 0
    milp_last_candidate_factors_removed: int = 0
    milp_advisory_accepts: int = 0
    milp_advisory_factors_added: int = 0
    milp_authoritative_accepts: int = 0
    milp_authoritative_states_added: int = 0
    milp_authoritative_states_removed: int = 0
    milp_authoritative_factors_added: int = 0
    milp_authoritative_factors_removed: int = 0
    milp_partial_factors_horizon_rejected: int = 0
    milp_partial_factors_observation_rejected: int = 0
    milp_factors_observation_rejected: int = 0
    milp_factor_solve_deferred: int = 0
    milp_topology_deferred: int = 0
    milp_duplicate_snapshot_skips: int = 0
    milp_refresh_deferred: int = 0
    manual_layout_installs: int = 0
    manual_layout_root_misses: int = 0
    recovery_shadow_queries: int = 0
    recovery_shadow_bound_skips: int = 0
    recovery_shadow_changed_source: int = 0
    recovery_shadow_early_stops: int = 0
    recovery_shadow_last_source_tokens: int = 0
    recovery_shadow_last_restored_tokens: int = 0
    recovery_shadow_last_predicted_ms: float = 0.0
    recovery_shadow_total_cpu_ms: float = 0.0
    recovery_shadow_max_cpu_ms: float = 0.0
    recovery_selected_queries: int = 0
    recovery_selected_bound_skips: int = 0
    recovery_selected_changed_source: int = 0
    recovery_selected_early_stops: int = 0
    recovery_selected_last_source_tokens: int = 0
    recovery_selected_last_restored_tokens: int = 0
    recovery_selected_last_predicted_ms: float = 0.0
    recovery_selected_total_cpu_ms: float = 0.0
    recovery_selected_max_cpu_ms: float = 0.0
    history_trajectory_evictions: int = 0
    history_shape_evictions: int = 0
    history_resident_overflows: int = 0
    milp_last_setup_cost_ms: float = 0.0
    milp_capacity_rejections: int = 0
    milp_backfill_rejections: int = 0
    milp_topology_stale_reasons: dict[str, int] = field(default_factory=dict)
    milp_last_topology_stale_reasons: tuple[str, ...] = ()
    milp_stale_repricing_attempts: int = 0
    milp_stale_repricing_accepts: int = 0
    milp_last_stale_repricing_reason: str = ""
    milp_stale_repricing_reasons: dict[str, int] = field(default_factory=dict)
    milp_last_resident_states: int = 0
    milp_last_resident_factors: int = 0
    milp_transition_capacity_rejections: int = 0
    milp_last_transition_mode: str = "none"
    milp_last_transition_state_lengths: tuple[int, ...] = ()
    milp_last_transition_factor_pages: int = 0
    shared_transition_direct_replaces: int = 0


@dataclass
class _Trajectory:
    trajectory_id: str
    token_ids: tuple[int, ...]
    demand: list[float]
    pending: list[float]
    full_token_ids: tuple[int, ...]
    token_demand: dict[int, float]
    token_pending: dict[int, float]
    request_demand: dict[tuple[int, int], float]
    request_pending: dict[tuple[int, int], float]
    observed_requests: int = 0
    last_seen: int = 0
    request_last_seen: dict[tuple[int, int], int] = field(default_factory=dict)
    _full_token_bytes: tuple[tuple[int, ...], bytes] | None = field(
        default=None, repr=False, compare=False
    )


@dataclass
class _Cluster:
    namespace: str
    extra_key: object
    trajectories: dict[str, _Trajectory]
    target_layout: ReplaySSMDesiredLayout | None = None
    pending_layout: ReplaySSMDesiredLayout | None = None
    dirty: bool = False
    topology_generation: int = 0
    last_topology_change_epoch: int = 0
    history_guard_key: tuple | None = None
    history_requirements_cache: tuple | None = None
    history_witnesses: frozenset[str] = frozenset()
    history_missing_witnesses: bool = False
    authoritative_layout: ReplaySSMDesiredLayout | None = None
    authoritative_forecast_prefixes: tuple[tuple[int, ...], ...] = ()


class ReplaySSMClusterOnlinePlannerRuntime:
    """Jointly plan divergent block trajectories under one shared namespace."""

    def __init__(
        self,
        *,
        runtime,
        compatibility,
        config,
        milp_shadow: bool = False,
        milp_advisory: bool = False,
        milp_authoritative: bool = False,
        manual_candidate: ReplaySSMMILPClusterCandidate | None = None,
        tp_control=None,
        bootstrap_greedy: bool = True,
    ) -> None:
        self.runtime = runtime
        self.tp_control = tp_control
        self.bootstrap_greedy = bootstrap_greedy
        self.compatibility: ReplaySSMCompatibilityKey = compatibility
        self.config: ReplaySSMOnlinePlannerRuntimeConfig = config
        if tp_control is not None:
            tp_control.agree("planner_contract", (compatibility, config))
            logger.info(
                "ReplaySSM TP planner: rank=%d coordinator=%s State_bytes=%d Factor_bytes=%d HBM_budget_bytes=%d",
                compatibility.tp_rank, tp_control.is_leader, config.state_bytes,
                config.factor_bytes, config.hbm_budget_bytes,
            )
        self.telemetry = ReplaySSMClusterOnlineTelemetry()
        self._clusters: dict[tuple, _Cluster] = {}
        self._clusters_by_namespace: dict[str, _Cluster] = {}
        self._epoch_opportunities = 0
        self._control_epoch = 0
        self._last_switch_epoch = 0
        self._shared_transition_namespaces: set[str] = set()
        if (
            sum(
                (
                    milp_shadow,
                    milp_advisory,
                    milp_authoritative,
                    manual_candidate is not None,
                )
            )
            > 1
        ):
            raise ValueError("planner rollout modes are mutually exclusive")
        if (
            milp_authoritative
            and config.milp_objective_mode == "latency_v3"
            and (config.min_relative_gain < 0.05 or config.min_net_benefit < 1.0)
        ):
            raise ValueError(
                "latency_v3 guarded authoritative rollout requires at least "
                "5% relative gain and 1 ms net benefit"
            )
        self._milp_shadow = bool(milp_shadow)
        self._milp_advisory = bool(milp_advisory)
        self._milp_authoritative = bool(milp_authoritative)
        self._manual_candidate = manual_candidate
        if config.milp_recovery_mode == "shadow" and not (
            self._milp_shadow or manual_candidate is not None
        ):
            raise ValueError(
                "conditional recovery is shadow-only; use MILP shadow or manual placement"
            )
        if config.milp_recovery_mode == "selected" and not (
            self._milp_authoritative or manual_candidate is not None
        ):
            raise ValueError(
                "selected recovery requires guarded MILP authoritative or manual placement"
            )
        self._manual_root = self._manual_layout_root(manual_candidate)
        if manual_candidate is not None:
            state_bytes = len(manual_candidate.state_prefixes) * config.state_bytes
            manual_factor_pages = len(
                physical_factor_page_groups(manual_candidate.factor_edges)
            )
            factor_bytes = manual_factor_pages * config.factor_bytes
            memory_model = getattr(config, "milp_memory_model", None)
            total_bytes = (
                state_bytes + factor_bytes
                if memory_model is None
                else memory_model.used_bytes(
                    len(manual_candidate.state_prefixes), manual_factor_pages
                )
            )
            if (
                state_bytes > config.hbm_state_budget_bytes
                or factor_bytes > config.hbm_factor_budget_bytes
                or total_bytes > config.hbm_budget_bytes
            ):
                raise ValueError(
                    "manual layout exceeds configured HBM budgets: "
                    f"State {state_bytes}/{config.hbm_state_budget_bytes}, "
                    f"Factor {factor_bytes}/{config.hbm_factor_budget_bytes}, "
                    f"total {total_bytes}/{config.hbm_budget_bytes}"
                )
        self._milp_snapshot_epoch = 0
        self._milp_min_valid_snapshot_epoch = 0
        self._milp_cost_version = {
            "cost_v1": 1,
            "latency_v2": 2,
            "latency_v3": 3,
        }[config.milp_objective_mode]
        if config.milp_recovery_mode == "shadow":
            self._milp_cost_version += 10
        elif config.milp_recovery_mode == "selected":
            self._milp_cost_version += 20
        if getattr(config, "milp_memory_model", None) is not None:
            self._milp_cost_version += 100
        self._milp_last_submitted_fingerprint = None
        self._milp_last_submitted_topology = None
        self._milp_last_submitted_structure = None
        self._milp_last_submit_control_epoch = -(1 << 60)
        self._milp_submission_contexts: dict[int, dict] = {}
        self._async_prepare_enabled = (
            os.environ.get("SGLANG_REPLAYSSM_ASYNC_PREPARE") == "1"
            and config.milp_recovery_mode == "selected"
            and config.milp_objective_mode == "latency_v3"
            and self._milp_authoritative
        )
        self._incoming_preparation = None
        self._active_preparation = None
        self._prepared_choices = {}
        self._preparation_targets = {}
        self._resident_prefix_cache = {}
        self._resident_prefix_cache_catalog = None
        self._resident_token_prefixes = {}
        self._resident_token_cache_catalog = None
        self._resident_token_cache_compatibility = None
        self._milp_idle_since = None
        self._milp_idle_released = False
        self._milp_worker = None
        if self._milp_shadow or self._milp_advisory or self._milp_authoritative:
            worker_factory = (
                ReplaySSMMILPWorkerClient if tp_control is None else tp_control.worker
            )
            self._milp_worker = worker_factory(
                ReplaySSMMILPWorkerConfig(
                    thread_count=config.milp_thread_count,
                    shutdown_timeout_seconds=(config.milp_shutdown_timeout_seconds),
                    restart_limit=1,
                )
            )
            self._milp_worker.start()
        if os.environ.get("SGLANG_REPLAYSSM_CONTROL_TIMING") == "1":
            self._install_control_timers()

    def _install_control_timers(self):
        self._control_timings = {}
        self._control_cpu_timings = {}
        timer_stack = threading.local()
        nvtx_enabled = os.environ.get("SGLANG_REPLAYSSM_CONTROL_NVTX") == "1"
        for name in (
            "_submit_milp_shadow", "_handle_milp_result_impl", "_milp_cluster_snapshot",
            "_candidate_fits_current_budget", "_repair_milp_candidate_for_tail",
            "_prune_milp_materialization_views", "_layout_prefixes", "_resolve_trajectory",
            "_make_history_room", "validate_tp_state", "_choose_ready_recovery",
            "_reprice_milp_candidates", "_milp_inputs", "_milp_topology_hash",
            "_classify_topology_stale",
        ):
            method = getattr(self, name)

            def timed(*args, _method=method, _name=name, **kwargs):
                if nvtx_enabled:
                    import torch
                    torch.cuda.nvtx.range_push("deferix." + _name)
                stack = getattr(timer_stack, "frames", None)
                if stack is None:
                    stack = timer_stack.frames = []
                frame = [0.0, 0.0]
                stack.append(frame)
                started = time.perf_counter()
                cpu_started = time.thread_time()
                try:
                    return _method(*args, **kwargs)
                finally:
                    elapsed = (time.perf_counter() - started) * 1000
                    cpu_ms = (time.thread_time() - cpu_started) * 1000
                    stack.pop()
                    if stack:
                        stack[-1][0] += elapsed
                        stack[-1][1] += cpu_ms
                    row = self._control_timings.setdefault(_name, [0, 0.0, 0.0])
                    row[0] += 1
                    row[1] += elapsed
                    row[2] = max(row[2], elapsed)
                    cpu_row = self._control_cpu_timings.setdefault(_name, [0.0, 0.0, 0.0])
                    cpu_row[0] += cpu_ms
                    cpu_row[1] += max(0.0, cpu_ms-frame[1])
                    cpu_row[2] += max(0.0, elapsed-frame[0])
                    if nvtx_enabled:
                        torch.cuda.nvtx.range_pop()

            setattr(self, name, timed)

    def clear(self) -> None:
        if hasattr(self, "_control_timings"):
            self._control_timings.clear()
            getattr(self, "_control_cpu_timings", {}).clear()
        self.telemetry = ReplaySSMClusterOnlineTelemetry()
        self._shared_transition_namespaces.clear()
        self._clusters.clear()
        self._clusters_by_namespace.clear()
        self._epoch_opportunities = 0
        self._control_epoch = 0
        self._last_switch_epoch = 0
        self._milp_last_submitted_fingerprint = None
        self._milp_last_submitted_topology = None
        self._milp_last_submitted_structure = None
        self._milp_last_submit_control_epoch = -(1 << 60)
        self._milp_submission_contexts.clear()
        self._incoming_preparation = None
        self._active_preparation = None
        self._prepared_choices = {}
        self._preparation_targets = {}
        getattr(self, "_resident_prefix_cache", {}).clear()
        self._resident_prefix_cache_catalog = None
        getattr(self, "_resident_token_prefixes", {}).clear()
        self._resident_token_cache_catalog = None
        self._milp_min_valid_snapshot_epoch = self._milp_snapshot_epoch + 1
        self._milp_idle_since = None
        self._milp_idle_released = False
        if self._milp_worker is not None:
            self._milp_worker.invalidate_pending()

    def shutdown(self) -> None:
        if self._milp_worker is not None:
            self._milp_worker.shutdown()

    def resolve_chain(self, token_ids, matched_tokens: int, extra_key):
        block_size = self.runtime.block.factor_block_size
        regular = matched_tokens - matched_tokens % block_size
        if regular < block_size:
            raise ValueError("cluster planner chain requires one complete Factor block")
        if isinstance(token_ids, tuple) and (
            not token_ids or type(token_ids[0]) is int
        ):
            tokens = token_ids[:regular]
        else:
            tokens = tuple(int(token) for token in token_ids[:regular])
        base = tokens[:block_size]
        key = self.compatibility, extra_key, _prefix_hash(base)
        cluster = self._clusters.get(key)
        if cluster is None:
            logical_compatibility = replace(self.compatibility, tp_rank=0)
            seed = f"{logical_compatibility!r}:{extra_key!r}:{_prefix_hash(base)}"
            namespace = hashlib.sha256(seed.encode("utf-8")).hexdigest()
            cluster = _Cluster(namespace, extra_key, {})
            self._clusters[key] = cluster
            self._clusters_by_namespace[namespace] = cluster
        full_tokens = None
        if self.config.milp_recovery_mode == "selected":
            full_tokens = tuple(int(token) for token in token_ids[:matched_tokens])
        trajectory, registry_match = self._resolve_trajectory(
            cluster, tokens, full_tokens=full_tokens
        )
        self._install_manual_layout(cluster, tokens)
        return ReplaySSMResolvedChain(
            namespace=cluster.namespace,
            token_ids=tokens,
            num_edges=len(tokens) // block_size,
            registry_matched_tokens=registry_match,
            trajectory_id=trajectory.trajectory_id,
        )

    @staticmethod
    def _manual_layout_root(candidate):
        if candidate is None:
            return None
        prefixes = [*candidate.state_prefixes]
        prefixes.extend(parent for parent, _child in candidate.factor_edges)
        prefixes.extend(child for _parent, child in candidate.factor_edges)
        if not prefixes or any(len(prefix) < 16 for prefix in prefixes):
            raise ValueError("manual layout must identify one 16-token cluster root")
        roots = {prefix[:16] for prefix in prefixes}
        if len(roots) != 1:
            raise ValueError("manual layout objects must share one cluster root")
        return next(iter(roots))

    @scheduler_nvtx_method("deferix.observed_prefix")
    def observed_prefix_length(self, token_ids, extra_key):
        """Read demand history independently of the physically recoverable KV prefix."""
        block_size = self.runtime.block.factor_block_size
        tokens = tuple(token_ids)
        if len(tokens) < block_size:
            return 0
        cluster = self._clusters.get((self.compatibility, extra_key, _prefix_hash(tokens[:block_size])))
        if cluster is None:
            return 0
        if os.environ.get("SGLANG_REPLAYSSM_OBSERVED_PREFIX_CACHE") == "1":
            observed = tuple(t for t in cluster.trajectories.values() if t.observed_requests > 0)
            packed = _pack_trajectory_tokens(tokens) if len(observed) > 1 else None
            best = 0
            for trajectory in observed:
                cached = getattr(trajectory, "_full_token_bytes", None)
                if packed is not None and cached is not None and cached[0] is trajectory.full_token_ids:
                    shared = _packed_common_prefix_length(cached[1], packed)
                else:
                    shared = _common_prefix_length(trajectory.full_token_ids, tokens)
                best = max(best, shared)
            return best
        return max((
            _common_prefix_length(trajectory.full_token_ids, tokens)
            for trajectory in cluster.trajectories.values()
            if trajectory.observed_requests > 0
        ), default=0)

    def _install_manual_layout(self, cluster, tokens) -> None:
        candidate = self._manual_candidate
        if candidate is None or cluster.target_layout is not None:
            return
        if tokens[: len(self._manual_root)] != self._manual_root:
            self.telemetry.manual_layout_root_misses += 1
            return
        renamed = ReplaySSMMILPClusterCandidate(
            namespace=cluster.namespace,
            state_prefixes=candidate.state_prefixes,
            factor_edges=candidate.factor_edges,
        )
        target = _with_epoch(
            self._candidate_layout(cluster, renamed),
            self.runtime.allocate_plan_epoch(),
        )
        cluster.target_layout = target
        cluster.pending_layout = target
        self.runtime.reconcile(target)
        self.telemetry.layouts_published += 1
        self.telemetry.target_states = len(target.state_replicas)
        self.telemetry.target_factors = len(target.factor_replicas)
        self.telemetry.manual_layout_installs += 1
        self._refresh_telemetry()

    def _resolve_trajectory(self, cluster, tokens, *, full_tokens=None):
        identity = tokens if full_tokens is None else full_tokens
        packed_identity = (
            _pack_trajectory_tokens(identity)
            if full_tokens is not None
            and os.environ.get("SGLANG_REPLAYSSM_TRAJECTORY_LOOKUP_FASTPATH") == "1"
            else None
        )
        encodes = cache_hits = 0
        best = None
        best_shared = 0
        registry_match = 0
        for trajectory in cluster.trajectories.values():
            previous = (
                trajectory.token_ids
                if full_tokens is None
                else trajectory.full_token_ids
            )
            packed_previous = None
            if packed_identity is not None:
                cached = getattr(trajectory, "_full_token_bytes", None)
                if cached is not None and cached[0] is previous:
                    packed_previous = cached[1]
                    cache_hits += 1
                else:
                    packed_previous = _pack_trajectory_tokens(previous)
                    if packed_previous is not None:
                        trajectory._full_token_bytes = previous, packed_previous
                        encodes += 1
            shared = (
                _packed_common_prefix_length(packed_previous, packed_identity)
                if packed_previous is not None
                else _common_prefix_length(previous, identity)
            )
            if trajectory.observed_requests > 0:
                registry_match = max(registry_match, shared)
            if shared > best_shared:
                best = trajectory
                best_shared = shared
            if shared == min(len(previous), len(identity)):
                best = trajectory
                best_shared = shared
                break
        if packed_identity is not None:
            self.telemetry.trajectory_lookup_fast_queries += 1
            self.telemetry.trajectory_token_encodes += encodes
            self.telemetry.trajectory_token_cache_hits += cache_hits
        previous = (
            ()
            if best is None
            else (best.token_ids if full_tokens is None else best.full_token_ids)
        )
        if best is not None and best_shared == min(len(previous), len(identity)):
            if len(tokens) > len(best.token_ids):
                block_size = self.runtime.block.factor_block_size
                extension = (len(tokens) - len(best.token_ids)) // block_size
                best.token_ids = tokens
                best.demand.extend([0.0] * extension)
                best.pending.extend([0.0] * extension)
                self._mark_cluster_topology_changed(cluster)
            if full_tokens is not None and len(full_tokens) > len(best.full_token_ids):
                best.full_token_ids = full_tokens
                self._mark_cluster_topology_changed(cluster)
                if cluster.history_missing_witnesses:
                    cluster.history_guard_key = None
            best.last_seen = self.telemetry.opportunities
            return best, registry_match
        if self.config.milp_recovery_mode == "selected":
            self._make_history_room(cluster)
        trajectory_id = hashlib.sha256(
            f"{cluster.namespace}:{_prefix_hash(identity)}:{len(cluster.trajectories)}".encode()
        ).hexdigest()
        edges = len(tokens) // self.runtime.block.factor_block_size
        trajectory = _Trajectory(
            trajectory_id=trajectory_id,
            token_ids=tokens,
            demand=[0.0] * (edges + 1),
            pending=[0.0] * (edges + 1),
            full_token_ids=identity,
            token_demand={},
            token_pending={},
            request_demand={},
            request_pending={},
            last_seen=self.telemetry.opportunities,
        )
        cluster.trajectories[trajectory_id] = trajectory
        if cluster.history_missing_witnesses:
            cluster.history_guard_key = None
        self._mark_cluster_topology_changed(cluster)
        return trajectory, registry_match

    def _make_history_room(self, cluster):
        limit = getattr(self.config, "history_max_trajectories", 128)
        if len(cluster.trajectories) < limit:
            return
        snapshot = self.runtime.snapshot()
        current = self.runtime.desired_store.get(cluster.namespace, self.compatibility)
        layouts = [
            layout for layout in (current, cluster.target_layout) if layout is not None
        ]
        key = snapshot.epoch, tuple(layout.epoch for layout in layouts)
        logical_guard = os.environ.get("SGLANG_REPLAYSSM_LOGICAL_HISTORY_GUARD") == "1"
        cache_inputs = (
            logical_guard
            and os.environ.get("SGLANG_REPLAYSSM_HISTORY_REQUIREMENT_FASTPATH") == "1"
            and all(isinstance(layout, ReplaySSMDesiredLayout) for layout in layouts)
        )
        inputs = (snapshot.epoch, tuple(id(layout) for layout in layouts)) if cache_inputs else None
        cached = getattr(cluster, "history_requirements_cache", None)
        wanted = None
        required = None
        if cache_inputs and cached is not None and cached[0] == inputs:
            required = cached[2]
            self.telemetry.history_requirement_input_hits += 1
        elif logical_guard or cluster.history_guard_key != key:
            wanted = set()
            for layout in layouts:
                wanted.update(layout.state_replicas)
                for edge in layout.factor_replicas:
                    wanted.update((edge.parent, edge.child))
            for record in snapshot.records:
                node = (
                    record.logical_id
                    if record.handle.kind == ReplaySSMReplicaKind.STATE
                    else record.logical_id.child
                )
                if (
                    node.namespace == cluster.namespace
                    and record.compatibility == self.compatibility
                ):
                    wanted.add(node)
        if logical_guard:
            if required is None:
                required = frozenset(wanted)
                if cache_inputs:
                    # Retain immutable layouts so their identities cannot be reused.
                    cluster.history_requirements_cache = inputs, tuple(layouts), required
            key = ("logical_requirements", required)
        if cluster.history_guard_key != key:
            if wanted is None:
                wanted = set(required)
            self.telemetry.history_requirement_rebuilds += 1
            witnesses = set()
            for trajectory in sorted(
                cluster.trajectories.values(),
                key=lambda item: item.last_seen,
                reverse=True,
            ):
                covered = {
                    node
                    for node in wanted
                    if node.token_length <= len(trajectory.full_token_ids)
                    and _prefix_hash(trajectory.full_token_ids[: node.token_length])
                    == node.prefix_hash
                }
                if covered:
                    witnesses.add(trajectory.trajectory_id)
                    wanted.difference_update(covered)
                if not wanted:
                    break
            cluster.history_guard_key = key
            cluster.history_witnesses = frozenset(witnesses)
            cluster.history_missing_witnesses = bool(wanted)
        else:
            self.telemetry.history_requirement_reuses += 1
        candidates = [
            trajectory
            for ident, trajectory in cluster.trajectories.items()
            if ident not in cluster.history_witnesses
        ]
        if candidates:
            victim = min(
                candidates, key=lambda item: (item.last_seen, item.trajectory_id)
            )
            del cluster.trajectories[victim.trajectory_id]
            self.telemetry.history_trajectory_evictions += 1
        else:
            # Resident witnesses are bounded by the physical catalog, not discarded.
            self.telemetry.history_resident_overflows += 1

    def _trim_request_history(self, trajectory):
        limit = getattr(self.config, "history_max_shapes", 128)
        keys = trajectory.request_demand.keys() | trajectory.request_pending.keys()
        while len(keys) > limit:
            victim = min(keys, key=lambda key: trajectory.request_last_seen.get(key, 0))
            trajectory.request_demand.pop(victim, None)
            trajectory.request_pending.pop(victim, None)
            trajectory.request_last_seen.pop(victim, None)
            keys.remove(victim)
            self.telemetry.history_shape_evictions += 1

    def _mark_cluster_topology_changed(self, cluster) -> None:
        cluster.topology_generation += 1
        cluster.last_topology_change_epoch = self._control_epoch

    def observe_request(
        self,
        *,
        token_ids,
        lexical_matched_tokens: int | None = None,
        physical_recoverable_tokens: int | None = None,
        extra_key,
        matched_tokens: int | None = None,
    ) -> None:
        if matched_tokens is not None:
            if (
                lexical_matched_tokens is not None
                or physical_recoverable_tokens is not None
            ):
                raise ValueError("legacy overlap cannot be mixed with typed overlap")
            lexical_matched_tokens = matched_tokens
            physical_recoverable_tokens = matched_tokens
        if lexical_matched_tokens is None or physical_recoverable_tokens is None:
            raise ValueError(
                "cluster observations require lexical and physical overlap"
            )
        if min(lexical_matched_tokens, physical_recoverable_tokens) < 0:
            raise ValueError("cluster overlap lengths must be non-negative")
        self.telemetry.opportunities += 1
        self._epoch_opportunities += 1
        block_size = self.runtime.block.factor_block_size
        regular_length = len(token_ids) - len(token_ids) % block_size
        if regular_length >= block_size:
            chain = self.resolve_chain(
                token_ids,
                len(token_ids)
                if self.config.milp_recovery_mode == "selected"
                else regular_length,
                extra_key,
            )
            cluster = self._clusters_by_namespace[chain.namespace]
            trajectory = cluster.trajectories[chain.trajectory_id]
            full_tokens = tuple(int(token) for token in token_ids)
            if (
                full_tokens[: len(trajectory.token_ids)] == trajectory.token_ids
                and len(full_tokens) >= len(trajectory.full_token_ids)
                and trajectory.full_token_ids != full_tokens
            ):
                trajectory.full_token_ids = full_tokens
                self._mark_cluster_topology_changed(cluster)
            lexical = max(
                lexical_matched_tokens,
                physical_recoverable_tokens,
                chain.registry_matched_tokens,
            )
            reuse_limit = (
                len(full_tokens) - 1
                if self.config.milp_recovery_mode == "selected"
                else len(full_tokens)
            )
            lexical = min(lexical, reuse_limit)
            lexical -= lexical % block_size
            physical = (
                physical_recoverable_tokens - physical_recoverable_tokens % block_size
            )
            trajectory.observed_requests += 1
            exact_lexical = min(
                max(
                    lexical_matched_tokens,
                    physical_recoverable_tokens,
                    chain.registry_matched_tokens,
                ),
                reuse_limit,
            )
            if exact_lexical >= block_size:
                if (
                    exact_lexical not in trajectory.token_demand
                    and exact_lexical not in trajectory.token_pending
                ):
                    self._mark_cluster_topology_changed(cluster)
                trajectory.token_pending[exact_lexical] = (
                    trajectory.token_pending.get(exact_lexical, 0.0) + 1.0
                )
                request_key = (exact_lexical, len(full_tokens))
                trajectory.request_pending[request_key] = (
                    trajectory.request_pending.get(request_key, 0.0) + 1.0
                )
                if self.config.milp_recovery_mode == "selected":
                    trajectory.request_last_seen[request_key] = (
                        self.telemetry.opportunities
                    )
                    self._trim_request_history(trajectory)
            if lexical >= block_size:
                boundary = min(lexical // block_size, len(trajectory.pending) - 1)
                trajectory.pending[boundary] += 1.0
                cluster.dirty = True
                self.telemetry.entries += 1
                if lexical > physical:
                    self.telemetry.lexical_only_entries += 1
        if self._epoch_opportunities >= self.config.epoch_opportunities:
            self._finish_epoch()

    def _finish_epoch(self) -> None:
        self._control_epoch += 1
        self.telemetry.epochs += 1
        self._epoch_opportunities = 0
        active = []
        for cluster in self._clusters.values():
            sample_mass = 0.0
            for trajectory in cluster.trajectories.values():
                for index in range(len(trajectory.demand)):
                    trajectory.demand[index] = (
                        self.config.estimator_decay * trajectory.demand[index]
                        + trajectory.pending[index]
                    )
                    trajectory.pending[index] = 0.0
                    sample_mass += trajectory.demand[index]
                token_lengths = (
                    trajectory.token_demand.keys() | trajectory.token_pending.keys()
                )
                trajectory.token_demand = {
                    length: value
                    for length in token_lengths
                    if (
                        value := self.config.estimator_decay
                        * trajectory.token_demand.get(length, 0.0)
                        + trajectory.token_pending.get(length, 0.0)
                    )
                    > 1e-12
                }
                trajectory.token_pending.clear()
                request_shapes = (
                    trajectory.request_demand.keys() | trajectory.request_pending.keys()
                )
                trajectory.request_demand = {
                    shape: value
                    for shape in request_shapes
                    if (
                        value := self.config.estimator_decay
                        * trajectory.request_demand.get(shape, 0.0)
                        + trajectory.request_pending.get(shape, 0.0)
                    )
                    > 1e-12
                }
                trajectory.request_pending.clear()
                if self.config.milp_recovery_mode == "selected":
                    trajectory.request_last_seen = {
                        key: value
                        for key, value in trajectory.request_last_seen.items()
                        if key in trajectory.request_demand
                    }
            if cluster.dirty and sample_mass >= self.config.min_sample_mass:
                active.append((sample_mass, cluster))
            cluster.dirty = False
        if self._manual_candidate is not None:
            self._refresh_telemetry()
            return
        if not active:
            return
        active.sort(key=lambda item: (-item[0], item[1].namespace))
        selected = tuple(
            cluster for _mass, cluster in active[: self.config.max_hot_chains]
        )
        if self.bootstrap_greedy:
            self._replan(selected)
        self._submit_milp_shadow(selected)

    def _replan(self, clusters) -> None:
        if self.config.milp_recovery_mode == "selected":
            clusters = tuple(
                cluster for cluster in clusters if cluster.authoritative_layout is None
            )
            if not clusters:
                return
        started = time.perf_counter()
        self.telemetry.replans += 1
        snapshot = self.runtime.snapshot()
        realized_states = sum(
            record.handle.kind == ReplaySSMReplicaKind.STATE
            and record.handle.tier == ReplaySSMReplicaTier.HBM
            for record in snapshot.records
        )
        realized_factors = sum(
            record.handle.kind == ReplaySSMReplicaKind.FACTOR
            and record.handle.tier == ReplaySSMReplicaTier.HBM
            for record in snapshot.records
        )
        retirable_states = self._retirable_endpoint_states(snapshot)
        remaining_state = max(
            0,
            self.config.hbm_state_budget_bytes
            - realized_states * self.config.state_bytes,
        )
        remaining_factor = max(
            0,
            self.config.hbm_factor_budget_bytes
            - realized_factors * self.config.factor_bytes,
        )
        remaining_total = max(
            0,
            self.config.hbm_budget_bytes
            - realized_states * self.config.state_bytes
            - realized_factors * self.config.factor_bytes,
        )
        replacement_credit = len(retirable_states) * self.config.state_bytes
        remaining_state += replacement_credit
        remaining_total += replacement_credit
        proposals = []
        total_saved = 0.0
        exact_windows = 0
        heuristic_windows = 0
        for cluster in clusters:
            paths = self._solver_paths(cluster)
            if not paths:
                continue
            placement = self._solve_bootstrap(
                paths,
                costs=ReplaySSMClusterPlacementCosts(
                    state_bytes=self.config.state_bytes,
                    factor_bytes=self.config.factor_bytes,
                    state_load_ms=self.config.state_hbm_ms,
                    factor_replay_ms=self.config.factor_hbm_ms,
                    recompute_ms=self.config.recompute_ms,
                ),
                config=ReplaySSMClusterPlannerConfig(
                    state_stride_blocks=(
                        self.runtime.block.state_stride
                        // self.runtime.block.factor_block_size
                    )
                ),
                hbm_budget_bytes=remaining_total,
                state_budget_bytes=remaining_state,
                factor_budget_bytes=remaining_factor,
            )
            target = self._placement_layout(cluster, placement)
            pending = self._monotonic_union(cluster, target)
            if self._layout_objects(pending) == self._layout_objects(
                self.runtime.desired_store.get(cluster.namespace, self.compatibility)
            ):
                continue
            proposals.append((cluster, target, pending, placement))
            remaining_total -= placement.hbm_bytes
            remaining_state -= len(placement.state_prefixes) * self.config.state_bytes
            remaining_factor -= len(placement.factor_edges) * self.config.factor_bytes
            total_saved += placement.expected_saved_ms
            exact_windows += placement.exact_windows
            heuristic_windows += placement.heuristic_windows
        elapsed_ms = (time.perf_counter() - started) * 1000
        if self.tp_control is not None:
            elapsed_ms = self.tp_control.broadcast("bootstrap_elapsed", elapsed_ms)
        self.telemetry.last_replan_ms = elapsed_ms
        if elapsed_ms > self.config.replan_soft_deadline_ms:
            self.telemetry.replan_soft_overruns += 1
        if elapsed_ms > self.config.replan_hard_deadline_ms:
            self.telemetry.replan_hard_rejections += 1
            self.telemetry.rejected_plans += 1
            self.telemetry.last_acceptance_reason = "replan_deadline"
            for cluster in clusters:
                cluster.dirty = True
            return
        threshold = max(
            self.config.min_net_benefit,
            self.config.min_relative_gain * max(total_saved, 1e-12),
        )
        if not proposals or total_saved * self.config.horizon_hits <= threshold:
            self.telemetry.unchanged_plans += 1
            self.telemetry.last_acceptance_reason = "unchanged"
            return
        generation = self.runtime.allocate_plan_epoch()
        for cluster, target, pending, placement in proposals:
            target = _with_epoch(target, generation)
            pending = _with_epoch(pending, generation)
            cluster.target_layout = target
            cluster.pending_layout = pending
            self.runtime.reconcile(pending)
            self.telemetry.layouts_published += 1
            self.telemetry.target_states += len(placement.state_prefixes)
            self.telemetry.target_factors += len(placement.factor_edges)
        self._last_switch_epoch = self._control_epoch
        self.telemetry.accepted_plans += 1
        self.telemetry.exact_windows += exact_windows
        self.telemetry.heuristic_windows += heuristic_windows
        self.telemetry.last_acceptance_reason = "cluster_gain"
        self._refresh_telemetry()

    def _solve_bootstrap(self, paths, **kwargs):
        if self.tp_control is None:
            return solve_cluster_placement(paths, **kwargs)
        self.tp_control.agree("bootstrap_input", (paths, kwargs))
        return self.tp_control.on_leader(
            "bootstrap_placement", lambda: solve_cluster_placement(paths, **kwargs)
        )

    def validate_tp_state(self, tag):
        if self.tp_control is None:
            return
        snapshot = self.runtime.snapshot()
        layouts = tuple(
            (namespace, self.runtime.desired_store.get(namespace, self.compatibility),
             cluster.target_layout, cluster.authoritative_layout)
            for namespace, cluster in sorted(self._clusters_by_namespace.items())
        )
        readers = tuple(self.runtime._catalog.reader_count(record.handle) for record in snapshot.records)
        layout_versions = tuple(
            (namespace, *(None if layout is None else layout.epoch for layout in values))
            for namespace, *values in layouts
        )
        key = (snapshot, layout_versions, readers)
        if getattr(self, "_tp_state_fingerprint_key", None) != key:
            residents = tuple(sorted((
                repr(record.logical_id), record.handle.kind.value, record.handle.tier.value, reader_count,
            ) for record, reader_count in zip(snapshot.records, readers)))
            self._tp_state_fingerprint = self.tp_control.fingerprint((residents, layouts))
            self._tp_state_fingerprint_key = key
        self.tp_control.agree(tag, (self._control_epoch, self._tp_state_fingerprint))
        if getattr(self, "_tp_last_logged_catalog_epoch", None) != snapshot.epoch:
            logger.info(
                "ReplaySSM TP catalog agreed: rank=%d epoch=%d States=%d Factor_views=%d",
                self.compatibility.tp_rank, snapshot.epoch,
                sum(record.handle.kind == ReplaySSMReplicaKind.STATE for record in snapshot.records),
                sum(record.handle.kind == ReplaySSMReplicaKind.FACTOR for record in snapshot.records),
            )
            self._tp_last_logged_catalog_epoch = snapshot.epoch

    def _solver_paths(self, cluster):
        block_size = self.runtime.block.factor_block_size
        result = []
        for trajectory in cluster.trajectories.values():
            if not any(trajectory.demand):
                continue
            blocks = tuple(
                trajectory.token_ids[index : index + block_size]
                for index in range(0, len(trajectory.token_ids), block_size)
            )
            result.append(ReplaySSMClusterPath(blocks, tuple(trajectory.demand)))
        return tuple(result)

    def _placement_layout(self, cluster, placement):
        states = {
            self._logical_node(cluster.namespace, prefix): frozenset(
                {ReplaySSMReplicaTier.HBM}
            )
            for prefix in placement.state_prefixes
        }
        factors = {
            ReplaySSMLogicalEdgeId(
                self._logical_node(cluster.namespace, parent),
                self._logical_node(cluster.namespace, child),
            ): frozenset({ReplaySSMReplicaTier.HBM})
            for parent, child in placement.factor_edges
        }
        return ReplaySSMDesiredLayout(
            epoch=0,
            namespace=cluster.namespace,
            compatibility=self.compatibility,
            block=self.runtime.block,
            state_replicas=states,
            factor_replicas=factors,
        )

    def _monotonic_union(self, cluster, target):
        current = self.runtime.desired_store.get(cluster.namespace, self.compatibility)
        if current is None:
            return target
        states = dict(current.state_replicas)
        states.update(target.state_replicas)
        factors = dict(current.factor_replicas)
        factors.update(target.factor_replicas)
        return ReplaySSMDesiredLayout(
            epoch=0,
            namespace=cluster.namespace,
            compatibility=self.compatibility,
            block=self.runtime.block,
            state_replicas=states,
            factor_replicas=factors,
            factor_page_groups=_merge_factor_page_groups(
                factors, current.factor_page_groups, target.factor_page_groups
            ),
            endpoint_states=current.endpoint_states,
            endpoint_factors=current.endpoint_factors,
        )

    def should_capture_seed(self, *, binding, token_ids, token_length):
        if self.config.milp_recovery_mode != "selected" or binding is None:
            return True
        node = self._logical_node(
            binding.node.namespace, tuple(token_ids[:token_length])
        )
        cluster = self._clusters_by_namespace.get(node.namespace)
        authoritative = None if cluster is None else cluster.authoritative_layout
        if authoritative is not None and node not in authoritative.state_replicas:
            self._release_authority_for_unseen_seed(cluster, node, token_ids)
            authoritative = cluster.authoritative_layout
        if authoritative is not None:
            return node in authoritative.state_replicas
        layout = self.runtime.desired_store.get(node.namespace, binding.compatibility)
        if layout is None or node in layout.state_replicas:
            return True
        if self._manual_candidate is not None:
            target_states = getattr(self._manual_candidate, "state_prefixes", ())
            return (
                node in target_states
                and len(layout.state_replicas) < self.runtime.state_capacity
            )
        return (
            self._manual_candidate is None
            and len(layout.state_replicas) < self.runtime.state_capacity
        )

    def _release_authority_for_unseen_seed(self, cluster, node, token_ids):
        if self.bootstrap_greedy or not self._milp_authoritative:
            return
        forecast = cluster.authoritative_forecast_prefixes
        if not forecast:
            return
        prefix = tuple(token_ids[:node.token_length])
        if any(len(target) >= len(prefix) and target[:len(prefix)] == prefix for target in forecast):
            return
        # A newly observed reuse exit lies outside the accepted plan's forecast.
        # Preserve the current objects, but resume capacity-checked seed admission
        # until MILP prices the expanded workload. Do not retire against an old target.
        current = self.runtime.desired_store.get(cluster.namespace, self.compatibility)
        cluster.authoritative_layout = None
        cluster.authoritative_forecast_prefixes = ()
        cluster.target_layout = current
        cluster.pending_layout = current
        self._shared_transition_namespaces.discard(cluster.namespace)
        self.telemetry.milp_forecast_scope_resets += 1
        logger.info("ReplaySSM forecast scope expanded: namespace=%s new_seed_tokens=%d", cluster.namespace[:12], node.token_length)

    def prepare_seed_layout(self, *, chain, node, current, endpoint):
        if chain.namespace != node.namespace:
            raise ValueError("cluster seed belongs to another namespace")
        cluster = self._clusters_by_namespace.get(chain.namespace)
        authoritative = None if cluster is None else cluster.authoritative_layout
        if authoritative is not None and node not in authoritative.state_replicas and not self.bootstrap_greedy:
            self._release_authority_for_unseen_seed(cluster, node, chain.token_ids)
            authoritative = cluster.authoritative_layout
        if authoritative is not None and node not in authoritative.state_replicas:
            return current
        states = {} if current is None else dict(current.state_replicas)
        if self._manual_candidate is not None and node not in states:
            target = self._manual_candidate
            if (
                node not in target.state_prefixes
                or len(states) >= self.runtime.state_capacity
            ):
                return current
            states[node] = frozenset({ReplaySSMReplicaTier.HBM})
            endpoints = set() if current is None else set(current.endpoint_states)
            endpoints.add(node)
            return ReplaySSMDesiredLayout(
                epoch=self.runtime.allocate_plan_epoch(),
                namespace=chain.namespace,
                compatibility=self.compatibility,
                block=self.runtime.block,
                state_replicas=states,
                factor_replicas={} if current is None else current.factor_replicas,
                endpoint_states=frozenset(endpoints),
                endpoint_factors=(
                    frozenset() if current is None else current.endpoint_factors
                ),
                factor_page_groups=(
                    () if current is None else current.factor_page_groups
                ),
            )
        if node not in states and len(states) >= self.runtime.state_capacity:
            return current
        states[node] = frozenset({ReplaySSMReplicaTier.HBM})
        endpoints = set() if current is None else set(current.endpoint_states)
        if endpoint:
            endpoints.add(node)
        return ReplaySSMDesiredLayout(
            epoch=self.runtime.allocate_plan_epoch(),
            namespace=chain.namespace,
            compatibility=self.compatibility,
            block=self.runtime.block,
            state_replicas=states,
            factor_replicas={} if current is None else current.factor_replicas,
            endpoint_states=frozenset(endpoints),
            endpoint_factors=(
                frozenset() if current is None else current.endpoint_factors
            ),
            factor_page_groups=(() if current is None else current.factor_page_groups),
        )

    def seed_pressure_candidates(self, incoming_namespace):
        """Offer cold probationary States; authoritative and Factor layouts stay owned."""
        if self.config.milp_recovery_mode != "selected" or self._manual_candidate is not None:
            return ()
        minimum_age = max(1, getattr(self.config, "epoch_requests", 16))
        factor_namespaces = {
            record.logical_id.parent.namespace
            for record in self.runtime.snapshot().records
            if record.handle.kind == ReplaySSMReplicaKind.FACTOR
            and record.compatibility == self.compatibility
        }
        candidates = []
        for namespace, cluster in self._clusters_by_namespace.items():
            if namespace == incoming_namespace or namespace in factor_namespaces:
                continue
            if any(getattr(cluster, name, None) is not None for name in (
                "authoritative_layout", "target_layout", "pending_layout"
            )):
                continue
            current = self.runtime.desired_store.get(namespace, self.compatibility)
            if current is None or current.factor_replicas:
                continue
            last_seen = max((t.last_seen for t in cluster.trajectories.values()), default=self.telemetry.opportunities)
            if self.telemetry.opportunities - last_seen < minimum_age:
                continue
            for node, tiers in current.state_replicas.items():
                if tiers == frozenset({ReplaySSMReplicaTier.HBM}):
                    candidates.append((last_seen, namespace, node.token_length, node.prefix_hash,
                        current, ReplaySSMPrefixStateBinding(node, self.compatibility)))
        return tuple((row[4], row[5]) for row in sorted(candidates, key=lambda row: row[:4]))

    def on_seed_pressure_retired(self, binding):
        cluster = self._clusters_by_namespace[binding.node.namespace]
        cluster.history_guard_key = None
        self._mark_cluster_topology_changed(cluster)
        self.telemetry.seed_pressure_reclaims += 1
        self.telemetry.seed_pressure_last_namespace = binding.node.namespace
        self.telemetry.seed_pressure_last_tokens = binding.node.token_length

    def prepare_state_swap(self, *, layout, node):
        cluster = self._clusters_by_namespace.get(layout.namespace)
        if (
            cluster is None
            or cluster.target_layout is None
            or node not in cluster.target_layout.state_replicas
        ):
            return None
        candidates = tuple(
            ReplaySSMPrefixStateBinding(candidate, self.compatibility)
            for candidate in layout.state_replicas
            if candidate not in cluster.target_layout.state_replicas
        )
        filter_retirable = getattr(
            self.runtime, "filter_planner_retirable_state_bindings", None
        )
        if filter_retirable is not None:
            authoritative = (
                self.config.milp_recovery_mode == "selected"
                and cluster.authoritative_layout is not None
                and node in cluster.authoritative_layout.state_replicas
            )
            candidates = tuple(
                filter_retirable(candidates, allow_regular=True)
                if authoritative
                else filter_retirable(candidates)
            )
        if self.config.milp_recovery_mode == "selected":
            resident_nodes = {
                record.logical_id
                for record in self.runtime.snapshot().records
                if record.handle.kind == ReplaySSMReplicaKind.STATE
                and record.handle.tier == ReplaySSMReplicaTier.HBM
                and record.compatibility == self.compatibility
            }
            candidates = tuple(
                binding for binding in candidates if binding.node in resident_nodes
            )
        if not candidates:
            return None
        victim = min(
            candidates,
            key=lambda binding: (
                binding.node.token_length,
                binding.node.prefix_hash,
            ),
        )
        states = dict(layout.state_replicas)
        states.pop(victim.node)
        revised = ReplaySSMDesiredLayout(
            epoch=self.runtime.allocate_plan_epoch(),
            namespace=layout.namespace,
            compatibility=layout.compatibility,
            block=layout.block,
            state_replicas=states,
            factor_replicas=layout.factor_replicas,
            endpoint_states=frozenset(layout.endpoint_states - {victim.node}),
            endpoint_factors=layout.endpoint_factors,
            factor_page_groups=layout.factor_page_groups,
        )
        return revised, victim

    def commit_state_swap(self, *, layout, victim) -> None:
        del victim
        cluster = self._clusters_by_namespace.get(layout.namespace)
        if cluster is not None:
            cluster.pending_layout = layout
            target = cluster.target_layout
            if target is not None and set(layout.state_replicas) == set(
                target.state_replicas
            ):
                finalized = _with_epoch(target, self.runtime.allocate_plan_epoch())
                self.runtime.reconcile(finalized)
                cluster.target_layout = finalized
                cluster.pending_layout = finalized

    def register_seed_plan(self, *, chain, node) -> None:
        if chain.namespace != node.namespace:
            raise ValueError("cluster seed belongs to another namespace")
        self.telemetry.bootstrap_plans_registered += 1

    def prepare_deferred_prefix_binding(
        self, *, token_ids, target_length: int, extra_key
    ) -> ReplaySSMDeferredPrefixBinding | None:
        if not self._milp_authoritative or target_length < 1:
            return None
        tokens = tuple(int(token) for token in token_ids[:target_length])
        regular = len(tokens) - len(tokens) % self.runtime.block.factor_block_size
        if regular < self.runtime.block.factor_block_size:
            return None
        chain = self.resolve_chain(tokens, regular, extra_key)
        cluster = self._clusters_by_namespace[chain.namespace]
        target_layout = cluster.target_layout
        if target_layout is None:
            return None
        sources = [
            node
            for node in target_layout.state_replicas
            if node.token_length < target_length
            and node.prefix_hash == _prefix_hash(tokens[: node.token_length])
        ]
        if not sources:
            return None
        source_node = max(sources, key=lambda node: node.token_length)
        if (
            target_length - source_node.token_length
            < self.config.milp_deferred_min_tokens
        ):
            return None
        target_node = self._logical_node(cluster.namespace, tokens)
        compatibility = self.compatibility
        return ReplaySSMDeferredPrefixBinding(
            target=ReplaySSMPrefixStateBinding(target_node, compatibility),
            source=ReplaySSMPrefixStateBinding(source_node, compatibility),
        )

    def validate_deferred_prefix_binding(
        self, binding: ReplaySSMDeferredPrefixBinding
    ) -> bool:
        if not self._milp_authoritative:
            return False
        cluster = self._clusters_by_namespace.get(binding.target.node.namespace)
        target_layout = None if cluster is None else cluster.target_layout
        if (
            target_layout is None
            or binding.source.node not in target_layout.state_replicas
            or binding.target.compatibility != self.compatibility
        ):
            return False
        if not self.runtime.has_state_binding(binding.source):
            return False
        target = binding.target.node
        source = binding.source.node
        for trajectory in cluster.trajectories.values():
            tokens = trajectory.full_token_ids
            if len(tokens) < target.token_length:
                continue
            if (
                _prefix_hash(tokens[: target.token_length]) == target.prefix_hash
                and _prefix_hash(tokens[: source.token_length]) == source.prefix_hash
            ):
                return True
        return False

    @scheduler_nvtx_method("deferix.poll_async")
    def poll_async(self) -> None:
        self._advance_shared_transitions()
        worker = self._milp_worker
        if worker is None:
            return
        started = time.perf_counter()
        results = worker.poll()
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.telemetry.milp_poll_calls += 1
        self.telemetry.milp_poll_total_ms += elapsed_ms
        self.telemetry.milp_poll_max_ms = max(
            self.telemetry.milp_poll_max_ms, elapsed_ms
        )
        for result in results:
            self._handle_milp_result(result)

    def on_scheduler_busy(self) -> None:
        worker = self._milp_worker
        if worker is None or self.config.milp_idle_grace_seconds <= 0:
            return
        self._milp_idle_since = None
        self._milp_idle_released = False
        worker.suspend()

    def on_scheduler_idle(self, *, force: bool = False) -> None:
        worker = self._milp_worker
        if worker is None or self.config.milp_idle_grace_seconds <= 0:
            return
        now = time.monotonic()
        if self._milp_idle_since is None:
            self._milp_idle_since = now
            if not force:
                return
        if not self._milp_idle_released and (
            force or now - self._milp_idle_since >= self.config.milp_idle_grace_seconds
        ):
            worker.resume()
            self._milp_idle_released = True

    def _submit_milp_shadow(self, clusters) -> None:
        worker = self._milp_worker
        if worker is None or not clusters:
            return
        self.poll_async()
        eligible_clusters = tuple(
            cluster
            for cluster in clusters
            if sum(
                trajectory.observed_requests
                for trajectory in cluster.trajectories.values()
            )
            >= self.config.milp_factor_min_observations
        )
        self.telemetry.milp_factor_solve_deferred += len(clusters) - len(
            eligible_clusters
        )
        if not eligible_clusters:
            return
        topology_fingerprint = tuple(
            (cluster.namespace, cluster.topology_generation)
            for cluster in eligible_clusters
        )
        fingerprint = (
            self._milp_cost_version,
            tuple(
                (
                    cluster.namespace,
                    cluster.topology_generation,
                    (
                        None
                        if (
                            layout := self.runtime.desired_store.get(
                                cluster.namespace, self.compatibility
                            )
                        )
                        is None
                        else layout.epoch
                    ),
                )
                for cluster in eligible_clusters
            ),
        )
        refresh_interval = max(1, 2 * self.config.milp_max_snapshot_age_epochs)
        refresh_due = (
            self._control_epoch - self._milp_last_submit_control_epoch
            >= refresh_interval
        )
        if self.config.milp_recovery_mode != "selected" and fingerprint == self._milp_last_submitted_fingerprint and not refresh_due:
            self.telemetry.milp_duplicate_snapshot_skips += 1
            return
        if (
            self.config.milp_recovery_mode != "selected"
            and topology_fingerprint == self._milp_last_submitted_topology
            and not refresh_due
        ):
            self.telemetry.milp_refresh_deferred += 1
            return
        cluster_snapshots = tuple(
            snapshot
            for cluster in eligible_clusters
            if (snapshot := self._milp_cluster_snapshot(cluster)) is not None
        )
        if not cluster_snapshots:
            return
        structure = None
        if self.config.milp_recovery_mode == "selected":
            structure = latency_planning_structure(
                cluster_snapshots, self.runtime.snapshot().epoch, self._milp_cost_version
            )
            if structure == self._milp_last_submitted_structure and not refresh_due:
                self.telemetry.milp_semantic_refresh_skips += 1
                return
            cluster_snapshots = normalize_milp_forecast(
                cluster_snapshots, self.config.horizon_hits
            )
        placement_variables = sum(
            sum(len(path.token_blocks) for path in cluster.paths)
            for cluster in cluster_snapshots
        )
        memory_model = getattr(self.config, "milp_memory_model", None)
        if (
            memory_model is not None
            and placement_variables > self.config.milp_small_problem_limit
        ):
            # Large topology solves only object-capacity packing. The exact
            # buddy/slab check remains mandatory before candidate mutation.
            memory_model = None
        time_limit = (
            self.config.milp_small_time_limit_seconds
            if placement_variables <= self.config.milp_small_problem_limit
            else self.config.milp_medium_time_limit_seconds
        )
        self._milp_snapshot_epoch += 1
        assert self.runtime.block.state_stride is not None
        selected_namespaces = {cluster.namespace for cluster in cluster_snapshots}
        outside_states = 0
        outside_factor_pages = set()
        for record in self.runtime.snapshot().records:
            if (
                record.compatibility != self.compatibility
                or self._logical_namespace(record.logical_id) in selected_namespaces
            ):
                continue
            if record.handle.kind == ReplaySSMReplicaKind.STATE:
                outside_states += 1
            else:
                outside_factor_pages.update(
                    (span.page_id, span.generation) for span in record.payload.spans
                )
        available_state_budget = max(
            0,
            self.config.hbm_state_budget_bytes
            - outside_states * self.config.state_bytes,
        )
        available_factor_budget = max(
            0,
            self.config.hbm_factor_budget_bytes
            - len(outside_factor_pages) * self.config.factor_bytes,
        )
        available_hbm_budget = max(
            0,
            self.config.hbm_budget_bytes
            - outside_states * self.config.state_bytes
            - len(outside_factor_pages) * self.config.factor_bytes,
        )
        if memory_model is not None:
            available_hbm_budget = self.config.hbm_budget_bytes
            memory_model = memory_model.with_outside(
                outside_states, len(outside_factor_pages)
            )
        snapshot = ReplaySSMMILPPlanningSnapshot(
            snapshot_epoch=self._milp_snapshot_epoch,
            control_epoch=self._control_epoch,
            topology_hash=self._milp_topology_hash(
                cluster_snapshots,
                demand_only=self.config.milp_recovery_mode == "selected",
            ),
            cost_version=self._milp_cost_version,
            clusters=cluster_snapshots,
            state_stride_blocks=(
                self.runtime.block.state_stride // self.runtime.block.factor_block_size
            ),
            state_bytes=self.config.state_bytes,
            factor_bytes=self.config.factor_bytes,
            hbm_budget_bytes=available_hbm_budget,
            state_budget_bytes=available_state_budget,
            factor_budget_bytes=available_factor_budget,
            state_load_ms=self.config.state_hbm_ms,
            factor_replay_ms=self.config.factor_hbm_ms,
            recompute_ms=self.config.recompute_ms,
            state_admission_ms=(
                self._selected_admission_costs()[0]
                if self.config.milp_recovery_mode == "selected"
                else self.config.state_hbm_ms / max(self.config.horizon_hits, 1.0)
            ),
            factor_admission_ms=(
                self._selected_admission_costs()[1]
                if self.config.milp_recovery_mode == "selected"
                else self.config.recompute_ms / max(self.config.horizon_hits, 1.0)
            ),
            time_limit_seconds=time_limit,
            objective_mode=self.config.milp_objective_mode,
            latency_profile=self.config.milp_latency_profile,
            allow_factor_early_stop=self.config.milp_recovery_mode != "legacy",
            allow_state_backfill=self.config.milp_recovery_mode != "selected",
            latency_v3_model=self.config.milp_latency_v3_model,
            state_retirement_ms=self.config.milp_state_retirement_ms,
            factor_retirement_ms=self.config.milp_factor_retirement_ms,
            joint_recompute_ms_per_token=(
                self.config.milp_joint_recompute_ms_per_token
            ),
            memory_model=memory_model,
        )
        worker.submit(snapshot)
        self._write_milp_audit("submitted", snapshot.snapshot_epoch, snapshot)
        self._milp_submission_contexts[snapshot.snapshot_epoch] = {
            "history_ids": {
                item.namespace: tuple(
                    sorted(self._clusters_by_namespace[item.namespace].trajectories)
                )
                for item in cluster_snapshots
            },
            "topologies": {
                item.namespace: self._snapshot_topology_shape(item)
                for item in cluster_snapshots
            },
            "residents": {
                item.namespace: self._snapshot_resident_shape(item)
                for item in cluster_snapshots
            },
        }
        while len(self._milp_submission_contexts) > 64:
            self._milp_submission_contexts.pop(min(self._milp_submission_contexts))
        self._milp_last_submitted_fingerprint = fingerprint
        self._milp_last_submitted_topology = topology_fingerprint
        self._milp_last_submitted_structure = structure
        self._milp_last_submit_control_epoch = self._control_epoch
        self.telemetry.milp_snapshots_submitted += 1
        self.telemetry.milp_last_placement_variables = placement_variables
        self.telemetry.milp_last_exact_memory_model = memory_model is not None
        self.telemetry.milp_last_snapshot_epoch = snapshot.snapshot_epoch

    def _handle_milp_result(self, result) -> None:
        prepared = result if isinstance(result, ReplaySSMMILPPreparedResult) else None
        if prepared is not None:
            result = prepared.request.result
            self.telemetry.milp_preparations_received += 1
            self.telemetry.milp_preparation_last_ms = prepared.prepare_ms
        self._incoming_preparation = prepared
        try:
            return self._handle_milp_result_audited(result)
        finally:
            self._incoming_preparation = None
            self._active_preparation = None
            self._prepared_choices = {}

    def _handle_milp_result_audited(self, result) -> None:
        audit_enabled = bool(os.environ.get("SGLANG_REPLAYSSM_MILP_AUDIT_DIR"))
        if not audit_enabled:
            return self._handle_milp_result_impl(result)
        before = asdict(self.telemetry)
        try:
            return self._handle_milp_result_impl(result)
        finally:
            self._write_milp_audit(
                "handled", result.snapshot_epoch,
                {"result": result, "before": before, "after": asdict(self.telemetry)},
            )

    def _write_milp_audit(self, stage, epoch, payload):
        directory = os.environ.get("SGLANG_REPLAYSSM_MILP_AUDIT_DIR")
        if not directory or self.compatibility.tp_rank != 0:
            return
        # Diagnostic-only local snapshots; never enable during performance runs.
        import gzip
        import pickle
        from pathlib import Path

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        name = f"{os.getpid()}_{epoch:04d}_{stage}_{time.time_ns()}.pkl.gz"
        with gzip.open(path / name, "wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    def _handle_milp_result_impl(self, result) -> None:
        prepared = getattr(self, "_incoming_preparation", None)
        if prepared is None:
            self.telemetry.milp_results += 1
        if result.snapshot_epoch < getattr(self, "_milp_min_valid_snapshot_epoch", 0):
            self.telemetry.milp_stale_rejections += 1
            self.telemetry.milp_last_guard_reason = "cleared_snapshot"
            return
        submission_context = (
            self._milp_submission_contexts.get(result.snapshot_epoch)
            if getattr(self, "_async_prepare_enabled", False)
            else self._milp_submission_contexts.pop(result.snapshot_epoch, None)
        )
        effective_candidates = result.candidates
        stale_repriced = False
        incremental_enabled = False
        if prepared is None and result.status == "optimal":
            self.telemetry.milp_optimal_results += 1
        elif prepared is None and result.status == "limit":
            self.telemetry.milp_limited_results += 1
        if not result.success:
            self.telemetry.milp_failed_results += 1
            return
        bounded_limit_gap = os.environ.get(
            "SGLANG_REPLAYSSM_MILP_ACCEPT_LIMIT_REL_GAP"
        )
        try:
            bounded_limit_threshold = (
                -1.0 if bounded_limit_gap is None else float(bounded_limit_gap)
            )
        except ValueError as error:
            raise ValueError(
                "SGLANG_REPLAYSSM_MILP_ACCEPT_LIMIT_REL_GAP must be numeric"
            ) from error
        allow_bounded_limit = (
            result.status == "limit"
            and 0.0 <= bounded_limit_threshold <= 1.0
            and result.relative_gap <= bounded_limit_threshold
        )
        if (
            self._milp_authoritative
            and self.config.milp_objective_mode == "latency_v3"
            and result.status != "optimal"
            and not allow_bounded_limit
        ):
            self.telemetry.milp_v3_nonoptimal_guard_rejections += 1
            self.telemetry.milp_last_guard_reason = "solver_not_optimal"
            return
        if allow_bounded_limit:
            self.telemetry.milp_bounded_limit_incumbent_accepts += 1
        clusters = tuple(
            self._clusters_by_namespace.get(candidate.namespace)
            for candidate in result.candidates
        )
        if any(cluster is None for cluster in clusters):
            self.telemetry.milp_topology_rejections += 1
            self._record_topology_stale_reasons(("missing_namespace",))
            return
        if getattr(self, "_async_prepare_enabled", False) and self._same_installing_target(result, clusters, prepared):
            self.telemetry.milp_preparation_target_skips += 1
            self.telemetry.milp_last_guard_reason = "target_already_installing"
            return
        current_snapshots = tuple(
            snapshot
            for cluster in clusters
            if (snapshot := self._milp_cluster_snapshot(cluster)) is not None
        )
        if (
            len(current_snapshots) != len(clusters)
            or self._milp_topology_hash(
                current_snapshots,
                demand_only=self.config.milp_recovery_mode == "selected",
            )
            != result.topology_hash
        ):
            self.telemetry.milp_topology_rejections += 1
            reasons = self._classify_topology_stale(
                submission_context, clusters, current_snapshots
            )
            self._record_topology_stale_reasons(reasons)
            if not self.config.milp_reprice_stale_results:
                return
            self.telemetry.milp_stale_repricing_attempts += 1
            incremental_enabled = (
                allow_bounded_limit
                and os.environ.get(
                    "SGLANG_REPLAYSSM_MILP_INCREMENTAL_STALE_REPRICE"
                ) == "1"
            )
            if incremental_enabled:
                rebuilt, rebuild_reason = self._incremental_stale_candidates(
                    current_snapshots, effective_candidates
                )
                if rebuilt is None:
                    repriced_candidates, reason = None, rebuild_reason
                else:
                    repriced_candidates, reason = self._reprice_milp_candidates(
                        current_snapshots,
                        rebuilt,
                        allow_resident_removal=True,
                    )
            else:
                repriced_candidates, reason = self._reprice_milp_candidates(
                    current_snapshots,
                    effective_candidates,
                    allow_resident_removal=(
                        allow_bounded_limit
                        and os.environ.get(
                            "SGLANG_REPLAYSSM_MILP_REPRICE_ALLOW_RESIDENT_REMOVAL"
                        ) == "1"
                    ),
                )
            self.telemetry.milp_last_stale_repricing_reason = reason
            self._record_stale_repricing_reason(reason)
            if repriced_candidates is None:
                return
            effective_candidates = repriced_candidates
            stale_repriced = True
        if result.cost_version != self._milp_cost_version:
            self.telemetry.milp_cost_rejections += 1
            return
        age = max(0, self._control_epoch - result.control_epoch)
        self.telemetry.milp_last_result_age_epochs = age
        if age > self.config.milp_max_snapshot_age_epochs and not (
            incremental_enabled and stale_repriced
        ):
            self.telemetry.milp_stale_rejections += 1
            return
        candidate_by_namespace = {
            candidate.namespace: candidate for candidate in effective_candidates
        }
        self.telemetry.milp_last_resident_states = sum(
            len(s.current_state_prefixes) for s in current_snapshots
        )
        self.telemetry.milp_last_resident_factors = sum(
            len(s.current_factor_edges) for s in current_snapshots
        )
        if getattr(self, "_async_prepare_enabled", False):
            if all(
                set(candidate_by_namespace[s.namespace].state_prefixes) == set(s.current_state_prefixes)
                and set(candidate_by_namespace[s.namespace].factor_edges) == set(s.current_factor_edges)
                for s in current_snapshots
            ):
                self.telemetry.milp_unchanged_candidate_skips += 1
                self.telemetry.milp_last_guard_reason = "unchanged_layout"
                self.telemetry.milp_last_net_benefit_ms = 0.0
                self.telemetry.milp_last_relative_gain = 0.0
                self.telemetry.milp_last_setup_cost_ms = 0.0
                return
            request = ReplaySSMMILPPreparationRequest(
                result=replace(result, candidates=tuple(effective_candidates)),
                clusters=current_snapshots, catalog_epoch=self.runtime.snapshot().epoch,
                profile=self.config.milp_latency_profile,
                latency_v3_model=self.config.milp_latency_v3_model,
                state_load_ms=self.config.state_hbm_ms,
                joint_recompute_ms_per_token=self.config.milp_joint_recompute_ms_per_token,
            )
            mismatch = None if prepared is None else self._preparation_mismatch_reason(prepared.request, request)
            if prepared is None or mismatch is not None:
                if prepared is not None:
                    self.telemetry.milp_preparations_invalidated += 1
                    reasons = self.telemetry.milp_preparation_invalidations_by_reason
                    reasons[mismatch] = reasons.get(mismatch, 0) + 1
                self._milp_worker.submit_preparation(request)
                self.telemetry.milp_preparations_submitted += 1
                self.telemetry.milp_last_guard_reason = "preparation_pending"
                return
            self._active_preparation = prepared
            self._prepared_choices = {}
            for namespace, target, suffix, before, after in prepared.choices:
                self._prepared_choices.setdefault(namespace, ({}, {}))[0][target, suffix] = before
                self._prepared_choices[namespace][1][target, suffix] = after
            self.telemetry.milp_preparations_revalidated += 1
        if self.config.milp_recovery_mode == "selected":
            candidate_by_namespace = self._prune_milp_materialization_views(
                current_snapshots, candidate_by_namespace
            )
            if all(
                set(candidate_by_namespace[s.namespace].state_prefixes) == set(s.current_state_prefixes)
                and set(candidate_by_namespace[s.namespace].factor_edges) == set(s.current_factor_edges)
                for s in current_snapshots
            ):
                self.telemetry.milp_unchanged_candidate_skips += 1
                self.telemetry.milp_last_guard_reason = "unchanged_layout"
                self.telemetry.milp_last_net_benefit_ms = 0.0
                self.telemetry.milp_last_relative_gain = 0.0
                self.telemetry.milp_last_setup_cost_ms = 0.0
                return
            backfills = sum(
                state_needs_backfill(
                    prefix,
                    snap.current_state_prefixes,
                    snap.current_factor_edges,
                    request_targets=snap.request_targets,
                )
                for snap in current_snapshots
                for prefix in candidate_by_namespace[snap.namespace].state_prefixes
            )
            if backfills:
                self.telemetry.milp_backfill_rejections += 1
                self.telemetry.milp_last_guard_reason = "state_backfill_unsupported"
                return
            current_snapshots = normalize_milp_forecast(
                current_snapshots, self.config.horizon_hits
            )
            if self._milp_authoritative:
                repaired_candidates = self._repair_milp_candidate_for_tail(
                    current_snapshots, candidate_by_namespace
                )
                if repaired_candidates is not None:
                    candidate_by_namespace = self._prune_milp_materialization_views(
                        current_snapshots, repaired_candidates
                    )
        self.telemetry.milp_last_candidate_states_added = sum(
            len(
                set(candidate_by_namespace[snapshot.namespace].state_prefixes)
                - set(snapshot.current_state_prefixes)
            )
            for snapshot in current_snapshots
        )
        self.telemetry.milp_last_candidate_states_removed = sum(
            len(
                set(snapshot.current_state_prefixes)
                - set(candidate_by_namespace[snapshot.namespace].state_prefixes)
            )
            for snapshot in current_snapshots
        )
        self.telemetry.milp_last_candidate_factors_added = sum(
            len(
                set(candidate_by_namespace[snapshot.namespace].factor_edges)
                - set(snapshot.current_factor_edges)
            )
            for snapshot in current_snapshots
        )
        self.telemetry.milp_last_candidate_factors_removed = sum(
            len(
                set(snapshot.current_factor_edges)
                - set(candidate_by_namespace[snapshot.namespace].factor_edges)
            )
            for snapshot in current_snapshots
        )
        self.telemetry.milp_last_current_state_lengths = tuple(
            sorted(
                len(state)
                for snapshot in current_snapshots
                for state in snapshot.current_state_prefixes
            )
        )
        self.telemetry.milp_last_candidate_state_lengths = tuple(
            sorted(
                len(state)
                for snapshot in current_snapshots
                for state in candidate_by_namespace[snapshot.namespace].state_prefixes
            )
        )
        fast_objective = 0.0
        candidate_objective = 0.0
        for snapshot in current_snapshots:
            candidate = candidate_by_namespace[snapshot.namespace]
            current_candidate = ReplaySSMMILPClusterCandidate(
                namespace=snapshot.namespace,
                state_prefixes=snapshot.current_state_prefixes,
                factor_edges=snapshot.current_factor_edges,
            )
            fast_objective += self._evaluate_milp_candidate(snapshot, current_candidate)
            candidate_objective += self._evaluate_milp_candidate(snapshot, candidate)
        self.telemetry.milp_last_fast_objective_ms = fast_objective
        self.telemetry.milp_last_candidate_objective_ms = candidate_objective
        gross_benefit = max(0.0, fast_objective - candidate_objective)
        setup_cost = 0.0
        if self.config.milp_recovery_mode == "selected":
            page_changes = tuple(
                physical_factor_page_churn(
                    snapshot.current_factor_edges,
                    candidate_by_namespace[snapshot.namespace].factor_edges,
                )
                for snapshot in current_snapshots
            )
            self.telemetry.milp_last_candidate_factor_pages_added = sum(
                added for added, removed in page_changes
            )
            self.telemetry.milp_last_candidate_factor_pages_removed = sum(
                removed for added, removed in page_changes
            )
            state_cost, factor_cost = self._selected_admission_costs()
            setup_cost = (
                self.telemetry.milp_last_candidate_states_added * state_cost
                + self.telemetry.milp_last_candidate_factor_pages_added * factor_cost
                + self.telemetry.milp_last_candidate_states_removed
                * self.config.milp_state_retirement_ms
                + self.telemetry.milp_last_candidate_factor_pages_removed
                * self.config.milp_factor_retirement_ms
            )
        net_benefit = gross_benefit - setup_cost
        self.telemetry.milp_last_setup_cost_ms = setup_cost
        self.telemetry.milp_last_net_benefit_ms = net_benefit
        self.telemetry.milp_last_model_uncertainty_ms = (
            self._latency_v3_model_uncertainty(current_snapshots)
            if self.config.milp_objective_mode == "latency_v3"
            else 0.0
        )
        self.telemetry.milp_last_relative_gain = (
            0.0 if fast_objective <= 0 else gross_benefit / fast_objective
        )
        if not (self._milp_advisory or self._milp_authoritative):
            self.telemetry.milp_last_guard_reason = "shadow_only"
            return
        if self.telemetry.milp_last_relative_gain < self.config.min_relative_gain:
            self.telemetry.milp_relative_gain_guard_rejections += 1
            self.telemetry.milp_last_guard_reason = "relative_gain_guard"
            return
        if net_benefit < self.telemetry.milp_last_model_uncertainty_ms:
            self.telemetry.milp_model_error_guard_rejections += 1
            self.telemetry.milp_last_guard_reason = "model_error_guard"
            return
        if net_benefit < self.config.min_net_benefit:
            self.telemetry.milp_net_benefit_guard_rejections += 1
            self.telemetry.milp_last_guard_reason = "net_benefit_guard"
            return
        if self.config.milp_recovery_mode == "selected" and not self._candidate_fits_current_budget(candidate_by_namespace):
            self.telemetry.milp_capacity_rejections += 1
            self.telemetry.milp_last_guard_reason = "capacity_changed"
            return
        if self.config.milp_recovery_mode == "selected" and (
            self._predicted_tail_regresses(current_snapshots, candidate_by_namespace)
        ):
            self.telemetry.milp_predicted_tail_guard_rejections += 1
            self.telemetry.milp_last_guard_reason = "predicted_p95_guard"
            return
        if self._milp_authoritative:
            transition_mode = self._authoritative_transition_mode(
                current_snapshots, candidate_by_namespace
            )
            if transition_mode is None:
                self.telemetry.milp_transition_capacity_rejections += 1
                self.telemetry.milp_last_guard_reason = "transition_capacity_guard"
                return
            self.telemetry.milp_last_transition_mode = transition_mode
        self.telemetry.milp_last_guard_reason = "accepted"
        if stale_repriced:
            self.telemetry.milp_stale_repricing_accepts += 1
            self._record_stale_repricing_reason("accepted_after_guards")
        if self._milp_authoritative:
            self._apply_milp_authoritative(
                current_snapshots,
                candidate_by_namespace,
                transition_mode=transition_mode,
            )
            if getattr(self, "_active_preparation", None) is not None and self.telemetry.milp_last_guard_reason == "accepted":
                original = {c.namespace: c for c in self._active_preparation.request.result.candidates}
                if not hasattr(self, "_preparation_targets"):
                    self._preparation_targets = {}
                for namespace, candidate in candidate_by_namespace.items():
                    layout = getattr(self._clusters_by_namespace[namespace], "authoritative_layout", None)
                    if layout is not None:
                        self._preparation_targets[namespace] = (layout, original[namespace], candidate)
                while len(self._preparation_targets) > 64:
                    self._preparation_targets.pop(next(iter(self._preparation_targets)))
        else:
            self._apply_milp_factor_advisory(
                current_snapshots, candidate_by_namespace
            )

    def _prune_milp_materialization_views(self, snapshots, candidates):
        prepared = getattr(self, "_active_preparation", None)
        if prepared is not None and (
            candidates == {c.namespace: c for c in prepared.request.result.candidates}
            or candidates == {c.namespace: c for c in prepared.candidates}
        ):
            cleaned = {candidate.namespace: candidate for candidate in prepared.candidates}
            self.telemetry.milp_unused_factor_views_pruned += sum(
                len(candidates[namespace].factor_edges) - len(candidate.factor_edges)
                for namespace, candidate in cleaned.items()
            )
            return cleaned
        if self.config.milp_objective_mode not in ("latency_v2", "latency_v3"):
            return candidates
        result = dict(candidates)
        for snapshot in snapshots:
            original = candidates[snapshot.namespace]
            cleaned = prune_unused_latency_factor_views(
                snapshot, original, profile=self.config.milp_latency_profile,
                state_load_ms=self.config.state_hbm_ms,
                joint_recompute_ms_per_token=self.config.milp_joint_recompute_ms_per_token,
                latency_v3_model=self.config.milp_latency_v3_model,
                allow_factor_early_stop=True,
            )
            self.telemetry.milp_unused_factor_views_pruned += len(original.factor_edges) - len(cleaned.factor_edges)
            result[snapshot.namespace] = cleaned
        return result

    def _same_installing_target(self, result, clusters, prepared):
        if result.cost_version != self._milp_cost_version or self._control_epoch - result.control_epoch > self.config.milp_max_snapshot_age_epochs:
            return False
        remembered = getattr(self, "_preparation_targets", {})
        cleaned = {} if prepared is None else {c.namespace: c for c in prepared.candidates}
        for candidate, cluster in zip(result.candidates, clusters, strict=True):
            entry = remembered.get(candidate.namespace)
            if entry is None:
                return False
            layout, original, final = entry
            if getattr(cluster, "authoritative_layout", None) is not layout:
                return False
            if candidate != original and cleaned.get(candidate.namespace) != final:
                return False
        return bool(clusters)

    @staticmethod
    def _preparation_mismatch_reason(previous, current):
        for name in ("result", "catalog_epoch", "profile", "latency_v3_model", "state_load_ms", "joint_recompute_ms_per_token"):
            if getattr(previous, name) != getattr(current, name):
                return name
        if preparation_geometry(previous.clusters) != preparation_geometry(current.clusters):
            return "geometry"
        return None

    @classmethod
    def _preparation_matches(cls, previous, current):
        return cls._preparation_mismatch_reason(previous, current) is None

    def _prepared_options_for(self, snapshot, candidate):
        prepared = getattr(self, "_active_preparation", None)
        if prepared is None or candidate.namespace != snapshot.namespace:
            return None
        options = self._prepared_choices.get(snapshot.namespace)
        if options is None:
            return None
        if (candidate.state_prefixes == snapshot.current_state_prefixes
                and candidate.factor_edges == snapshot.current_factor_edges):
            return options[0]
        proposed = next((c for c in prepared.candidates if c.namespace == snapshot.namespace), None)
        if candidate == proposed:
            return options[1]
        self.telemetry.milp_preparation_sync_fallbacks += 1
        return None

    @staticmethod
    def _snapshot_topology_shape(snapshot):
        return (
            tuple(
                path.token_blocks
                for path in sorted(
                    snapshot.paths,
                    key=lambda item: (len(item.token_blocks), item.token_blocks),
                )
            ),
            tuple(
                (item.parent_prefix, item.child_prefix)
                for item in sorted(
                    snapshot.partial_targets,
                    key=lambda item: (
                        len(item.parent_prefix),
                        item.parent_prefix,
                        len(item.child_prefix),
                        item.child_prefix,
                    ),
                )
            ),
            tuple(
                item.prefix
                for item in sorted(
                    snapshot.request_targets,
                    key=lambda item: (len(item.prefix), item.prefix),
                )
            ),
        )

    @staticmethod
    def _snapshot_resident_shape(snapshot):
        return (
            tuple(sorted(snapshot.current_state_prefixes)),
            tuple(sorted(snapshot.current_factor_edges)),
        )

    def _classify_topology_stale(self, context, clusters, current_snapshots):
        if context is None:
            return ("submission_context_missing",)
        reasons = []
        current_by_namespace = {
            item.namespace: item for item in current_snapshots
        }
        if len(current_by_namespace) != len(clusters):
            return ("current_snapshot_missing",)

        submitted_ids = context["history_ids"]
        current_ids = {
            cluster.namespace: tuple(sorted(cluster.trajectories))
            for cluster in clusters
            if cluster is not None
        }
        if set(submitted_ids) != set(current_ids) or any(
            submitted_ids.get(namespace) != identifiers
            for namespace, identifiers in current_ids.items()
        ):
            reasons.append("history_evicted")

        submitted_topologies = context["topologies"]
        for namespace, submitted_shape in submitted_topologies.items():
            current_snapshot = current_by_namespace.get(namespace)
            if current_snapshot is None:
                reasons.append("current_snapshot_missing")
                continue
            current_shape = self._snapshot_topology_shape(current_snapshot)
            if submitted_shape[0] != current_shape[0]:
                reasons.append("path_changed")
            if submitted_shape[1] != current_shape[1]:
                reasons.append("partial_target_changed")
            if submitted_shape[2] != current_shape[2]:
                reasons.append("request_target_changed")

        submitted_residents = context["residents"]
        if any(
            submitted_residents.get(namespace)
            != self._snapshot_resident_shape(current_by_namespace.get(namespace))
            for namespace in submitted_residents
        ):
            reasons.append("resident_changed")

        return tuple(dict.fromkeys(reasons)) or ("hash_only_mismatch",)

    def _record_topology_stale_reasons(self, reasons):
        unique_reasons = tuple(dict.fromkeys(reasons))
        for reason in unique_reasons:
            self.telemetry.milp_topology_stale_reasons[reason] = (
                self.telemetry.milp_topology_stale_reasons.get(reason, 0) + 1
            )
        self.telemetry.milp_last_topology_stale_reasons = unique_reasons

    def _record_stale_repricing_reason(self, reason):
        self.telemetry.milp_stale_repricing_reasons[reason] = (
            self.telemetry.milp_stale_repricing_reasons.get(reason, 0) + 1
        )

    def _reprice_milp_candidates(
        self, current_snapshots, candidates, *, allow_resident_removal=False
    ):
        current_namespaces = {
            snapshot.namespace for snapshot in current_snapshots
        }
        candidate_namespaces = {candidate.namespace for candidate in candidates}
        if current_namespaces != candidate_namespaces:
            return None, "namespace_changed"

        usable_prefixes = {}
        targeted = os.environ.get("SGLANG_REPLAYSSM_TARGETED_REPRICE") == "1"
        wanted_by_namespace = {}
        if targeted:
            for candidate in candidates:
                wanted = wanted_by_namespace.setdefault(candidate.namespace, set())
                wanted.update(candidate.state_prefixes)
                for parent, child in candidate.factor_edges:
                    wanted.update((parent, child))
        for snapshot in current_snapshots:
            prefixes = set()
            wanted_lengths = {len(prefix) for prefix in wanted_by_namespace.get(snapshot.namespace, ())}
            for path in snapshot.paths:
                if targeted:
                    # Only candidate endpoints need membership witnesses.
                    tokens = []
                    for block in path.token_blocks:
                        tokens.extend(block)
                        if len(tokens) in wanted_lengths:
                            prefixes.add(tuple(tokens))
                else:
                    prefix = ()
                    for block in path.token_blocks:
                        prefix += block
                        prefixes.add(prefix)
            prefixes.update(
                item.parent_prefix for item in snapshot.partial_targets
            )
            prefixes.update(item.child_prefix for item in snapshot.partial_targets)
            prefixes.update(item.prefix for item in snapshot.request_targets)
            usable_prefixes[snapshot.namespace] = prefixes

        for candidate in candidates:
            prefixes = usable_prefixes[candidate.namespace]
            snapshot = next(
                item
                for item in current_snapshots
                if item.namespace == candidate.namespace
            )
            if set(snapshot.current_state_prefixes) - set(
                candidate.state_prefixes
            ) and not allow_resident_removal:
                return None, "repricing_removes_resident_state"
            if any(state not in prefixes for state in candidate.state_prefixes):
                return None, "candidate_state_missing"
            if any(
                parent not in prefixes or child not in prefixes
                for parent, child in candidate.factor_edges
            ):
                return None, "candidate_factor_missing"
        return tuple(candidates), "passed_current_topology"

    def _incremental_stale_candidates(self, current_snapshots, candidates):
        """Rebuild a stale incumbent at the same size from current residents."""
        current_by_namespace = {
            snapshot.namespace: snapshot for snapshot in current_snapshots
        }
        candidate_by_namespace = {
            candidate.namespace: candidate for candidate in candidates
        }
        if set(current_by_namespace) != set(candidate_by_namespace):
            return None, "namespace_changed"

        result = []
        for namespace, snapshot in current_by_namespace.items():
            candidate = candidate_by_namespace[namespace]
            current_states = set(snapshot.current_state_prefixes)
            old_states = set(candidate.state_prefixes)
            factors = tuple(candidate.factor_edges)
            factor_sources = {
                parent for parent, _child in factors if parent in current_states
            }
            target_count = min(len(current_states), len(old_states))
            target_count = max(target_count, len(factor_sources))
            removals = sorted(current_states - old_states)
            retained = sorted(current_states & old_states)
            retained.extend(sorted(current_states - old_states))
            states = set(retained)
            index = 0
            while len(states) > target_count:
                while index < len(removals) and (
                    removals[index] not in states
                    or removals[index] in factor_sources
                ):
                    index += 1
                if index >= len(removals):
                    droppable = sorted(states - factor_sources)
                    if not droppable:
                        return None, "incremental_state_target_infeasible"
                    states.remove(droppable[0])
                else:
                    states.remove(removals[index])
                    index += 1
            result.append(
                ReplaySSMMILPClusterCandidate(
                    namespace=namespace,
                    state_prefixes=tuple(sorted(states)),
                    factor_edges=factors,
                )
            )
        return tuple(result), "incremental_layout_rebuilt"

    def _candidate_fits_current_budget(self, candidates):
        outside_states = 0
        outside_factor_pages = set()
        for record in self.runtime.snapshot().records:
            if record.compatibility != self.compatibility:
                continue
            node = (
                record.logical_id
                if record.handle.kind == ReplaySSMReplicaKind.STATE
                else record.logical_id.parent
            )
            if node.namespace in candidates:
                continue
            if record.handle.kind == ReplaySSMReplicaKind.STATE:
                outside_states += 1
            else:
                outside_factor_pages.update(
                    (span.page_id, span.generation) for span in record.payload.spans
                )
        states = (
            outside_states + sum(len(c.state_prefixes) for c in candidates.values())
        ) * self.config.state_bytes
        candidate_factor_pages = sum(
            len(physical_factor_page_groups(c.factor_edges))
            for c in candidates.values()
        )
        factors = (
            len(outside_factor_pages) + candidate_factor_pages
        ) * self.config.factor_bytes
        memory_model = getattr(self.config, "milp_memory_model", None)
        total_bytes = states + factors
        if memory_model is not None:
            total_bytes = memory_model.used_bytes(
                outside_states
                + sum(len(c.state_prefixes) for c in candidates.values()),
                len(outside_factor_pages) + candidate_factor_pages,
            )
        return (
            states <= self.config.hbm_state_budget_bytes
            and factors <= self.config.hbm_factor_budget_bytes
            and total_bytes <= self.config.hbm_budget_bytes
            and self.runtime.shared_layout_fits(
                self._candidate_layout(
                    self._clusters_by_namespace[namespace], candidate
                )
                for namespace, candidate in candidates.items()
            )
        )

    def _repair_milp_candidate_for_tail(self, snapshots, candidates):
        """Repair a mean-optimal candidate without weakening the tail guard."""
        self.telemetry.milp_last_tail_repair_anchor_state_lengths = ()
        self.telemetry.milp_last_tail_repair_dropped_state_lengths = ()
        if (
            self.config.milp_recovery_mode != "selected"
            or self.config.milp_objective_mode not in ("latency_v2", "latency_v3")
            or any(s.current_factor_edges for s in snapshots)
            or any(c.factor_edges for c in candidates.values())
            or sum(len(c.state_prefixes) for c in candidates.values()) > 16
            or sum(len(_request_targets(s)) for s in snapshots) > 128
            or not self._predicted_tail_regresses(snapshots, candidates)
        ):
            return None

        self.telemetry.milp_tail_candidate_repairs_attempted += 1
        kwargs = {
            "profile": self.config.milp_latency_profile,
            "state_load_ms": self.config.state_hbm_ms,
            "joint_recompute_ms_per_token": (
                self.config.milp_joint_recompute_ms_per_token
            ),
            "latency_v3_model": (
                self.config.milp_latency_v3_model
                if self.config.milp_objective_mode == "latency_v3"
                else None
            ),
            "allow_factor_early_stop": True,
        }
        anchors_by_namespace: dict[str, set[tuple[int, ...]]] = {}
        for snapshot in snapshots:
            incumbent = ReplaySSMMILPClusterCandidate(
                snapshot.namespace,
                snapshot.current_state_prefixes,
                snapshot.current_factor_edges,
            )
            proposed = candidates[snapshot.namespace]
            removed_states = set(snapshot.current_state_prefixes) - set(
                proposed.state_prefixes
            )
            if not removed_states:
                continue
            anchors = anchors_by_namespace.setdefault(snapshot.namespace, set())
            for target, suffix, _demand in _request_targets(snapshot):
                current_option = select_latency_recovery(
                    target, suffix, incumbent, **kwargs
                )
                proposed_option = select_latency_recovery(
                    target, suffix, proposed, **kwargs
                )
                if (
                    current_option.source_prefix in removed_states
                    and proposed_option.expected_latency_ms
                    > current_option.expected_latency_ms + 1e-9
                ):
                    anchors.add(current_option.source_prefix)

        anchors_by_namespace = {
            namespace: anchors
            for namespace, anchors in anchors_by_namespace.items()
            if anchors
        }
        self.telemetry.milp_last_tail_repair_anchor_state_lengths = tuple(
            sorted(
                len(prefix)
                for anchors in anchors_by_namespace.values()
                for prefix in anchors
            )
        )
        if not anchors_by_namespace:
            self.telemetry.milp_tail_candidate_repairs_rejected += 1
            self.telemetry.milp_last_guard_reason = "tail_repair_no_anchor"
            return None

        repaired = {
            namespace: ReplaySSMMILPClusterCandidate(
                namespace=namespace,
                state_prefixes=tuple(
                    sorted(
                        set(candidate.state_prefixes)
                        | anchors_by_namespace.get(namespace, set())
                    )
                ),
                factor_edges=candidate.factor_edges,
            )
            for namespace, candidate in candidates.items()
        }
        dropped: list[tuple[int, ...]] = []
        while not self._candidate_fits_current_budget(repaired):
            choices = []
            for snapshot in snapshots:
                namespace = snapshot.namespace
                droppable = set(
                    repaired[namespace].state_prefixes
                ) - anchors_by_namespace.get(namespace, set())
                for prefix in droppable:
                    trial = dict(repaired)
                    trial[namespace] = ReplaySSMMILPClusterCandidate(
                        namespace=namespace,
                        state_prefixes=tuple(
                            sorted(set(repaired[namespace].state_prefixes) - {prefix})
                        ),
                        factor_edges=repaired[namespace].factor_edges,
                    )
                    objective = sum(
                        self._evaluate_milp_candidate(item, trial[item.namespace])
                        for item in snapshots
                    )
                    choices.append((objective, namespace, prefix))
            if not choices:
                self.telemetry.milp_tail_candidate_repairs_rejected += 1
                self.telemetry.milp_last_guard_reason = "tail_repair_capacity"
                return None
            _objective, namespace, prefix = min(
                choices, key=lambda choice: (choice[0], choice[1], choice[2])
            )
            repaired[namespace] = ReplaySSMMILPClusterCandidate(
                namespace=namespace,
                state_prefixes=tuple(
                    sorted(set(repaired[namespace].state_prefixes) - {prefix})
                ),
                factor_edges=repaired[namespace].factor_edges,
            )
            dropped.append(prefix)

        if self._predicted_tail_regresses(snapshots, repaired):
            self.telemetry.milp_tail_candidate_repairs_rejected += 1
            self.telemetry.milp_last_guard_reason = "tail_repair_still_regresses"
            return None
        self.telemetry.milp_last_tail_repair_dropped_state_lengths = tuple(
            sorted(len(prefix) for prefix in dropped)
        )
        self.telemetry.milp_tail_candidate_repairs_succeeded += 1
        return repaired

    def _predicted_tail_regresses(self, snapshots, candidates):
        """Guard forecast P95 before mutation; this is not a statistical SLO guarantee."""
        current, proposed = [], []
        kwargs = {
            "profile": self.config.milp_latency_profile,
            "state_load_ms": self.config.state_hbm_ms,
            "joint_recompute_ms_per_token": self.config.milp_joint_recompute_ms_per_token,
            "latency_v3_model": self.config.milp_latency_v3_model,
            "allow_factor_early_stop": True,
        }
        diagnostic_samples = []
        for snapshot in snapshots:
            incumbent = ReplaySSMMILPClusterCandidate(
                snapshot.namespace,
                snapshot.current_state_prefixes,
                snapshot.current_factor_edges,
            )
            current_options = self._prepared_options_for(snapshot, incumbent)
            proposed_options = self._prepared_options_for(snapshot, candidates[snapshot.namespace])
            for target, suffix, demand in _request_targets(snapshot):
                current_option = current_options[target, suffix] if current_options is not None else select_latency_recovery(
                    target, suffix, incumbent, **kwargs
                )
                proposed_option = proposed_options[target, suffix] if proposed_options is not None else select_latency_recovery(
                    target, suffix, candidates[snapshot.namespace], **kwargs
                )
                current.append((current_option.expected_latency_ms, demand))
                proposed.append((proposed_option.expected_latency_ms, demand))
                if len(diagnostic_samples) >= 128:
                    continue
                diagnostic_samples.append(
                    {
                        "target_tokens": len(target),
                        "suffix_tokens": suffix,
                        "demand": demand,
                        "current_source_tokens": len(current_option.source_prefix),
                        "candidate_source_tokens": len(proposed_option.source_prefix),
                        "current_ms": current_option.expected_latency_ms,
                        "candidate_ms": proposed_option.expected_latency_ms,
                    }
                )
        before = weighted_latency_quantile(current)
        after = weighted_latency_quantile(proposed)
        self.telemetry.milp_last_current_p95_ms = before
        self.telemetry.milp_last_candidate_p95_ms = after
        self.telemetry.milp_last_p95_samples = tuple(diagnostic_samples)
        return after > before * 1.03

    def _selected_admission_costs(self):
        model = self.config.milp_latency_v3_model
        state = None if model is None else model.state_admission_ms
        factor = None if model is None else model.factor_admission_ms
        return (
            self.config.state_hbm_ms if state is None else state,
            self.config.recompute_ms if factor is None else factor,
        )

    def _latency_v3_model_uncertainty(self, snapshots) -> float:
        model = self.config.milp_latency_v3_model
        if model is None:
            return 0.0
        demand_mass = 0.0
        for snapshot in snapshots:
            if snapshot.request_targets:
                demand_mass += sum(target.demand for target in snapshot.request_targets)
                continue
            demand_mass += sum(sum(path.demand_by_boundary) for path in snapshot.paths)
            demand_mass += sum(target.demand for target in snapshot.partial_targets)
        paired_error_ms = getattr(model, "paired_p95_error_ms", None)
        if paired_error_ms is not None:
            # Repeated requests can share the same systematic model error.
            # Forecast mass is not a count of independent calibration samples.
            # This is an empirical guard, not a confidence bound or SLO guarantee.
            return paired_error_ms * demand_mass
        # Legacy profiles have only absolute per-option errors. In that case the
        # paired bound is 2*|error| per request; do not assume cancellation.
        return 2.0 * model.p95_error_ms * demand_mass

    def _apply_milp_factor_advisory(
        self, current_snapshots, candidate_by_namespace
    ) -> None:
        max_factors = self.config.hbm_factor_budget_bytes // self.config.factor_bytes
        current_factor_count = sum(
            len(snapshot.current_factor_edges)
            for snapshot in (
                self._milp_cluster_snapshot(cluster)
                for cluster in self._clusters.values()
            )
            if snapshot is not None
        )
        available = max(0, max_factors - current_factor_count)
        if available == 0:
            return
        ranked = []
        for snapshot in current_snapshots:
            candidate = candidate_by_namespace[snapshot.namespace]
            cluster = self._clusters_by_namespace[snapshot.namespace]
            observations = sum(
                trajectory.observed_requests
                for trajectory in cluster.trajectories.values()
            )
            if observations < self.config.milp_factor_min_observations:
                self.telemetry.milp_factors_observation_rejected += len(
                    set(candidate.factor_edges) - set(snapshot.current_factor_edges)
                )
                continue
            current_states = set(snapshot.current_state_prefixes)
            current_factors = set(snapshot.current_factor_edges)
            reachable = set(current_states)
            changed = True
            while changed:
                changed = False
                for parent, child in current_factors:
                    if parent in reachable and child not in reachable:
                        reachable.add(child)
                        changed = True
            baseline = self._evaluate_milp_candidate(
                snapshot,
                ReplaySSMMILPClusterCandidate(
                    namespace=snapshot.namespace,
                    state_prefixes=snapshot.current_state_prefixes,
                    factor_edges=snapshot.current_factor_edges,
                ),
            )
            for edge in set(candidate.factor_edges) - current_factors:
                parent, _child = edge
                if parent not in reachable:
                    continue
                partial = (
                    len(edge[1]) - len(parent) < self.runtime.block.factor_block_size
                )
                if partial:
                    if (
                        self.config.horizon_hits
                        < self.config.milp_partial_factor_min_horizon_hits
                    ):
                        self.telemetry.milp_partial_factors_horizon_rejected += 1
                        continue
                    if observations < self.config.milp_partial_factor_min_observations:
                        self.telemetry.milp_partial_factors_observation_rejected += 1
                        continue
                objective = self._evaluate_milp_candidate(
                    snapshot,
                    ReplaySSMMILPClusterCandidate(
                        namespace=snapshot.namespace,
                        state_prefixes=snapshot.current_state_prefixes,
                        factor_edges=tuple(current_factors | {edge}),
                    ),
                )
                gain = baseline - objective
                if gain > 1e-12:
                    ranked.append((gain, snapshot.namespace, edge))
        selected = ranked[:]
        selected.sort(
            key=lambda item: (
                -item[0],
                item[1],
                len(item[2][1]),
                item[2],
            )
        )
        selected = selected[:available]
        if not selected:
            return
        by_namespace = {}
        for _gain, namespace, edge in selected:
            by_namespace.setdefault(namespace, set()).add(edge)
        generation = self.runtime.allocate_plan_epoch()
        for namespace, additions in by_namespace.items():
            cluster = self._clusters_by_namespace[namespace]
            current = self.runtime.desired_store.get(namespace, self.compatibility)
            if current is None:
                continue
            factors = dict(current.factor_replicas)
            endpoint_factors = set(current.endpoint_factors)
            for parent, child in additions:
                edge = ReplaySSMLogicalEdgeId(
                    self._logical_node(namespace, parent),
                    self._logical_node(namespace, child),
                )
                factors[edge] = frozenset({ReplaySSMReplicaTier.HBM})
                if edge.token_length < self.runtime.block.factor_block_size:
                    endpoint_factors.add(edge)
            layout = ReplaySSMDesiredLayout(
                epoch=generation,
                namespace=namespace,
                compatibility=self.compatibility,
                block=self.runtime.block,
                state_replicas=current.state_replicas,
                factor_replicas=factors,
                endpoint_states=current.endpoint_states,
                endpoint_factors=frozenset(endpoint_factors),
                factor_page_groups=_merge_factor_page_groups(
                    factors, current.factor_page_groups
                ),
            )
            cluster.target_layout = layout
            cluster.pending_layout = layout
            self.runtime.reconcile(layout)
            self.telemetry.layouts_published += 1
        self.telemetry.milp_advisory_accepts += 1
        self.telemetry.milp_advisory_factors_added += len(selected)

    def _apply_milp_authoritative(
        self, current_snapshots, candidate_by_namespace, transition_mode=None
    ) -> None:
        changes = []
        if transition_mode is None:
            transition_mode = self._authoritative_transition_mode(
                current_snapshots, candidate_by_namespace
            )
        if transition_mode is None:
            self.telemetry.milp_transition_capacity_rejections += 1
            self.telemetry.milp_last_guard_reason = "transition_capacity_guard"
            return
        for snapshot in current_snapshots:
            candidate = candidate_by_namespace[snapshot.namespace]
            if (
                candidate.state_prefixes == snapshot.current_state_prefixes
                and candidate.factor_edges == snapshot.current_factor_edges
            ):
                continue
            cluster = self._clusters_by_namespace[snapshot.namespace]
            direct = transition_mode == "direct"
            (
                target,
                current_states,
                current_factors,
                prune,
                transition,
            ) = self._build_authoritative_transition(snapshot, candidate, direct=direct)
            prune = _with_epoch(prune, self.runtime.allocate_plan_epoch())
            self.runtime.reconcile(prune)
            transition = _with_epoch(transition, self.runtime.allocate_plan_epoch())
            self.runtime.reconcile(transition)
            if direct:
                self.telemetry.shared_transition_direct_replaces += 1
            cluster.target_layout = _with_epoch(target, transition.epoch)
            cluster.pending_layout = transition
            if self.config.milp_recovery_mode == "selected":
                cluster.authoritative_layout = target
                cluster.authoritative_forecast_prefixes = tuple(
                    prefix for prefix, _suffix, _demand in _request_targets(snapshot)
                )
                if self.runtime._state_pool.shared_store is not None:
                    if not hasattr(self, "_shared_transition_namespaces"):
                        self._shared_transition_namespaces = set()
                    self._shared_transition_namespaces.add(cluster.namespace)
            changes.append(
                (
                    len(set(target.state_replicas) - set(current_states)),
                    len(set(current_states) - set(target.state_replicas)),
                    len(set(target.factor_replicas) - set(current_factors)),
                    len(set(current_factors) - set(target.factor_replicas)),
                )
            )
            self.telemetry.layouts_published += 2
        if not changes:
            return
        self.telemetry.milp_authoritative_accepts += 1
        self.telemetry.milp_authoritative_states_added += sum(
            change[0] for change in changes
        )
        self.telemetry.milp_authoritative_states_removed += sum(
            change[1] for change in changes
        )
        self.telemetry.milp_authoritative_factors_added += sum(
            change[2] for change in changes
        )
        self.telemetry.milp_authoritative_factors_removed += sum(
            change[3] for change in changes
        )
        self._advance_shared_transitions()

    def _build_authoritative_transition(self, snapshot, candidate, *, direct=False):
        cluster = self._clusters_by_namespace[snapshot.namespace]
        target = self._candidate_layout(cluster, candidate)
        current = self.runtime.desired_store.get(snapshot.namespace, self.compatibility)
        if current is None:
            current_states = {}
            current_factors = {}
            current_endpoints = frozenset()
        else:
            current_states = dict(current.state_replicas)
            current_factors = dict(current.factor_replicas)
            current_endpoints = current.endpoint_states
        if self.config.milp_recovery_mode == "selected":
            resident = self._candidate_layout(
                cluster,
                ReplaySSMMILPClusterCandidate(
                    snapshot.namespace,
                    snapshot.current_state_prefixes,
                    snapshot.current_factor_edges,
                ),
            )
            current_states = dict(resident.state_replicas)
            current_factors = dict(resident.factor_replicas)
            current_endpoints = frozenset(current_endpoints & current_states.keys())
        prune_states = dict(current_states)
        if direct:
            prune_states = {
                node: tiers
                for node, tiers in prune_states.items()
                if node in target.state_replicas
            }
        else:
            prune_states.update(target.state_replicas)
        transition_states = (
            dict(target.state_replicas) if direct else dict(prune_states)
        )
        retained_factors = {
            edge: tiers
            for edge, tiers in current_factors.items()
            if edge in target.factor_replicas
        }
        prune = ReplaySSMDesiredLayout(
            epoch=0,
            namespace=target.namespace,
            compatibility=target.compatibility,
            block=target.block,
            state_replicas=prune_states,
            factor_replicas=retained_factors,
            endpoint_states=frozenset(
                node for node in current_endpoints if node in prune_states
            ),
            endpoint_factors=frozenset(
                edge for edge in target.endpoint_factors if edge in retained_factors
            ),
            factor_page_groups=_merge_factor_page_groups(
                retained_factors, target.factor_page_groups
            ),
        )
        transition = ReplaySSMDesiredLayout(
            epoch=0,
            namespace=target.namespace,
            compatibility=target.compatibility,
            block=target.block,
            state_replicas=transition_states,
            factor_replicas=target.factor_replicas,
            endpoint_states=prune.endpoint_states,
            endpoint_factors=target.endpoint_factors,
            factor_page_groups=target.factor_page_groups,
        )
        return target, current_states, current_factors, prune, transition

    def _authoritative_transition_fits(self, current_snapshots, candidates):
        return (
            self._authoritative_transition_mode(current_snapshots, candidates)
            is not None
        )

    def _authoritative_transition_mode(self, current_snapshots, candidates):
        shared_layout_fits = getattr(self.runtime, "shared_layout_fits", None)
        if shared_layout_fits is None:
            return "union"
        for mode, direct in (("union", False), ("direct", True)):
            prune_layouts = []
            transition_layouts = []
            state_lengths = []
            factor_pages = 0
            changed = False
            for snapshot in current_snapshots:
                candidate = candidates[snapshot.namespace]
                if (
                    candidate.state_prefixes == snapshot.current_state_prefixes
                    and candidate.factor_edges == snapshot.current_factor_edges
                ):
                    continue
                changed = True
                _target, _states, _factors, prune, transition = (
                    self._build_authoritative_transition(
                        snapshot, candidate, direct=direct
                    )
                )
                prune_layouts.append(prune)
                transition_layouts.append(transition)
                state_lengths.extend(
                    node.token_length for node in transition.state_replicas
                )
                factor_pages += len(physical_factor_page_groups(candidate.factor_edges))
            if not changed:
                return "union"
            if shared_layout_fits(prune_layouts) and shared_layout_fits(
                transition_layouts
            ):
                self.telemetry.milp_last_transition_state_lengths = tuple(
                    sorted(state_lengths)
                )
                self.telemetry.milp_last_transition_factor_pages = factor_pages
                return mode
        return None

    def _advance_shared_transitions(self) -> None:
        """Release obsolete States once the target's capture sources are READY.

        Keep this on the outstanding-diff path: ordinary requests do not scan
        the catalog or reconcile again after the transition has been finalized.
        """
        pending = getattr(self, "_shared_transition_namespaces", ())
        for namespace in sorted(pending):
            cluster = self._clusters_by_namespace.get(namespace)
            target = None if cluster is None else cluster.authoritative_layout
            if target is None:
                pending.discard(namespace)
                continue
            records = tuple(
                record
                for record in self.runtime.snapshot().records
                if record.compatibility == self.compatibility
                and record.handle.kind == ReplaySSMReplicaKind.STATE
                and record.handle.tier == ReplaySSMReplicaTier.HBM
                and record.logical_id.namespace == namespace
            )
            if not set(target.state_replicas) <= {
                record.logical_id for record in records
            }:
                continue
            obsolete = tuple(
                record
                for record in records
                if record.logical_id not in target.state_replicas
            )
            if any(
                self.runtime._catalog.reader_count(record.handle) for record in obsolete
            ):
                self.telemetry.shared_transition_waits += 1
                continue
            bindings = tuple(
                ReplaySSMPrefixStateBinding(record.logical_id, record.compatibility)
                for record in obsolete
            )
            retirement = self.runtime.retire_radix_state_bindings(bindings)
            if not retirement.complete:
                self.telemetry.shared_transition_waits += 1
                continue
            final = _with_epoch(target, self.runtime.allocate_plan_epoch())
            self.runtime.reconcile(final)
            cluster.target_layout = final
            cluster.pending_layout = final
            cluster.authoritative_layout = final
            pending.discard(namespace)
            self.telemetry.shared_transition_states_retired += len(obsolete)
            self.telemetry.layouts_published += 1

    def _candidate_layout(self, cluster, candidate):
        states = {
            self._logical_node(cluster.namespace, prefix): frozenset(
                {ReplaySSMReplicaTier.HBM}
            )
            for prefix in candidate.state_prefixes
        }
        factors = {}
        logical_edges = {}
        endpoint_factors = set()
        for parent, child in candidate.factor_edges:
            edge = ReplaySSMLogicalEdgeId(
                self._logical_node(cluster.namespace, parent),
                self._logical_node(cluster.namespace, child),
            )
            factors[edge] = frozenset({ReplaySSMReplicaTier.HBM})
            logical_edges[parent, child] = edge
            if edge.token_length < self.runtime.block.factor_block_size:
                endpoint_factors.add(edge)
        page_groups = tuple(
            tuple(logical_edges[edge] for edge in group)
            for group in physical_factor_page_groups(candidate.factor_edges)
        )
        return ReplaySSMDesiredLayout(
            epoch=0,
            namespace=cluster.namespace,
            compatibility=self.compatibility,
            block=self.runtime.block,
            state_replicas=states,
            factor_replicas=factors,
            endpoint_factors=frozenset(endpoint_factors),
            factor_page_groups=page_groups,
        )

    def _evaluate_milp_candidate(self, snapshot, candidate) -> float:
        options = self._prepared_options_for(snapshot, candidate)
        if options is not None:
            return sum(demand * options[target, suffix].expected_latency_ms
                for target, suffix, demand in _request_targets(snapshot))
        if self.config.milp_objective_mode in ("latency_v2", "latency_v3"):
            return evaluate_latency_candidate(
                snapshot,
                candidate,
                profile=self.config.milp_latency_profile,
                allow_factor_early_stop=self.config.milp_recovery_mode != "legacy",
                state_load_ms=self.config.state_hbm_ms,
                joint_recompute_ms_per_token=(
                    self.config.milp_joint_recompute_ms_per_token
                ),
                latency_v3_model=(
                    self.config.milp_latency_v3_model
                    if self.config.milp_objective_mode == "latency_v3"
                    else None
                ),
            )
        return evaluate_milp_candidate(
            snapshot,
            candidate,
            state_load_ms=self.config.state_hbm_ms,
            factor_replay_ms=self.config.factor_hbm_ms,
            recompute_ms=self.config.recompute_ms,
        )

    def observe_recovery_choice(self, *, binding, token_ids, suffix_tokens, execution):
        if self.config.milp_recovery_mode != "shadow":
            return
        self._choose_ready_recovery(
            binding, token_ids, suffix_tokens, execution, "shadow"
        )

    def select_recovery_choice(self, *, binding, token_ids, suffix_tokens, execution):
        if self.config.milp_recovery_mode != "selected":
            return None
        return self._choose_ready_recovery(
            binding, token_ids, suffix_tokens, execution, "selected"
        )

    def _choose_ready_recovery(
        self, binding, token_ids, suffix_tokens, execution, lane
    ):
        started = time.perf_counter()
        prefix = f"recovery_{lane}_"

        def increment(name, value=1):
            key = prefix + name
            setattr(self.telemetry, key, getattr(self.telemetry, key) + value)

        try:
            candidate = self.runtime.ready_latency_candidate(binding, token_ids)
            if candidate is None:
                increment("bound_skips")
                return
            option = select_latency_recovery(
                tuple(token_ids),
                suffix_tokens,
                candidate,
                profile=self.config.milp_latency_profile,
                state_load_ms=self.config.state_hbm_ms,
                joint_recompute_ms_per_token=(
                    self.config.milp_joint_recompute_ms_per_token
                ),
                latency_v3_model=self.config.milp_latency_v3_model,
                allow_factor_early_stop=True,
            )
            actual_source = execution.program.steps[0].end.token_length
            increment("queries")
            increment("changed_source", int(len(option.source_prefix) != actual_source))
            increment(
                "early_stops",
                int(len(option.restored_prefix) < binding.node.token_length),
            )
            setattr(
                self.telemetry, prefix + "last_source_tokens", len(option.source_prefix)
            )
            setattr(
                self.telemetry,
                prefix + "last_restored_tokens",
                len(option.restored_prefix),
            )
            setattr(
                self.telemetry, prefix + "last_predicted_ms", option.expected_latency_ms
            )
            return option
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            increment("total_cpu_ms", elapsed)
            setattr(
                self.telemetry,
                prefix + "max_cpu_ms",
                max(getattr(self.telemetry, prefix + "max_cpu_ms"), elapsed),
            )

    def _milp_cluster_snapshot(self, cluster):
        direct = (
            os.environ.get("SGLANG_REPLAYSSM_DIRECT_SNAPSHOT") == "1"
            and self.config.milp_recovery_mode == "selected"
            and self.runtime.block.factor_block_size == 16
            and bool(cluster.trajectories)
            and all(len(t.token_ids) % 16 == 0 for t in cluster.trajectories.values())
        )
        snapshot = self._build_milp_cluster_snapshot(cluster, include_paths=not direct)
        telemetry = getattr(self, "telemetry", None)
        if direct:
            if snapshot is not None and snapshot.paths:
                if telemetry is not None:
                    telemetry.milp_direct_snapshot_builds += 1
            else:
                if telemetry is not None:
                    telemetry.milp_direct_snapshot_fallbacks += 1
                snapshot = self._build_milp_cluster_snapshot(cluster, include_paths=True)
        return snapshot

    def _build_milp_cluster_snapshot(self, cluster, *, include_paths):
        paths, partial_targets, request_targets = self._milp_inputs(cluster, include_paths=include_paths)
        if (not paths and (include_paths or not request_targets)) or (
            not request_targets
            and not partial_targets
            and not any(any(path.demand_by_boundary) for path in paths)
        ):
            return None
        layout = self.runtime.desired_store.get(cluster.namespace, self.compatibility)
        states, factors = self._layout_prefixes(
            cluster, layout, resident_only=self.config.milp_recovery_mode == "selected"
        )
        snapshot = ReplaySSMMILPClusterSnapshot(
            namespace=cluster.namespace,
            paths=paths,
            current_state_prefixes=states,
            current_factor_edges=factors,
            partial_targets=partial_targets,
            request_targets=request_targets,
        )
        return compact_latency_cluster(snapshot) if self.config.milp_recovery_mode == "selected" else snapshot

    def _milp_inputs(self, cluster, *, include_paths=True):
        block_size = self.runtime.block.factor_block_size
        paths = []
        partial_targets = []
        request_targets = []
        for trajectory in cluster.trajectories.values():
            regular_length = len(trajectory.token_ids)
            blocks = tuple(
                trajectory.token_ids[index : index + block_size]
                for index in range(0, regular_length, block_size)
            ) if include_paths else ()
            demand = [0.0] * ((regular_length + block_size - 1) // block_size + 1)
            for length, value in trajectory.token_demand.items():
                if length % block_size == 0 and length <= regular_length:
                    demand[length // block_size] += value
                elif length % block_size and length <= len(trajectory.full_token_ids):
                    parent_length = length - length % block_size
                    partial_targets.append(
                        ReplaySSMMILPPartialTarget(
                            parent_prefix=trajectory.full_token_ids[:parent_length],
                            child_prefix=trajectory.full_token_ids[:length],
                            demand=value,
                        )
                    )
            if include_paths:
                paths.append(ReplaySSMClusterPath(blocks, tuple(demand)))
            elif any(value < 0 for value in demand):
                raise ValueError("cluster demand weights must be non-negative")
            for (prefix_length, total_length), value in sorted(
                trajectory.request_demand.items()
            ):
                if prefix_length <= len(trajectory.full_token_ids):
                    request_targets.append(
                        ReplaySSMMILPRequestTarget(
                            prefix=trajectory.full_token_ids[:prefix_length],
                            suffix_tokens=max(0, total_length - prefix_length),
                            demand=value,
                        )
                    )
        if self.config.milp_recovery_mode == "selected":
            merged = {}
            for target in request_targets:
                key = target.prefix, target.suffix_tokens
                merged[key] = merged.get(key, 0.0) + target.demand
            request_targets = [
                ReplaySSMMILPRequestTarget(prefix, suffix, demand)
                for (prefix, suffix), demand in sorted(merged.items())
            ]
        return tuple(paths), tuple(partial_targets), tuple(request_targets)

    def _layout_prefixes(self, cluster, layout, *, resident_only=False):
        token_cache = None
        if resident_only:
            snapshot = self.runtime.snapshot()
            if os.environ.get("SGLANG_REPLAYSSM_RESIDENT_TOKEN_CACHE") == "1":
                if getattr(self, "_resident_token_cache_compatibility", None) != self.compatibility:
                    self._resident_token_prefixes = {}
                    self._resident_token_cache_catalog = None
                    self._resident_token_cache_compatibility = self.compatibility
                    self._resident_prefix_cache = {}
                    self._resident_prefix_cache_catalog = None
                token_cache = getattr(self, "_resident_token_prefixes", {})
                if getattr(self, "_resident_token_cache_catalog", None) is not snapshot:
                    live = set()
                    for record in snapshot.records:
                        if record.handle.tier != ReplaySSMReplicaTier.HBM or record.compatibility != self.compatibility:
                            continue
                        if record.handle.kind == ReplaySSMReplicaKind.STATE:
                            live.add(record.logical_id)
                        else:
                            live.update((record.logical_id.parent, record.logical_id.child))
                    token_cache = {node: prefix for node, prefix in token_cache.items() if node in live}
                    self._resident_token_prefixes = token_cache
                    self._resident_token_cache_catalog = snapshot
            cache = getattr(self, "_resident_prefix_cache", None)
            if cache is None or getattr(self, "_resident_prefix_cache_catalog", None) is not snapshot:
                cache = self._resident_prefix_cache = {}
                self._resident_prefix_cache_catalog = snapshot
            cached = cache.get(cluster.namespace)
            if cached is not None and cached[0] is snapshot:
                return cached[1]
            # Desired/pending objects have not necessarily completed admission.
            states, factors = set(), set()
            for record in snapshot.records:
                if (
                    record.handle.tier != ReplaySSMReplicaTier.HBM
                    or record.compatibility != self.compatibility
                ):
                    continue
                logical = record.logical_id
                namespace = (
                    logical.namespace
                    if record.handle.kind == ReplaySSMReplicaKind.STATE
                    else logical.parent.namespace
                )
                if namespace != cluster.namespace:
                    continue
                (
                    states
                    if record.handle.kind == ReplaySSMReplicaKind.STATE
                    else factors
                ).add(logical)
        elif layout is None:
            return (), ()
        else:
            states, factors = layout.state_replicas, layout.factor_replicas
        state_nodes, factor_edges = states, factors
        wanted_nodes = set(state_nodes)
        for edge in factor_edges:
            wanted_nodes.add(edge.parent)
            wanted_nodes.add(edge.child)
        wanted = {
            (node.prefix_hash, node.token_length)
            for node in wanted_nodes
            if node.token_length > 0
        }
        prefixes = {("root", 0): ()}
        if token_cache is not None:
            prefixes.update({(node.prefix_hash, node.token_length): token_cache[node]
                for node in wanted_nodes if node in token_cache})
        missing = set(wanted) - prefixes.keys()
        wanted_lengths = sorted({length for _prefix_hash_value, length in missing})
        for trajectory in cluster.trajectories.values():
            for length in wanted_lengths:
                if length > len(trajectory.full_token_ids):
                    continue
                prefix = trajectory.full_token_ids[:length]
                key = (_prefix_hash(prefix), length)
                if key in missing:
                    prefixes[key] = prefix
                    missing.remove(key)
            if not missing:
                break
        if token_cache is not None:
            token_cache.update({node: prefixes[node.prefix_hash, node.token_length]
                for node in wanted_nodes if (node.prefix_hash, node.token_length) in prefixes})
        states = []
        for node in state_nodes:
            prefix = prefixes.get((node.prefix_hash, node.token_length))
            if prefix is not None:
                states.append(prefix)
        factors = []
        for edge in factor_edges:
            parent = prefixes.get((edge.parent.prefix_hash, edge.parent.token_length))
            child = prefixes.get((edge.child.prefix_hash, edge.child.token_length))
            if parent is not None and child is not None:
                factors.append((parent, child))
        result = (
            tuple(sorted(set(states), key=lambda prefix: (len(prefix), prefix))),
            tuple(
                sorted(
                    set(factors),
                    key=lambda edge: (
                        len(edge[0]),
                        edge[0],
                        len(edge[1]),
                        edge[1],
                    ),
                )
            ),
        )
        if resident_only and not missing:
            cache[cluster.namespace] = (snapshot, result)
        return result

    @staticmethod
    def _milp_topology_hash(clusters, *, demand_only=False) -> str:
        digest = hashlib.sha256()
        for cluster in sorted(clusters, key=lambda item: item.namespace):
            digest.update(cluster.namespace.encode("utf-8"))
            if demand_only and cluster.request_targets:
                # A fresh non-reused tail changes weights, not placement topology.
                prefixes = {target.prefix for target in cluster.request_targets}
                # Incumbent changes are repriced and capacity-checked at receipt.
                for prefix in sorted(prefixes):
                    digest.update(len(prefix).to_bytes(8, "little"))
                    digest.update(array("q", prefix).tobytes())
                continue
            for path in sorted(
                cluster.paths,
                key=lambda item: (len(item.token_blocks), item.token_blocks),
            ):
                digest.update(len(path.token_blocks).to_bytes(8, "little"))
                for block in path.token_blocks:
                    digest.update(array("q", block).tobytes())
            for partial in sorted(
                cluster.partial_targets,
                key=lambda item: (
                    len(item.parent_prefix),
                    item.parent_prefix,
                    len(item.child_prefix),
                    item.child_prefix,
                ),
            ):
                digest.update(array("q", partial.parent_prefix).tobytes())
                digest.update(array("q", partial.child_prefix).tobytes())
        return digest.hexdigest()

    def internal_state(self) -> dict:
        # Inspection is not guaranteed to execute on every TP rank.
        if self.tp_control is None:
            self.poll_async()
        self._refresh_telemetry()
        if os.environ.get("SGLANG_REPLAYSSM_MILP_AUDIT_DIR"):
            snapshot = self.runtime.snapshot()
            if getattr(self, "_audit_catalog_epoch", None) != snapshot.epoch:
                self._audit_catalog_epoch = snapshot.epoch
                self._write_milp_audit("catalog", snapshot.epoch, {
                    "ready": tuple((r.logical_id, r.handle.kind.value) for r in snapshot.records),
                    "desired": tuple((c.namespace,
                        tuple(layout.state_replicas), tuple(layout.factor_replicas), layout.factor_page_groups)
                        for c in self._clusters_by_namespace.values()
                        if (layout := self.runtime.desired_store.get(c.namespace, self.compatibility)) is not None),
                })
        return {
            **asdict(self.telemetry),
            "milp_async_prepare_enabled": getattr(self, "_async_prepare_enabled", False),
            "diagnostic_control_timings": {
                name: {"calls": row[0], "inclusive_ms": row[1], "max_ms": row[2]}
                for name, row in getattr(self, "_control_timings", {}).items()
            },
            "diagnostic_control_cpu_timings": {
                name: {"thread_cpu_inclusive_ms": row[0], "thread_cpu_exclusive_ms": row[1],
                       "wall_exclusive_ms": row[2]}
                for name, row in getattr(self, "_control_cpu_timings", {}).items()
            },
            "milp_objective_mode": self.config.milp_objective_mode,
            "milp_recovery_mode": self.config.milp_recovery_mode,
            "milp_cost_version": self._milp_cost_version,
            "milp_restrict_state_backfill": self.config.milp_recovery_mode
            == "selected",
            "strategy": (
                "planner_v3_cluster_manual"
                if self._manual_candidate is not None
                else (
                    "planner_v3_cluster_milp_authoritative"
                    if self._milp_authoritative
                    else (
                        "planner_v3_cluster_milp_advisory"
                        if self._milp_advisory
                        else (
                            "planner_v3_cluster_milp_shadow"
                            if self._milp_shadow
                            else "planner_v3_cluster"
                        )
                    )
                )
            ),
            "milp_worker": (
                None
                if self._milp_worker is None
                else self._milp_worker.internal_state()
            ),
            "bootstrap_greedy": self.bootstrap_greedy,
            "tp_control": (
                None if self.tp_control is None else {
                    "rank": self.compatibility.tp_rank,
                    "sequence": self.tp_control.sequence,
                    "agreements": self.tp_control.agreements,
                    "collective_ms": self.tp_control.collective_ms,
                    "hash_ms": self.tp_control.hash_ms,
                }
            ),
            "clusters": [
                {
                    "namespace": cluster.namespace,
                    "trajectories": len(cluster.trajectories),
                    "target_objects": len(self._layout_objects(cluster.target_layout)),
                    "pending_objects": len(
                        self._layout_objects(cluster.pending_layout)
                    ),
                }
                for cluster in sorted(
                    self._clusters.values(), key=lambda item: item.namespace
                )
            ],
        }

    def _refresh_telemetry(self) -> None:
        self.telemetry.tracked_clusters = len(self._clusters)
        self.telemetry.tracked_trajectories = sum(
            len(cluster.trajectories) for cluster in self._clusters.values()
        )
        self.telemetry.branch_nodes = sum(
            _branch_count(cluster, self.runtime.block.factor_block_size)
            for cluster in self._clusters.values()
        )
        snapshot = self.runtime.snapshot()
        desired = set()
        for cluster in self._clusters.values():
            desired.update(self._layout_objects(cluster.pending_layout))
        realized = {
            (record.handle.kind, record.logical_id, record.handle.tier)
            for record in snapshot.records
        }
        self.telemetry.pending_objects = len(desired - realized)

    def _retirable_endpoint_states(self, snapshot):
        bindings = tuple(
            ReplaySSMPrefixStateBinding(record.logical_id, record.compatibility)
            for record in snapshot.records
            if record.handle.kind == ReplaySSMReplicaKind.STATE
            and record.handle.tier == ReplaySSMReplicaTier.HBM
            and record.compatibility == self.compatibility
        )
        filter_retirable = getattr(
            self.runtime, "filter_planner_retirable_state_bindings", None
        )
        return (
            bindings if filter_retirable is None else tuple(filter_retirable(bindings))
        )

    @staticmethod
    def _logical_node(namespace, prefix):
        return ReplaySSMLogicalNodeId(namespace, _prefix_hash(prefix), len(prefix))

    @staticmethod
    def _logical_namespace(logical_id):
        return (
            logical_id.parent.namespace
            if isinstance(logical_id, ReplaySSMLogicalEdgeId)
            else logical_id.namespace
        )

    @staticmethod
    def _layout_objects(layout):
        if layout is None:
            return set()
        result = {
            (ReplaySSMReplicaKind.STATE, node, tier)
            for node, tiers in layout.state_replicas.items()
            for tier in tiers
        }
        result.update(
            (ReplaySSMReplicaKind.FACTOR, edge, tier)
            for edge, tiers in layout.factor_replicas.items()
            for tier in tiers
        )
        return result


def _with_epoch(layout, epoch):
    return ReplaySSMDesiredLayout(
        epoch=epoch,
        namespace=layout.namespace,
        compatibility=layout.compatibility,
        block=layout.block,
        state_replicas=layout.state_replicas,
        factor_replicas=layout.factor_replicas,
        endpoint_states=layout.endpoint_states,
        endpoint_factors=layout.endpoint_factors,
        factor_page_groups=layout.factor_page_groups,
    )


def _merge_factor_page_groups(factors, *sources):
    result = []
    seen = set()
    for source in sources:
        for group in source:
            members = tuple(group)
            if members in seen or not all(edge in factors for edge in members):
                continue
            seen.add(members)
            result.append(members)
    return tuple(result)


def _pack_trajectory_tokens(tokens):
    if not isinstance(tokens, tuple):
        return None
    try:
        return array("q", tokens).tobytes()
    except (OverflowError, TypeError):
        return None


def _packed_common_prefix_length(first, second):
    """Compare complete int64 tokens; byte-level partial matches never count."""
    limit = min(len(first), len(second)) // 8
    if first[:limit * 8] == second[:limit * 8]:
        return limit
    low, high = 0, limit
    while low + 1 < high:
        middle = (low + high) // 2
        if first[:middle * 8] == second[:middle * 8]:
            low = middle
        else:
            high = middle
    return low


def _common_prefix_length(first, second):
    shared = 0
    if isinstance(first, tuple) and isinstance(second, tuple):
        limit = min(len(first), len(second))
        if first[:limit] == second[:limit]:
            return limit
        while shared + 64 <= limit and first[shared:shared+64] == second[shared:shared+64]:
            shared += 64
    for left, right in zip(first[shared:], second[shared:]):
        if left != right:
            break
        shared += 1
    return shared


def _branch_count(cluster, block_size):
    root = {}
    branches = 0
    for trajectory in cluster.trajectories.values():
        parent = root
        for index in range(block_size, len(trajectory.token_ids) + 1, block_size):
            # Store one block per edge instead of hashing every growing prefix.
            block = trajectory.token_ids[index - block_size : index]
            child = parent.get(block)
            if child is None:
                if len(parent) == 1:
                    branches += 1
                child = {}
                parent[block] = child
            parent = child
    return branches
