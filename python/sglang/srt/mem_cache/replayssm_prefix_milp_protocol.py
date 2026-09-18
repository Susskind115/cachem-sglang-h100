"""Pure-data protocol for asynchronous ReplaySSM MILP planning."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise

from sglang.srt.mem_cache.replayssm_prefix_cluster_planner import (
    ReplaySSMClusterPath,
)


@dataclass(frozen=True)
class ReplaySSMMILPPartialTarget:
    parent_prefix: tuple[int, ...]
    child_prefix: tuple[int, ...]
    demand: float

    def __post_init__(self) -> None:
        length = len(self.child_prefix) - len(self.parent_prefix)
        if (
            length < 1
            or length >= 16
            or self.child_prefix[: len(self.parent_prefix)] != self.parent_prefix
        ):
            raise ValueError("MILP partial target must be one exact sub-block tail")
        if self.demand <= 0:
            raise ValueError("MILP partial target demand must be positive")


@dataclass(frozen=True)
class ReplaySSMMILPRequestTarget:
    """One observed reuse endpoint and the uncached suffix that followed it."""

    prefix: tuple[int, ...]
    suffix_tokens: int
    demand: float

    def __post_init__(self) -> None:
        if not self.prefix:
            raise ValueError("MILP request target prefix must be non-empty")
        if self.suffix_tokens < 0:
            raise ValueError("MILP request target suffix must be non-negative")
        if not math.isfinite(self.demand) or self.demand <= 0:
            raise ValueError("MILP request target demand must be finite and positive")


@dataclass(frozen=True)
class ReplaySSMLatencyProfilePoint:
    """Measured latency for one fused recovery and new-prefill shape."""

    recovery_tokens: int
    factor_tokens: int
    new_tokens: int
    state_loaded: bool
    latency_ms: float

    def __post_init__(self) -> None:
        if min(self.recovery_tokens, self.factor_tokens, self.new_tokens) < 0:
            raise ValueError("latency profile token counts must be non-negative")
        if self.factor_tokens > self.recovery_tokens:
            raise ValueError("Factor coverage cannot exceed recovery tokens")
        if not math.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency profile cost must be finite and non-negative")


@dataclass(frozen=True)
class ReplaySSMPairedRecomputeModel:
    """Controlled net-cost model for exact State versus State+recompute."""

    intercept_ms: float
    context_ms_per_1024: float
    recompute_ms_per_64: float
    active_ms_per_128: float
    forced_bucket_ms: float
    min_context_tokens: int = 256
    max_context_tokens: int = 1280
    max_recompute_tokens: int = 128
    max_new_tokens: int = 129

    def __post_init__(self) -> None:
        values = (
            self.intercept_ms,
            self.context_ms_per_1024,
            self.recompute_ms_per_64,
            self.active_ms_per_128,
            self.forced_bucket_ms,
        )
        if any(not math.isfinite(value) for value in values):
            raise ValueError("paired recompute model values must be finite")
        if min(self.min_context_tokens, self.max_context_tokens) <= 0:
            raise ValueError("paired recompute context bounds must be positive")
        if self.min_context_tokens > self.max_context_tokens:
            raise ValueError("paired recompute context bounds are inverted")
        if min(self.max_recompute_tokens, self.max_new_tokens) < 0:
            raise ValueError("paired recompute token bounds must be non-negative")


@dataclass(frozen=True)
class ReplaySSMPairedStateSourceModel:
    """Net cost of a shallow State source for a fixed long-suffix target."""

    intercept_ms: float
    recompute_ms_per_256: float
    suffix_ms_per_1024: float
    bucket_cross_ms: float
    min_source_tokens: int = 64
    max_source_tokens: int = 320
    min_recovery_tokens: int = 1
    max_recovery_tokens: int = 256
    min_new_tokens: int = 1053
    max_new_tokens: int = 2101
    min_target_tokens: int = 320
    max_target_tokens: int = 352

    def __post_init__(self) -> None:
        values = (
            self.intercept_ms,
            self.recompute_ms_per_256,
            self.suffix_ms_per_1024,
            self.bucket_cross_ms,
        )
        if any(not math.isfinite(value) for value in values):
            raise ValueError("paired State-source model values must be finite")
        bounds = (
            self.min_source_tokens,
            self.max_source_tokens,
            self.min_recovery_tokens,
            self.max_recovery_tokens,
            self.min_new_tokens,
            self.max_new_tokens,
            self.min_target_tokens,
            self.max_target_tokens,
        )
        if min(bounds) <= 0:
            raise ValueError("paired State-source bounds must be positive")
        if (
            self.min_source_tokens > self.max_source_tokens
            or self.min_recovery_tokens > self.max_recovery_tokens
            or self.min_new_tokens > self.max_new_tokens
            or self.min_target_tokens > self.max_target_tokens
        ):
            raise ValueError("paired State-source bounds are inverted")


@dataclass(frozen=True)
class ReplaySSMPartialStateSourceModel:
    """Runtime-aware net cost for a State source under a partial target."""

    recompute_ms_per_256: float
    bucket_cross_ms: float
    min_source_tokens: int = 64
    max_source_tokens: int = 320
    max_recovery_tokens: int = 256
    min_normal_tokens: int = 1083
    max_normal_tokens: int = 2132

    def __post_init__(self) -> None:
        values = (self.recompute_ms_per_256, self.bucket_cross_ms)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("partial State-source model values must be finite")
        bounds = (
            self.min_source_tokens,
            self.max_source_tokens,
            self.max_recovery_tokens,
            self.min_normal_tokens,
            self.max_normal_tokens,
        )
        if min(bounds) <= 0:
            raise ValueError("partial State-source bounds must be positive")
        if self.min_source_tokens > self.max_source_tokens:
            raise ValueError("partial State-source source bounds are inverted")
        if self.min_normal_tokens > self.max_normal_tokens:
            raise ValueError("partial State-source normal bounds are inverted")


@dataclass(frozen=True)
class ReplaySSMLatencyV3Model:
    """Compact State-backed latency model fitted across serving trace groups."""

    endpoint_state_ms: tuple[tuple[int, float], ...]
    state_bucket_coefficients: tuple[float, float, float, float, float]
    max_state_recovery_tokens: int
    p95_error_ms: float
    execution_buckets: tuple[int, ...] = ()
    execution_coefficients: tuple[float, ...] = ()
    execution_contract: tuple[tuple[str, str], ...] = ()
    execution_max_factor_tokens: int = 0
    state_admission_ms: float | None = None
    factor_admission_ms: float | None = None
    state_backfill_ms: float | None = None
    execution_recompute_ramp_tokens: int = 0
    active_token_domain: bool = False
    paired_p95_error_ms: float | None = None
    paired_recompute_model: ReplaySSMPairedRecomputeModel | None = None
    paired_state_source_model: ReplaySSMPairedStateSourceModel | None = None
    partial_state_source_model: ReplaySSMPartialStateSourceModel | None = None

    def __post_init__(self) -> None:
        suffixes = [suffix for suffix, _latency in self.endpoint_state_ms]
        if self.execution_recompute_ramp_tokens < 0:
            raise ValueError("recompute ramp length must be non-negative")
        if not suffixes or len(suffixes) != len(set(suffixes)):
            raise ValueError("latency_v3 endpoint State suffixes must be unique")
        if min(suffixes) < 0 or self.max_state_recovery_tokens < 16:
            raise ValueError("latency_v3 model token bounds are invalid")
        values = [
            *(latency for _suffix, latency in self.endpoint_state_ms),
            *self.state_bucket_coefficients,
            self.p95_error_ms,
        ]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("latency_v3 model values must be finite")
        if any(latency < 0 for _suffix, latency in self.endpoint_state_ms):
            raise ValueError("latency_v3 endpoint State costs must be non-negative")
        if self.p95_error_ms < 0:
            raise ValueError("latency_v3 P95 error must be non-negative")
        if self.paired_p95_error_ms is not None and (
            not math.isfinite(self.paired_p95_error_ms) or self.paired_p95_error_ms < 0
        ):
            raise ValueError("latency_v3 paired P95 error must be non-negative")
        # The paired model is optional because it is fitted on a bounded
        # Factor-free diagnostic grid and must not silently change old profiles.
        if self.paired_recompute_model is not None:
            model = self.paired_recompute_model
            if model.max_recompute_tokens > self.max_state_recovery_tokens:
                raise ValueError(
                    "paired recompute bounds exceed latency_v3 recovery bounds"
                )
        if self.paired_state_source_model is not None:
            state_model = self.paired_state_source_model
            # This optional correction intentionally covers shallow-source
            # recovery beyond the compact execution fit, where the base model
            # otherwise falls back to an uncalibrated profile surface.
        if self.partial_state_source_model is not None:
            # Like the paired State-source correction, this intentionally
            # covers runtime recovery beyond the compact execution fit.
            pass
        if any(
            value is not None and (not math.isfinite(value) or value < 0)
            for value in (
                self.state_admission_ms,
                self.factor_admission_ms,
                self.state_backfill_ms,
            )
        ):
            raise ValueError(
                "latency_v3 admission costs must be finite and non-negative"
            )
        if self.execution_buckets:
            if (
                tuple(sorted(set(self.execution_buckets))) != self.execution_buckets
                or min(self.execution_buckets) < 1
                or len(self.execution_coefficients)
                != 2 * len(self.execution_buckets) + 3
                or self.execution_max_factor_tokens < 0
                or not all(math.isfinite(c) for c in self.execution_coefficients)
            ):
                raise ValueError("latency_v3 execution bucket model is invalid")
        elif self.execution_coefficients or self.execution_contract:
            raise ValueError("latency_v3 execution model requires buckets")


@dataclass(frozen=True)
class ReplaySSMMILPClusterSnapshot:
    namespace: str
    paths: tuple[ReplaySSMClusterPath, ...]
    current_state_prefixes: tuple[tuple[int, ...], ...] = ()
    current_factor_edges: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()
    partial_targets: tuple[ReplaySSMMILPPartialTarget, ...] = ()
    request_targets: tuple[ReplaySSMMILPRequestTarget, ...] = ()


@dataclass(frozen=True)
class ReplaySSMMILPMemoryModel:
    """Shared large blocks plus globally packed typed slab slots."""

    state_large_bytes: int
    factor_large_bytes: int
    slab_groups: tuple[tuple[int, int, int, int], ...]
    outside_states: int = 0
    outside_factors: int = 0

    def __post_init__(self):
        if (
            min(
                self.state_large_bytes,
                self.factor_large_bytes,
                self.outside_states,
                self.outside_factors,
            )
            < 0
        ):
            raise ValueError("memory model counts must be non-negative")
        if any(
            min(s, f) < 0 or min(capacity, size) <= 0
            for s, f, capacity, size in self.slab_groups
        ):
            raise ValueError("invalid slab group")

    def with_outside(self, states, factors):
        return replace(self, outside_states=states, outside_factors=factors)

    def used_bytes(self, states, factors):
        states += self.outside_states
        factors += self.outside_factors
        return (
            states * self.state_large_bytes
            + factors * self.factor_large_bytes
            + sum(
                ((s * states + f * factors + capacity - 1) // capacity) * size
                for s, f, capacity, size in self.slab_groups
            )
        )


@dataclass(frozen=True)
class ReplaySSMMILPPlanningSnapshot:
    snapshot_epoch: int
    control_epoch: int
    topology_hash: str
    cost_version: int
    clusters: tuple[ReplaySSMMILPClusterSnapshot, ...]
    state_stride_blocks: int
    state_bytes: int
    factor_bytes: int
    hbm_budget_bytes: int
    state_budget_bytes: int
    factor_budget_bytes: int
    state_load_ms: float
    factor_replay_ms: float
    recompute_ms: float
    state_admission_ms: float = 0.0
    factor_admission_ms: float = 0.0
    time_limit_seconds: float = 3.5
    objective_mode: str = "cost_v1"
    latency_profile: tuple[ReplaySSMLatencyProfilePoint, ...] = ()
    latency_v3_model: ReplaySSMLatencyV3Model | None = None
    state_retirement_ms: float = 0.0
    factor_retirement_ms: float = 0.0
    joint_recompute_ms_per_token: float = 0.0
    allow_factor_early_stop: bool = False
    allow_state_backfill: bool = True
    memory_model: ReplaySSMMILPMemoryModel | None = None
    required_state_prefixes: tuple[tuple[int, ...], ...] = ()
    required_factor_edges: tuple[
        tuple[tuple[int, ...], tuple[int, ...]], ...
    ] = ()

    def __post_init__(self) -> None:
        if self.snapshot_epoch < 1 or self.control_epoch < 0:
            raise ValueError("MILP snapshot epochs are invalid")
        if not self.topology_hash or self.cost_version < 0:
            raise ValueError("MILP snapshot identity is incomplete")
        if self.state_stride_blocks < 1:
            raise ValueError("MILP State stride must be positive")
        if any(not prefix for prefix in self.required_state_prefixes):
            raise ValueError("required MILP State prefixes must be non-empty")
        if any(
            not parent
            or not child
            or len(child) <= len(parent)
            or child[: len(parent)] != parent
            for parent, child in self.required_factor_edges
        ):
            raise ValueError("required MILP Factor edges are invalid")
        if min(self.state_bytes, self.factor_bytes) < 1:
            raise ValueError("MILP object bytes must be positive")
        if (
            min(
                self.hbm_budget_bytes,
                self.state_budget_bytes,
                self.factor_budget_bytes,
            )
            < 0
        ):
            raise ValueError("MILP budgets must be non-negative")
        if (
            min(
                self.state_load_ms,
                self.factor_replay_ms,
                self.recompute_ms,
                self.state_admission_ms,
                self.factor_admission_ms,
                self.state_retirement_ms,
                self.factor_retirement_ms,
                self.joint_recompute_ms_per_token,
            )
            < 0
        ):
            raise ValueError("MILP costs must be non-negative")
        if self.time_limit_seconds <= 0:
            raise ValueError("MILP time limit must be positive")
        if self.objective_mode not in ("cost_v1", "latency_v2", "latency_v3"):
            raise ValueError(
                "MILP objective must be cost_v1, latency_v2, or latency_v3"
            )
        if (
            self.objective_mode in ("latency_v2", "latency_v3")
            and not self.latency_profile
        ):
            raise ValueError(
                f"{self.objective_mode} requires a non-empty latency profile"
            )
        if self.objective_mode == "latency_v3":
            if self.cost_version < 3:
                raise ValueError("latency_v3 requires cost_version >= 3")
            validate_latency_v3_profile(self.latency_profile)
            if self.latency_v3_model is None:
                raise ValueError("latency_v3 requires a compact State-backed model")


@dataclass(frozen=True)
class ReplaySSMMILPClusterCandidate:
    namespace: str
    state_prefixes: tuple[tuple[int, ...], ...]
    factor_edges: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]


@dataclass(frozen=True)
class ReplaySSMMILPPlanningResult:
    snapshot_epoch: int
    control_epoch: int
    topology_hash: str
    cost_version: int
    status: str
    success: bool
    priced_objective_ms: float
    expected_restore_ms: float
    admission_ms: float
    lower_bound_ms: float
    relative_gap: float
    solve_ms: float
    candidates: tuple[ReplaySSMMILPClusterCandidate, ...]
    state_count: int
    factor_count: int
    message: str


@dataclass(frozen=True)
class ReplaySSMMILPPreparationRequest:
    result: ReplaySSMMILPPlanningResult
    clusters: tuple[ReplaySSMMILPClusterSnapshot, ...]
    catalog_epoch: int
    profile: tuple[ReplaySSMLatencyProfilePoint, ...]
    latency_v3_model: ReplaySSMLatencyV3Model
    state_load_ms: float
    joint_recompute_ms_per_token: float
    request_id: int = 0

    @property
    def snapshot_epoch(self):
        return self.result.snapshot_epoch


@dataclass(frozen=True)
class ReplaySSMMILPPreparedResult:
    request: ReplaySSMMILPPreparationRequest
    candidates: tuple[ReplaySSMMILPClusterCandidate, ...]
    choices: tuple
    prepare_ms: float


@dataclass(frozen=True)
class ReplaySSMMILPPreparedMessage:
    request_id: int
    kept_factor_indices: tuple
    choices: tuple
    prepare_ms: float


def pack_prepared_result(prepared):
    originals = {c.namespace: c for c in prepared.request.result.candidates}
    kept = []
    for candidate in prepared.candidates:
        indices = {edge: index for index, edge in enumerate(originals[candidate.namespace].factor_edges)}
        kept.append((candidate.namespace, tuple(indices[edge] for edge in candidate.factor_edges)))
    choices = tuple((len(before.source_prefix), len(before.restored_prefix), before.expected_latency_ms,
                     len(after.source_prefix), len(after.restored_prefix), after.expected_latency_ms)
        for _namespace, _target, _suffix, before, after in prepared.choices)
    return ReplaySSMMILPPreparedMessage(prepared.request.request_id, tuple(kept), choices, prepared.prepare_ms)


def unpack_prepared_result(message, request):
    if message.request_id != request.request_id:
        raise ValueError("Preparation result identity changed")
    originals = {c.namespace: c for c in request.result.candidates}
    if len(message.kept_factor_indices) != len(originals) or {n for n, _ in message.kept_factor_indices} != set(originals):
        raise ValueError("Preparation result namespaces changed")
    candidates = []
    for namespace, indices in message.kept_factor_indices:
        original = originals[namespace]
        if tuple(sorted(set(indices))) != indices or any(i < 0 or i >= len(original.factor_edges) for i in indices):
            raise ValueError("Preparation contains invalid Factor indices")
        candidates.append(replace(original, factor_edges=tuple(original.factor_edges[i] for i in indices)))
    targets = tuple((c.namespace, target, suffix) for c in request.clusters
        for target, suffix, _ in _request_targets(c))
    choices = []
    for (namespace, target, suffix), values in zip(targets, message.choices, strict=True):
        before_source, before_stop, before_ms, after_source, after_stop, after_ms = values
        if not (0 <= before_source <= before_stop <= len(target) and 0 <= after_source <= after_stop <= len(target)):
            raise ValueError("Preparation contains invalid recovery lengths")
        choices.append((namespace, target, suffix,
            ReplaySSMLatencyRecoveryOption(target[:before_source], target[:before_stop], before_ms),
            ReplaySSMLatencyRecoveryOption(target[:after_source], target[:after_stop], after_ms)))
    return ReplaySSMMILPPreparedResult(request, tuple(candidates), tuple(choices), message.prepare_ms)


def preparation_geometry(clusters):
    """Demand weights may change; priced request shapes and residency may not."""
    return tuple(
        (cluster.namespace, cluster.current_state_prefixes, cluster.current_factor_edges,
         tuple(sorted({(target, suffix) for target, suffix, _ in _request_targets(cluster)})))
        for cluster in sorted(clusters, key=lambda cluster: cluster.namespace)
    )


def prepare_milp_candidate(request):
    """Prepare immutable recovery choices without accessing live runtime objects."""
    started = time.perf_counter()
    candidates = {candidate.namespace: candidate for candidate in request.result.candidates}
    if len(candidates) != len(request.result.candidates) or set(candidates) != {c.namespace for c in request.clusters}:
        raise ValueError("Preparation namespaces do not match")
    kwargs = dict(profile=request.profile, latency_v3_model=request.latency_v3_model,
        state_load_ms=request.state_load_ms,
        joint_recompute_ms_per_token=request.joint_recompute_ms_per_token,
        allow_factor_early_stop=True)
    cleaned, choices = [], []
    for cluster in request.clusters:
        candidate = prune_unused_latency_factor_views(cluster, candidates[cluster.namespace], **kwargs)
        incumbent = ReplaySSMMILPClusterCandidate(cluster.namespace,
            cluster.current_state_prefixes, cluster.current_factor_edges)
        cleaned.append(candidate)
        for target, suffix, _demand in _request_targets(cluster):
            choices.append((cluster.namespace, target, suffix,
                select_latency_recovery(target, suffix, incumbent, **kwargs),
                select_latency_recovery(target, suffix, candidate, **kwargs)))
    return ReplaySSMMILPPreparedResult(request, tuple(cleaned), tuple(choices),
        (time.perf_counter() - started) * 1000)


def _nested_prefix(left, right) -> bool:
    return left[: len(right)] == right or right[: len(left)] == left


def compact_latency_cluster(cluster):
    """Retain demand and resident witnesses without unpriced suffix branches."""
    if not cluster.request_targets or any(
        len(block) != 16 for path in cluster.paths for block in path.token_blocks
    ):
        return cluster
    wanted = {target.prefix for target in cluster.request_targets}
    wanted.update(cluster.current_state_prefixes)
    wanted.update(prefix for edge in cluster.current_factor_edges for prefix in edge)
    wanted.update(target.parent_prefix for target in cluster.partial_targets)
    prefixes = sorted({prefix[: len(prefix) // 16 * 16] for prefix in wanted})
    leaves = [
        prefix for index, prefix in enumerate(prefixes)
        if index + 1 == len(prefixes) or prefixes[index + 1][: len(prefix)] != prefix
    ]
    paths = tuple(
        ReplaySSMClusterPath(
            tuple(prefix[index:index + 16] for index in range(0, len(prefix), 16)),
            (0.0,) * (len(prefix) // 16 + 1),
        )
        for prefix in leaves if prefix
    )
    if not paths:
        return cluster
    partials = {}
    for target in cluster.partial_targets:
        key = target.parent_prefix, target.child_prefix
        previous = partials.get(key)
        partials[key] = target if previous is None else replace(
            previous, demand=previous.demand + target.demand
        )
    return replace(
        cluster, paths=paths,
        partial_targets=tuple(partials[key] for key in sorted(partials)),
    )


def latency_planning_structure(clusters, catalog_epoch, cost_version):
    """Weights refresh periodically; new recovery geometry or residency refreshes now."""
    return (
        catalog_epoch, cost_version,
        tuple(
            (
                cluster.namespace,
                tuple(sorted({(t.prefix, t.suffix_tokens) for t in cluster.request_targets})),
                cluster.current_state_prefixes, cluster.current_factor_edges,
            )
            for cluster in sorted(clusters, key=lambda cluster: cluster.namespace)
        ),
    )


def physical_factor_page_groups(factor_edges):
    """Group exact Factor views backed by the same canonical physical page.

    Two sub-block endpoints can share a page only when their prefixes are
    nested. Sibling branches after the parent may start with the same token but
    require different canonical payloads and therefore remain distinct pages.
    """
    factor_edges = tuple(factor_edges)
    by_parent = {}
    for edge in factor_edges:
        parent, child = edge
        if child[: len(parent)] != parent:
            raise ValueError("Factor child does not extend its parent")
        by_parent.setdefault(parent, []).append(edge)

    groups = []
    for parent in sorted(by_parent, key=lambda value: (len(value), value)):
        pending = sorted(
            by_parent[parent],
            key=lambda edge: (len(edge[1]), edge[1]),
        )
        while pending:
            edge = pending.pop()
            members = [edge]
            changed = True
            while changed:
                changed = False
                remaining = []
                for other in pending:
                    # A short common view must not bridge divergent backing pages.
                    if _nested_prefix(other[1], edge[1]):
                        members.append(other)
                        changed = True
                    else:
                        remaining.append(other)
                pending = remaining
            groups.append(
                tuple(sorted(members, key=lambda edge: (len(edge[1]), edge[1])))
            )
    return tuple(groups)


def physical_factor_page_churn(current_edges, candidate_edges):
    """Price canonical backing pages, including views already in the catalog."""
    current_pages = [group[-1] for group in physical_factor_page_groups(set(current_edges))]
    candidate_pages = [group[-1] for group in physical_factor_page_groups(set(candidate_edges))]
    remaining = list(current_pages)
    reused = 0
    for parent, child in candidate_pages:
        match = next((old for old in remaining
                      if old[0] == parent and _nested_prefix(child, old[1])), None)
        if match is not None:
            remaining.remove(match)
            reused += 1
    return len(candidate_pages) - reused, len(current_pages) - reused


@dataclass(frozen=True)
class ReplaySSMMILPWorkerConfig:
    thread_count: int = 8
    shutdown_timeout_seconds: float = 1.0
    restart_limit: int = 1

    def __post_init__(self) -> None:
        if self.thread_count < 1:
            raise ValueError("MILP worker thread count must be positive")
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError("MILP worker shutdown timeout must be positive")
        if self.restart_limit < 0:
            raise ValueError("MILP worker restart limit must be non-negative")


def validate_latency_v3_profile(
    points: tuple[ReplaySSMLatencyProfilePoint, ...],
) -> None:
    """Reject profiles that cannot identify the latency-v3 execution classes."""
    suffixes = {point.new_tokens for point in points}
    if not {1, 8} <= suffixes:
        raise ValueError("latency_v3 profile requires new-token points at 1 and 8")
    if not any(not point.state_loaded for point in points):
        raise ValueError("latency_v3 profile requires root recovery points")
    if not any(point.state_loaded and point.recovery_tokens == 0 for point in points):
        raise ValueError("latency_v3 profile requires endpoint State points")
    if not any(0 < point.factor_tokens < point.recovery_tokens for point in points):
        raise ValueError("latency_v3 profile requires intermediate Factor coverage")


def evaluate_milp_candidate(
    cluster: ReplaySSMMILPClusterSnapshot,
    candidate: ReplaySSMMILPClusterCandidate,
    *,
    state_load_ms: float,
    factor_replay_ms: float,
    recompute_ms: float,
    factor_block_tokens: int = 16,
) -> float:
    if candidate.namespace != cluster.namespace:
        raise ValueError("MILP candidate belongs to another cluster")
    if min(state_load_ms, factor_replay_ms, recompute_ms) < 0:
        raise ValueError("MILP evaluation costs must be non-negative")
    targets: dict[tuple[int, ...], float] = {}
    for path in cluster.paths:
        prefix = ()
        for boundary, block in enumerate(path.token_blocks, start=1):
            prefix += block
            demand = path.demand_by_boundary[boundary]
            if demand:
                targets[prefix] = targets.get(prefix, 0.0) + demand
    for partial in cluster.partial_targets:
        targets[partial.child_prefix] = (
            targets.get(partial.child_prefix, 0.0) + partial.demand
        )
    total = 0.0
    factors = tuple(candidate.factor_edges)
    for target, demand in targets.items():
        sources = [()] + [
            state
            for state in candidate.state_prefixes
            if len(state) <= len(target) and target[: len(state)] == state
        ]
        best = float("inf")
        for source in sources:
            boundaries = {len(source), len(target)}
            usable_factors = []
            for parent, child in factors:
                if (
                    len(source) <= len(parent) < len(child) <= len(target)
                    and target[: len(parent)] == parent
                    and target[: len(child)] == child
                ):
                    boundaries.update((len(parent), len(child)))
                    usable_factors.append((len(parent), len(child)))
            ordered = sorted(boundaries)
            costs = {length: float("inf") for length in ordered}
            costs[len(source)] = 0.0 if not source else state_load_ms
            factors_by_parent = {}
            for parent, child in usable_factors:
                factors_by_parent.setdefault(parent, []).append(child)
            for index, length in enumerate(ordered[:-1]):
                current = costs[length]
                if current == float("inf"):
                    continue
                next_length = ordered[index + 1]
                costs[next_length] = min(
                    costs[next_length],
                    current
                    + (next_length - length) / factor_block_tokens * recompute_ms,
                )
                for child in factors_by_parent.get(length, ()):
                    costs[child] = min(
                        costs[child],
                        current
                        + (child - length) / factor_block_tokens * factor_replay_ms,
                    )
            best = min(best, costs[len(target)])
        total += demand * best
    return total


@lru_cache(maxsize=16)
def _latency_profile_axes(points):
    """Reuse immutable measured axes without caching workload-specific choices."""
    grouped = {}
    for point in points:
        recoveries = grouped.setdefault(point.new_tokens, {})
        recoveries.setdefault(point.recovery_tokens, []).append(
            (point.factor_tokens / max(point.recovery_tokens, 1), point.latency_ms)
        )
    return tuple(
        (suffix, tuple(
            (recovery, tuple(sorted(values)))
            for recovery, values in sorted(recoveries.items())
        ))
        for suffix, recoveries in sorted(grouped.items())
    )


def estimate_profile_latency(
    points: tuple[ReplaySSMLatencyProfilePoint, ...],
    *,
    recovery_tokens: int,
    factor_tokens: int,
    new_tokens: int,
    state_loaded: bool,
    allow_state_recovery_interpolation: bool = False,
) -> float:
    """Interpolate a measured latency surface with bounded edge extrapolation."""
    if not points:
        raise ValueError("latency profile is empty")
    if min(recovery_tokens, factor_tokens, new_tokens) < 0:
        raise ValueError("latency query token counts must be non-negative")
    factor_tokens = min(factor_tokens, recovery_tokens)
    selected = tuple(point for point in points if point.state_loaded == state_loaded)
    if state_loaded and recovery_tokens > 0 and not allow_state_recovery_interpolation:
        measured_recoveries = {point.recovery_tokens for point in selected}
        if recovery_tokens not in measured_recoveries:
            no_state = tuple(point for point in points if not point.state_loaded)
            if no_state:
                selected = no_state
    if not selected:
        selected = points

    fraction = factor_tokens / max(recovery_tokens, 1)
    return _linear_interpolate(
        [
            (suffix, _linear_interpolate(
                [(recovery, _linear_interpolate(values, fraction))
                 for recovery, values in recoveries],
                recovery_tokens,
            ))
            for suffix, recoveries in _latency_profile_axes(tuple(selected))
        ],
        new_tokens,
    )


def latency_v3_execution_features(
    buckets, *, recovery_tokens, factor_tokens, new_tokens, recompute_ramp_tokens=0
):
    """Price the actual normal-prefill body and graph-outside recovery work."""
    active = recovery_tokens - factor_tokens + new_tokens
    bucket = next((value for value in buckets if active <= value), None)
    if bucket is None:
        return None
    return (
        tuple(float(value == bucket) for value in buckets)
        + tuple(
            (bucket - active) / bucket if value == bucket else 0.0 for value in buckets
        )
        + (
            float(factor_tokens > 0),
            float(math.ceil(factor_tokens / 16)),
            (
                min(
                    max(0, recovery_tokens - factor_tokens) / recompute_ramp_tokens, 1.0
                )
                if recompute_ramp_tokens
                else float(recovery_tokens > factor_tokens)
            ),
        )
    )


def _estimate_latency_v3_base(
    points: tuple[ReplaySSMLatencyProfilePoint, ...],
    model: ReplaySSMLatencyV3Model,
    *,
    recovery_tokens: int,
    factor_tokens: int,
    new_tokens: int,
    state_loaded: bool,
) -> float:
    """Estimate one v3 shape without expanding the fitted bucket model."""
    factor_tokens = min(factor_tokens, recovery_tokens)
    if (
        model.execution_buckets
        and factor_tokens <= model.execution_max_factor_tokens
        and (
            state_loaded
            and recovery_tokens <= model.max_state_recovery_tokens
            if not model.active_token_domain
            else model.active_token_domain
            and recovery_tokens - factor_tokens + new_tokens
            <= max(model.execution_buckets)
        )
    ):
        features = latency_v3_execution_features(
            model.execution_buckets,
            recovery_tokens=recovery_tokens,
            factor_tokens=factor_tokens,
            new_tokens=new_tokens,
            recompute_ramp_tokens=model.execution_recompute_ramp_tokens,
        )
        if features is not None:
            return max(
                0.0,
                sum(
                    c * x
                    for c, x in zip(model.execution_coefficients, features, strict=True)
                ),
            )
    if state_loaded and model.execution_buckets:
        # The old State bucket fit must not underprice an eager fallback.
        return estimate_profile_latency(
            points,
            recovery_tokens=recovery_tokens,
            factor_tokens=factor_tokens,
            new_tokens=new_tokens,
            state_loaded=False,
        )
    if state_loaded and recovery_tokens <= model.max_state_recovery_tokens:
        endpoint = _linear_interpolate(model.endpoint_state_ms, new_tokens)
        if recovery_tokens == 0:
            return endpoint
        active_tokens = recovery_tokens - factor_tokens + new_tokens
        features = (
            1.0,
            float(factor_tokens > 0),
            float(active_tokens <= 64),
            float(64 < active_tokens <= 128),
            active_tokens / 64.0,
        )
        overhead = max(
            0.0,
            sum(
                coefficient * feature
                for coefficient, feature in zip(
                    model.state_bucket_coefficients, features, strict=True
                )
            ),
        )
        return endpoint + overhead
    return estimate_profile_latency(
        points,
        recovery_tokens=recovery_tokens,
        factor_tokens=factor_tokens,
        new_tokens=new_tokens,
        state_loaded=False,
    )


def estimate_latency_v3(
    points: tuple[ReplaySSMLatencyProfilePoint, ...],
    model: ReplaySSMLatencyV3Model,
    *,
    recovery_tokens: int,
    factor_tokens: int,
    new_tokens: int,
    state_loaded: bool,
    source_context_tokens: int | None = None,
) -> float:
    """Estimate one v3 shape, optionally applying a gated paired correction."""
    base = _estimate_latency_v3_base(
        points,
        model,
        recovery_tokens=recovery_tokens,
        factor_tokens=factor_tokens,
        new_tokens=new_tokens,
        state_loaded=state_loaded,
    )
    paired = model.paired_recompute_model
    if (
        paired is None
        or not state_loaded
        or factor_tokens != 0
        or recovery_tokens <= 0
        or source_context_tokens is None
        or not paired.min_context_tokens
        <= source_context_tokens
        <= paired.max_context_tokens
        or recovery_tokens > paired.max_recompute_tokens
        or new_tokens > paired.max_new_tokens
    ):
        pass
    else:
        exact = _estimate_latency_v3_base(
            points,
            model,
            recovery_tokens=0,
            factor_tokens=0,
            new_tokens=new_tokens,
            state_loaded=state_loaded,
        )
        corrected_net = (
            paired.intercept_ms
            + paired.context_ms_per_1024 * source_context_tokens / 1024.0
            + paired.recompute_ms_per_64 * recovery_tokens / 64.0
            + paired.active_ms_per_128
            * (recovery_tokens + new_tokens)
            / 128.0
        )
        return max(0.0, exact + corrected_net)

    exact = _estimate_latency_v3_base(
        points,
        model,
        recovery_tokens=0,
        factor_tokens=0,
        new_tokens=new_tokens,
        state_loaded=state_loaded,
    )
    partial = model.partial_state_source_model
    if (
        partial is not None
        and model.execution_buckets
        and state_loaded
        and factor_tokens == 0
        and source_context_tokens is not None
        and partial.min_source_tokens
        <= source_context_tokens
        <= partial.max_source_tokens
        and recovery_tokens <= partial.max_recovery_tokens
        and partial.min_normal_tokens <= new_tokens <= partial.max_normal_tokens
    ):
        def bucket_for(tokens):
            return next(
                value for value in model.execution_buckets if tokens <= value
            )

        bucket_cross = model.execution_buckets.index(
            bucket_for(recovery_tokens + new_tokens)
        ) - model.execution_buckets.index(bucket_for(new_tokens))
        corrected_net = (
            partial.recompute_ms_per_256 * recovery_tokens / 256.0
            + partial.bucket_cross_ms * bucket_cross
        )
        return max(0.0, exact + corrected_net)

    state_source = model.paired_state_source_model
    target_tokens = (
        None
        if source_context_tokens is None
        else source_context_tokens + recovery_tokens
    )
    if (
        state_source is None
        or not model.execution_buckets
        or not state_loaded
        or factor_tokens != 0
        or recovery_tokens <= 0
        or source_context_tokens is None
        or target_tokens is None
        or not state_source.min_source_tokens
        <= source_context_tokens
        <= state_source.max_source_tokens
        or not state_source.min_recovery_tokens
        <= recovery_tokens
        <= state_source.max_recovery_tokens
        or not state_source.min_new_tokens
        <= new_tokens
        <= state_source.max_new_tokens
        or not state_source.min_target_tokens
        <= target_tokens
        <= state_source.max_target_tokens
    ):
        return base

    def bucket_for(tokens):
        return next(
            value for value in model.execution_buckets if tokens <= value
        )

    bucket_cross = model.execution_buckets.index(
        bucket_for(recovery_tokens + new_tokens)
    ) - model.execution_buckets.index(bucket_for(new_tokens))
    corrected_net = (
        state_source.intercept_ms
        + state_source.recompute_ms_per_256 * recovery_tokens / 256.0
        + state_source.suffix_ms_per_1024 * new_tokens / 1024.0
        + state_source.bucket_cross_ms * bucket_cross
    )
    return max(0.0, exact + corrected_net)


@dataclass(frozen=True)
class ReplaySSMLatencyRecoveryOption:
    source_prefix: tuple[int, ...]
    restored_prefix: tuple[int, ...]
    expected_latency_ms: float

    @property
    def factor_tokens(self) -> int:
        return len(self.restored_prefix) - len(self.source_prefix)


def select_latency_recovery(
    target: tuple[int, ...],
    suffix_tokens: int,
    candidate: ReplaySSMMILPClusterCandidate,
    *,
    profile: tuple[ReplaySSMLatencyProfilePoint, ...],
    state_load_ms: float,
    joint_recompute_ms_per_token: float = 0.0,
    allow_state_recovery_interpolation: bool = False,
    latency_v3_model: ReplaySSMLatencyV3Model | None = None,
    allow_factor_early_stop: bool = False,
) -> ReplaySSMLatencyRecoveryOption:
    """Choose a State and contiguous Factor stop for one observed request."""
    if suffix_tokens < 0:
        raise ValueError("recovery suffix must be non-negative")
    factors = tuple(candidate.factor_edges)
    sources = [()] + [
        state
        for state in candidate.state_prefixes
        if len(state) <= len(target) and target[: len(state)] == state
    ]
    matching_edges = sorted(
        (
            (parent, child)
            for parent, child in factors
            if len(parent) < len(child) <= len(target)
            and target[: len(parent)] == parent
            and target[: len(child)] == child
        ),
        key=lambda edge: len(edge[1]),
    )
    options = []
    for source in sources:
        reachable = {source}
        for parent, child in matching_edges:
            if len(source) <= len(parent) and parent in reachable:
                reachable.add(child)
        stops = sorted(reachable, key=len)
        if not allow_factor_early_stop:
            stops = stops[-1:]
        recovery_tokens = len(target) - len(source)
        for cursor in stops:
            factor_tokens = len(cursor) - len(source)
            pricing_recovery = recovery_tokens
            pricing_new_tokens = suffix_tokens
            if (
                latency_v3_model is not None
                and latency_v3_model.partial_state_source_model is not None
                and source
                and factor_tokens == 0
            ):
                physical_target = max(
                    (
                        state
                        for state in sources
                        if target[: len(state)] == state
                    ),
                    key=len,
                    default=source,
                )
                pricing_recovery = len(physical_target) - len(source)
                pricing_new_tokens = (
                    len(target) - len(physical_target) + suffix_tokens
                )
            if latency_v3_model is None:
                latency = estimate_profile_latency(
                    profile,
                    recovery_tokens=pricing_recovery,
                    factor_tokens=factor_tokens,
                    new_tokens=pricing_new_tokens,
                    state_loaded=bool(source),
                    allow_state_recovery_interpolation=(
                        allow_state_recovery_interpolation
                    ),
                )
            else:
                latency = estimate_latency_v3(
                    profile,
                    latency_v3_model,
                    recovery_tokens=pricing_recovery,
                    factor_tokens=factor_tokens,
                    new_tokens=pricing_new_tokens,
                    state_loaded=bool(source),
                    source_context_tokens=len(source),
                )
            if source:
                latency += state_load_ms
            latency += (recovery_tokens - factor_tokens) * joint_recompute_ms_per_token
            options.append(ReplaySSMLatencyRecoveryOption(source, cursor, latency))
    return min(
        options,
        key=lambda option: (
            option.expected_latency_ms,
            option.factor_tokens,
            -len(option.source_prefix),
        ),
    )


def prune_unused_latency_factor_views(cluster, candidate, **kwargs):
    """Materialize consumed views, not every possible endpoint of a selected page."""
    if not candidate.factor_edges or set(candidate.factor_edges) <= set(cluster.current_factor_edges):
        return candidate
    by_child = {child: (parent, child) for parent, child in candidate.factor_edges}
    used = set(cluster.current_factor_edges).intersection(candidate.factor_edges)
    for target, suffix, _demand in _request_targets(cluster):
        option = select_latency_recovery(target, suffix, candidate, **kwargs)
        cursor = option.restored_prefix
        while cursor != option.source_prefix:
            edge = by_child.get(cursor)
            if edge is None or len(edge[0]) < len(option.source_prefix):
                raise ValueError("Selected Factor path is not contained in candidate")
            used.add(edge)
            cursor = edge[0]
    factors = tuple(edge for edge in candidate.factor_edges if edge in used)
    return candidate if factors == candidate.factor_edges else replace(candidate, factor_edges=factors)


def evaluate_latency_candidate(
    cluster: ReplaySSMMILPClusterSnapshot,
    candidate: ReplaySSMMILPClusterCandidate,
    *,
    profile: tuple[ReplaySSMLatencyProfilePoint, ...],
    state_load_ms: float,
    joint_recompute_ms_per_token: float = 0.0,
    allow_state_recovery_interpolation: bool = False,
    latency_v3_model: ReplaySSMLatencyV3Model | None = None,
    allow_factor_early_stop: bool = False,
) -> float:
    """Reprice placement with the same request choices exposed to execution."""
    if candidate.namespace != cluster.namespace:
        raise ValueError("MILP candidate belongs to another cluster")
    return sum(
        demand
        * select_latency_recovery(
            target,
            suffix_tokens,
            candidate,
            profile=profile,
            state_load_ms=state_load_ms,
            joint_recompute_ms_per_token=joint_recompute_ms_per_token,
            allow_state_recovery_interpolation=allow_state_recovery_interpolation,
            latency_v3_model=latency_v3_model,
            allow_factor_early_stop=allow_factor_early_stop,
        ).expected_latency_ms
        for target, suffix_tokens, demand in _request_targets(cluster)
    )


def latency_candidate_samples(cluster, candidate, **kwargs):
    """Return predicted request latencies with their forecast probability mass."""
    if candidate.namespace != cluster.namespace:
        raise ValueError("MILP candidate belongs to another cluster")
    return tuple(
        (
            select_latency_recovery(
                target, suffix, candidate, **kwargs
            ).expected_latency_ms,
            demand,
        )
        for target, suffix, demand in _request_targets(cluster)
    )


def weighted_latency_quantile(samples, quantile=0.95):
    if not 0 < quantile <= 1:
        raise ValueError("latency quantile must be in (0, 1]")
    samples = tuple(samples)
    if any(
        not math.isfinite(latency) or not math.isfinite(mass) or mass < 0
        for latency, mass in samples
    ):
        raise ValueError("latency samples must be finite with nonnegative mass")
    total = sum(mass for _, mass in samples)
    if total <= 0:
        return 0.0
    cumulative = 0.0
    for latency, mass in sorted(samples):
        cumulative += mass
        if cumulative >= quantile * total:
            return latency
    return max(latency for latency, _ in samples)


def state_needs_backfill(
    prefix,
    current_states,
    current_factors,
    state_stride_tokens=64,
    *,
    request_targets=(),
):
    """Detect States that cannot be captured by the ordinary forward-only path."""
    if prefix in current_states:
        return False
    endpoints = (*current_states, *(child for _, child in current_factors))
    # A retained descendant only skips this checkpoint on its own branch.
    # An observed cold sibling can cross it during an ordinary forward.
    for target in request_targets:
        if (
            target.demand <= 0
            or target.prefix[: len(prefix)] != prefix
            or len(target.prefix) + target.suffix_tokens <= len(prefix)
        ):
            continue
        sources = [
            endpoint
            for endpoint in endpoints
            if target.prefix[: len(endpoint)] == endpoint
            or endpoint[: len(target.prefix)] == target.prefix
        ]
        source = max(sources, key=len, default=())
        if len(source) < len(prefix) and (
            not len(source) % state_stride_tokens
            or any(
                len(state) < len(prefix)
                and not len(state) % state_stride_tokens
                and prefix[: len(state)] == state
                for state in current_states
            )
        ):
            return False
    if any(
        len(endpoint) >= len(prefix) and endpoint[: len(prefix)] == prefix
        for endpoint in endpoints
    ):
        return True
    ancestors = [
        endpoint for endpoint in endpoints if prefix[: len(endpoint)] == endpoint
    ]
    source = max(ancestors, key=len, default=())
    if not len(source) % state_stride_tokens:
        return False
    # A future checkpoint can be captured by replaying the upcoming prefill
    # from a READY aligned State. Covered historical checkpoints stay rejected
    # by the descendant check above.
    return not any(
        not len(state) % state_stride_tokens and prefix[: len(state)] == state
        for state in current_states
    )


def normalize_milp_forecast(clusters, horizon_hits):
    """Normalize historical weights to one shared future-request horizon."""
    if not math.isfinite(horizon_hits) or horizon_hits <= 0:
        raise ValueError("MILP forecast horizon must be positive")
    clusters = tuple(clusters)
    mass = sum(
        demand for cluster in clusters for _, _, demand in _request_targets(cluster)
    )
    if mass <= 0:
        return clusters
    scale = horizon_hits / mass
    return tuple(
        replace(
            cluster,
            paths=tuple(
                replace(
                    path,
                    demand_by_boundary=tuple(
                        value * scale for value in path.demand_by_boundary
                    ),
                )
                for path in cluster.paths
            ),
            partial_targets=tuple(
                replace(target, demand=target.demand * scale)
                for target in cluster.partial_targets
            ),
            request_targets=tuple(
                replace(target, demand=target.demand * scale)
                for target in cluster.request_targets
            ),
        )
        for cluster in clusters
    )


def _request_targets(cluster: ReplaySSMMILPClusterSnapshot):
    if cluster.request_targets:
        return tuple(
            (target.prefix, target.suffix_tokens, target.demand)
            for target in cluster.request_targets
        )
    targets: dict[tuple[int, ...], float] = {}
    for path in cluster.paths:
        prefix = ()
        for boundary, block in enumerate(path.token_blocks, start=1):
            prefix += block
            demand = path.demand_by_boundary[boundary]
            if demand:
                targets[prefix] = targets.get(prefix, 0.0) + demand
    for partial in cluster.partial_targets:
        targets[partial.child_prefix] = (
            targets.get(partial.child_prefix, 0.0) + partial.demand
        )
    return tuple((target, 0, demand) for target, demand in targets.items())


def _linear_interpolate(points, query: float) -> float:
    ordered = sorted(points)
    if not ordered:
        raise ValueError("latency profile axis is empty")
    if query <= ordered[0][0]:
        return float(ordered[0][1])
    if query >= ordered[-1][0]:
        return float(ordered[-1][1])
    for (left_x, left_y), (right_x, right_y) in pairwise(ordered):
        if left_x <= query <= right_x:
            if right_x == left_x:
                return float(right_y)
            weight = (query - left_x) / (right_x - left_x)
            return float(left_y + weight * (right_y - left_y))
    raise AssertionError("interpolation bounds were not exhaustive")
