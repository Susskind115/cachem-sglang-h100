"""Pure-data protocol for asynchronous ReplaySSM MILP planning."""

from __future__ import annotations

from dataclasses import dataclass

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
class ReplaySSMMILPClusterSnapshot:
    namespace: str
    paths: tuple[ReplaySSMClusterPath, ...]
    current_state_prefixes: tuple[tuple[int, ...], ...] = ()
    current_factor_edges: tuple[
        tuple[tuple[int, ...], tuple[int, ...]], ...
    ] = ()
    partial_targets: tuple[ReplaySSMMILPPartialTarget, ...] = ()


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

    def __post_init__(self) -> None:
        if self.snapshot_epoch < 1 or self.control_epoch < 0:
            raise ValueError("MILP snapshot epochs are invalid")
        if not self.topology_hash or self.cost_version < 0:
            raise ValueError("MILP snapshot identity is incomplete")
        if self.state_stride_blocks < 1:
            raise ValueError("MILP State stride must be positive")
        if min(self.state_bytes, self.factor_bytes) < 1:
            raise ValueError("MILP object bytes must be positive")
        if min(
            self.hbm_budget_bytes,
            self.state_budget_bytes,
            self.factor_budget_bytes,
        ) < 0:
            raise ValueError("MILP budgets must be non-negative")
        if min(
            self.state_load_ms,
            self.factor_replay_ms,
            self.recompute_ms,
            self.state_admission_ms,
            self.factor_admission_ms,
        ) < 0:
            raise ValueError("MILP costs must be non-negative")
        if self.time_limit_seconds <= 0:
            raise ValueError("MILP time limit must be positive")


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
                    + (next_length - length)
                    / factor_block_tokens
                    * recompute_ms,
                )
                for child in factors_by_parent.get(length, ()):
                    costs[child] = min(
                        costs[child],
                        current
                        + (child - length)
                        / factor_block_tokens
                        * factor_replay_ms,
                    )
            best = min(best, costs[len(target)])
        total += demand * best
    return total
