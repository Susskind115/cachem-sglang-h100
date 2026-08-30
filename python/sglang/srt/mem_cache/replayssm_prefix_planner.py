"""Pure-CPU Planner V2 reference solver for one canonical ReplaySSM chain."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar


class ReplaySSMStateTier(str, Enum):
    HBM = "hbm"
    DRAM = "dram"


class ReplaySSMEdgeMode(str, Enum):
    FACTOR_HBM = "factor_hbm"
    FACTOR_DRAM = "factor_dram"
    RECOMPUTE = "recompute"


@dataclass(frozen=True)
class ReplaySSMPlannerResourceUsage:
    hbm_bytes: int = 0
    dram_bytes: int = 0
    hbm_state_bytes: int = 0
    hbm_factor_bytes: int = 0
    dram_state_bytes: int = 0
    dram_factor_bytes: int = 0

    def __post_init__(self) -> None:
        if min(
            self.hbm_bytes,
            self.dram_bytes,
            self.hbm_state_bytes,
            self.hbm_factor_bytes,
            self.dram_state_bytes,
            self.dram_factor_bytes,
        ) < 0:
            raise ValueError("planner resource bytes must be non-negative")
        if self.hbm_state_bytes + self.hbm_factor_bytes > self.hbm_bytes:
            raise ValueError("typed HBM usage cannot exceed total HBM usage")
        if self.dram_state_bytes + self.dram_factor_bytes > self.dram_bytes:
            raise ValueError("typed DRAM usage cannot exceed total DRAM usage")

    def __add__(
        self, other: ReplaySSMPlannerResourceUsage
    ) -> ReplaySSMPlannerResourceUsage:
        return ReplaySSMPlannerResourceUsage(
            self.hbm_bytes + other.hbm_bytes,
            self.dram_bytes + other.dram_bytes,
            self.hbm_state_bytes + other.hbm_state_bytes,
            self.hbm_factor_bytes + other.hbm_factor_bytes,
            self.dram_state_bytes + other.dram_state_bytes,
            self.dram_factor_bytes + other.dram_factor_bytes,
        )


@dataclass(frozen=True)
class ReplaySSMWorkloadProfile:
    """Conditional overlap distribution p[0..N] and chain entry intensity."""

    probabilities: tuple[float, ...]
    hit_intensity: float = 1.0
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.probabilities:
            raise ValueError("workload profile must contain at least p[0]")
        if any(not math.isfinite(value) or value < 0 for value in self.probabilities):
            raise ValueError("overlap probabilities must be finite and non-negative")
        if not math.isclose(sum(self.probabilities), 1.0, abs_tol=1e-9):
            raise ValueError("conditional overlap probabilities must sum to one")
        if not math.isfinite(self.hit_intensity) or self.hit_intensity < 0:
            raise ValueError("entry hit intensity must be finite and non-negative")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("workload confidence must be within [0, 1]")

    @property
    def num_edges(self) -> int:
        return len(self.probabilities) - 1

    @property
    def survival(self) -> tuple[float, ...]:
        rho = [0.0] * (len(self.probabilities) + 1)
        running = 0.0
        for index in range(len(self.probabilities) - 1, -1, -1):
            running += self.probabilities[index]
            rho[index] = running
        return tuple(rho)


@dataclass(frozen=True)
class ReplaySSMPlannerCosts:
    state_hbm_load: float
    state_dram_load: float
    factor_hbm: float
    factor_dram: float
    recompute: float
    state_hbm_usage: ReplaySSMPlannerResourceUsage
    state_dram_usage: ReplaySSMPlannerResourceUsage
    factor_hbm_usage: ReplaySSMPlannerResourceUsage
    factor_dram_usage: ReplaySSMPlannerResourceUsage
    allow_state_hbm: bool = True
    allow_state_dram: bool = True
    allow_factor_hbm: bool = True
    allow_factor_dram: bool = True

    def __post_init__(self) -> None:
        values = (
            self.state_hbm_load,
            self.state_dram_load,
            self.factor_hbm,
            self.factor_dram,
            self.recompute,
        )
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("planner restore costs must be finite and non-negative")

    def state_load(self, tier: ReplaySSMStateTier | None) -> float:
        if tier is None:
            return 0.0
        return (
            self.state_hbm_load
            if tier == ReplaySSMStateTier.HBM
            else self.state_dram_load
        )

    def state_usage(self, tier: ReplaySSMStateTier) -> ReplaySSMPlannerResourceUsage:
        return (
            self.state_hbm_usage
            if tier == ReplaySSMStateTier.HBM
            else self.state_dram_usage
        )

    def edge_cost(self, mode: ReplaySSMEdgeMode) -> float:
        if mode == ReplaySSMEdgeMode.FACTOR_HBM:
            return self.factor_hbm
        if mode == ReplaySSMEdgeMode.FACTOR_DRAM:
            return self.factor_dram
        return self.recompute

    def edge_usage(self, mode: ReplaySSMEdgeMode) -> ReplaySSMPlannerResourceUsage:
        if mode == ReplaySSMEdgeMode.FACTOR_HBM:
            return self.factor_hbm_usage
        if mode == ReplaySSMEdgeMode.FACTOR_DRAM:
            return self.factor_dram_usage
        return ReplaySSMPlannerResourceUsage()

    def state_tiers(self) -> tuple[ReplaySSMStateTier, ...]:
        tiers = []
        if self.allow_state_hbm:
            tiers.append(ReplaySSMStateTier.HBM)
        if self.allow_state_dram:
            tiers.append(ReplaySSMStateTier.DRAM)
        return tuple(tiers)

    def edge_modes(self) -> tuple[ReplaySSMEdgeMode, ...]:
        modes = []
        if self.allow_factor_hbm:
            modes.append(ReplaySSMEdgeMode.FACTOR_HBM)
        if self.allow_factor_dram:
            modes.append(ReplaySSMEdgeMode.FACTOR_DRAM)
        modes.append(ReplaySSMEdgeMode.RECOMPUTE)
        return tuple(modes)


@dataclass(frozen=True)
class ReplaySSMPlannerConfig:
    search_window: int
    lambda_hbm: float
    lambda_dram: float
    state_candidate_stride: int = 1
    max_restore_distance: int | None = None
    generation: int = 0

    def __post_init__(self) -> None:
        if self.search_window < 1:
            raise ValueError("planner search window must be positive")
        if self.state_candidate_stride < 1:
            raise ValueError("State candidate stride must be positive")
        if self.max_restore_distance is not None and self.max_restore_distance < 0:
            raise ValueError("maximum restore distance must be non-negative")
        if self.generation < 0:
            raise ValueError("desired plan generation must be non-negative")
        if (
            not math.isfinite(self.lambda_hbm)
            or not math.isfinite(self.lambda_dram)
            or self.lambda_hbm < 0
            or self.lambda_dram < 0
        ):
            raise ValueError("planner shadow prices must be finite and non-negative")

    def price(self, usage: ReplaySSMPlannerResourceUsage) -> float:
        return self.lambda_hbm * usage.hbm_bytes + self.lambda_dram * usage.dram_bytes

    def is_state_candidate(self, boundary: int) -> bool:
        return boundary > 0 and boundary % self.state_candidate_stride == 0


@dataclass(frozen=True)
class ReplaySSMEdgeDecision:
    mode: ReplaySSMEdgeMode
    priced_cost: float
    actual_restore_cost: float
    usage: ReplaySSMPlannerResourceUsage


@dataclass(frozen=True)
class ReplaySSMEdgeRun:
    begin_edge: int
    end_edge: int
    mode: ReplaySSMEdgeMode


@dataclass(frozen=True)
class ReplaySSMSegmentPlan:
    source_boundary: int
    source_tier: ReplaySSMStateTier | None
    next_boundary: int
    next_state_tier: ReplaySSMStateTier | None
    runs: tuple[ReplaySSMEdgeRun, ...]


@dataclass(frozen=True)
class ReplaySSMDesiredPlan:
    generation: int
    node_state: tuple[ReplaySSMStateTier | None, ...]
    edge_mode: tuple[ReplaySSMEdgeMode | None, ...]
    segments: tuple[ReplaySSMSegmentPlan, ...]
    predicted_restore_cost: float
    priced_objective: float
    usage: ReplaySSMPlannerResourceUsage
    lambda_hbm: float
    lambda_dram: float
    workload_confidence: float


@dataclass(frozen=True)
class _StateParent:
    source_boundary: int
    source_tier: ReplaySSMStateTier | None


@dataclass(frozen=True)
class _StateLabel:
    priced_objective: float
    parent: _StateParent


class ReplaySSMPricedChainPlanner:
    """Naive O(NW) dual-priced State segmentation reference solver."""

    _EDGE_TIE_ORDER: ClassVar[dict[ReplaySSMEdgeMode, int]] = {
        ReplaySSMEdgeMode.RECOMPUTE: 0,
        ReplaySSMEdgeMode.FACTOR_DRAM: 1,
        ReplaySSMEdgeMode.FACTOR_HBM: 2,
    }

    def __init__(
        self, *, costs: ReplaySSMPlannerCosts, config: ReplaySSMPlannerConfig
    ) -> None:
        self.costs = costs
        self.config = config
        self._edge_decision_cache: dict[float, ReplaySSMEdgeDecision] = {}
        self._edge_prefix_cache: dict[float, tuple[float, ...]] = {}

    def evaluate_edge(self, reach_mass: float) -> ReplaySSMEdgeDecision:
        if not math.isfinite(reach_mass) or reach_mass < -1e-12:
            raise ValueError("edge reach mass must be finite and non-negative")
        reach_mass = max(0.0, reach_mass)
        cached = self._edge_decision_cache.get(reach_mass)
        if cached is not None:
            return cached
        decision = self._evaluate_edge_uncached(reach_mass)
        self._edge_decision_cache[reach_mass] = decision
        return decision

    def _evaluate_edge_uncached(self, reach_mass: float) -> ReplaySSMEdgeDecision:
        candidates = []
        for mode in self.costs.edge_modes():
            usage = self.costs.edge_usage(mode)
            actual = reach_mass * self.costs.edge_cost(mode)
            candidates.append(
                ReplaySSMEdgeDecision(
                    mode=mode,
                    priced_cost=actual + self.config.price(usage),
                    actual_restore_cost=actual,
                    usage=usage,
                )
            )
        return min(
            candidates,
            key=lambda item: (
                item.priced_cost,
                self._EDGE_TIE_ORDER[item.mode],
            ),
        )

    def solve(self, profile: ReplaySSMWorkloadProfile) -> ReplaySSMDesiredPlan:
        n = profile.num_edges
        rho = profile.survival
        self._edge_prefix_cache.clear()
        labels = {tier: [None] * (n + 1) for tier in self.costs.state_tiers()}

        for q in range(1, n + 1):
            if not self.config.is_state_candidate(q):
                continue
            best = self._best_segment_source(q, profile, rho, labels)
            if best is None:
                continue
            base_objective, parent = best
            for tier in self.costs.state_tiers():
                usage = self.costs.state_usage(tier)
                labels[tier][q] = _StateLabel(
                    priced_objective=base_objective + self.config.price(usage),
                    parent=parent,
                )

        sink = self._best_segment_source(n + 1, profile, rho, labels)
        if sink is None:
            raise ValueError(
                "no feasible State segmentation within max predecessor distance"
            )
        sink_objective, sink_parent = sink
        anchors = self._backtrack_anchors(sink_parent, labels)
        plan = self._build_plan(profile, anchors)
        if not math.isclose(
            plan.priced_objective, sink_objective, rel_tol=1e-10, abs_tol=1e-10
        ):
            raise RuntimeError("Planner V2 backtracking changed the priced objective")
        return plan

    def _best_segment_source(self, q, profile, rho, labels):
        left = max(0, q - self.config.search_window)
        if self.config.max_restore_distance is not None:
            left = max(left, q - 1 - self.config.max_restore_distance)
        prefix = self._edge_cost_prefix(profile, rho, rho[q])
        candidates = []
        sources = []
        if left == 0:
            sources.append(0)
        stride = self.config.state_candidate_stride
        first_state = max(stride, ((left + stride - 1) // stride) * stride)
        sources.extend(range(first_state, q, stride))
        for s in sources:
            suffix = prefix[q - 1] - prefix[s]
            mass = profile.hit_intensity * (rho[s] - rho[q])
            if s == 0:
                candidates.append((suffix, 0, s, _StateParent(0, None)))
                continue
            for priority, tier in enumerate(self.costs.state_tiers(), start=1):
                label = labels[tier][s]
                if label is None:
                    continue
                objective = (
                    label.priced_objective
                    + mass * self.costs.state_load(tier)
                    + suffix
                )
                candidates.append((objective, priority, s, _StateParent(s, tier)))
        if not candidates:
            return None
        objective, _priority, _boundary, parent = min(
            candidates, key=lambda item: item[:3]
        )
        return objective, parent

    def _edge_cost_prefix(self, profile, rho, target_survival):
        cached = self._edge_prefix_cache.get(target_survival)
        if cached is not None:
            return cached
        prefix = [0.0] * (profile.num_edges + 1)
        for edge in range(1, profile.num_edges + 1):
            reach = max(0.0, profile.hit_intensity * (rho[edge] - target_survival))
            prefix[edge] = prefix[edge - 1] + self.evaluate_edge(reach).priced_cost
        result = tuple(prefix)
        self._edge_prefix_cache[target_survival] = result
        return result

    @staticmethod
    def _backtrack_anchors(sink_parent, labels):
        reverse = []
        parent = sink_parent
        while parent.source_boundary:
            reverse.append((parent.source_boundary, parent.source_tier))
            label = labels[parent.source_tier][parent.source_boundary]
            if label is None:
                raise RuntimeError("Planner V2 parent references a missing label")
            parent = label.parent
        reverse.reverse()
        return ((0, None), *reverse)

    def _build_plan(self, profile, anchors):
        n = profile.num_edges
        node_state = [None] * (n + 1)
        for boundary, tier in anchors[1:]:
            node_state[boundary] = tier
        edge_mode: list[ReplaySSMEdgeMode | None] = [None] * (n + 1)
        sentinel_anchors = (*anchors, (n + 1, None))
        rho = profile.survival
        segments = []
        predicted = 0.0
        usage = ReplaySSMPlannerResourceUsage()
        for boundary, tier in anchors[1:]:
            usage += self.costs.state_usage(tier)

        for (s, source_tier), (q, next_tier) in itertools.pairwise(sentinel_anchors):
            mass = profile.hit_intensity * (rho[s] - rho[q])
            predicted += mass * self.costs.state_load(source_tier)
            segment_modes = []
            for edge in range(s + 1, q):
                reach = profile.hit_intensity * (rho[edge] - rho[q])
                decision = self.evaluate_edge(reach)
                edge_mode[edge] = decision.mode
                predicted += decision.actual_restore_cost
                usage += decision.usage
                segment_modes.append((edge, decision.mode))
            segments.append(
                ReplaySSMSegmentPlan(
                    source_boundary=s,
                    source_tier=source_tier,
                    next_boundary=q,
                    next_state_tier=next_tier,
                    runs=_merge_edge_runs(segment_modes),
                )
            )
        return ReplaySSMDesiredPlan(
            generation=self.config.generation,
            node_state=tuple(node_state),
            edge_mode=tuple(edge_mode),
            segments=tuple(segments),
            predicted_restore_cost=predicted,
            priced_objective=predicted + self.config.price(usage),
            usage=usage,
            lambda_hbm=self.config.lambda_hbm,
            lambda_dram=self.config.lambda_dram,
            workload_confidence=profile.confidence,
        )


def _merge_edge_runs(
    edge_modes: list[tuple[int, ReplaySSMEdgeMode]],
) -> tuple[ReplaySSMEdgeRun, ...]:
    runs = []
    for edge, mode in edge_modes:
        if runs and runs[-1].mode == mode and runs[-1].end_edge + 1 == edge:
            previous = runs[-1]
            runs[-1] = ReplaySSMEdgeRun(previous.begin_edge, edge, mode)
        else:
            runs.append(ReplaySSMEdgeRun(edge, edge, mode))
    return tuple(runs)


def exhaustive_priced_chain_plan(
    *,
    profile: ReplaySSMWorkloadProfile,
    costs: ReplaySSMPlannerCosts,
    config: ReplaySSMPlannerConfig,
) -> ReplaySSMDesiredPlan:
    """Enumerate canonical layouts for a small-chain numerical oracle."""
    n = profile.num_edges
    if n > 8:
        raise ValueError("exhaustive Planner V2 oracle supports at most 8 edges")
    domains = []
    for boundary in range(1, n + 1):
        domain: list[ReplaySSMStateTier | ReplaySSMEdgeMode] = list(costs.edge_modes())
        if config.is_state_candidate(boundary):
            domain.extend(costs.state_tiers())
        domains.append(tuple(domain))

    best = None
    for choices in itertools.product(*domains):
        anchors = [(0, None)]
        for boundary, choice in enumerate(choices, start=1):
            if isinstance(choice, ReplaySSMStateTier):
                anchors.append((boundary, choice))
        boundaries = [item[0] for item in anchors] + [n + 1]
        if any(
            right - left > config.search_window
            or (
                config.max_restore_distance is not None
                and right - left - 1 > config.max_restore_distance
            )
            for left, right in itertools.pairwise(boundaries)
        ):
            continue
        plan = _build_enumerated_plan(
            profile=profile,
            costs=costs,
            config=config,
            choices=choices,
            anchors=tuple(anchors),
        )
        persistent = plan.usage.hbm_bytes + plan.usage.dram_bytes
        key = (
            plan.priced_objective,
            persistent,
            plan.usage.hbm_bytes,
            tuple(str(choice) for choice in choices),
        )
        if best is None or key < best[0]:
            best = key, plan
    if best is None:
        raise ValueError("no feasible exhaustive layout")
    return best[1]


def _build_enumerated_plan(*, profile, costs, config, choices, anchors):
    n = profile.num_edges
    rho = profile.survival
    node_state = [None] * (n + 1)
    edge_mode: list[ReplaySSMEdgeMode | None] = [None] * (n + 1)
    usage = ReplaySSMPlannerResourceUsage()
    for boundary, choice in enumerate(choices, start=1):
        if isinstance(choice, ReplaySSMStateTier):
            node_state[boundary] = choice
            usage += costs.state_usage(choice)
        else:
            edge_mode[boundary] = choice
            usage += costs.edge_usage(choice)

    predicted = 0.0
    segments = []
    for (s, source_tier), (q, next_tier) in itertools.pairwise(
        (*anchors, (n + 1, None))
    ):
        mass = profile.hit_intensity * (rho[s] - rho[q])
        predicted += mass * costs.state_load(source_tier)
        segment_modes = []
        for edge in range(s + 1, q):
            mode = edge_mode[edge]
            if mode is None:
                raise RuntimeError("enumerated segment contains an internal State")
            reach = profile.hit_intensity * (rho[edge] - rho[q])
            predicted += reach * costs.edge_cost(mode)
            segment_modes.append((edge, mode))
        segments.append(
            ReplaySSMSegmentPlan(
                source_boundary=s,
                source_tier=source_tier,
                next_boundary=q,
                next_state_tier=next_tier,
                runs=_merge_edge_runs(segment_modes),
            )
        )
    return ReplaySSMDesiredPlan(
        generation=config.generation,
        node_state=tuple(node_state),
        edge_mode=tuple(edge_mode),
        segments=tuple(segments),
        predicted_restore_cost=predicted,
        priced_objective=predicted + config.price(usage),
        usage=usage,
        lambda_hbm=config.lambda_hbm,
        lambda_dram=config.lambda_dram,
        workload_confidence=profile.confidence,
    )
