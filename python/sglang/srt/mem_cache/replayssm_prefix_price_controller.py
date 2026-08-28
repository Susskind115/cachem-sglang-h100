"""Hard-budget price controllers for independent Planner V2 prefix chains."""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, replace

from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMDesiredPlan,
    ReplaySSMPlannerConfig,
    ReplaySSMPlannerCosts,
    ReplaySSMPlannerResourceUsage,
    ReplaySSMPricedChainPlanner,
    ReplaySSMWorkloadProfile,
)


@dataclass(frozen=True)
class ReplaySSMChainPlanningProblem:
    profile: ReplaySSMWorkloadProfile
    costs: ReplaySSMPlannerCosts


@dataclass(frozen=True)
class ReplaySSMPriceSample:
    lambda_hbm: float
    lambda_dram: float
    usage: ReplaySSMPlannerResourceUsage
    predicted_restore_cost: float
    priced_objective: float
    feasible: bool


@dataclass(frozen=True)
class ReplaySSMPriceControllerResult:
    plans: tuple[ReplaySSMDesiredPlan, ...]
    usage: ReplaySSMPlannerResourceUsage
    predicted_restore_cost: float
    priced_objective: float
    lambda_hbm: float
    lambda_dram: float
    feasible: bool
    iterations: int
    history: tuple[ReplaySSMPriceSample, ...]
    selection_mode: str = "price_grid"
    candidate_count: int = 0


@dataclass(frozen=True)
class _AggregatePlan:
    plans: tuple[ReplaySSMDesiredPlan, ...]
    sample: ReplaySSMPriceSample
    selection_mode: str = "price_grid"
    candidate_count: int = 0


_USAGE_FIELDS = (
    "hbm_bytes",
    "dram_bytes",
    "hbm_state_bytes",
    "hbm_factor_bytes",
    "dram_state_bytes",
    "dram_factor_bytes",
)


def _validate_inputs(problems, hbm_budget_bytes, dram_budget_bytes) -> None:
    if not problems:
        raise ValueError("PriceController requires at least one chain")
    if hbm_budget_bytes < 0 or dram_budget_bytes < 0:
        raise ValueError("effective planner budgets must be non-negative")


def _solve_at_prices(
    *,
    problems: tuple[ReplaySSMChainPlanningProblem, ...],
    planner_config: ReplaySSMPlannerConfig,
    lambda_hbm: float,
    lambda_dram: float,
    hbm_budget_bytes: int,
    dram_budget_bytes: int,
    usage_validator=None,
) -> _AggregatePlan:
    config = replace(planner_config, lambda_hbm=lambda_hbm, lambda_dram=lambda_dram)
    plans = tuple(
        ReplaySSMPricedChainPlanner(costs=problem.costs, config=config).solve(
            problem.profile
        )
        for problem in problems
    )
    usage = ReplaySSMPlannerResourceUsage()
    predicted_restore_cost = 0.0
    priced_objective = 0.0
    for plan in plans:
        usage += plan.usage
        predicted_restore_cost += plan.predicted_restore_cost
        priced_objective += plan.priced_objective
    sample = ReplaySSMPriceSample(
        lambda_hbm=lambda_hbm,
        lambda_dram=lambda_dram,
        usage=usage,
        predicted_restore_cost=predicted_restore_cost,
        priced_objective=priced_objective,
        feasible=(
            usage.hbm_bytes <= hbm_budget_bytes
            and usage.dram_bytes <= dram_budget_bytes
            and (usage_validator is None or usage_validator(usage))
        ),
    )
    return _AggregatePlan(plans=plans, sample=sample)


def _feasible_key(candidate: _AggregatePlan):
    sample = candidate.sample
    return (
        sample.predicted_restore_cost,
        sample.usage.hbm_bytes + sample.usage.dram_bytes,
        sample.usage.hbm_bytes,
        sample.lambda_hbm,
        sample.lambda_dram,
    )


def _usage_key(usage: ReplaySSMPlannerResourceUsage) -> tuple[int, ...]:
    return tuple(getattr(usage, field) for field in _USAGE_FIELDS)


def _placement_key(plan: ReplaySSMDesiredPlan) -> tuple:
    return (
        tuple("" if tier is None else tier.value for tier in plan.node_state),
        tuple("" if mode is None else mode.value for mode in plan.edge_mode),
    )


def _candidate_key(plan: ReplaySSMDesiredPlan) -> tuple:
    usage = plan.usage
    return (
        plan.predicted_restore_cost,
        usage.hbm_bytes + usage.dram_bytes,
        *_usage_key(usage),
        _placement_key(plan),
    )


def _dominates(first: ReplaySSMDesiredPlan, second: ReplaySSMDesiredPlan) -> bool:
    first_resources = _usage_key(first.usage)
    second_resources = _usage_key(second.usage)
    no_worse = first.predicted_restore_cost <= second.predicted_restore_cost and all(
        left <= right
        for left, right in zip(first_resources, second_resources, strict=True)
    )
    strictly_better = (
        first.predicted_restore_cost < second.predicted_restore_cost
        or first_resources != second_resources
    )
    return no_worse and strictly_better


def _bounded_candidate_frontier(plans, max_candidates: int):
    by_placement = {}
    for plan in plans:
        key = _placement_key(plan)
        previous = by_placement.get(key)
        if previous is None or _candidate_key(plan) < _candidate_key(previous):
            by_placement[key] = plan
    frontier = []
    for plan in sorted(by_placement.values(), key=_candidate_key):
        if any(_dominates(other, plan) for other in frontier):
            continue
        frontier = [other for other in frontier if not _dominates(plan, other)]
        frontier.append(plan)
    frontier.sort(key=_candidate_key)
    if len(frontier) <= max_candidates:
        return tuple(frontier)

    selected = []
    metric_keys = (
        lambda plan: plan.predicted_restore_cost,
        *(lambda plan, field=field: getattr(plan.usage, field) for field in _USAGE_FIELDS),
    )
    for metric in metric_keys:
        candidate = min(frontier, key=lambda plan: (metric(plan), _candidate_key(plan)))
        if candidate not in selected:
            selected.append(candidate)
    for candidate in frontier:
        if len(selected) >= max_candidates:
            break
        if candidate not in selected:
            selected.append(candidate)
    return tuple(sorted(selected[:max_candidates], key=_candidate_key))


def _fits_usage(
    usage,
    *,
    hbm_budget_bytes,
    dram_budget_bytes,
    usage_validator,
) -> bool:
    return (
        usage.hbm_bytes <= hbm_budget_bytes
        and usage.dram_bytes <= dram_budget_bytes
        and (usage_validator is None or usage_validator(usage))
    )


def _aggregate_from_plans(plans, *, selection_mode, candidate_count):
    usage = ReplaySSMPlannerResourceUsage()
    predicted_restore_cost = 0.0
    for plan in plans:
        usage += plan.usage
        predicted_restore_cost += plan.predicted_restore_cost
    sample = ReplaySSMPriceSample(
        lambda_hbm=0.0,
        lambda_dram=0.0,
        usage=usage,
        predicted_restore_cost=predicted_restore_cost,
        priced_objective=predicted_restore_cost,
        feasible=True,
    )
    return _AggregatePlan(
        plans=tuple(plans),
        sample=sample,
        selection_mode=selection_mode,
        candidate_count=candidate_count,
    )


def _subtract_usage(first, second):
    return ReplaySSMPlannerResourceUsage(
        *(left - right for left, right in zip(_usage_key(first), _usage_key(second)))
    )


def _positive_usage_delta(first, second):
    return ReplaySSMPlannerResourceUsage(
        *(
            max(0, left - right)
            for left, right in zip(_usage_key(first), _usage_key(second))
        )
    )


def _resource_pressure(usage, hbm_budget_bytes, dram_budget_bytes):
    if usage.hbm_bytes and hbm_budget_bytes == 0:
        return math.inf
    if usage.dram_bytes and dram_budget_bytes == 0:
        return math.inf
    return (
        usage.hbm_bytes / max(1, hbm_budget_bytes)
        + usage.dram_bytes / max(1, dram_budget_bytes)
    )


def _select_candidates_greedy(
    candidate_sets,
    *,
    hbm_budget_bytes,
    dram_budget_bytes,
    usage_validator,
    repair_passes,
):
    selected = [
        min(
            candidates,
            key=lambda plan: (
                plan.usage.hbm_bytes + plan.usage.dram_bytes,
                *_usage_key(plan.usage),
                plan.predicted_restore_cost,
                _placement_key(plan),
            ),
        )
        for candidates in candidate_sets
    ]
    usage = ReplaySSMPlannerResourceUsage()
    for plan in selected:
        usage += plan.usage
    if not _fits_usage(
        usage,
        hbm_budget_bytes=hbm_budget_bytes,
        dram_budget_bytes=dram_budget_bytes,
        usage_validator=usage_validator,
    ):
        return None

    heap = []
    for chain_index, (base, candidates) in enumerate(
        zip(selected, candidate_sets, strict=True)
    ):
        for candidate in candidates:
            benefit = base.predicted_restore_cost - candidate.predicted_restore_cost
            if benefit <= 1e-12:
                continue
            delta = _positive_usage_delta(candidate.usage, base.usage)
            pressure = _resource_pressure(
                delta, hbm_budget_bytes, dram_budget_bytes
            )
            density = benefit / max(pressure, 1e-12)
            heapq.heappush(
                heap,
                (
                    -density,
                    -benefit,
                    _candidate_key(candidate),
                    chain_index,
                    candidate,
                ),
            )
    upgraded = set()
    while heap:
        _density, _benefit, _key, chain_index, candidate = heapq.heappop(heap)
        if chain_index in upgraded:
            continue
        current = selected[chain_index]
        candidate_usage = _subtract_usage(usage, current.usage) + candidate.usage
        if not _fits_usage(
            candidate_usage,
            hbm_budget_bytes=hbm_budget_bytes,
            dram_budget_bytes=dram_budget_bytes,
            usage_validator=usage_validator,
        ):
            continue
        selected[chain_index] = candidate
        usage = candidate_usage
        upgraded.add(chain_index)

    for _ in range(repair_passes):
        changed = False
        for chain_index, candidates in enumerate(candidate_sets):
            current = selected[chain_index]
            base_usage = _subtract_usage(usage, current.usage)
            feasible = []
            for candidate in candidates:
                if candidate.predicted_restore_cost >= current.predicted_restore_cost - 1e-12:
                    continue
                candidate_usage = base_usage + candidate.usage
                if _fits_usage(
                    candidate_usage,
                    hbm_budget_bytes=hbm_budget_bytes,
                    dram_budget_bytes=dram_budget_bytes,
                    usage_validator=usage_validator,
                ):
                    feasible.append((candidate, candidate_usage))
            if not feasible:
                continue
            candidate, candidate_usage = min(
                feasible, key=lambda item: _candidate_key(item[0])
            )
            selected[chain_index] = candidate
            usage = candidate_usage
            changed = True
        if not changed:
            break
    return tuple(selected)


def _select_candidates_exact(
    candidate_sets,
    *,
    hbm_budget_bytes,
    dram_budget_bytes,
    usage_validator,
):
    count = len(candidate_sets)
    suffix_lower_bound = [0.0] * (count + 1)
    for index in range(count - 1, -1, -1):
        suffix_lower_bound[index] = suffix_lower_bound[index + 1] + min(
            plan.predicted_restore_cost for plan in candidate_sets[index]
        )
    selected = [None] * count
    best = None
    best_key = None

    def search(index, usage, restore_cost):
        nonlocal best, best_key
        if best_key is not None and restore_cost + suffix_lower_bound[index] > best_key[0]:
            return
        if index == count:
            plans = tuple(selected)
            key = (
                restore_cost,
                usage.hbm_bytes + usage.dram_bytes,
                *_usage_key(usage),
                tuple(_placement_key(plan) for plan in plans),
            )
            if best_key is None or key < best_key:
                best = plans
                best_key = key
            return
        for plan in candidate_sets[index]:
            next_usage = usage + plan.usage
            if not _fits_usage(
                next_usage,
                hbm_budget_bytes=hbm_budget_bytes,
                dram_budget_bytes=dram_budget_bytes,
                usage_validator=usage_validator,
            ):
                continue
            selected[index] = plan
            search(
                index + 1,
                next_usage,
                restore_cost + plan.predicted_restore_cost,
            )

    search(0, ReplaySSMPlannerResourceUsage(), 0.0)
    return best


def _result(
    selected: _AggregatePlan,
    history: list[ReplaySSMPriceSample],
) -> ReplaySSMPriceControllerResult:
    sample = selected.sample
    return ReplaySSMPriceControllerResult(
        plans=selected.plans,
        usage=sample.usage,
        predicted_restore_cost=sample.predicted_restore_cost,
        priced_objective=sample.priced_objective,
        lambda_hbm=sample.lambda_hbm,
        lambda_dram=sample.lambda_dram,
        feasible=sample.feasible,
        iterations=len(history),
        history=tuple(history),
        selection_mode=selected.selection_mode,
        candidate_count=selected.candidate_count,
    )


class ReplaySSMGridPriceController:
    """Reference two-dimensional lambda grid evaluated under hard budgets."""

    def __init__(
        self,
        lambda_hbm_values: tuple[float, ...],
        lambda_dram_values: tuple[float, ...],
        usage_validator=None,
        max_candidates_per_chain: int = 8,
        max_exact_candidates_per_chain: int = 32,
        exact_chain_limit: int = 6,
        greedy_repair_passes: int = 2,
        max_price_pairs: int = 28,
    ) -> None:
        self.lambda_hbm_values = self._validate_grid(lambda_hbm_values, "HBM")
        self.lambda_dram_values = self._validate_grid(lambda_dram_values, "DRAM")
        self.usage_validator = usage_validator
        if min(
            max_candidates_per_chain,
            max_exact_candidates_per_chain,
            exact_chain_limit,
            greedy_repair_passes,
        ) < 1:
            raise ValueError("global candidate controller limits must be positive")
        if max_price_pairs < 3:
            raise ValueError("price probe limit must be at least three")
        self.max_candidates_per_chain = max_candidates_per_chain
        self.max_exact_candidates_per_chain = max_exact_candidates_per_chain
        self.exact_chain_limit = exact_chain_limit
        self.greedy_repair_passes = greedy_repair_passes
        self.max_price_pairs = max_price_pairs

    @staticmethod
    def _validate_grid(values, name):
        values = tuple(sorted(set(values)))
        if not values:
            raise ValueError(f"{name} lambda grid cannot be empty")
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"{name} lambda grid must be finite and non-negative")
        return values

    @staticmethod
    def _sample_grid(values, count):
        if len(values) <= count:
            return values
        if count == 1:
            return (values[0],)
        indices = {
            round(index * (len(values) - 1) / (count - 1))
            for index in range(count)
        }
        return tuple(values[index] for index in sorted(indices))

    def _price_pairs(self):
        full_count = len(self.lambda_hbm_values) * len(self.lambda_dram_values)
        if full_count <= self.max_price_pairs:
            return tuple(
                itertools.product(self.lambda_hbm_values, self.lambda_dram_values)
            )

        low_hbm, high_hbm = self.lambda_hbm_values[0], self.lambda_hbm_values[-1]
        low_dram, high_dram = self.lambda_dram_values[0], self.lambda_dram_values[-1]
        mid_hbm = self.lambda_hbm_values[len(self.lambda_hbm_values) // 2]
        mid_dram = self.lambda_dram_values[len(self.lambda_dram_values) // 2]
        anchors = (
            (low_hbm, low_dram),
            (high_hbm, low_dram),
            (low_hbm, high_dram),
            (high_hbm, high_dram),
            (mid_hbm, low_dram),
            (low_hbm, mid_dram),
            (mid_hbm, mid_dram),
        )
        pairs = []
        seen = set()

        def add(pair):
            if pair not in seen and len(pairs) < self.max_price_pairs:
                seen.add(pair)
                pairs.append(pair)

        for pair in anchors:
            add(pair)

        diagonal_count = max(
            len(self.lambda_hbm_values), len(self.lambda_dram_values)
        )
        diagonal = []
        anti_diagonal = []
        for index in range(diagonal_count):
            hbm_index = round(
                index * (len(self.lambda_hbm_values) - 1) / max(1, diagonal_count - 1)
            )
            dram_index = round(
                index
                * (len(self.lambda_dram_values) - 1)
                / max(1, diagonal_count - 1)
            )
            diagonal.append(
                (self.lambda_hbm_values[hbm_index], self.lambda_dram_values[dram_index])
            )
            anti_diagonal.append(
                (
                    self.lambda_hbm_values[hbm_index],
                    self.lambda_dram_values[-1 - dram_index],
                )
            )
        for pair in (
            *self._sample_grid(tuple(diagonal), self.max_price_pairs),
            *self._sample_grid(tuple(anti_diagonal), self.max_price_pairs),
            *self._sample_grid(
                tuple(
                    itertools.product(
                        self.lambda_hbm_values, self.lambda_dram_values
                    )
                ),
                self.max_price_pairs,
            ),
        ):
            add(pair)
            if len(pairs) >= self.max_price_pairs:
                break
        return tuple(pairs)

    def solve(
        self,
        *,
        problems: tuple[ReplaySSMChainPlanningProblem, ...],
        planner_config: ReplaySSMPlannerConfig,
        hbm_budget_bytes: int,
        dram_budget_bytes: int,
    ) -> ReplaySSMPriceControllerResult:
        problems = tuple(problems)
        _validate_inputs(problems, hbm_budget_bytes, dram_budget_bytes)
        history = []
        feasible = []
        per_chain_plans = [[] for _ in problems]
        for lambda_hbm, lambda_dram in self._price_pairs():
            aggregate = _solve_at_prices(
                problems=problems,
                planner_config=planner_config,
                lambda_hbm=lambda_hbm,
                lambda_dram=lambda_dram,
                hbm_budget_bytes=hbm_budget_bytes,
                dram_budget_bytes=dram_budget_bytes,
                usage_validator=self.usage_validator,
            )
            history.append(aggregate.sample)
            for index, plan in enumerate(aggregate.plans):
                per_chain_plans[index].append(plan)
            if aggregate.sample.feasible:
                feasible.append(aggregate)
        if not feasible:
            raise ValueError("lambda grid contains no hard-budget feasible plan")
        selected = min(feasible, key=_feasible_key)
        candidate_limit = (
            self.max_exact_candidates_per_chain
            if len(problems) <= self.exact_chain_limit
            else self.max_candidates_per_chain
        )
        candidate_sets = tuple(
            _bounded_candidate_frontier(plans, candidate_limit)
            for plans in per_chain_plans
        )
        candidate_count = sum(len(candidates) for candidates in candidate_sets)
        if len(problems) <= self.exact_chain_limit:
            plans = _select_candidates_exact(
                candidate_sets,
                hbm_budget_bytes=hbm_budget_bytes,
                dram_budget_bytes=dram_budget_bytes,
                usage_validator=self.usage_validator,
            )
            selection_mode = "global_exact"
        else:
            plans = _select_candidates_greedy(
                candidate_sets,
                hbm_budget_bytes=hbm_budget_bytes,
                dram_budget_bytes=dram_budget_bytes,
                usage_validator=self.usage_validator,
                repair_passes=self.greedy_repair_passes,
            )
            selection_mode = "global_greedy"
        if plans is not None:
            mixed = _aggregate_from_plans(
                plans,
                selection_mode=selection_mode,
                candidate_count=candidate_count,
            )
            if (
                mixed.sample.predicted_restore_cost
                < selected.sample.predicted_restore_cost - 1e-12
            ):
                selected = mixed
        return _result(selected, history)


@dataclass(frozen=True)
class ReplaySSMDualPriceControllerConfig:
    max_iterations: int
    eta_hbm: float
    eta_dram: float
    smoothing: float = 1.0

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("dual controller iteration count must be positive")
        if (
            not math.isfinite(self.eta_hbm)
            or not math.isfinite(self.eta_dram)
            or self.eta_hbm < 0
            or self.eta_dram < 0
        ):
            raise ValueError(
                "dual controller step sizes must be finite and non-negative"
            )
        if not math.isfinite(self.smoothing) or not 0 < self.smoothing <= 1:
            raise ValueError("dual price smoothing must be within (0, 1]")


class ReplaySSMDualPriceController:
    """Warm-started projected dual updates with best-feasible retention."""

    def __init__(
        self, config: ReplaySSMDualPriceControllerConfig, usage_validator=None
    ) -> None:
        self.config = config
        self.usage_validator = usage_validator

    def solve(
        self,
        *,
        problems: tuple[ReplaySSMChainPlanningProblem, ...],
        planner_config: ReplaySSMPlannerConfig,
        hbm_budget_bytes: int,
        dram_budget_bytes: int,
    ) -> ReplaySSMPriceControllerResult:
        problems = tuple(problems)
        _validate_inputs(problems, hbm_budget_bytes, dram_budget_bytes)
        lambda_hbm = planner_config.lambda_hbm
        lambda_dram = planner_config.lambda_dram
        history = []
        best_feasible = None

        for _ in range(self.config.max_iterations):
            aggregate = _solve_at_prices(
                problems=problems,
                planner_config=planner_config,
                lambda_hbm=lambda_hbm,
                lambda_dram=lambda_dram,
                hbm_budget_bytes=hbm_budget_bytes,
                dram_budget_bytes=dram_budget_bytes,
                usage_validator=self.usage_validator,
            )
            history.append(aggregate.sample)
            if aggregate.sample.feasible and (
                best_feasible is None
                or _feasible_key(aggregate) < _feasible_key(best_feasible)
            ):
                best_feasible = aggregate

            raw_hbm = max(
                0.0,
                lambda_hbm
                + self.config.eta_hbm
                * (aggregate.sample.usage.hbm_bytes - hbm_budget_bytes),
            )
            raw_dram = max(
                0.0,
                lambda_dram
                + self.config.eta_dram
                * (aggregate.sample.usage.dram_bytes - dram_budget_bytes),
            )
            next_hbm = (
                1 - self.config.smoothing
            ) * lambda_hbm + self.config.smoothing * raw_hbm
            next_dram = (
                1 - self.config.smoothing
            ) * lambda_dram + self.config.smoothing * raw_dram
            if next_hbm == lambda_hbm and next_dram == lambda_dram:
                break
            lambda_hbm, lambda_dram = next_hbm, next_dram

        if best_feasible is None:
            raise ValueError("dual updates found no hard-budget feasible plan")
        return _result(best_feasible, history)
