"""Hard-budget price controllers for independent Planner V2 prefix chains."""

from __future__ import annotations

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


@dataclass(frozen=True)
class _AggregatePlan:
    plans: tuple[ReplaySSMDesiredPlan, ...]
    sample: ReplaySSMPriceSample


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
    )


class ReplaySSMGridPriceController:
    """Reference two-dimensional lambda grid evaluated under hard budgets."""

    def __init__(
        self,
        lambda_hbm_values: tuple[float, ...],
        lambda_dram_values: tuple[float, ...],
        usage_validator=None,
    ) -> None:
        self.lambda_hbm_values = self._validate_grid(lambda_hbm_values, "HBM")
        self.lambda_dram_values = self._validate_grid(lambda_dram_values, "DRAM")
        self.usage_validator = usage_validator

    @staticmethod
    def _validate_grid(values, name):
        values = tuple(values)
        if not values:
            raise ValueError(f"{name} lambda grid cannot be empty")
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"{name} lambda grid must be finite and non-negative")
        return values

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
        for lambda_hbm, lambda_dram in itertools.product(
            self.lambda_hbm_values, self.lambda_dram_values
        ):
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
            if aggregate.sample.feasible:
                feasible.append(aggregate)
        if not feasible:
            raise ValueError("lambda grid contains no hard-budget feasible plan")
        return _result(min(feasible, key=_feasible_key), history)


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
