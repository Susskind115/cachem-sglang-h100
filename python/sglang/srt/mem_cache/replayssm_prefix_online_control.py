"""Online workload estimation and plan-acceptance controls for Planner V2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMDesiredPlan,
    ReplaySSMWorkloadProfile,
)
from sglang.srt.mem_cache.replayssm_prefix_price_controller import (
    ReplaySSMChainPlanningProblem,
    ReplaySSMPriceControllerResult,
)


class ReplaySSMChainWorkloadEstimator:
    """Epoch-based EWMA of conditional overlap and chain entry intensity."""

    def __init__(
        self,
        *,
        num_edges: int,
        decay: float,
        confidence_prior_mass: float = 16.0,
    ) -> None:
        if num_edges < 0:
            raise ValueError("workload estimator edge count must be non-negative")
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("workload EWMA decay must be within [0, 1)")
        if not math.isfinite(confidence_prior_mass) or confidence_prior_mass <= 0:
            raise ValueError("confidence prior mass must be finite and positive")
        self.num_edges = num_edges
        self.decay = decay
        self.confidence_prior_mass = confidence_prior_mass
        self._probabilities = [1.0] + [0.0] * num_edges
        self._hit_intensity = 0.0
        self._sample_mass = 0.0
        self._pending = [0.0] * (num_edges + 1)

    def observe_overlap(self, target_boundary: int, *, count: int = 1) -> None:
        if not 0 <= target_boundary <= self.num_edges:
            raise ValueError("observed overlap target is outside the chain")
        if count < 1:
            raise ValueError("observed overlap count must be positive")
        self._pending[target_boundary] += count

    @property
    def sample_mass(self) -> float:
        return self._sample_mass + sum(self._pending)

    def extend_num_edges(self, num_edges: int) -> None:
        if num_edges < self.num_edges:
            raise ValueError("workload estimator cannot shrink its chain")
        extension = num_edges - self.num_edges
        if extension:
            self._probabilities.extend([0.0] * extension)
            self._pending.extend([0.0] * extension)
            self.num_edges = num_edges

    def advance_epoch(self, *, entry_opportunities: int) -> ReplaySSMWorkloadProfile:
        profile, probabilities, hit_intensity, sample_mass = self._epoch_profile(
            entry_opportunities=entry_opportunities
        )
        self._probabilities = probabilities
        self._hit_intensity = hit_intensity
        self._sample_mass = sample_mass
        self._pending = [0.0] * (self.num_edges + 1)
        return profile

    def preview_epoch(self, *, entry_opportunities: int) -> ReplaySSMWorkloadProfile:
        """Preview the current request-level histogram without consuming it."""
        profile, _probabilities, _hit_intensity, _sample_mass = self._epoch_profile(
            entry_opportunities=entry_opportunities
        )
        return profile

    def _epoch_profile(
        self, *, entry_opportunities: int
    ) -> tuple[ReplaySSMWorkloadProfile, list[float], float, float]:
        if entry_opportunities < 1:
            raise ValueError("entry opportunities must be positive")
        observed_hits = sum(self._pending)
        if observed_hits > entry_opportunities:
            raise ValueError("chain entries cannot exceed entry opportunities")
        if observed_hits:
            observed = [count / observed_hits for count in self._pending]
            probabilities = [
                self.decay * old + (1 - self.decay) * new
                for old, new in zip(self._probabilities, observed, strict=True)
            ]
        else:
            probabilities = list(self._probabilities)
        observed_intensity = observed_hits / entry_opportunities
        hit_intensity = (
            self.decay * self._hit_intensity + (1 - self.decay) * observed_intensity
        )
        sample_mass = self.decay * self._sample_mass + observed_hits
        confidence = sample_mass / (sample_mass + self.confidence_prior_mass)
        profile = ReplaySSMWorkloadProfile(
            probabilities=tuple(probabilities),
            hit_intensity=hit_intensity,
            confidence=confidence,
        )
        return profile, probabilities, hit_intensity, sample_mass


@dataclass(frozen=True)
class ReplaySSMPlanAcceptanceConfig:
    min_relative_gain: float
    min_net_benefit: float
    max_migration_bytes_per_epoch: int
    min_plan_lifetime_epochs: int

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.min_relative_gain)
            or not 0 <= self.min_relative_gain <= 1
        ):
            raise ValueError("minimum relative gain must be within [0, 1]")
        if not math.isfinite(self.min_net_benefit) or self.min_net_benefit < 0:
            raise ValueError("minimum net benefit must be finite and non-negative")
        if self.max_migration_bytes_per_epoch < 0:
            raise ValueError("migration byte limit must be non-negative")
        if self.min_plan_lifetime_epochs < 0:
            raise ValueError("minimum plan lifetime must be non-negative")


@dataclass(frozen=True)
class ReplaySSMPlanTransitionEstimate:
    old_restore_cost: float
    new_restore_cost: float
    horizon_hits: float
    migration_cost: float
    migration_bytes: int

    def __post_init__(self) -> None:
        values = (
            self.old_restore_cost,
            self.new_restore_cost,
            self.horizon_hits,
            self.migration_cost,
        )
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("plan transition costs and horizon must be non-negative")
        if self.migration_bytes < 0:
            raise ValueError("plan transition migration bytes must be non-negative")


@dataclass(frozen=True)
class ReplaySSMPlanAcceptanceDecision:
    accepted: bool
    reason: str
    gross_benefit: float
    net_benefit: float
    relative_gain: float


class ReplaySSMPlanAcceptance:
    """Apply benefit and churn guards before switching desired generations."""

    def __init__(self, config: ReplaySSMPlanAcceptanceConfig) -> None:
        self.config = config

    def evaluate(
        self,
        estimate: ReplaySSMPlanTransitionEstimate,
        *,
        current_epoch: int,
        last_switch_epoch: int,
        memory_emergency: bool = False,
    ) -> ReplaySSMPlanAcceptanceDecision:
        if current_epoch < 0 or last_switch_epoch < 0:
            raise ValueError("plan epochs must be non-negative")
        if current_epoch < last_switch_epoch:
            raise ValueError("current epoch cannot precede the last plan switch")
        improvement = estimate.old_restore_cost - estimate.new_restore_cost
        relative_gain = (
            improvement / estimate.old_restore_cost
            if estimate.old_restore_cost > 0
            else 0.0
        )
        gross_benefit = estimate.horizon_hits * improvement
        net_benefit = gross_benefit - estimate.migration_cost

        reason = "accepted"
        if improvement <= 0:
            reason = "no_improvement"
        elif estimate.migration_bytes > self.config.max_migration_bytes_per_epoch:
            reason = "migration_bytes"
        elif (
            not memory_emergency
            and current_epoch - last_switch_epoch < self.config.min_plan_lifetime_epochs
        ):
            reason = "minimum_lifetime"
        elif relative_gain < self.config.min_relative_gain:
            reason = "relative_gain"
        elif net_benefit <= self.config.min_net_benefit:
            reason = "net_benefit"
        return ReplaySSMPlanAcceptanceDecision(
            accepted=reason == "accepted",
            reason=reason,
            gross_benefit=gross_benefit,
            net_benefit=net_benefit,
            relative_gain=relative_gain,
        )


@dataclass(frozen=True)
class ReplaySSMPlanMigrationEstimate:
    cost: float
    bytes: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.cost) or self.cost < 0 or self.bytes < 0:
            raise ValueError("migration estimate must be finite and non-negative")


class ReplaySSMPlanMigrationEstimator(Protocol):
    def __call__(
        self,
        old_plans: tuple[ReplaySSMDesiredPlan, ...],
        new_plans: tuple[ReplaySSMDesiredPlan, ...],
    ) -> ReplaySSMPlanMigrationEstimate: ...


class ReplaySSMPriceController(Protocol):
    def solve(
        self,
        *,
        problems: tuple[ReplaySSMChainPlanningProblem, ...],
        planner_config,
        hbm_budget_bytes: int,
        dram_budget_bytes: int,
    ) -> ReplaySSMPriceControllerResult: ...


@dataclass(frozen=True)
class ReplaySSMOnlineReplanResult:
    candidate: ReplaySSMPriceControllerResult
    acceptance: ReplaySSMPlanAcceptanceDecision
    migration: ReplaySSMPlanMigrationEstimate


class ReplaySSMOnlineReplanCoordinator:
    """Run one control-plane replan without mutating desired or realized state."""

    def __init__(
        self,
        *,
        price_controller: ReplaySSMPriceController,
        plan_acceptance: ReplaySSMPlanAcceptance,
    ) -> None:
        self.price_controller = price_controller
        self.plan_acceptance = plan_acceptance

    def replan(
        self,
        *,
        problems: tuple[ReplaySSMChainPlanningProblem, ...],
        planner_config,
        hbm_budget_bytes: int,
        dram_budget_bytes: int,
        current: ReplaySSMPriceControllerResult | None,
        migration_estimator: ReplaySSMPlanMigrationEstimator,
        horizon_multiplier: float,
        current_epoch: int,
        last_switch_epoch: int,
        memory_emergency: bool = False,
        bypass_minimum_lifetime: bool = False,
    ) -> ReplaySSMOnlineReplanResult:
        if not math.isfinite(horizon_multiplier) or horizon_multiplier < 0:
            raise ValueError("replan horizon multiplier must be non-negative")
        candidate = self.price_controller.solve(
            problems=problems,
            planner_config=planner_config,
            hbm_budget_bytes=hbm_budget_bytes,
            dram_budget_bytes=dram_budget_bytes,
        )
        if current is None:
            migration = ReplaySSMPlanMigrationEstimate(0.0, 0)
            acceptance = ReplaySSMPlanAcceptanceDecision(
                accepted=True,
                reason="initial_plan",
                gross_benefit=0.0,
                net_benefit=0.0,
                relative_gain=0.0,
            )
        elif len(candidate.plans) == len(current.plans) and all(
            old.node_state == new.node_state and old.edge_mode == new.edge_mode
            for old, new in zip(current.plans, candidate.plans, strict=True)
        ):
            migration = ReplaySSMPlanMigrationEstimate(0.0, 0)
            acceptance = ReplaySSMPlanAcceptanceDecision(
                accepted=False,
                reason="unchanged",
                gross_benefit=0.0,
                net_benefit=0.0,
                relative_gain=0.0,
            )
        else:
            migration = migration_estimator(current.plans, candidate.plans)
            releases_resources = (
                candidate.usage.hbm_bytes + candidate.usage.dram_bytes
                < current.usage.hbm_bytes + current.usage.dram_bytes
            )
            if candidate.feasible and not current.feasible:
                acceptance = self._resource_decision(
                    "budget_recovery",
                    migration,
                    current_epoch=current_epoch,
                    last_switch_epoch=last_switch_epoch,
                    bypass_lifetime=True,
                )
            elif (
                releases_resources
                and candidate.predicted_restore_cost <= current.predicted_restore_cost
            ):
                acceptance = self._resource_decision(
                    "resource_reclaim",
                    migration,
                    current_epoch=current_epoch,
                    last_switch_epoch=last_switch_epoch,
                    bypass_lifetime=(memory_emergency or bypass_minimum_lifetime),
                )
            else:
                acceptance = self.plan_acceptance.evaluate(
                    ReplaySSMPlanTransitionEstimate(
                        old_restore_cost=current.predicted_restore_cost,
                        new_restore_cost=candidate.predicted_restore_cost,
                        horizon_hits=horizon_multiplier,
                        migration_cost=migration.cost,
                        migration_bytes=migration.bytes,
                    ),
                    current_epoch=current_epoch,
                    last_switch_epoch=last_switch_epoch,
                    memory_emergency=(memory_emergency or bypass_minimum_lifetime),
                )
        return ReplaySSMOnlineReplanResult(
            candidate=candidate,
            acceptance=acceptance,
            migration=migration,
        )

    def _resource_decision(
        self,
        accepted_reason: str,
        migration: ReplaySSMPlanMigrationEstimate,
        *,
        current_epoch: int,
        last_switch_epoch: int,
        bypass_lifetime: bool,
    ) -> ReplaySSMPlanAcceptanceDecision:
        config = self.plan_acceptance.config
        if migration.bytes > config.max_migration_bytes_per_epoch:
            reason = "migration_bytes"
        elif (
            not bypass_lifetime
            and current_epoch - last_switch_epoch < config.min_plan_lifetime_epochs
        ):
            reason = "minimum_lifetime"
        else:
            reason = accepted_reason
        return ReplaySSMPlanAcceptanceDecision(
            accepted=reason == accepted_reason,
            reason=reason,
            gross_benefit=0.0,
            net_benefit=-migration.cost,
            relative_gain=0.0,
        )
