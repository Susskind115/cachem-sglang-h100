"""Versioned planner-to-runtime contract for ConvReplay installation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from sglang.srt.mem_cache.convreplay_native_prefix import NativePrefix


PLAN_SCHEMA_VERSION = 1
STATE_LATTICE_STRIDE = 64
ARM_C_PAGE_TOKENS = 16
ARM_C_PAGES_PER_STATE = 8


class CaptureTrigger(str, Enum):
    NATURAL_PRODUCER = "NATURAL_PRODUCER"
    EXPLICIT_PREFLIGHT = "EXPLICIT_PREFLIGHT"


class InstallTiming(str, Enum):
    ON_PRODUCER_PASS = "ON_PRODUCER_PASS"
    AFTER_PRODUCER_ACK = "AFTER_PRODUCER_ACK"


class RestorePolicy(str, Enum):
    DISTINCT_ENDPOINT_ONCE = "DISTINCT_ENDPOINT_ONCE"
    PER_REQUEST = "PER_REQUEST"


class StatePromotionPolicy(str, Enum):
    PLANNER_SELECTED_ONLY = "PLANNER_SELECTED_ONLY"
    NEVER = "NEVER"


class RetirementPolicy(str, Enum):
    READER_DRAINED_GENERATION = "READER_DRAINED_GENERATION"
    IMMEDIATE_REPLACE = "IMMEDIATE_REPLACE"


class RollbackStrategy(str, Enum):
    SAFE_RECOMPUTE = "SAFE_RECOMPUTE"
    PREVIOUS_LAYOUT = "PREVIOUS_LAYOUT"


class RouteMethod(str, Enum):
    STATE_RECOMPUTE = "STATE_RECOMPUTE"
    CONVREPLAY_THEN_RECOMPUTE = "CONVREPLAY_THEN_RECOMPUTE"
    MATERIALIZED_STATE = "MATERIALIZED_STATE"


@dataclass(frozen=True)
class ConvReplayFactorSpan:
    factor_id: str
    source: int
    stop: int
    physical_pages: int

    @property
    def length(self) -> int:
        return self.stop - self.source

    @property
    def logical_pages(self) -> int:
        return (self.length + ARM_C_PAGE_TOKENS - 1) // ARM_C_PAGE_TOKENS

    def validate(self, state_positions: tuple[int, ...]) -> None:
        if not self.factor_id:
            raise ValueError("factor_id must be non-empty")
        if self.source not in state_positions:
            raise ValueError("Factor source must be a selected State")
        if self.stop <= self.source:
            raise ValueError("Factor stop must follow its source")
        if self.physical_pages != self.logical_pages:
            raise ValueError("physical Factor page accounting mismatch")


@dataclass(frozen=True)
class ConvReplayEndpointView:
    endpoint: int
    suffix_tokens: int
    route_method: RouteMethod
    source_state: int
    factor_id: str | None
    factor_stop: int | None
    residual_tokens: int
    expected_consumers: int

    def validate(self, factors: dict[str, ConvReplayFactorSpan]) -> None:
        if self.endpoint < 0 or self.suffix_tokens <= 0:
            raise ValueError("endpoint view has invalid endpoint/suffix")
        if self.expected_consumers <= 0:
            raise ValueError("endpoint view consumer count must be positive")
        if self.source_state < 0 or self.endpoint < self.source_state:
            raise ValueError("endpoint view source exceeds endpoint")
        if self.route_method is RouteMethod.MATERIALIZED_STATE:
            if self.source_state != self.endpoint or self.residual_tokens:
                raise ValueError("materialized endpoint must hit exactly")
            return
        if self.route_method is RouteMethod.STATE_RECOMPUTE:
            if self.factor_id is not None or self.factor_stop is not None:
                raise ValueError("State route cannot reference Factor")
            if self.residual_tokens != self.endpoint - self.source_state:
                raise ValueError("State route residual mismatch")
            return
        if self.factor_id is None or self.factor_stop is None:
            raise ValueError("ConvReplay route requires a Factor view")
        factor = factors.get(self.factor_id)
        if factor is None:
            raise ValueError("endpoint view references an unknown Factor")
        if not factor.source < self.factor_stop <= factor.stop:
            raise ValueError("Factor view stop is outside parent span")
        if self.source_state != factor.source:
            raise ValueError("ConvReplay route source must match Factor source")
        if self.residual_tokens != self.endpoint - self.factor_stop:
            raise ValueError("ConvReplay route residual mismatch")


@dataclass(frozen=True)
class ConvReplayExpectedBenefit:
    objective_mode: str
    planned_value_ms: float
    state_only_value_ms: float
    gain_ms: float
    active_tokens: int
    restore_once_ms: float

    def validate(self) -> None:
        if self.planned_value_ms < 0 or self.state_only_value_ms < 0:
            raise ValueError("benefit values must be non-negative")
        if self.active_tokens < 0 or self.restore_once_ms < 0:
            raise ValueError("benefit token/restore costs must be non-negative")


@dataclass(frozen=True)
class ConvReplayRollbackLayout:
    strategy: RollbackStrategy
    states: tuple[int, ...]
    retained_factor_ids: tuple[str, ...]


@dataclass(frozen=True)
class ConvReplayStateBinding:
    """Transient mapping from a planned lattice candidate to actual State b."""

    candidate: int
    actual: int | None


@dataclass(frozen=True)
class ConvReplayRuntimePlan:
    schema_version: int
    plan_id: str
    generation: int
    group_id: str
    prefix_identity: str | None
    anchor: int
    objective_mode: str
    memory_budget_state_equivalents: float
    selected_lattice_states: tuple[int, ...]
    factors: tuple[ConvReplayFactorSpan, ...]
    endpoint_views: tuple[ConvReplayEndpointView, ...]
    capture_trigger: CaptureTrigger
    install_timing: InstallTiming
    restore_policy: RestorePolicy
    state_promotion_policy: StatePromotionPolicy
    retirement_policy: RetirementPolicy
    rollback: ConvReplayRollbackLayout
    expected_benefit: ConvReplayExpectedBenefit
    cost_table_revision: str
    state_bindings: tuple[ConvReplayStateBinding, ...] = ()
    native_prefix_mode: bool = False
    prefix_target: NativePrefix | None = None

    def validate(self) -> None:
        if self.schema_version != PLAN_SCHEMA_VERSION:
            raise ValueError("unsupported ConvReplay plan schema version")
        if self.generation < 0:
            raise ValueError("plan generation must be non-negative")
        if not self.plan_id or not self.group_id:
            raise ValueError("plan identity fields must be non-empty")
        if self.native_prefix_mode:
            actual_anchor = next(
                (binding.actual for binding in self.state_bindings
                 if binding.candidate == self.anchor and binding.actual is not None),
                self.anchor,
            )
            if (self.prefix_identity is not None
                    or not isinstance(self.prefix_target, NativePrefix)
                    or len(self.prefix_target) < actual_anchor):
                raise ValueError("native plan requires its actual prefix relation")
        elif not isinstance(self.prefix_identity, str) or not self.prefix_identity or self.prefix_target is not None:
            raise ValueError("legacy plan requires a content identity string")
        if not self.selected_lattice_states or self.selected_lattice_states[0] != self.anchor:
            raise ValueError("first selected State must be the group anchor")
        if list(self.selected_lattice_states) != sorted(set(self.selected_lattice_states)):
            raise ValueError("selected States must be sorted and unique")
        for position in self.selected_lattice_states:
            if position < self.anchor or (position - self.anchor) % STATE_LATTICE_STRIDE:
                raise ValueError("selected States must lie on the 64-token lattice")
        candidates = set(self.selected_lattice_states)
        bindings = {binding.candidate: binding.actual for binding in self.state_bindings}
        if not set(bindings).issubset(candidates):
            raise ValueError("State binding references an unselected candidate")
        actuals = [actual for actual in bindings.values() if actual is not None]
        if len(actuals) != len(set(actuals)):
            raise ValueError("actual State bindings must be unique")
        for candidate, actual in bindings.items():
            if actual is None:
                continue
            if actual <= 0 or (actual + STATE_LATTICE_STRIDE - 1) // STATE_LATTICE_STRIDE \
                    * STATE_LATTICE_STRIDE != candidate:
                raise ValueError("actual State does not belong to its candidate cell")
        if self.memory_budget_state_equivalents < self.used_memory_state_equivalents:
            raise ValueError("plan memory exceeds its budget")

        factor_ids: set[str] = set()
        factors: dict[str, ConvReplayFactorSpan] = {}
        for factor in self.factors:
            factor.validate(self.selected_lattice_states)
            if factor.factor_id in factor_ids:
                raise ValueError("duplicate Factor id")
            factor_ids.add(factor.factor_id)
            factors[factor.factor_id] = factor
        endpoint_views: set[tuple[int, int]] = set()
        for view in self.endpoint_views:
            view.validate(factors)
            view_key = (view.endpoint, view.suffix_tokens)
            if view_key in endpoint_views:
                raise ValueError("duplicate endpoint/suffix view")
            endpoint_views.add(view_key)
        retained = set(self.rollback.retained_factor_ids)
        if not retained.issubset(factor_ids):
            raise ValueError("rollback references an unknown Factor")
        if self.restore_policy is RestorePolicy.PER_REQUEST:
            raise ValueError("production plans must restore each endpoint once")
        self.expected_benefit.validate()
        if not self.cost_table_revision:
            raise ValueError("cost_table_revision is required")

    @property
    def physical_factor_pages(self) -> int:
        return sum(factor.physical_pages for factor in self.factors)

    @property
    def used_memory_state_equivalents(self) -> float:
        return len(self.selected_lattice_states) + (
            self.physical_factor_pages / ARM_C_PAGES_PER_STATE
        )


@dataclass(frozen=True)
class ConvReplayPlanEnvelope:
    schema_version: int
    generation: int
    plans: tuple[ConvReplayRuntimePlan, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.schema_version != PLAN_SCHEMA_VERSION:
            raise ValueError("unsupported ConvReplay envelope schema version")
        group_ids: set[str] = set()
        plan_ids: set[str] = set()
        for plan in self.plans:
            plan.validate()
            if plan.generation != self.generation:
                raise ValueError("all TP ranks must consume one plan generation")
            if plan.group_id in group_ids:
                raise ValueError("duplicate group plan in envelope")
            if plan.plan_id in plan_ids:
                raise ValueError("duplicate plan id in envelope")
            group_ids.add(plan.group_id)
            plan_ids.add(plan.plan_id)


@dataclass
class ConvReplayPlanCatalog:
    """Generation-ordered local view shared identically by every TP rank."""

    generation: int = -1
    plans: dict[str, ConvReplayRuntimePlan] = field(default_factory=dict)

    def apply(self, envelope: ConvReplayPlanEnvelope) -> None:
        envelope.validate()
        if envelope.generation <= self.generation:
            raise ValueError(
                f"stale ConvReplay plan generation {envelope.generation}; "
                f"active generation is {self.generation}"
            )
        self.generation = envelope.generation
        self.plans = {plan.group_id: plan for plan in envelope.plans}


def _load_enum(data: dict[str, Any], key: str, enum_type: type) -> Any:
    return enum_type(data[key])


def plan_from_dict(data: dict[str, Any]) -> ConvReplayRuntimePlan:
    if data.get("native_prefix_mode", False):
        raise ValueError("Native plans require object/pickle transport, not the legacy wire format")
    rollback_data = data["rollback"]
    benefit_data = data["expected_benefit"]
    return ConvReplayRuntimePlan(
        schema_version=int(data["schema_version"]),
        plan_id=data["plan_id"],
        generation=int(data["generation"]),
        group_id=data["group_id"],
        prefix_identity=data["prefix_identity"],
        native_prefix_mode=data.get("native_prefix_mode", False),
        anchor=int(data["anchor"]),
        objective_mode=data["objective_mode"],
        memory_budget_state_equivalents=float(
            data["memory_budget_state_equivalents"]
        ),
        selected_lattice_states=tuple(data["selected_lattice_states"]),
        state_bindings=tuple(
            ConvReplayStateBinding(**item) for item in data.get("state_bindings", ())
        ),
        factors=tuple(
            ConvReplayFactorSpan(**item) for item in data["factors"]
        ),
        endpoint_views=tuple(
            ConvReplayEndpointView(
                endpoint=int(item["endpoint"]),
                suffix_tokens=int(item["suffix_tokens"]),
                route_method=RouteMethod(item["route_method"]),
                source_state=int(item["source_state"]),
                factor_id=item.get("factor_id"),
                factor_stop=(
                    int(item["factor_stop"])
                    if item.get("factor_stop") is not None
                    else None
                ),
                residual_tokens=int(item["residual_tokens"]),
                expected_consumers=int(item["expected_consumers"]),
            )
            for item in data["endpoint_views"]
        ),
        capture_trigger=_load_enum(data, "capture_trigger", CaptureTrigger),
        install_timing=_load_enum(data, "install_timing", InstallTiming),
        restore_policy=_load_enum(data, "restore_policy", RestorePolicy),
        state_promotion_policy=_load_enum(
            data, "state_promotion_policy", StatePromotionPolicy
        ),
        retirement_policy=_load_enum(data, "retirement_policy", RetirementPolicy),
        rollback=ConvReplayRollbackLayout(
            strategy=RollbackStrategy(rollback_data["strategy"]),
            states=tuple(rollback_data["states"]),
            retained_factor_ids=tuple(rollback_data["retained_factor_ids"]),
        ),
        expected_benefit=ConvReplayExpectedBenefit(
            objective_mode=benefit_data["objective_mode"],
            planned_value_ms=float(benefit_data["planned_value_ms"]),
            state_only_value_ms=float(benefit_data["state_only_value_ms"]),
            gain_ms=float(benefit_data["gain_ms"]),
            active_tokens=int(benefit_data["active_tokens"]),
            restore_once_ms=float(benefit_data["restore_once_ms"]),
        ),
        cost_table_revision=data["cost_table_revision"],
    )


def envelope_from_dict(data: dict[str, Any]) -> ConvReplayPlanEnvelope:
    return ConvReplayPlanEnvelope(
        schema_version=int(data["schema_version"]),
        generation=int(data["generation"]),
        plans=tuple(plan_from_dict(item) for item in data["plans"]),
    )


def plan_wire(plan: ConvReplayRuntimePlan) -> dict[str, Any]:
    if plan.native_prefix_mode or plan.prefix_target is not None:
        raise ValueError("Native plans require object/pickle transport, not the legacy wire format")
    return asdict(plan)


def envelope_wire(envelope: ConvReplayPlanEnvelope) -> dict[str, Any]:
    if any(plan.native_prefix_mode or plan.prefix_target is not None for plan in envelope.plans):
        raise ValueError("Native plans require object/pickle transport, not the legacy wire format")
    return asdict(envelope)


def stable_plan_id(*parts: Any) -> str:
    payload = json.dumps(parts, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def stable_prefix_identity(group: dict[str, Any]) -> str:
    payload = json.dumps(group, separators=(",", ":"), sort_keys=True)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()
