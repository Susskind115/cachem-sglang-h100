"""Past-only ConvReplay plan discovery for strict-online serving."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from sglang.srt.mem_cache.convreplay_runtime_plan import (
    ARM_C_PAGE_TOKENS,
    ARM_C_PAGES_PER_STATE,
    CaptureTrigger,
    ConvReplayEndpointView,
    ConvReplayExpectedBenefit,
    ConvReplayFactorSpan,
    ConvReplayPlanEnvelope,
    ConvReplayRuntimePlan,
    ConvReplayRollbackLayout,
    InstallTiming,
    PLAN_SCHEMA_VERSION,
    RestorePolicy,
    RetirementPolicy,
    RollbackStrategy,
    RouteMethod,
    StatePromotionPolicy,
    stable_plan_id,
)


STATE_STRIDE = 64
MIN_JOIN_TOKENS = 512
MIN_JOIN_COVERAGE = 0.75
FACTOR_STABILITY_THRESHOLD = 3


def _token_hash(tokens: list[int]) -> str:
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(int(token).to_bytes(8, "little", signed=False))
    return digest.hexdigest()


def _prefix_hash(tokens: list[int], length: int) -> str:
    return "sha256:" + _token_hash(tokens[:length])


def _lcp(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


@dataclass
class _OnlineFamily:
    family_id: str
    join_key: str
    common_prefix: list[int]
    request_count: int = 0
    unique_variant_count: int = 0
    exact_repeat_count: int = 0
    state_endpoints: set[int] = field(default_factory=set)
    suffix_counts: dict[int, int] = field(default_factory=dict)
    observed_endpoint: int = 0
    consumer_floor: int | None = None
    endpoint_stable_streak: int = 0
    last_endpoint: int | None = None

    @property
    def repeated(self) -> bool:
        return self.unique_variant_count >= 2 or self.exact_repeat_count >= 1


class ConvReplayOnlinePlanner:
    """Build generation-ordered plans from already arrived token prefixes.

    A State source is admitted only at a 64-token position crossed by a real
    completed request. This avoids inventing an unexecuted lattice State. Factor
    spans are admitted only after a repeated family endpoint remains stable for
    three consecutive arrivals.
    """

    def __init__(
        self, *, max_families: int = 96, enable_factors: bool = True
    ):
        self.max_families = max_families
        self.enable_factors = enable_factors
        self.generation = -1
        self.families: dict[str, _OnlineFamily] = {}
        self._family_by_prompt: dict[str, str] = {}
        self._join_keys: dict[str, list[str]] = {}
        self.last_event: dict | None = None

    @staticmethod
    def _join_key(tokens: list[int]) -> str:
        return _token_hash(tokens[:MIN_JOIN_TOKENS])

    def _candidate_family(self, tokens: list[int]) -> tuple[_OnlineFamily | None, int, float]:
        if len(tokens) < MIN_JOIN_TOKENS:
            return None, 0, 0.0
        key = self._join_key(tokens)
        best = None
        best_match = 0
        best_coverage = 0.0
        for family_id in self._join_keys.get(key, ()):
            family = self.families[family_id]
            match = _lcp(family.common_prefix, tokens)
            coverage = match / min(len(family.common_prefix), len(tokens))
            if match < MIN_JOIN_TOKENS or coverage < MIN_JOIN_COVERAGE:
                continue
            if match > best_match or (match == best_match and coverage > best_coverage):
                best = family
                best_match = match
                best_coverage = coverage
        return best, best_match, best_coverage

    def _create_family(self, tokens: list[int]) -> _OnlineFamily:
        digest = hashlib.sha256(self._join_key(tokens).encode()).hexdigest()[:16]
        family_id = f"online-{digest}"
        if family_id in self.families:
            raise RuntimeError("online family identity collision")
        family = _OnlineFamily(
            family_id=family_id,
            join_key=self._join_key(tokens),
            common_prefix=list(tokens),
            observed_endpoint=len(tokens),
            endpoint_stable_streak=0,
        )
        self.families[family_id] = family
        self._join_keys.setdefault(self._join_key(tokens), []).append(family_id)
        if len(self.families) > self.max_families:
            victim = min(
                self.families.values(),
                key=lambda item: (item.request_count, item.observed_endpoint),
            )
            self.families.pop(victim.family_id)
            self._join_keys[victim.join_key].remove(victim.family_id)
        return family

    def _build_plan(self, family: _OnlineFamily) -> ConvReplayRuntimePlan | None:
        lattice_source = (
            family.observed_endpoint // STATE_STRIDE
        ) * STATE_STRIDE
        endpoints = sorted(
            endpoint
            for endpoint in family.state_endpoints
            if endpoint <= family.observed_endpoint
        )
        if lattice_source > 0 and not endpoints:
            endpoints = [lattice_source]
        if not endpoints:
            return None
        source = endpoints[-1]
        endpoint = family.observed_endpoint
        factor = (
            endpoint > source
            and family.repeated
            and family.endpoint_stable_streak >= FACTOR_STABILITY_THRESHOLD
            and self.enable_factors
        )
        views: list[ConvReplayEndpointView] = []
        factors: list[ConvReplayFactorSpan] = []
        method = RouteMethod.MATERIALIZED_STATE
        factor_id: str | None = None
        factor_stop: int | None = None
        if factor:
            factor_id = f"g{family.family_id}"
            factor_stop = endpoint
            length = endpoint - source
            factors.append(
                ConvReplayFactorSpan(
                    factor_id=factor_id,
                    source=source,
                    stop=endpoint,
                    physical_pages=(
                        length + ARM_C_PAGE_TOKENS - 1
                    )
                    // ARM_C_PAGE_TOKENS,
                )
            )
            method = RouteMethod.CONVREPLAY_THEN_RECOMPUTE

        for suffix_tokens, consumers in sorted(family.suffix_counts.items()):
            if suffix_tokens <= 0:
                continue
            view_endpoint = factor_stop if factor else source
            views.append(
                ConvReplayEndpointView(
                    endpoint=view_endpoint,
                    suffix_tokens=suffix_tokens,
                    route_method=method,
                    source_state=source,
                    factor_id=factor_id,
                    factor_stop=factor_stop,
                    residual_tokens=0,
                    expected_consumers=consumers,
                )
            )
            if factor:
                # Keep a State fallback so the first arrival after Factor
                # promotion can bind the source prefix and install the Factor.
                state_suffix_tokens = endpoint + suffix_tokens - source
                views.append(
                    ConvReplayEndpointView(
                        endpoint=source,
                        suffix_tokens=state_suffix_tokens,
                        route_method=RouteMethod.MATERIALIZED_STATE,
                        source_state=source,
                        factor_id=None,
                        factor_stop=None,
                        residual_tokens=0,
                        expected_consumers=consumers,
                    )
                )
        used_memory = 1 + sum(
            item.physical_pages for item in factors
        ) / ARM_C_PAGES_PER_STATE
        prefix_identity = _prefix_hash(family.common_prefix, endpoint)
        active_tokens = sum(family.suffix_counts.values())
        return ConvReplayRuntimePlan(
            schema_version=PLAN_SCHEMA_VERSION,
            plan_id=stable_plan_id(
                self.generation + 1,
                family.family_id,
                "strict-online",
                (source,),
                tuple((item.source, item.stop) for item in factors),
            ),
            generation=self.generation + 1,
            group_id=family.family_id,
            prefix_identity=prefix_identity,
            anchor=source,
            objective_mode="strict-online",
            memory_budget_state_equivalents=float(used_memory),
            selected_lattice_states=(source,),
            factors=tuple(factors),
            endpoint_views=tuple(views),
            capture_trigger=(
                CaptureTrigger.NATURAL_PRODUCER
                if factors
                else CaptureTrigger.EXPLICIT_PREFLIGHT
            ),
            install_timing=(
                InstallTiming.ON_PRODUCER_PASS
                if factors
                else InstallTiming.AFTER_PRODUCER_ACK
            ),
            restore_policy=RestorePolicy.DISTINCT_ENDPOINT_ONCE,
            state_promotion_policy=StatePromotionPolicy.PLANNER_SELECTED_ONLY,
            retirement_policy=RetirementPolicy.READER_DRAINED_GENERATION,
            rollback=ConvReplayRollbackLayout(
                strategy=RollbackStrategy.SAFE_RECOMPUTE,
                states=(source,),
                retained_factor_ids=(),
            ),
            expected_benefit=ConvReplayExpectedBenefit(
                objective_mode="strict-online",
                planned_value_ms=0.0,
                state_only_value_ms=0.0,
                gain_ms=0.0,
                active_tokens=active_tokens,
                restore_once_ms=0.0,
            ),
            cost_table_revision="online-v1",
        )

    def observe(self, tokens: list[int]) -> ConvReplayPlanEnvelope | None:
        """Observe one arrived request and return an updated plan envelope."""
        prompt_hash = _token_hash(tokens)
        exact_repeat = prompt_hash in self._family_by_prompt
        if exact_repeat:
            family = self.families[self._family_by_prompt[prompt_hash]]
        else:
            family, _, _ = self._candidate_family(tokens)
            if family is None:
                family = self._create_family(tokens)
            else:
                old_prefix = family.common_prefix
                match = _lcp(old_prefix, tokens)
                if family.consumer_floor is None:
                    if match == len(old_prefix) and len(tokens) > match:
                        # The first longer arrival establishes the consumer
                        # endpoint above a natural seed State.
                        family.common_prefix = list(tokens)
                        family.consumer_floor = len(tokens)
                    else:
                        family.common_prefix = old_prefix[:match]
                        family.consumer_floor = match
                else:
                    endpoint = min(family.consumer_floor, match)
                    family.common_prefix = old_prefix[:endpoint]

        family.request_count += 1
        family.exact_repeat_count += exact_repeat
        if not exact_repeat:
            family.unique_variant_count += 1
            self._family_by_prompt[prompt_hash] = family.family_id

        endpoint = len(family.common_prefix)
        if family.last_endpoint is not None and family.last_endpoint != endpoint:
            family.suffix_counts = {}
        family.endpoint_stable_streak = (
            family.endpoint_stable_streak + 1
            if family.last_endpoint == endpoint
            else 0
        )
        family.last_endpoint = endpoint
        family.observed_endpoint = endpoint
        family.state_endpoints = {
            item for item in family.state_endpoints if item <= endpoint
        }
        if len(tokens) % STATE_STRIDE == 0 and len(tokens) <= endpoint:
            family.state_endpoints.add(len(tokens))
        family.suffix_counts[len(tokens) - endpoint] = (
            family.suffix_counts.get(len(tokens) - endpoint, 0) + 1
        )
        available_sources = sorted(
            position
            for position in family.state_endpoints
            if position <= family.observed_endpoint
        )
        if not available_sources:
            fallback = (
                family.observed_endpoint // STATE_STRIDE
            ) * STATE_STRIDE
            if fallback > 0:
                available_sources.append(fallback)
        self.last_event = {
            "family_id": family.family_id,
            "observed_endpoint": family.observed_endpoint,
            "source": available_sources[-1] if available_sources else 0,
        }

        plans = []
        for candidate in self.families.values():
            plan = self._build_plan(candidate)
            if plan is not None:
                plans.append(plan)
        if not plans:
            return None
        self.generation += 1
        envelope = ConvReplayPlanEnvelope(
            schema_version=PLAN_SCHEMA_VERSION,
            generation=self.generation,
            plans=tuple(plans),
        )
        envelope.validate()
        return envelope
