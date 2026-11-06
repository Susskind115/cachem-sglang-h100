"""Past-only ConvReplay plan discovery for strict-online serving."""

from __future__ import annotations

import hashlib
import time
from array import array
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence

from sglang.srt.mem_cache.convreplay_demand_profile import GroupDemandProfile
from sglang.srt.mem_cache.convreplay_identity import (
    canonical_prefix_identity,
    prefix_identity_mode,
)
from sglang.srt.mem_cache.convreplay_native_prefix import NativePrefix
from sglang.srt.mem_cache.convreplay_global_allocator import (
    allocate_options_exact,
    layout_key as portfolio_layout_key,
)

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
    ConvReplayStateBinding,
    InstallTiming,
    PLAN_SCHEMA_VERSION,
    RestorePolicy,
    RetirementPolicy,
    RollbackStrategy,
    RouteMethod,
    StatePromotionPolicy,
    stable_plan_id,
)
from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput,
    LayoutOption,
    RESTORE_CURVE,
    UnifiedFamilyStats,
    UnifiedPlannerConfig,
    UnifiedRuntimeFamily,
    UnifiedValuePlanner,
    allocate_options_globally,
)
from sglang.srt.utils import logger


STATE_STRIDE = 64
MIN_JOIN_TOKENS = 512
MIN_JOIN_COVERAGE = 0.75
FACTOR_STABILITY_THRESHOLD = 3
NATIVE_HISTORY_LIMIT = 16


def _token_hash(tokens: list[int]) -> str:
    return canonical_prefix_identity(tokens).removeprefix("sha256:")


def _prefix_hash(tokens: list[int], length: int) -> str:
    return canonical_prefix_identity(tokens[:length])


def _lcp(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


@dataclass
class _OnlineFamily:
    family_id: str
    join_key: object
    common_prefix: list[int]
    request_count: int = 0
    unique_variant_count: int = 0
    exact_repeat_count: int = 0
    state_endpoints: set[int] = field(default_factory=set)
    suffix_counts: dict[int, int] = field(default_factory=dict)
    endpoint_suffix_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    prompt_lengths: list[int] = field(default_factory=list)
    observed_endpoint: int = 0
    consumer_floor: int | None = None
    endpoint_stable_streak: int = 0
    last_endpoint: int | None = None
    native_history: list[int] = field(default_factory=list)
    natural_tail_source: int = 0
    speculative_tail_source: int = 0
    prefer_exact_tail: bool = False
    planning_prefix: list[int] | None = None
    last_overlap_tokens: int | None = None
    overlap_miss_count: int = 0
    overlap_unavailable_count: int = 0
    overlap_stop_counts: dict[str, int] = field(default_factory=dict)
    demand_profile: GroupDemandProfile | None = None
    native_namespace: str | None = None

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

    use_native_sequence_identity = False
    use_ready_prefix_inheritance = False

    def __init__(
        self,
        *,
        budget_state_equivalents: int = 96,
        enable_factors: bool = True,
        policy: str = "conservative",
        min_join_tokens: int = MIN_JOIN_TOKENS,
        demand_decay: float = 0.99,
        max_factor_tokens: int | None = None,
        refresh_interval: int = 1,
        refresh_warmup_requests: int = 8,
        global_allocator: str = "dp",
        ab_cost_path: str | None = None,
        async_planning: bool = False,
        native_prefix_mode: bool = False,
        runtime_plan_reuse: bool = False,
        demand_config=None,
    ):
        if min_join_tokens <= 0:
            raise ValueError("min_join_tokens must be positive")
        if budget_state_equivalents < 0:
            raise ValueError("budget_state_equivalents must be non-negative")
        if not 0 < demand_decay <= 1:
            raise ValueError("demand decay must lie in (0, 1]")
        if refresh_interval < 1 or refresh_warmup_requests < 0:
            raise ValueError("planning interval must be positive and warmup nonnegative")
        if refresh_interval != 1 and policy != "unified":
            raise ValueError("periodic planning requires the unified policy")
        self.refresh_interval = refresh_interval
        if global_allocator not in ("dp", "greedy"):
            raise ValueError("global allocator must be dp or greedy")
        self.global_allocator = global_allocator
        self._global_layouts = {}
        self.last_allocation_ms = 0.0
        self.refresh_warmup_requests = refresh_warmup_requests
        self._last_refresh_counts = {}
        self._refresh_inputs = {}
        self._selected_sources = {}
        self.refresh_count = 0
        self.deferred_count = 0
        self.budget_state_equivalents = budget_state_equivalents
        self.min_join_tokens = min_join_tokens
        self.demand_decay = demand_decay
        self.enable_factors = enable_factors
        self.native_prefix_mode = native_prefix_mode
        self._observation_namespace = None
        self._native_family_serial = 0
        self.generation = -1
        self.families: dict[str, _OnlineFamily] = {}
        self._global_common_prefix: list[int] = []
        self._global_request_count = 0
        self._global_endpoint_suffix_counts: dict[tuple[int, int], int] = {}
        self._frontier_options_cache: dict[str, list[LayoutOption]] = {}
        self._frontier_producer_keys: set[tuple[str, tuple[int, ...], tuple[tuple[int, int, int], ...]]] = set()
        self._discovered_frontier: _OnlineFamily | None = None
        self._frontier_updated_generation = -2
        self._family_by_prompt: dict[str, str] = {}
        self._join_keys: dict[str, list[str]] = {}
        self.last_event: dict | None = None
        self.last_family_options = ()
        self._unified_options_cache: dict[str, list[LayoutOption]] = {}
        self._runtime_inventory_keys: dict[str, tuple] = {}
        self._plan_inventory_keys: dict[tuple, tuple] = {}
        self._unified_plan_cache: dict[
            tuple[str, tuple[int, ...], tuple[tuple[int, int, int], ...]],
            ConvReplayRuntimePlan,
        ] = {}
        if policy not in ("conservative", "unified"):
            raise ValueError(f"unknown online planner policy: {policy}")
        self.policy = policy
        self._unified_planner = (
            UnifiedValuePlanner(
                restore_table=RESTORE_CURVE,
                config=UnifiedPlannerConfig(
                    enable_factors=enable_factors,
                    factor_generation="cross" if enable_factors else "prefix",
                    global_budget_state_equivalents=budget_state_equivalents,
                    prior_support_lattices=16,
                    max_factor_tokens=max_factor_tokens,
                ),
            )
            if policy == "unified"
            else None
        )
        self._ab_planner = None
        self.async_planning = async_planning
        self.ab_cost_path = ab_cost_path
        self._async_pending = None
        self._async_epoch = 0
        self._async_revision = 0
        self._async_applied = 0
        self._async_observed = 0
        self.async_stats = dict(applied=0, discarded=0, solve_ms=0.0, main_ms=0.0, last_age_requests=0)
        self._runtime_plan_reuse_enabled = runtime_plan_reuse
        if runtime_plan_reuse:
            self._runtime_plan_reuse = {
                "groups": {}, "stats": dict(hits=0, misses=0, builds=0, calls=0),
            }
        if async_planning and ab_cost_path is None:
            raise ValueError("Async planning requires the A/B planner")
        if ab_cost_path is not None:
            if self._unified_planner is None or global_allocator != "dp":
                raise ValueError("A/B online planning requires unified policy and global DP")
            from sglang.srt.mem_cache.convreplay_ab_planner import ABIntervalPlanner

            self._ab_planner = ABIntervalPlanner(
                self._unified_planner, ab_cost_path, demand_config=demand_config
            )

    def invalidate_async(self):
        self._async_epoch += 1
        self._async_pending = None
        self._last_refresh_counts.clear()
        if getattr(self, "_runtime_plan_reuse_enabled", False):
            self._runtime_plan_reuse["groups"].clear()

    def accept_async(self, result):
        if getattr(self, "_deferix_runtime", None) is not None:
            from sglang.srt.mem_cache.full_factor.planner_runtime import accept_result

            observer = getattr(self._deferix_runtime, "_deferix_observer", None)
            envelope = (observer.measure("accept", accept_result, self, result)
                        if observer is not None else accept_result(self, result))
            self._last_demand_worker_report = dict(
                revision=result.get("revision"), accepted=envelope is not None,
                groups=result.get("demand_posterior_diagnostics", {}))
            return envelope
        return self._accept_async_runtime(result)

    def _accept_async_runtime(self, result):
        if (result["epoch"] != self._async_epoch
            or result["revision"] <= self._async_applied
            or result["budget"] != self.budget_state_equivalents):
            self.async_stats["discarded"] += 1
            return None
        allocation = result["allocation"]
        if sum(o.resource_eighths for o in allocation.values()) > 8*self.budget_state_equivalents:
            raise ValueError("Async layout exceeds the current budget")
        families = dict(self.families)
        if self._discovered_frontier is not None:
            families[self._discovered_frontier.family_id] = self._discovered_frontier
        accepted, plans = {}, []
        for group, option in allocation.items():
            family = families.get(group)
            if family is None or not option.states:
                continue
            stop = max((*option.states, *(f.stop for f in option.factors)))
            prefix = family.planning_prefix or family.common_prefix
            previous = result["prefixes"][group]
            if stop > len(prefix) or stop > len(previous):
                continue
            if self.native_prefix_mode:
                if not isinstance(previous, NativePrefix) or not previous.prefix(stop).matches(
                    NativePrefix.from_tokens(prefix, stop, family.native_namespace)
                ):
                    continue
            elif isinstance(previous, NativePrefix) or tuple(prefix[:stop]) != previous[:stop]:
                continue
            logical_states = None
            lattice_by_group = result.get("state_lattice")
            if isinstance(lattice_by_group, dict):
                logical_states = lattice_by_group.get(group)
            plan = self._build_unified_plan(
                family, option, logical_states=logical_states
            )
            if plan is not None:
                plans.append(plan)
                accepted[group] = option
        envelope = ConvReplayPlanEnvelope(schema_version=PLAN_SCHEMA_VERSION,
                                          generation=self.generation+1, plans=tuple(plans))
        envelope.validate()
        self.generation += 1
        self._async_applied = result["revision"]
        self._global_layouts = {group: portfolio_layout_key(o) for group,o in accepted.items()}
        self._selected_sources = {group: max(o.states) for group,o in accepted.items()}
        self.last_family_options = ()
        self.async_stats["applied"] += 1
        self.async_stats["solve_ms"] += result["solve_ms"]
        self.async_stats["last_age_requests"] = self._async_observed-result["observed"]
        return envelope

    def _join_key(self, tokens: list[int]):
        if self.native_prefix_mode:
            # This is the existing fixed-size join bucket, not a full-prefix
            # digest. Namespace is part of both bucketing and exact relations.
            return self._observation_namespace, tuple(tokens[:self.min_join_tokens])
        return _token_hash(tokens[:self.min_join_tokens])

    def _native_family_id(self, *, frontier=False):
        self._native_family_serial += 1
        kind = "online-frontier-native" if frontier else "online-native"
        return f"{kind}-{self._native_family_serial:016d}"

    def _plan_prefix(self, family, tokens, endpoint):
        if self.native_prefix_mode:
            return NativePrefix.from_tokens(tokens, namespace=family.native_namespace)
        return _prefix_hash(tokens, endpoint)

    def _candidate_family(self, tokens: list[int]) -> tuple[_OnlineFamily | None, int, float]:
        if len(tokens) < self.min_join_tokens:
            return None, 0, 0.0
        key = self._join_key(tokens)
        best = None
        best_match = 0
        best_coverage = 0.0
        for family_id in self._join_keys.get(key, ()):
            family = self.families[family_id]
            match = _lcp(family.common_prefix, tokens)
            coverage = match / min(len(family.common_prefix), len(tokens))
            if match < self.min_join_tokens or coverage < MIN_JOIN_COVERAGE:
                continue
            if match > best_match or (match == best_match and coverage > best_coverage):
                best = family
                best_match = match
                best_coverage = coverage
        return best, best_match, best_coverage

    def record_native_depth(self, family_id: str, native_depth: int) -> None:
        """Record the actual native prefix depth after UnifiedTree matching."""
        family = self.families.get(family_id)
        if family is None:
            return
        native_depth = max(0, int(native_depth))
        family.native_history.append(native_depth)
        del family.native_history[:-NATIVE_HISTORY_LIMIT]

    def capture_prefix_matches(self, family_id: str, tokens, endpoint: int) -> bool:
        """A branch plan must never install another branch's State or Factors."""
        family = self.families.get(family_id)
        if family is None or family.planning_prefix is None:
            return True
        return (
            tokens is not None
            and endpoint <= len(tokens)
            and endpoint <= len(family.planning_prefix)
            and family.planning_prefix[:endpoint] == list(tokens[:endpoint])
        )

    def native_route_floor(self, family_id: str) -> int:
        family = self.families.get(family_id)
        if family is None or not family.native_history:
            return 0
        return int(family.native_history[-1])

    def route_endpoint_allowed(self, family_id: str, endpoint: int) -> bool:
        return int(endpoint) >= self.native_route_floor(family_id)

    def _create_family(self, tokens: list[int]) -> _OnlineFamily:
        if self.native_prefix_mode:
            family_id = self._native_family_id()
        else:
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
            natural_tail_source=self._natural_tail_source(len(tokens)),
            speculative_tail_source=self._speculative_tail_source(len(tokens)),
            native_namespace=self._observation_namespace if self.native_prefix_mode else None,
        )
        self.families[family_id] = family
        self._join_keys.setdefault(self._join_key(tokens), []).append(family_id)
        return family

    def _tree_observation_family(self, tokens, evidence):
        """Keep one content-consistent planning spine per observed branch.

        This consults only family representatives in the existing join index,
        never walks the cache again or compares every historical request.
        """
        best = None
        best_match = -1
        for family_id in self._join_keys.get(self._join_key(tokens), ()):
            family = self.families[family_id]
            spine = family.planning_prefix
            if spine is None:
                continue
            match = _lcp(spine, tokens)
            if match < min(self.min_join_tokens, len(spine), len(tokens)):
                continue
            # A deeper overlap on a different suffix needs its own content identity.
            if (
                evidence.has_overlap
                and evidence.matched_tokens > match
                and match < len(spine)
            ):
                continue
            if match > best_match:
                best, best_match = family, match
        if best is None:
            prefix = list(
                tokens[: evidence.matched_tokens]
                if evidence.exact and evidence.matched_tokens >= self.min_join_tokens
                else tokens
            )
            join_key = self._join_key(tokens)
            if self.native_prefix_mode:
                family_id = self._native_family_id()
            else:
                digest = hashlib.sha256(
                    (join_key + ":" + _token_hash(prefix)).encode()
                ).hexdigest()[:16]
                family_id = f"online-{digest}"
            best = self.families.get(family_id)
            if best is None:
                best = _OnlineFamily(
                    family_id=family_id,
                    join_key=join_key,
                    common_prefix=list(prefix),
                    planning_prefix=prefix,
                    native_namespace=self._observation_namespace if self.native_prefix_mode else None,
                )
                self.families[family_id] = best
                self._join_keys.setdefault(join_key, []).append(family_id)
                if self.use_native_sequence_identity and type(tokens) is array and tokens.typecode == "q":
                    # This owned list contains standard ints; native adaptation
                    # still checks uint32 bounds when an identity is needed.
                    best._integer_planning_prefix = prefix
            best_match = _lcp(best.planning_prefix, tokens)
        else:
            spine = best.planning_prefix
            if best_match == len(spine):
                # A censored extension supplies capture candidates, not an
                # empirical claim that its suffix will be reused.
                limit = evidence.matched_tokens if evidence.exact else len(tokens)
                if limit > len(spine):
                    best.planning_prefix = list(tokens[:limit])
                    if self.use_native_sequence_identity and type(tokens) is array and tokens.typecode == "q":
                        best._integer_planning_prefix = best.planning_prefix
                        if (self.use_ready_prefix_inheritance
                                and getattr(best, "_ready_identity_source", None) is spine):
                            # The existing full-spine LCP proves every old
                            # position unchanged, including skipped captures.
                            best._ready_identity_source = best.planning_prefix
                    self._unified_options_cache.pop(best.family_id, None)
        best.common_prefix = best.common_prefix[: _lcp(best.common_prefix, tokens)]
        # This remains a capture-candidate hint; measured demand uses the tree's
        # overlap directly, including positive tree-end and bounded matches.
        endpoint = (
            evidence.matched_tokens
            if evidence.exact
            else _lcp(best.planning_prefix, tokens)
        )
        return best, endpoint

    @staticmethod
    def _natural_tail_source(prefix_length: int) -> int:
        source = prefix_length // STATE_STRIDE * STATE_STRIDE
        return max(0, source)

    def _frontier_family(self, current: _OnlineFamily) -> _OnlineFamily | None:
        """Build a frontier candidate from mature families plus the current one."""
        if (self.native_prefix_mode and self._discovered_frontier is not None
                and self._discovered_frontier.native_namespace != current.native_namespace):
            self._discovered_frontier = None
            self._frontier_updated_generation = -2
        if self._frontier_updated_generation == self.generation:
            return self._discovered_frontier

        def latest_count(prompt_lengths: list[int], endpoint: int):
            return {
                (endpoint, length - endpoint): prompt_lengths.count(length)
                for length in set(prompt_lengths)
            }

        participants = [
            family
            for family in self.families.values()
            if (family.request_count >= 2 or family.family_id == current.family_id)
            and (not self.native_prefix_mode or family.native_namespace == current.native_namespace)
        ]
        if len(participants) < 2 and self._discovered_frontier is None:
            self._frontier_updated_generation = self.generation
            return None

        if len(participants) >= 2:
            prefix = list(participants[0].common_prefix)
            prompt_lengths = list(participants[0].prompt_lengths)
            for family in participants[1:]:
                prefix = prefix[: _lcp(prefix, family.common_prefix)]
                prompt_lengths.extend(family.prompt_lengths)
        else:
            prefix = list(self._discovered_frontier.common_prefix)
            prompt_lengths = [
                *self._discovered_frontier.prompt_lengths,
                current.prompt_lengths[-1],
            ]

        endpoint = len(prefix)
        if endpoint < STATE_STRIDE:
            self._frontier_updated_generation = self.generation
            self._discovered_frontier = None
            return None
        endpoint_suffix_counts = latest_count(prompt_lengths, endpoint)
        self._global_common_prefix = prefix
        self._global_request_count = len(prompt_lengths)
        self._global_endpoint_suffix_counts = endpoint_suffix_counts
        if self.native_prefix_mode:
            old = self._discovered_frontier
            same = old is not None and NativePrefix.from_tokens(
                old.common_prefix, namespace=old.native_namespace
            ).matches(NativePrefix.from_tokens(prefix, namespace=current.native_namespace))
            family_id = old.family_id if same else self._native_family_id(frontier=True)
        else:
            digest = hashlib.sha256(_token_hash(prefix).encode()).hexdigest()[:16]
            family_id = f"online-frontier-{digest}"
        if (
            self._discovered_frontier is not None
            and self._discovered_frontier.family_id == family_id
        ):
            frontier = self._discovered_frontier
            frontier.common_prefix = list(prefix)
            frontier.request_count = len(prompt_lengths)
            frontier.unique_variant_count = len(participants)
            frontier.prompt_lengths = prompt_lengths
            frontier.endpoint_suffix_counts = endpoint_suffix_counts
        else:
            frontier = _OnlineFamily(
                family_id=family_id,
                join_key=self._join_key(prefix) if self.native_prefix_mode else _token_hash(prefix),
                common_prefix=list(prefix),
                request_count=len(prompt_lengths),
                unique_variant_count=len(participants),
                endpoint_suffix_counts=endpoint_suffix_counts,
                prompt_lengths=prompt_lengths,
                observed_endpoint=endpoint,
                natural_tail_source=self._natural_tail_source(endpoint),
                speculative_tail_source=self._speculative_tail_source(endpoint),
                prefer_exact_tail=True,
                native_namespace=current.native_namespace if self.native_prefix_mode else None,
            )
            self._discovered_frontier = frontier
        self._frontier_updated_generation = self.generation
        return frontier

    @staticmethod
    def _speculative_tail_source(prefix_length: int) -> int:
        source = (prefix_length // STATE_STRIDE - 1) * STATE_STRIDE
        return max(0, source)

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
        prefix_identity = self._plan_prefix(family, family.common_prefix, endpoint)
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
            prefix_identity=None if self.native_prefix_mode else prefix_identity,
            prefix_target=prefix_identity if self.native_prefix_mode else None,
            native_prefix_mode=self.native_prefix_mode,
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

    def _build_unified_plan(
        self,
        family: _OnlineFamily,
        option: LayoutOption,
        *,
        logical_states: tuple[int, ...] | None = None,
    ) -> ConvReplayRuntimePlan | None:
        observer = getattr(getattr(self, "_deferix_runtime", None), "_deferix_observer", None)
        if observer is not None:
            return observer.measure("build", self._build_unified_plan_selected,
                                    family, option, logical_states=logical_states)
        return self._build_unified_plan_selected(family, option, logical_states=logical_states)

    def _build_unified_plan_selected(self, family, option, *, logical_states=None):
        if getattr(self, "_runtime_plan_reuse_enabled", False):
            from sglang.srt.mem_cache.full_factor.runtime_plan_reuse import build_cached_plan

            return build_cached_plan(
                self, family, option, logical_states=logical_states,
                original_build=type(self)._build_unified_plan_uncached,
            )
        return self._build_unified_plan_uncached(family, option, logical_states=logical_states)

    def _build_unified_plan_uncached(
        self,
        family: _OnlineFamily,
        option: LayoutOption,
        *,
        logical_states: tuple[int, ...] | None = None,
    ) -> ConvReplayRuntimePlan | None:
        if not option.states:
            return None
        actual_states = tuple(option.states)
        lattice_states = tuple(logical_states or actual_states)
        if len(lattice_states) != len(actual_states):
            raise ValueError("logical and actual State layouts must have equal length")
        anchor = min(lattice_states)
        state_bindings = tuple(
            ConvReplayStateBinding(candidate=candidate, actual=actual)
            for candidate, actual in zip(lattice_states, actual_states)
            if candidate != actual
        )
        factors: list[ConvReplayFactorSpan] = []
        factor_by_source: dict[int, object] = {}
        for item in option.factors:
            factor_id = f"g{family.family_id}:{item.source}"
            span = ConvReplayFactorSpan(
                factor_id=factor_id,
                source=item.source,
                stop=item.stop,
                physical_pages=item.pages,
            )
            factors.append(span)
            factor_by_source[item.source] = (span, item)

        views: list[ConvReplayEndpointView] = []
        if self.enable_factors:
            for factor, candidate in factor_by_source.values():
                covered = {
                    endpoint
                    for endpoint, _suffix in family.endpoint_suffix_counts
                    if factor.source < endpoint <= factor.stop
                } | set(candidate.logical_stops)
                for endpoint in sorted(covered):
                    for (observed_endpoint, suffix), consumers in sorted(
                        family.endpoint_suffix_counts.items()
                    ):
                        if observed_endpoint != endpoint:
                            continue
                        if suffix <= 0:
                            continue
                        views.append(
                            ConvReplayEndpointView(
                                endpoint=endpoint,
                                suffix_tokens=suffix,
                                route_method=RouteMethod.CONVREPLAY_THEN_RECOMPUTE,
                                source_state=factor.source,
                                factor_id=factor.factor_id,
                                factor_stop=endpoint,
                                residual_tokens=0,
                                expected_consumers=consumers,
                            )
                        )

        # State fallback views are keyed by total request length. They let a
        # request bind a READY source even when its Factor endpoint is absent.
        for source in sorted(set(actual_states)):
            for (_endpoint, suffix), consumers in sorted(
                family.endpoint_suffix_counts.items()
            ):
                total_tokens = _endpoint + suffix
                state_suffix = total_tokens - source
                if state_suffix <= 0:
                    continue
                views.append(
                    ConvReplayEndpointView(
                        endpoint=source,
                        suffix_tokens=state_suffix,
                        route_method=RouteMethod.MATERIALIZED_STATE,
                        source_state=source,
                        factor_id=None,
                        factor_stop=None,
                        residual_tokens=0,
                        expected_consumers=consumers,
                    )
                )

        # One runtime route is allowed per (endpoint, total-length) pair. Factor
        # routes take precedence over the State fallback when both are legal.
        views_by_key = {}
        for view in views:
            key = (view.endpoint, view.suffix_tokens)
            existing = views_by_key.get(key)
            if existing is None or (
                view.route_method is RouteMethod.CONVREPLAY_THEN_RECOMPUTE
                and existing.route_method
                is not RouteMethod.CONVREPLAY_THEN_RECOMPUTE
            ):
                views_by_key[key] = view
        views = list(views_by_key.values())

        identity_prefix = family.planning_prefix or family.common_prefix
        identity_length = min(anchor, len(identity_prefix))
        prefix_target = self._plan_prefix(family, identity_prefix, identity_length)
        used_memory = len(option.states) + sum(
            item.pages for item in option.factors
        ) / ARM_C_PAGES_PER_STATE
        return ConvReplayRuntimePlan(
            schema_version=PLAN_SCHEMA_VERSION,
            plan_id=stable_plan_id(
                self.generation + 1,
                family.family_id,
                "strict-online-unified",
                lattice_states,
                actual_states,
                tuple((item.source, item.stop) for item in option.factors),
            ),
            generation=self.generation + 1,
            group_id=family.family_id,
            prefix_identity=None if self.native_prefix_mode else prefix_target,
            prefix_target=prefix_target if self.native_prefix_mode else None,
            native_prefix_mode=self.native_prefix_mode,
            anchor=anchor,
            objective_mode="strict-online-unified",
            memory_budget_state_equivalents=float(used_memory),
            selected_lattice_states=lattice_states,
            state_bindings=state_bindings,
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
                states=actual_states,
                retained_factor_ids=(),
            ),
            expected_benefit=ConvReplayExpectedBenefit(
                objective_mode="strict-online-unified",
                planned_value_ms=abs(float(option.score_ms)),
                state_only_value_ms=0.0,
                gain_ms=max(0.0, -float(option.score_ms)),
                active_tokens=int(option.layout_active_tokens),
                restore_once_ms=float(option.restore_ms),
            ),
            cost_table_revision="unified-v1-sigma0.1",
        )

    def _planning_input(self, candidate, *, is_current, is_frontier):
        if self.refresh_interval > 1 and not is_frontier and not is_current:
            frozen = self._refresh_inputs.get(candidate.family_id)
            if frozen is not None:
                return replace(frozen, capture_row_available=False)
        arrivals = max(1, candidate.request_count)
        cold_weight = 4.0 / (4.0 + arrivals)
        data = FamilyPlanInput(
            family=UnifiedFamilyStats(
                family_id=candidate.family_id,
                arrivals=arrivals,
                endpoint_suffix_counts=dict(candidate.endpoint_suffix_counts),
            ),
            current_prefix_limit=len(
                candidate.planning_prefix or candidate.common_prefix
            ),
            native_history=tuple(candidate.native_history),
            effective_sample_size=float(arrivals),
            exploration_score=cold_weight * (arrivals / (arrivals + 1.0)),
            capture_row_available=is_current,
            natural_tail_source=candidate.natural_tail_source,
            speculative_tail_source=candidate.speculative_tail_source,
            demand_snapshot=candidate.demand_profile.snapshot()
            if candidate.demand_profile
            else None,
        )
        if self.refresh_interval > 1 and not is_frontier:
            self._refresh_inputs[candidate.family_id] = data
        return data

    def observe(
        self,
        tokens: list[int],
        *,
        evidence: PrefixMatchEvidence | None = None,
        native_depth: int | None = None,
        runtimes: dict[str, UnifiedRuntimeFamily] | None = None,
        namespace: str | None = None,
    ) -> ConvReplayPlanEnvelope | None:
        """Observe one arrived request and return an updated plan envelope."""
        if self.native_prefix_mode:
            self._observation_namespace = namespace
            prompt_hash = self._join_key(tokens), len(tokens)
            prompt = NativePrefix.from_tokens(tokens, namespace=namespace)
            exact_family = next((group for previous, group in self._family_by_prompt.get(prompt_hash, ())
                                 if previous.matches(prompt)), None)
            exact_repeat = exact_family is not None
        else:
            if (self.use_native_sequence_identity and type(tokens) is array
                    and tokens.typecode == "q" and prefix_identity_mode() == "sglang_uint32"):
                from sglang.srt.mem_cache.full_factor.native_information_identity import canonical_buffer_identity

                # Own the buffer before native hashing releases the GIL. Array
                # slicing copies in C; native conversion retains uint32 checks.
                prompt_hash = canonical_buffer_identity(tokens[:]).removeprefix("sha256:")
            else:
                prompt_hash = _token_hash(tokens)
            exact_repeat = prompt_hash in self._family_by_prompt
        if evidence is not None:
            if not 0 <= evidence.matched_tokens <= len(tokens):
                raise ValueError("tree evidence lies outside the request")
            family, endpoint = self._tree_observation_family(tokens, evidence)
        elif exact_repeat:
            family = self.families[exact_family if self.native_prefix_mode
                                   else self._family_by_prompt[prompt_hash]]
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
        self._async_observed += 1
        family.exact_repeat_count += exact_repeat
        if not exact_repeat:
            family.unique_variant_count += 1
            if self.native_prefix_mode:
                self._family_by_prompt.setdefault(prompt_hash, []).append((prompt, family.family_id))
            else:
                self._family_by_prompt[prompt_hash] = family.family_id

        if evidence is None:
            endpoint = len(family.common_prefix)
        if family.demand_profile is None:
            family.demand_profile = GroupDemandProfile(gamma=self.demand_decay)
        family.demand_profile.observe(
            endpoint
            if evidence is None
            else evidence.matched_tokens
            if evidence.observed
            else None,
            len(tokens),
        )
        if native_depth is not None:
            self.record_native_depth(family.family_id, native_depth)
        if family.last_endpoint is not None and family.last_endpoint != endpoint:
            family.suffix_counts = {}
        family.endpoint_stable_streak = (
            family.endpoint_stable_streak + 1 if family.last_endpoint == endpoint else 0
        )
        family.last_endpoint = endpoint
        family.observed_endpoint = endpoint
        family.natural_tail_source = self._natural_tail_source(endpoint)
        family.speculative_tail_source = self._speculative_tail_source(endpoint)
        prefix_limit = len(family.planning_prefix or family.common_prefix)
        family.state_endpoints = {
            item for item in family.state_endpoints if item <= prefix_limit
        }
        if (
            len(tokens) % STATE_STRIDE == 0
            and len(tokens) <= prefix_limit
            and (
                evidence is None or _lcp(family.planning_prefix, tokens) == len(tokens)
            )
        ):
            family.state_endpoints.add(len(tokens))
        family.suffix_counts[len(tokens) - endpoint] = (
            family.suffix_counts.get(len(tokens) - endpoint, 0) + 1
        )
        family.prompt_lengths.append(len(tokens))
        if evidence is None:
            key = (endpoint, len(tokens) - endpoint)
            family.endpoint_suffix_counts[key] = (
                family.endpoint_suffix_counts.get(key, 0) + 1
            )
        else:
            family.overlap_stop_counts[evidence.stop_reason] = (
                family.overlap_stop_counts.get(evidence.stop_reason, 0) + 1
            )
            family.last_overlap_tokens = (
                evidence.matched_tokens if evidence.observed else None
            )
            if evidence.has_overlap:
                key = (evidence.matched_tokens, len(tokens) - evidence.matched_tokens)
                family.endpoint_suffix_counts[key] = (
                    family.endpoint_suffix_counts.get(key, 0) + 1
                )
            elif evidence.observed:
                family.overlap_miss_count += 1
            else:
                family.overlap_unavailable_count += 1
        available_sources = sorted(
            position
            for position in family.state_endpoints
            if position <= family.observed_endpoint
        )
        if not available_sources:
            fallback = (family.observed_endpoint // STATE_STRIDE) * STATE_STRIDE
            if fallback > 0:
                available_sources.append(fallback)
        observed_overlap = (
            evidence.matched_tokens if evidence is not None and evidence.observed else None
        )
        self.last_event = {
            "family_id": family.family_id,
            "observed_endpoint": family.observed_endpoint,
            "observed_overlap": observed_overlap,
            "source": available_sources[-1] if available_sources else 0,
        }

        if self._unified_planner is not None:
            last_refresh = self._last_refresh_counts.get(family.family_id)
            due = (
                last_refresh is None
                or family.request_count <= self.refresh_warmup_requests
                or family.request_count - last_refresh >= self.refresh_interval
            )
            if not due:
                source = self._selected_sources.get(family.family_id, 0)
                self.last_event.update(
                    source=source,
                    producer_source=source,
                    producer_group=family.family_id,
                )
                self.deferred_count += 1
                return None
            self._last_refresh_counts[family.family_id] = family.request_count
            self.refresh_count += 1
            family_options = {}
            ab_inputs = {}
            frontier = self._frontier_family(family)
            candidates = [*self.families.values()]
            if frontier is not None:
                candidates.append(frontier)
            for candidate in candidates:
                runtime = (runtimes or {}).get(candidate.family_id)
                if runtime is None:
                    runtime = UnifiedRuntimeFamily(family_id=candidate.family_id)
                inventory_key = runtime.inventory_key()
                if self._runtime_inventory_keys.get(candidate.family_id) != inventory_key:
                    self._unified_options_cache.pop(candidate.family_id, None)
                    self._frontier_options_cache.pop(candidate.family_id, None)
                    self._runtime_inventory_keys[candidate.family_id] = inventory_key
                input_data = self._planning_input(candidate,
                    is_current=candidate.family_id==family.family_id,
                    is_frontier=candidate is frontier)
                if self._ab_planner is not None:
                    ab_inputs[candidate.family_id] = (input_data, runtime)
                    continue
                is_current = candidate.family_id == family.family_id or (
                    frontier is not None and candidate.family_id == frontier.family_id
                )
                if candidate is frontier:
                    options = self._frontier_options_cache.get(candidate.family_id)
                    if options is None:
                        options = self._unified_planner.build_family_options(
                            input_data,
                            runtime,
                        )
                        self._frontier_options_cache[candidate.family_id] = options
                elif is_current:
                    options = self._unified_planner.build_family_options(
                        input_data,
                        runtime,
                    )
                    # Current-family options include producer availability and
                    # must not be reused after this arrival changes its stats.
                    self._unified_options_cache.pop(candidate.family_id, None)
                else:
                    options = self._unified_options_cache.get(candidate.family_id)
                    if options is None:
                        options = self._unified_planner.build_family_options(
                            input_data,
                            runtime,
                        )
                        self._unified_options_cache[candidate.family_id] = options
                empty = LayoutOption(
                    states=(),
                    factors=(),
                    resource_state_equivalents=0.0,
                    score_ms=0.0,
                    baseline_active_tokens=0.0,
                    layout_active_tokens=0.0,
                    restore_ms=0.0,
                    action_cost_ms=0.0,
                    exploration_bonus_ms=0.0,
                )
                family_options[candidate.family_id] = options + [empty]
            if self._ab_planner is not None:
                if self.async_planning:
                    self._async_revision += 1
                    self._async_pending = dict(
                        epoch=self._async_epoch, revision=self._async_revision,
                        observed=self._async_observed, budget=self.budget_state_equivalents,
                        inputs=deepcopy(ab_inputs), layouts=dict(self._global_layouts),
                        prefixes={c.family_id: (NativePrefix.from_tokens(
                            c.planning_prefix or c.common_prefix, namespace=c.native_namespace
                        ) if self.native_prefix_mode else tuple(c.planning_prefix or c.common_prefix))
                                  for c in candidates},
                    )
                    source = self._selected_sources.get(family.family_id, 0)
                    self.last_event.update(source=source, producer_source=source, producer_group=family.family_id)
                    return None
                family_options = self._ab_planner.build_menus(
                    ab_inputs, budget=self.budget_state_equivalents,
                    current_layouts=self._global_layouts,
                )
            allocation_started = time.perf_counter()
            if self.global_allocator == "dp":
                allocation = allocate_options_exact(
                    family_options,
                    global_budget_state_equivalents=self.budget_state_equivalents,
                    current_layouts=self._global_layouts,
                )
            else:
                allocation = allocate_options_globally(
                    family_options,
                    global_budget_state_equivalents=self.budget_state_equivalents,
                )
            self.last_allocation_ms = (time.perf_counter()-allocation_started)*1000
            self._global_layouts = {
                group: portfolio_layout_key(option)
                for group, option in allocation.items()
            }
            logger.info(
                "ConvReplay global allocation algorithm=%s groups=%d covered=%d "
                "budget_units=%d used_units=%d cpu_ms=%.4f",
                self.global_allocator,
                len(family_options),
                sum(bool(o.states) for o in allocation.values()),
                self.budget_state_equivalents * ARM_C_PAGES_PER_STATE,
                sum(o.resource_eighths for o in allocation.values()),
                self.last_allocation_ms,
            )
            plans = []
            for candidate in candidates:
                option = allocation.get(candidate.family_id)
                if option is None or not option.states:
                    continue
                layout_key = (
                    candidate.family_id,
                    tuple(option.states),
                    tuple(
                        (item.source, item.stop, item.pages)
                        for item in option.factors
                    ),
                )
                cached_plan = self._unified_plan_cache.get(layout_key)
                inventory_key = self._runtime_inventory_keys[candidate.family_id]
                if (
                    candidate.family_id == family.family_id
                    or self._plan_inventory_keys.get(layout_key) != inventory_key
                ):
                    # The current family may add endpoint/suffix views without
                    # changing its State/Factor layout key.
                    cached_plan = self._build_unified_plan(candidate, option)
                    self._unified_plan_cache[layout_key] = cached_plan
                    self._plan_inventory_keys[layout_key] = inventory_key
                elif cached_plan is None:
                    cached_plan = self._build_unified_plan(candidate, option)
                    self._unified_plan_cache[layout_key] = cached_plan
                    self._plan_inventory_keys[layout_key] = inventory_key
                if cached_plan is None:
                    continue
                generation = self.generation + 1
                plan = (
                    cached_plan
                    if cached_plan.generation == generation
                    else replace(
                        cached_plan,
                        generation=generation,
                        plan_id=stable_plan_id(
                            generation,
                            candidate.family_id,
                            "strict-online-unified",
                            option.states,
                            tuple((item.source, item.stop) for item in option.factors),
                        ),
                    )
                )
                if plan is not None:
                    plans.append(plan)
            self.last_family_options = family_options[family.family_id]
            self._selected_sources = {
                group: int(option.factors[0].source if option.factors else max(option.states, default=0))
                for group, option in allocation.items()
            }
            selected = allocation.get(family.family_id)
            frontier_selected = (
                allocation.get(frontier.family_id)
                if frontier is not None
                else None
            )
            frontier_layout_key = None
            if frontier_selected is not None:
                frontier_layout_key = (
                    frontier.family_id,
                    tuple(frontier_selected.states),
                    tuple(
                        (item.source, item.stop, item.pages)
                        for item in frontier_selected.factors
                    ),
                )
            producer_family = family
            producer_option = selected
            if (
                frontier_layout_key is not None
                and frontier_layout_key not in self._frontier_producer_keys
            ):
                producer_family = frontier
                producer_option = frontier_selected
                self._frontier_producer_keys.add(frontier_layout_key)
                logger.info(
                    "ConvReplay GlobalFrontier producer selected group=%s "
                    "states=%s factors=%s",
                    frontier.family_id,
                    tuple(frontier_selected.states),
                    tuple(
                        (item.source, item.stop)
                        for item in frontier_selected.factors
                    ),
                )
            selected_source = 0
            producer_source = 0
            if producer_option is not None:
                if producer_option.factors:
                    producer_base_source = int(producer_option.factors[0].source)
                elif producer_option.states:
                    producer_base_source = int(max(producer_option.states))
                else:
                    producer_base_source = 0
                if (
                    not producer_family.prefer_exact_tail
                    and producer_family.speculative_tail_source
                    in producer_option.states
                ):
                    producer_source = int(producer_family.speculative_tail_source)
                if producer_family.natural_tail_source in producer_option.states:
                    producer_source = int(producer_family.natural_tail_source)
                if producer_source == 0:
                    producer_source = producer_base_source
            if selected is not None:
                if selected.factors:
                    selected_source = int(selected.factors[0].source)
                elif selected.states:
                    selected_source = int(max(selected.states))
            self.last_event = {
                "family_id": family.family_id,
                "observed_endpoint": family.observed_endpoint,
                "observed_overlap": observed_overlap,
                "source": selected_source,
                "producer_source": producer_source,
                "producer_group": producer_family.family_id,
            }
            self.generation += 1
            envelope = ConvReplayPlanEnvelope(
                schema_version=PLAN_SCHEMA_VERSION,
                generation=self.generation,
                plans=tuple(plans),
            )
            envelope.validate()
            return envelope

        plans = []
        for candidate in self.families.values():
            plan = self._build_plan(candidate)
            if plan is not None:
                plans.append(plan)
        self.generation += 1
        envelope = ConvReplayPlanEnvelope(
            schema_version=PLAN_SCHEMA_VERSION,
            generation=self.generation,
            plans=tuple(plans),
        )
        envelope.validate()
        return envelope
