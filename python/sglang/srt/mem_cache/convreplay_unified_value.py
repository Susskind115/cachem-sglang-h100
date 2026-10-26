"""Shared posterior/value core for strict-online ConvReplay planning."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from itertools import combinations
from math import comb, floor
from statistics import median
from typing import Any, Iterable

import numpy as np

from sglang.srt.mem_cache.convreplay_demand_profile import (
    DemandSnapshot,
    posterior_probabilities,
)
from sglang.srt.mem_cache.convreplay_state_skeleton import state_skeleton_frontier

from sglang.srt.mem_cache.convreplay_runtime_plan import (
    ARM_C_PAGE_TOKENS,
    ARM_C_PAGES_PER_STATE,
    STATE_LATTICE_STRIDE,
)


PAGE_TOKENS = ARM_C_PAGE_TOKENS
STATE_RESOURCE_UNITS = ARM_C_PAGES_PER_STATE

BATCH_CURVE = (
    (512, 138.886847),
    (1024, 147.309003),
    (2048, 208.977981),
    (4096, 291.821251),
    (8192, 517.722464),
    (16384, 895.006128),
)

RESTORE_CURVE = (
    (16, 0.4845056042075157),
    (64, 0.7170560091736033),
    (128, 1.0307583617480568),
    (256, 1.5834974344280393),
    (512, 2.3596542771729582),
    (1025, 5.102950508232666),
    (4032, 16.313241767983314),
)


def _interpolate(points, x):
    if x <= points[0][0]:
        left_x, left_y = points[0]
        right_x, right_y = points[1]
        return left_y + (x - left_x) * (right_y - left_y) / (right_x - left_x)
    if x >= points[-1][0]:
        left_x, left_y = points[-2]
        right_x, right_y = points[-1]
        return right_y + (x - right_x) * (right_y - left_y) / (right_x - left_x)
    for (left_x, left_y), (right_x, right_y) in zip(points, points[1:]):
        if left_x <= x <= right_x:
            fraction = (x - left_x) / (right_x - left_x)
            return left_y + fraction * (right_y - left_y)
    raise ValueError(f"value outside interpolation domain: {x}")


def batch_ms(active_tokens):
    return _interpolate(BATCH_CURVE, active_tokens)


def restore_ms(_table, tokens):
    return _interpolate(RESTORE_CURVE, tokens)


@dataclass
class UnifiedFamilyStats:
    family_id: str
    arrivals: int
    endpoint_suffix_counts: dict[tuple[int, int], int]


@dataclass(frozen=True)
class UnifiedPlannerConfig:
    factor_generation: str = "prefix"
    global_budget_state_equivalents: int = 96
    prior_strength: float = 4.0
    prior_lattice_sigma: float = 0.1
    max_state_count: int | None = None
    # Kept for old experiment configs; no longer prunes legal State sites.
    max_state_search_candidates: int = 12
    max_local_budget_state_equivalents: int = 4
    state_capture_cost_ms: float = 2.0
    factor_install_cost_ms_per_page: float = 0.15
    retire_cost_ms: float = 0.05
    exploration_bonus_ms: float = 12.0
    base_future_consumers: float = 1.25
    illegal_endpoint_penalty_tokens: float = 64.0
    prior_support_lattices: int = 16
    enable_factors: bool = True
    max_exact_factor_skeletons: int = 2048
    max_factor_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.factor_generation not in {"prefix", "greedy", "cross"}:
            raise ValueError("factor_generation must be prefix, greedy, or cross")
        if self.prior_lattice_sigma <= 0:
            raise ValueError("prior_lattice_sigma must be positive")
        if self.max_state_count is not None and self.max_state_count < 0:
            raise ValueError("State budget cannot be negative")
        if (
            self.max_local_budget_state_equivalents < 0
            or self.global_budget_state_equivalents < 0
        ):
            raise ValueError("memory budget cannot be negative")
        if self.max_exact_factor_skeletons < 1:
            raise ValueError("exact Factor skeleton work limit must be positive")


@dataclass
class FactorRuntime:
    source: int
    stop: int
    pages: int
    logical_stops: set[int]
    ready_position: int
    page_ids: tuple = ()
    prefix_identity: str | None = None
    continuous: bool = False


@dataclass
class UnifiedRuntimeFamily:
    family_id: str
    states: dict[int, int] = field(default_factory=dict)
    factors: dict[tuple[int, int], FactorRuntime] = field(default_factory=dict)
    state_captures: int = 0
    factor_installs: int = 0
    factor_endpoint_updates: int = 0
    retired_states: int = 0
    retired_factors: int = 0
    pending_states: set[int] = field(default_factory=set)
    pending_factors: dict[tuple[int, int], FactorRuntime] = field(default_factory=dict)
    state_ids: dict[int, Any] = field(default_factory=dict)
    allocated_factor_pages: set = field(default_factory=set)
    state_prefix_identities: dict[int, str | None] = field(default_factory=dict)
    state_prefix_targets: dict[int, Any] = field(default_factory=dict)

    def inventory_key(self) -> tuple:
        def factors_key(factors):
            return tuple(
                (
                    key,
                    item.pages,
                    tuple(sorted(item.logical_stops)),
                    item.ready_position,
                    item.page_ids,
                    item.prefix_identity,
                    item.continuous,
                )
                for key, item in sorted(factors.items())
            )

        return (
            tuple(sorted(self.states.items())),
            tuple(sorted(self.pending_states)),
            factors_key(self.factors),
            factors_key(self.pending_factors),
            tuple(sorted(self.state_ids.items())),
            frozenset(self.allocated_factor_pages),
            tuple(sorted(self.state_prefix_identities.items())),
        )


@dataclass(frozen=True)
class DemandRow:
    endpoint: int
    suffix: float
    weight: float

    @property
    def total_tokens(self) -> float:
        return self.endpoint + self.suffix


@dataclass
class FactorCandidate:
    source: int
    stop: int
    pages: int
    logical_stops: tuple[int, ...]

    @property
    def key(self) -> tuple[int, int]:
        return self.source, self.stop

    @property
    def resource_state_equivalents(self) -> float:
        return self.pages / STATE_RESOURCE_UNITS


@dataclass
class LayoutOption:
    states: tuple[int, ...]
    factors: tuple[FactorCandidate, ...]
    resource_state_equivalents: float
    score_ms: float
    baseline_active_tokens: float
    layout_active_tokens: float
    restore_ms: float
    action_cost_ms: float
    exploration_bonus_ms: float

    @property
    def resource_eighths(self) -> int:
        return round(self.resource_state_equivalents * STATE_RESOURCE_UNITS)


@dataclass
class FamilyPlanInput:
    family: UnifiedFamilyStats
    current_prefix_limit: int
    native_history: tuple[int, ...]
    effective_sample_size: float
    exploration_score: float
    capture_row_available: bool
    natural_tail_source: int = 0
    speculative_tail_source: int = 0
    demand_snapshot: DemandSnapshot | None = None


def runtime_units(runtime: UnifiedRuntimeFamily) -> float:
    states = (
        len(set(runtime.state_ids.values()))
        if runtime.state_ids
        else len(set(runtime.states) | runtime.pending_states)
    )
    pages = (
        len(runtime.allocated_factor_pages)
        if runtime.allocated_factor_pages
        else sum(
            factor.pages
            for factor in (*runtime.factors.values(), *runtime.pending_factors.values())
        )
    )
    return states + pages / STATE_RESOURCE_UNITS


def total_runtime_units(runtimes: dict[str, UnifiedRuntimeFamily]) -> float:
    return sum(runtime_units(runtime) for runtime in runtimes.values())


def row_can_capture_state(
    *,
    source: int,
    token_count: int,
    prefix_legal_limit: int,
    baseline_cached_tokens: int,
) -> bool:
    return (
        baseline_cached_tokens <= source
        and source <= prefix_legal_limit
        and source <= token_count
    )


def route_runtime(
    runtime: UnifiedRuntimeFamily,
    *,
    position: int,
    token_count: int,
    prefix_legal_limit: int | None,
    baseline_cached_tokens: int,
) -> dict[str, Any]:
    native_active = token_count - baseline_cached_tokens
    best = {
        "route": "native_prefix",
        "source": baseline_cached_tokens,
        "endpoint": None,
        "active_tokens": native_active,
    }
    if prefix_legal_limit is None:
        return best

    for source, ready_position in runtime.states.items():
        legal = (
            ready_position <= position
            and baseline_cached_tokens < source <= prefix_legal_limit
        )
        if not legal:
            continue
        active = token_count - source
        if active < best["active_tokens"]:
            best = {
                "route": "state",
                "source": source,
                "endpoint": source,
                "active_tokens": active,
            }

    for factor in runtime.factors.values():
        if (factor.ready_position > position or factor.source not in runtime.states
                or runtime.states[factor.source] > position):
            continue
        candidate_stops = (min(factor.stop, prefix_legal_limit),) if factor.continuous else factor.logical_stops
        legal_stops = sorted(
            stop
            for stop in candidate_stops
            if max(baseline_cached_tokens, factor.source) < stop <= prefix_legal_limit
        )
        if not legal_stops:
            continue
        stop = legal_stops[-1]
        active = token_count - stop
        if active < best["active_tokens"]:
            best = {
                "route": "factor",
                "source": factor.source,
                "endpoint": stop,
                "active_tokens": active,
                "physical_stop": factor.stop,
                "factor_pages": factor.pages,
            }
    return best


class UnifiedValuePlanner:
    """Build and allocate posterior-valued, runtime-feasible DSG portfolios."""

    def __init__(
        self,
        *,
        restore_table: tuple[tuple[int, float], ...],
        config: UnifiedPlannerConfig,
    ):
        self.restore_table = restore_table
        self.config = config
        # Bound cached numerical results, not the number of observed families.
        self._family_option_cache = OrderedDict()
        self._factor_geometry_cache = OrderedDict()

    def posterior_demand(
        self,
        input_data: FamilyPlanInput,
    ) -> tuple[tuple[DemandRow, ...], int]:
        counts = (
            dict(input_data.demand_snapshot.joint_counts)
            if input_data.demand_snapshot is not None
            else input_data.family.endpoint_suffix_counts
        )
        counts = {
            key: float(count)
            for key, count in counts.items()
            if 0 < key[0] <= input_data.current_prefix_limit
        }
        observed_weight = sum(counts.values())

        current_lattice = (
            input_data.current_prefix_limit // STATE_LATTICE_STRIDE
        ) * STATE_LATTICE_STRIDE
        sigma = self.config.prior_lattice_sigma
        prior_raw: dict[int, float] = {}
        for lattice in range(
            max(
                STATE_LATTICE_STRIDE,
                current_lattice
                - self.config.prior_support_lattices * STATE_LATTICE_STRIDE,
            ),
            current_lattice + 1,
            STATE_LATTICE_STRIDE,
        ):
            shrink_lattices = (current_lattice - lattice) / STATE_LATTICE_STRIDE
            prior_raw[lattice] = pow(2.718281828459045, -shrink_lattices / sigma)
        default_suffix = (
            max(
                1,
                round(
                    sum(suffix * count for (_, suffix), count in counts.items())
                    / observed_weight
                ),
            )
            if observed_weight
            else 1
        )
        joint = posterior_probabilities(
            counts,
            prior={
                (endpoint, default_suffix): weight
                for endpoint, weight in prior_raw.items()
            },
            prior_strength=self.config.prior_strength,
        )
        endpoint_rows: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for (endpoint, suffix), weight in joint.items():
            endpoint_rows[endpoint].append((suffix, weight))
        # The current solver expects one row per endpoint. A conditional mean
        # preserves linear token expectations; the profile retains the full joint law.
        rows = tuple(
            DemandRow(
                endpoint=endpoint,
                suffix=sum(suffix * weight for suffix, weight in suffixes)
                / sum(weight for _, weight in suffixes),
                weight=sum(weight for _, weight in suffixes),
            )
            for endpoint, suffixes in sorted(endpoint_rows.items())
        )
        expected_native = (
            int(round(median(input_data.native_history)))
            if input_data.native_history
            else 0
        )
        return rows, expected_native

    @staticmethod
    def baseline_active(
        rows: Iterable[DemandRow],
        *,
        expected_native: int,
    ) -> float:
        return sum(
            row.weight * max(0, row.total_tokens - expected_native)
            for row in rows
        )

    @staticmethod
    def state_active(
        rows: Iterable[DemandRow],
        states: tuple[int, ...],
        *,
        expected_native: int,
        illegal_endpoint_penalty_tokens: float = 0.0,
    ) -> float:
        selected = tuple(sorted(states))
        total = 0.0
        for row in rows:
            baseline = max(0, row.total_tokens - expected_native)
            legal = [source for source in selected if source <= row.endpoint]
            if not legal:
                total += row.weight * (baseline + illegal_endpoint_penalty_tokens)
                continue
            source = legal[-1]
            active = row.total_tokens - source
            total += row.weight * min(baseline, active)
        return total

    def factor_chain_candidate(
        self,
        rows: tuple[DemandRow, ...],
        source: int,
        *,
        expected_native: int,
        future_consumers: float,
    ) -> FactorCandidate | None:
        covered_endpoints = tuple(
            sorted({row.endpoint for row in rows if source < row.endpoint})
        )
        if not covered_endpoints:
            return None

        maximum_endpoint = max(covered_endpoints)
        maximum_pages = (maximum_endpoint - source) // PAGE_TOKENS + 1
        if self.config.factor_generation == "prefix":
            maximum_pages = min(maximum_pages, STATE_RESOURCE_UNITS // 2)
        elif self.config.factor_generation == "greedy":
            maximum_pages = min(
                maximum_pages,
                STATE_RESOURCE_UNITS * self._state_budget(),
            )

        state_base = self.state_active(
            rows,
            (source,),
            expected_native=expected_native,
            illegal_endpoint_penalty_tokens=(
                self.config.illegal_endpoint_penalty_tokens
            ),
        )
        # Empty physical pages between observed endpoints do not change payload
        # coverage and only add install cost. Jump directly to each meaningful
        # page boundary so long crossing chains remain O(observed endpoints).
        page_by_stop = {
            stop: (stop - source + PAGE_TOKENS - 1) // PAGE_TOKENS
            for stop in covered_endpoints
        }
        meaningful_stops = tuple(
            stop for stop in covered_endpoints if page_by_stop[stop] <= maximum_pages
        )
        rows_by_endpoint = {row.endpoint: row for row in rows}
        active = self.state_active(
            rows,
            (source,),
            expected_native=expected_native,
            illegal_endpoint_penalty_tokens=(
                self.config.illegal_endpoint_penalty_tokens
            ),
        )
        restore = 0.0
        stops: tuple[int, ...] = ()

        best: tuple[float, FactorCandidate] | None = None
        previous_score: float | None = None

        for stop in meaningful_stops:
            pages = page_by_stop[stop]
            newly_covered = tuple(
                endpoint
                for endpoint in covered_endpoints
                if endpoint <= stop and endpoint not in stops
            )
            for endpoint in newly_covered:
                row = rows_by_endpoint[endpoint]
                baseline = max(0, row.total_tokens - expected_native)
                active += row.weight * (row.suffix - baseline)
                restore += row.weight * restore_ms(
                    self.restore_table,
                    max(0, endpoint - source),
                )
            stops = stops + newly_covered
            score = (
                future_consumers
                * (batch_ms(active) - batch_ms(state_base) + restore)
                + pages * self.config.factor_install_cost_ms_per_page
            )
            candidate = FactorCandidate(
                source=source,
                stop=stop,
                pages=pages,
                logical_stops=stops,
            )
            if self.config.factor_generation == "greedy":
                if previous_score is not None and score >= previous_score:
                    break
                previous_score = score
                if score < 0.0:
                    best = (score, candidate)
            elif score < (best[0] if best is not None else float("inf")):
                best = (score, candidate)

        if best is None or best[0] >= 0.0:
            return None
        return best[1]

    @staticmethod
    def _factor_active(
        rows: tuple[DemandRow, ...],
        source: int,
        stop: int,
        *,
        expected_native: int,
    ) -> float:
        total = 0.0
        for row in rows:
            if source < row.endpoint <= stop:
                total += row.weight * row.suffix
            else:
                total += row.weight * max(
                    0,
                    row.total_tokens - expected_native,
                )
        return total

    def _factor_restore(
        self,
        rows: tuple[DemandRow, ...],
        source: int,
        stop: int,
    ) -> float:
        return sum(
            row.weight * restore_ms(self.restore_table, max(0, row.endpoint - source))
            for row in rows
            if source < row.endpoint <= stop
        )

    def _state_budget(self) -> int:
        budget = floor(
            min(
                self.config.max_local_budget_state_equivalents,
                self.config.global_budget_state_equivalents,
            )
        )
        if self.config.max_state_count is not None:
            budget = min(budget, self.config.max_state_count)
        return budget

    def _state_skeletons(self, rows, input_data, runtime, expected_native):
        sources = tuple(
            range(
                STATE_LATTICE_STRIDE,
                input_data.current_prefix_limit + 1,
                STATE_LATTICE_STRIDE,
            )
        )
        budget = min(self._state_budget(), len(sources))
        if any(right[1] < left[1] for left, right in zip(BATCH_CURVE, BATCH_CURVE[1:])):
            raise ValueError("State DP requires a nondecreasing batch-time curve")
        linear_token_cost = None
        upper_active = self.baseline_active(
            rows, expected_native=expected_native
        ) + max(0, self.config.illegal_endpoint_penalty_tokens) * sum(
            row.weight for row in rows
        )
        if not self.config.enable_factors and upper_active <= BATCH_CURVE[1][0]:
            slope = (BATCH_CURVE[1][1] - BATCH_CURVE[0][1]) / (
                BATCH_CURVE[1][0] - BATCH_CURVE[0][0]
            )
            linear_token_cost = (
                self.config.base_future_consumers + input_data.effective_sample_size
            ) * slope
        candidates = set(
            state_skeleton_frontier(
                rows,
                sources,
                max_states=budget,
                expected_native=expected_native,
                illegal_endpoint_penalty_tokens=self.config.illegal_endpoint_penalty_tokens,
                ready_states=set(runtime.states),
                pending_states=runtime.pending_states,
                linear_token_cost=linear_token_cost,
                new_state_cost=self.config.state_capture_cost_ms
                + (0 if input_data.capture_row_available else 0.05),
                retained_state_credit=self.config.retire_cost_ms,
            )
        )
        algorithm = (
            "state_dp_linear"
            if linear_token_cost is not None
            else "state_dp_action_frontier"
        )
        if self.config.enable_factors and budget:
            combinations_count = sum(
                comb(len(sources), k) for k in range(1, budget + 1)
            )
            if combinations_count <= self.config.max_exact_factor_skeletons:
                candidates = {
                    states
                    for k in range(1, budget + 1)
                    for states in combinations(sources, k)
                }
                algorithm = "factor_exhaustive_skeletons"
            else:
                # A State-only winner is not necessarily the best Factor anchor.
                # Keep every singleton plus inventory-related alternatives. This
                # is polynomial candidate generation, not a joint optimality claim.
                candidates.update((s,) for s in sources)
                owned = (
                    set(runtime.states)
                    | runtime.pending_states
                    | {
                        f.source
                        for f in (
                            *runtime.factors.values(),
                            *runtime.pending_factors.values(),
                        )
                    }
                ) & set(sources)
                resident = tuple(sorted(owned))
                if resident and len(resident) <= budget:
                    candidates.add(resident)
                if budget >= 2:
                    candidates.update(
                        tuple(sorted({old, new})) for old in owned for new in sources
                    )
                for states in tuple(candidates):
                    if len(states) >= budget:
                        continue
                    # Complete a proposed skeleton with the full resident layout
                    # where it fits, without exponentially expanding subsets.
                    combined = tuple(sorted(set(states) | owned))
                    if len(combined) <= budget:
                        candidates.add(combined)
                algorithm = "factor_dp_and_inventory_frontier"
        self.last_state_search = {
            "algorithm": algorithm,
            "legal_sources": len(sources),
            "state_budget": budget,
            "skeletons": len(candidates),
            "state_only_exact_for_current_cost": not self.config.enable_factors,
            "factor_joint_optimality_claimed": False,
        }
        by_size = defaultdict(list)
        for states in sorted(candidates, reverse=True):
            by_size[len(states)].append(states)
        return by_size

    def build_family_options(
        self,
        input_data: FamilyPlanInput,
        runtime: UnifiedRuntimeFamily,
    ) -> list[LayoutOption]:
        rows, expected_native = self.posterior_demand(input_data)
        if not rows:
            return []
        baseline_active = self.baseline_active(rows, expected_native=expected_native)
        future_consumers = (
            self.config.base_future_consumers + input_data.effective_sample_size
        )
        if future_consumers < 0:
            raise ValueError("expected consumers cannot be negative")
        cache_key = None
        if self.config.enable_factors:
            cache_key = (
                rows,
                expected_native,
                input_data.current_prefix_limit,
                future_consumers,
                input_data.exploration_score,
                runtime.inventory_key(),
                self.config,
                tuple(BATCH_CURVE),
                tuple(RESTORE_CURVE),
                tuple(self.restore_table),
            )
            cached = self._family_option_cache.get(input_data.family.family_id)
            if cached is not None and cached[0] == cache_key:
                self._family_option_cache.move_to_end(input_data.family.family_id)
                self.last_state_search = dict(cached[2])
                return self._copy_options(cached[1][input_data.capture_row_available])
        skeletons = self._state_skeletons(rows, input_data, runtime, expected_native)
        baseline_time = batch_ms(baseline_active)
        exploration_bonus = min(
            self.config.exploration_bonus_ms,
            self.config.exploration_bonus_ms * input_data.exploration_score,
        )

        producer_modes = (
            (True, False)
            if cache_key is not None
            else (input_data.capture_row_available,)
        )
        options_by_mode = {mode: {} for mode in producer_modes}
        segment_cache = self._prepare_factor_geometry(
            rows, skeletons, input_data, runtime, expected_native, future_consumers
        ) if self.config.enable_factors and self.config.factor_generation != "greedy" else {}
        for state_count in sorted(skeletons):
            for states in skeletons[state_count]:
                states = tuple(sorted(states))
                if self.config.enable_factors:
                    base_active, base_action, frontier = self._factor_frontier(
                        rows,
                        states,
                        input_data,
                        runtime,
                        expected_native,
                        future_consumers,
                        cache=segment_cache,
                        scalar=True,
                    )
                else:
                    base_active = self._portfolio_active(
                        rows,
                        states,
                        (),
                        expected_native=expected_native,
                        illegal_endpoint_penalty_tokens=self.config.illegal_endpoint_penalty_tokens,
                    )
                    base_action = self._action_cost(
                        runtime,
                        states,
                        (),
                        capture_row_available=input_data.capture_row_available,
                    )
                    frontier = {0: [(0.0, 0.0, (), 0.0, 0.0)]}
                base_actions = {input_data.capture_row_available: base_action}
                if cache_key is not None:
                    other_mode = not input_data.capture_row_available
                    # Producer availability changes only a per-skeleton State
                    # wait charge. Factor choices/DP are shared across modes.
                    base_actions[other_mode] = self._action_cost(
                        runtime,
                        states,
                        (),
                        capture_row_available=other_mode,
                    )
                for pages, entries in frontier.items():
                    resource_eighths = len(states) * STATE_RESOURCE_UNITS + pages
                    resource = (
                        len(states)
                        if not pages
                        else resource_eighths / STATE_RESOURCE_UNITS
                    )
                    if resource > self.config.max_local_budget_state_equivalents + 1e-9:
                        continue
                    for (
                        active_delta,
                        _,
                        factors,
                        restore_total,
                        action_delta,
                    ) in entries:
                        layout_active = base_active + active_delta
                        gross_benefit = future_consumers * (
                            baseline_time - batch_ms(layout_active)
                        )
                        for mode in producer_modes:
                            action_cost = base_actions[mode] + action_delta
                            score = (
                                -gross_benefit
                                + future_consumers * restore_total
                                + action_cost
                                - exploration_bonus
                            )
                            options_by_resource = options_by_mode[mode]
                            current = options_by_resource.get(resource_eighths)
                            # Preserve the first winner on equal-resource ties.
                            if (
                                current is not None
                                and not score < current.score_ms - 1e-12
                            ):
                                continue
                            options_by_resource[resource_eighths] = LayoutOption(
                                states=states,
                                factors=factors,
                                resource_state_equivalents=resource,
                                score_ms=score,
                                baseline_active_tokens=baseline_active,
                                layout_active_tokens=layout_active,
                                restore_ms=restore_total,
                                action_cost_ms=action_cost,
                                exploration_bonus_ms=exploration_bonus,
                            )

        results = {
            mode: sorted(
                options.values(),
                key=lambda item: (item.resource_eighths, item.score_ms),
            )
            for mode, options in options_by_mode.items()
        }
        if cache_key is not None:
            self._family_option_cache[input_data.family.family_id] = (
                cache_key,
                results,
                dict(self.last_state_search),
            )
            self._family_option_cache.move_to_end(input_data.family.family_id)
            while len(self._family_option_cache) > 64:
                self._family_option_cache.popitem(last=False)
            return self._copy_options(results[input_data.capture_row_available])
        return results[input_data.capture_row_available]

    @staticmethod
    def _copy_options(options):
        return [
            replace(option, factors=tuple(replace(factor) for factor in option.factors))
            for option in options
        ]

    def _prepare_factor_geometry(self, rows, skeletons, data, runtime, native, future):
        """Reuse fixed endpoint effects, then weight them with current demand.

        Tables omit demand weights, suffix lengths, inventory ownership and
        action costs. Those quantities are refreshed on every numerical solve.
        Oversized searches keep the scalar path instead of caching dense tables.
        """
        states_list = tuple(
            states for count in sorted(skeletons) for states in skeletons[count]
        )
        endpoints = tuple(row.endpoint for row in rows)
        page_budget = int(
            (self.config.max_local_budget_state_equivalents - 1) * STATE_RESOURCE_UNITS
        )
        if page_budget < 1:
            return {}
        partial = tuple(
            sorted(
                {
                    (item.source, item.stop, item.pages)
                    for item in (
                        *runtime.factors.values(),
                        *runtime.pending_factors.values(),
                    )
                }
            )
        )
        key = (
            states_list,
            endpoints,
            native,
            data.current_prefix_limit,
            page_budget,
            self.config.max_factor_tokens,
            partial,
            tuple(RESTORE_CURVE),
            tuple(self.restore_table),
        )
        geometry = self._factor_geometry_cache.get(key)
        if geometry is None:
            domains = tuple(
                dict.fromkeys(
                    (
                        source,
                        states[i + 1] if i + 1 < len(states) else None,
                        min(
                            data.current_prefix_limit,
                            states[i + 1]
                            if i + 1 < len(states)
                            else data.current_prefix_limit,
                        ),
                    )
                    for states in states_list
                    if len(states) < self.config.max_local_budget_state_equivalents
                    for i, source in enumerate(states)
                )
            )
            bound = len(states_list) + len(domains) * (page_budget + len(partial))
            if bound * len(rows) > 262144:
                return {}
            candidates, domain_slices = [], []
            for source, next_state, limit in domains:
                begin = len(candidates)
                local = self.factor_prefix_candidates(
                    rows, source, limit, page_budget, runtime
                )
                candidates.extend(local)
                domain_slices.append((begin, len(candidates)))
            savings = np.zeros((len(candidates), len(rows)), dtype=np.float64)
            restores = np.zeros_like(savings)
            for (source, next_state, _), (begin, end) in zip(domains, domain_slices):
                for index in range(begin, end):
                    stop = candidates[index].stop
                    for column, endpoint in enumerate(endpoints):
                        if next_state is not None and endpoint >= next_state:
                            continue
                        target = min(endpoint, stop)
                        if target > max(source, native):
                            savings[index, column] = target - max(source, native)
                            restores[index, column] = restore_ms(
                                self.restore_table, target - source
                            )
            sources = np.asarray(
                [
                    [
                        max((s for s in states if s <= endpoint), default=-1)
                        for endpoint in endpoints
                    ]
                    for states in states_list
                ],
                dtype=np.int64,
            ).reshape(len(states_list), len(rows))
            # Store immutable descriptions; callers receive their own candidates.
            descriptions = tuple(
                (f.source, f.stop, f.pages, f.logical_stops) for f in candidates
            )
            geometry = (
                domains,
                domain_slices,
                descriptions,
                savings,
                restores,
                sources,
            )
            self._factor_geometry_cache[key] = geometry
            while len(self._factor_geometry_cache) > 8:
                self._factor_geometry_cache.popitem(last=False)
        self._factor_geometry_cache.move_to_end(key)
        domains, domain_slices, descriptions, savings, restores, sources = geometry
        weights = np.asarray([row.weight for row in rows], dtype=np.float64)
        total = np.asarray([row.total_tokens for row in rows], dtype=np.float64)
        # cumsum preserves the scalar left-to-right accumulation order, including
        # near ties; a BLAS dot/reduction can change which equal-cost plan wins.
        active_delta = -np.cumsum(savings * weights, axis=1)[:, -1]
        restore_total = np.cumsum(restores * weights, axis=1)[:, -1]
        baseline = np.maximum(0, total - native)
        state_active = np.where(
            sources < 0,
            baseline + self.config.illegal_endpoint_penalty_tokens,
            np.minimum(baseline, total - sources),
        )
        base_active = np.cumsum(state_active * weights, axis=1)[:, -1]
        cache = {
            ("base", states): float(active)
            for states, active in zip(states_list, base_active)
        }
        action_cache = {}
        empty_action = self._action_cost(
            runtime, (), (), capture_row_available=data.capture_row_available
        )
        candidates = [FactorCandidate(*description) for description in descriptions]
        for domain, (begin, end) in zip(domains, domain_slices):
            choices = [(0, 0.0, 0.0, (), 0.0, 0.0)]
            for index in range(begin, end):
                candidate = candidates[index]
                if candidate.key not in action_cache:
                    action_cache[candidate.key] = (
                        self._action_cost(
                            runtime,
                            (),
                            (candidate,),
                            capture_row_available=data.capture_row_available,
                        )
                        - empty_action
                    )
                action = action_cache[candidate.key]
                active, restore = (
                    float(active_delta[index]),
                    float(restore_total[index]),
                )
                choices.append(
                    (
                        candidate.pages,
                        active,
                        future * restore + action,
                        (candidate,),
                        restore,
                        action,
                    )
                )
            cache[domain] = choices
        cache["actions"] = action_cache
        return cache

    def factor_prefix_candidates(self, rows, source, stop_limit, page_budget, runtime):
        """Enumerate physical page prefixes; never stop at a local demand gap."""
        if self.config.max_factor_tokens is not None:
            stop_limit = min(stop_limit, source + self.config.max_factor_tokens)
        pages = min(page_budget, max(0, (stop_limit - source) // PAGE_TOKENS))
        stops = {source + n * PAGE_TOKENS for n in range(1, pages + 1)}
        # Preserve old partial-page chains as retention alternatives.
        stops.update(
            item.stop
            for item in (*runtime.factors.values(), *runtime.pending_factors.values())
            if item.source == source
            and source < item.stop <= stop_limit
            and item.pages <= page_budget
        )
        return [
            FactorCandidate(
                source,
                stop,
                (stop - source + PAGE_TOKENS - 1) // PAGE_TOKENS,
                tuple(
                    sorted(
                        {row.endpoint for row in rows if source < row.endpoint <= stop}
                    )
                ),
            )
            for stop in sorted(stops)
        ]

    def _factor_portfolios(
        self,
        rows,
        states,
        data,
        runtime,
        native,
        future,
        *,
        cache=None,
        with_costs=False,
    ):
        base_active, base_action, frontier = self._factor_frontier(
            rows, states, data, runtime, native, future, cache=cache
        )
        if with_costs:
            return [
                (factors, base_active + a, r, base_action + c)
                for entries in frontier.values()
                for a, _, factors, r, c in entries
            ]
        return [
            factors for entries in frontier.values() for _, _, factors, _, _ in entries
        ]

    def _factor_frontier(
        self, rows, states, data, runtime, native, future, *, cache=None, scalar=False
    ):
        """Budget DP over disjoint State segments.

        At equal bytes, lower active tokens AND lower additive restore/action
        cost dominate for the monotone batch-cost function. On a proven affine
        interval, retain scalar winners (and numerical ties); otherwise keep
        the full Pareto frontier. Local page prefixes are never greedily cut.
        """
        page_budget = int(
            (self.config.max_local_budget_state_equivalents - len(states))
            * STATE_RESOURCE_UNITS
        )
        base_active = None if cache is None else cache.get(("base",states))
        if base_active is None:
            base_active = self._portfolio_active(
                rows,states,(),expected_native=native,
                illegal_endpoint_penalty_tokens=self.config.illegal_endpoint_penalty_tokens,
            )
        base_action = self._action_cost(
            runtime, states, (), capture_row_available=data.capture_row_available
        )
        if page_budget <= 0:
            return base_active, base_action, {0: [(0.0, 0.0, (), 0.0, 0.0)]}
        cache = {} if cache is None else cache
        action_cache = cache.setdefault("actions", {})
        empty_action = self._action_cost(
            runtime, (), (), capture_row_available=data.capture_row_available
        )
        frontier = {0: [(0.0, 0.0, (), 0.0, 0.0)]}
        linear_cost = None
        if (
            scalar
            and self.config.illegal_endpoint_penalty_tokens >= 0
            and 0 <= base_active <= BATCH_CURVE[1][0]
        ):
            # Factor coverage only reduces active tokens. The entire reachable
            # interval is in the first affine piece, including extrapolation.
            linear_cost = (
                future
                * (BATCH_CURVE[1][1] - BATCH_CURVE[0][1])
                / (BATCH_CURVE[1][0] - BATCH_CURVE[0][0])
            )
        for index, source in enumerate(states):
            next_state = states[index + 1] if index + 1 < len(states) else None
            limit = min(
                data.current_prefix_limit, next_state or data.current_prefix_limit
            )
            # Compute each domain once; the merge enforces remaining capacity.
            key = source, next_state, limit
            choices = cache.get(key)
            if choices is None:
                candidates = self.factor_prefix_candidates(
                    rows,
                    source,
                    limit,
                    int(
                        (self.config.max_local_budget_state_equivalents - 1)
                        * STATE_RESOURCE_UNITS
                    ),
                    runtime,
                )
                if self.config.factor_generation == "greedy":
                    candidate = self.factor_chain_candidate(
                        rows, source, expected_native=native, future_consumers=future
                    )
                    candidates = (
                        [candidate]
                        if candidate is not None and candidate.stop <= limit
                        else []
                    )
                affected = [
                    row
                    for row in rows
                    if source < row.endpoint
                    and (next_state is None or row.endpoint < next_state)
                ]
                choices = [(0, 0.0, 0.0, (), 0.0, 0.0)]
                for candidate in candidates:
                    active, restore = 0.0, 0.0
                    for row in affected:
                        end = min(row.endpoint, candidate.stop)
                        if end > max(source, native):
                            active -= row.weight * (end - max(source, native))
                            restore += row.weight * restore_ms(
                                self.restore_table, end - source
                            )
                    if candidate.key not in action_cache:
                        action_cache[candidate.key] = (
                            self._action_cost(
                                runtime,
                                (),
                                (candidate,),
                                capture_row_available=data.capture_row_available,
                            )
                            - empty_action
                        )
                    action = action_cache[candidate.key]
                    choices.append(
                        (
                            candidate.pages,
                            active,
                            future * restore + action,
                            (candidate,),
                            restore,
                            action,
                        )
                    )
                cache[key] = choices
            merge_key = (
                "merge",
                states[: index + 1],
                next_state,
                page_budget,
                linear_cost,
            )
            cached_frontier = cache.get(merge_key)
            if cached_frontier is not None:
                frontier = cached_frontier
                continue
            if linear_cost is not None:
                combined = {}
                best_scores = {}
                for used, entries in frontier.items():
                    for pages, active, extra, factors, restore, action in choices:
                        total_pages = used + pages
                        if total_pages > page_budget:
                            continue
                        for a, b, f, r, c in entries:
                            new_active, new_extra = a + active, b + extra
                            score = linear_cost * new_active + new_extra
                            best = best_scores.get(total_pages)
                            tolerance = 1e-9 + abs(score) * 1e-12
                            if best is not None and score > best + tolerance:
                                continue
                            entry = (
                                new_active,
                                new_extra,
                                f + factors,
                                r + restore,
                                c + action,
                            )
                            if best is None or score < best - tolerance:
                                combined[total_pages] = [entry]
                                best_scores[total_pages] = score
                            else:
                                combined[total_pages].append(entry)
                                best_scores[total_pages] = min(best, score)
            else:
                combined = defaultdict(list)
                for used, entries in frontier.items():
                    for pages, active, extra, factors, restore, action in choices:
                        if used + pages <= page_budget:
                            combined[used + pages].extend(
                                (
                                    a + active,
                                    b + extra,
                                    f + factors,
                                    r + restore,
                                    c + action,
                                )
                                for a, b, f, r, c in entries
                            )
            frontier = {}
            for pages, entries in combined.items():
                if linear_cost is not None:
                    best = min(linear_cost * entry[0] + entry[1] for entry in entries)
                    # Keep numerical ties for the existing stable Pareto order.
                    tolerance = 1e-9 + abs(best) * 1e-12
                    entries = [
                        entry
                        for entry in entries
                        if linear_cost * entry[0] + entry[1] <= best + tolerance
                    ]
                best_extra = float("inf")
                kept = []
                for entry in sorted(entries, key=lambda x: (x[0], x[1])):
                    if entry[1] < best_extra:
                        kept.append(entry)
                        best_extra = entry[1]
                frontier[pages] = kept
            cache[merge_key] = frontier
        return base_active, base_action, frontier

    def _portfolio_restore(self, rows, states, factors, *, expected_native):
        total = 0.0
        for row in rows:
            endpoint = max([expected_native, *(s for s in states if s <= row.endpoint)])
            cost = 0.0
            for factor in factors:
                end = min(row.endpoint, factor.stop)
                if end <= factor.source:
                    continue
                candidate_cost = restore_ms(self.restore_table, end - factor.source)
                if end > endpoint or (end == endpoint and candidate_cost < cost):
                    endpoint, cost = end, candidate_cost
            total += row.weight * cost
        return total

    def _portfolio_active(
        self,
        rows: tuple[DemandRow, ...],
        states: tuple[int, ...],
        factors: tuple[FactorCandidate, ...],
        *,
        expected_native: int,
        illegal_endpoint_penalty_tokens: float,
    ) -> float:
        total = 0.0
        sorted_states = sorted(states)
        for row in rows:
            baseline = max(0, row.total_tokens - expected_native)
            legal_states = [source for source in sorted_states if source <= row.endpoint]
            active = baseline
            if not legal_states:
                active += illegal_endpoint_penalty_tokens
            else:
                active = min(
                    active,
                    row.total_tokens - legal_states[-1],
                )
            for factor in factors:
                if factor.source < row.endpoint:
                    active = min(active, row.total_tokens-min(row.endpoint, factor.stop))
            total += row.weight * active
        return total

    def _action_cost(
        self,
        runtime: UnifiedRuntimeFamily,
        states: tuple[int, ...],
        factors: tuple[FactorCandidate, ...],
        *,
        capture_row_available: bool,
    ) -> float:
        cost = 0.0
        desired_states = set(states)
        owned_states = set(runtime.states) | runtime.pending_states
        owned_factors = {**runtime.factors, **runtime.pending_factors}

        def covered(candidate):
            return any(
                item.source == candidate.source and item.stop >= candidate.stop
                for item in owned_factors.values()
            )

        for source in states:
            if source not in owned_states:
                cost += self.config.state_capture_cost_ms
        for factor in factors:
            if not covered(factor):
                cost += factor.pages * self.config.factor_install_cost_ms_per_page
        if capture_row_available:
            # A producer pass exists now, so no extra wait/repair penalty is
            # charged. Otherwise installation remains a planned future action.
            cost += 0.0
        else:
            cost += 0.05 * len(desired_states - owned_states)
        # Prefix views sharing a chain are one physical retirement candidate.
        retired_chains = set()
        for item in runtime.factors.values():
            if not any(
                f.source == item.source and f.stop <= item.stop for f in factors
            ):
                identity = (
                    item.page_ids[0] if item.page_ids else (item.source, item.stop)
                )
                retired_chains.add(identity)
        retained_chains = {
            item.page_ids[0]
            for item in runtime.factors.values()
            if item.page_ids
            and any(f.source == item.source and f.stop <= item.stop for f in factors)
        }
        retired_chains.difference_update(retained_chains)
        cost += self.config.retire_cost_ms * (
            len(set(runtime.states) - desired_states) + len(retired_chains)
        )
        return cost


def allocate_options_globally(
    family_options: dict[str, list[LayoutOption]],
    *,
    global_budget_state_equivalents: int,
) -> dict[str, LayoutOption]:
    """Allocate one bounded portfolio per family in the foreground planner.

    The replay-only exact knapsack is too expensive on the request path. This
    deterministic greedy policy preserves the same family-level candidates and
    bounded global budget while avoiding a resource-indexed DP over every
    arrival.
    """
    total_budget = global_budget_state_equivalents * STATE_RESOURCE_UNITS
    best_by_family = []
    empty_candidates = []
    for family_id, options in family_options.items():
        feasible = [option for option in options if option.resource_eighths <= total_budget]
        if not feasible:
            raise RuntimeError("global allocation has no feasible option")
        empty = [option for option in feasible if not option.states]
        empty_candidates.extend((family_id, option) for option in empty)
        nonempty = [option for option in feasible if option.states]
        if not nonempty:
            continue
        best = min(
            nonempty,
            key=lambda option: (
                option.score_ms,
                option.resource_eighths,
            ),
        )
        best_by_family.append((family_id, best))

    used = 0
    allocation: dict[str, LayoutOption] = {}
    for family_id, option in sorted(
        best_by_family,
        key=lambda item: (
            item[1].score_ms,
            item[1].resource_eighths,
            item[0],
        ),
    ):
        if used + option.resource_eighths <= total_budget:
            allocation[family_id] = option
            used += option.resource_eighths

    # Families that did not fit their best portfolio receive the best option
    # that still fits, or the explicit empty option otherwise.
    for family_id, options in sorted(family_options.items()):
        if family_id in allocation:
            continue
        remaining = total_budget - used
        feasible = [
            option
            for option in options
            if option.resource_eighths <= remaining
        ]
        if not feasible:
            raise RuntimeError("global allocation cannot satisfy family budget")
        option = min(
            feasible,
            key=lambda item: (item.score_ms, item.resource_eighths),
        )
        allocation[family_id] = option
        used += option.resource_eighths
    return allocation
