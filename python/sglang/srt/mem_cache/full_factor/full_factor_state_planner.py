"""Pure State-only A-stage menus and frozen-layout scoring for shadow work.

Coverage is supplied through the inherited set_coverage snapshot API. Planning
only reads family/runtime inputs; it does not install or retire inventory.
"""

import numpy as np

from sglang.srt.mem_cache.full_factor.chunk_prefill_planner import ChunkPrefillFactorAwarePlanner
from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption


class FullFactorStatePlanner(ChunkPrefillFactorAwarePlanner):
    def __init__(self, core, cost_path, recovery_cost_path, prefill_cost_path,
                 chain_cost_path=None, *, demand_config=DemandPosteriorConfig()):
        if core.config.enable_factors:
            raise ValueError("FullFactorStatePlanner requires enable_factors=False")
        if not isinstance(demand_config, DemandPosteriorConfig):
            raise TypeError("demand_config must be a DemandPosteriorConfig")
        super().__init__(core, cost_path, recovery_cost_path, prefill_cost_path,
                         chain_cost_path, demand_config=demand_config)
        # Keep the same explicit demand weights throughout the constructor chain.
        self.demand_posterior_config = demand_config

    def build_menus(self, inputs, *, budget, current_layouts):
        """Return AB's initial A-stage options, before allocation or B/rebuild.

        current_layouts is consumed by solve_snapshot's global allocator. It
        must not constrain these local menus or make any State mandatory.
        """
        _validate_budget(budget)
        self.demand_posterior_diagnostics = {}
        menus = {}
        cap = min(budget, self.core.config.max_local_budget_state_equivalents) * 8
        for group, (data, runtime) in inputs.items():
            rows, native = self.rows(data)
            sites = tuple(sorted(
                {int(e) // 64 * 64 for e, _, _ in rows if e >= 64}
                | {s for s in set(runtime.states) | runtime.pending_states
                   if 0 < s <= data.current_prefix_limit and s % 64 == 0}
            ))
            # Preserve AB's relaxed search, THEN filter, including tie behavior.
            ideal = self.menu(rows, native, data, runtime, sites,
                              cap=8 * len(sites))
            menus[group] = [o for o in ideal if o.resource_eighths <= cap]
        self.diagnostics = dict(
            groups=len(inputs), cache_entries=len(self.cache),
            demand_posterior_diagnostics=dict(self.demand_posterior_diagnostics),
        )
        return menus


def _validate_budget(budget):
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("global State budget must be a nonnegative integer")


def _checked_states(data, states, *, existing_states=()):
    states = tuple(states)
    if any(isinstance(s, bool) or not isinstance(s, int)
           or s <= 0 or s > data.current_prefix_limit
           or (s % 64 and s not in existing_states)
           for s in states):
        raise ValueError("States must be positive 64-aligned sites within prefix")
    if states != tuple(sorted(set(states))):
        raise ValueError("States must be sorted and unique")
    return states


def evaluate_layout(solver, data, runtime, states, *,
                    allow_existing_nonaligned=False) -> LayoutOption:
    """Score a fixed State tuple without running menu DP or changing inventory.

    Works with either the mirror ChunkPrefillFactorAwarePlanner or candidate.
    The native-history baseline, posterior rows, future multiplier, covered
    recovery, and full action cost are identical to those used by menu().
    Geometry is checked here; validate_layouts also checks allocation budgets.
    """
    if solver.core.config.enable_factors:
        raise ValueError("State layout evaluation requires enable_factors=False")
    existing = (set(runtime.states) | runtime.pending_states
                if allow_existing_nonaligned else ())
    states = _checked_states(data, states, existing_states=existing)
    rows, native = solver.rows(data)
    action = solver.core._action_cost(
        runtime, states, (), capture_row_available=data.capture_row_available)
    if not rows:
        return LayoutOption(states, (), len(states), action, 0, 0, 0, action, 0)
    endpoints = np.asarray([r[0] for r in rows])
    totals = np.asarray([r[0] + r[1] for r in rows])
    weights = np.asarray([r[2] for r in rows])
    baseline = np.minimum(endpoints, native)
    baseline_service, baseline_active, baseline_restore = solver.service_components(
        totals, baseline, endpoints, data)
    if not states:
        return LayoutOption((), (), 0, action, float(baseline_active @ weights),
                            float(baseline_active @ weights),
                            float(baseline_restore @ weights), action, 0)
    # The zero sentinel handles rows preceding every retained State.
    sources = np.asarray((0, *states))
    targets = np.maximum(baseline, sources[
        np.searchsorted(sources, endpoints, side="right") - 1])
    service, active, restore = solver.service_components(
        totals, targets, endpoints, data)
    future = solver.core.config.base_future_consumers + data.effective_sample_size
    return LayoutOption(
        states, (), len(states),
        future * (float(service @ weights) - float(baseline_service @ weights))
        + action,
        float(baseline_active @ weights), float(active @ weights),
        float(restore @ weights), action, 0,
    )


def validate_layouts(solver, inputs, layouts, *, budget) -> None:
    """Raise ValueError for infeasible group -> LayoutOption allocations.

    Fixed layouts may use any legal aligned site, not only demand candidates.
    Scores are recomputed separately with evaluate_layout for either planner.
    """
    _validate_budget(budget)
    if solver.core.config.enable_factors:
        raise ValueError("State layout validation requires enable_factors=False")
    if set(layouts) != set(inputs):
        raise ValueError("layout groups must exactly match input groups")
    total = 0
    for group, option in layouts.items():
        states = _checked_states(inputs[group][0], option.states)
        if option.factors:
            raise ValueError("State-only layouts cannot contain Factors")
        if option.resource_state_equivalents != len(states):
            raise ValueError("layout resource count must equal State count")
        if len(states) > solver.core.config.max_local_budget_state_equivalents:
            raise ValueError("layout exceeds local State budget")
        total += len(states)
    if total > budget:
        raise ValueError("layouts exceed global State budget")
