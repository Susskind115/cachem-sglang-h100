"""Factor-aware valuation with a prefix-aware chunked prefill cost curve."""

import functools
from dataclasses import replace
import os
import traceback

import numpy as np

import sglang.srt.mem_cache.full_factor.factor_aware_value as factor_aware_value
from sglang.srt.mem_cache.full_factor.factor_aware_async import worker as _factor_worker
from sglang.srt.mem_cache.full_factor.factor_aware_value import FactorAwareABPlanner as _FactorAwareABPlanner


def _linear_hull_worker(requests, results, config, cost_path, *, state_prior_config=None):
    """Run the State-only linear-hull planner with the formal async schema."""
    try:
        import torch

        torch.set_num_threads(1)
        from sglang.srt.mem_cache.full_factor.linear_planner_job import create_solver, solve_job

        solver = create_solver(
            config, cost_path, state_prior_config=state_prior_config,
        )
        while True:
            job = requests.get()
            if job is None:
                return
            results.put(solve_job(solver, job))
    except BaseException:
        results.put(dict(error=traceback.format_exc()))


class ChunkPrefillFactorAwarePlanner(_FactorAwareABPlanner):
    def __init__(self, core, cost_path, recovery_cost_path, prefill_cost_path,
                 chain_cost_path=None, *, demand_config=None):
        from sglang.srt.mem_cache.convreplay_unified_value import UnifiedValuePlanner

        # 2026-10-09: The legacy early-stage prior does not fit the Full Factor
        # route, which supplies cold-start coverage. Keep shared/SPC cores intact.
        # The shared demand posterior is separate from this suppressed legacy
        # prior; its explicit frequency mode preserves the prior=0 behavior.
        core = UnifiedValuePlanner(restore_table=core.restore_table,
                                   config=replace(core.config, prior_strength=0.0))
        super().__init__(core, cost_path, recovery_cost_path, demand_config=demand_config)
        from sglang.srt.mem_cache.full_factor.chunk_prefill_cost import ChunkPrefillCost

        self.prefill = ChunkPrefillCost(prefill_cost_path)
        self.chain_restore = None
        if chain_cost_path is not None:
            from sglang.srt.mem_cache.full_factor.chunk_restore_cost import ChunkRestoreCost

            self.chain_restore = ChunkRestoreCost(chain_cost_path)

    def cost_context(self, data):
        context = super().cost_context(data) + ('shared-demand-posterior', self.prefill.key)
        if self.chain_restore is not None:
            context += (self.chain_restore.key,)
        return context

    def service_components(self, totals, targets, endpoints, data):
        covered = endpoints <= self._coverage.get(data.family.family_id, 0)
        cost = np.empty(endpoints.shape, dtype=float)
        active = np.empty(endpoints.shape, dtype=float)
        recovery_cost = np.zeros(endpoints.shape, dtype=float)
        uncovered = ~covered
        if np.any(uncovered):
            active[uncovered] = totals[uncovered] - targets[uncovered]
            cost[uncovered] = self.prefill.cost(
                active[uncovered], targets[uncovered]
            )
        if np.any(covered):
            distance = endpoints[covered] - targets[covered]
            if self.chain_restore is not None:
                recovery = self.chain_restore.cost(distance)
            else:
                if np.any(distance < 0) or np.any(distance > self.restore_buckets[-1]):
                    raise ValueError("covered recovery distance exceeds calibrated range")
                recovery = np.full(distance.shape, self.physical_state_ms)
                positive = distance > 0
                recovery[positive] = self.restore_values[
                    np.searchsorted(self.restore_buckets, distance[positive])
                ]
            active[covered] = totals[covered] - endpoints[covered]
            recovery_cost[covered] = recovery
            cost[covered] = self.prefill.cost(
                active[covered], endpoints[covered]
            ) + recovery
        return cost, active, recovery_cost


def install(prefill_cost_path, chain_cost_path=None):
    """Adapt the existing worker's three-argument constructor in this process."""
    factor_aware_value.FactorAwareABPlanner = functools.partial(
        ChunkPrefillFactorAwarePlanner, prefill_cost_path=prefill_cost_path,
        chain_cost_path=chain_cost_path
    )


def worker(requests, results, config, cost_path, *, state_prior_config=None):
    """Spawn-safe entrypoint; install before the original worker imports its solver."""
    if os.environ.get("FULL_FACTOR_STATE_PLANNER", "ab") == "linear_hull":
        _linear_hull_worker(requests, results, config, cost_path,
                            state_prior_config=state_prior_config)
        return
    if state_prior_config is not None and state_prior_config.mode != "none":
        results.put(dict(error="State tail prior requires the linear_hull worker"))
        return
    previous = factor_aware_value.FactorAwareABPlanner
    try:
        install(os.environ["PREFILL_CHUNK_COST"], os.environ.get("FACTOR_CHAIN_COST"))
        _factor_worker(requests, results, config, cost_path)
    except BaseException:
        results.put(dict(error=traceback.format_exc()))
    finally:
        factor_aware_value.FactorAwareABPlanner = previous
