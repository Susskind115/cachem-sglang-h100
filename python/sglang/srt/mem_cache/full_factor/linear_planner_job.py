"""Shared CPU linear-hull solver and job result schema for sync/async callers."""

from dataclasses import asdict
import os


__all__ = ("create_solver", "solve_job")


def create_solver(config, cost_path, *, state_prior_config=None,
                  recovery_cost_path=None, prefill_cost_path=None,
                  chain_cost_path=None):
    """Create a persistent solver, defaulting omitted cost paths to legacy env."""
    # Import lazily: the linear solver inherits from chunk_prefill_planner.
    from sglang.srt.mem_cache.full_factor.full_factor_linear_planner import FullFactorLinearHullPlanner
    from sglang.srt.mem_cache.full_factor.linear_state_prior import LinearStatePriorConfig
    from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
    from sglang.srt.mem_cache.convreplay_unified_value import (
        RESTORE_CURVE, UnifiedValuePlanner,
    )

    core = UnifiedValuePlanner(restore_table=RESTORE_CURVE, config=config)
    if core.config.enable_factors:
        raise ValueError("linear_hull formal arm requires online_state_only")
    if recovery_cost_path is None:
        recovery_cost_path = os.environ["FACTOR_AWARE_RECOVERY_COST"]
    if prefill_cost_path is None:
        prefill_cost_path = os.environ["PREFILL_CHUNK_COST"]
    if chain_cost_path is None:
        chain_cost_path = os.environ.get("FACTOR_CHAIN_COST")
    return FullFactorLinearHullPlanner(
        core,
        cost_path,
        recovery_cost_path,
        prefill_cost_path,
        chain_cost_path,
        demand_config=DemandPosteriorConfig.from_env(),
        state_prior_config=state_prior_config or LinearStatePriorConfig(),
    )


def solve_job(solver, job):
    """Solve one frozen job with the existing accept_async-compatible schema."""
    from sglang.srt.mem_cache.full_factor.full_factor_grid_planner import logical_grid_positions
    from sglang.srt.mem_cache.convreplay_async_planner import solve_snapshot

    solver.set_coverage(job["factor_coverage"])
    result = solve_snapshot(solver, job)
    state_lattice = {
        group: logical_grid_positions(data, runtime, option.states)
        for group, option in result["allocation"].items()
        for data, runtime in (job["inputs"][group],)
    }
    result.update(
        factor_coverage=job["factor_coverage"],
        coverage_witnesses=job["coverage_witnesses"],
        factor_aware_mode=os.environ.get("FACTOR_AWARE_MODE", "factor"),
        state_planner="linear_hull",
        state_lattice=state_lattice,
        demand_posterior_diagnostics=dict(solver.demand_posterior_diagnostics),
        linear_state_prior=asdict(solver.state_prior_config),
        state_prior_diagnostics=dict(solver.state_prior_diagnostics),
    )
    return result
