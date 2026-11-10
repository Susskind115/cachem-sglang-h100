"""Explicit configuration and spawn-safe worker for the linear-hull planner."""

from dataclasses import asdict, dataclass, replace
import traceback


__all__ = ("PlannerSettings", "create_solver", "solve_job", "worker")


@dataclass(frozen=True)
class PlannerSettings:
    recovery_cost_path: str
    prefill_cost_path: str
    chain_cost_path: str | None
    state_prior_mode: str = "tail"
    state_prior_strength: float = 2.0
    demand_mode: str = "frequency"
    demand_strength: float = 4.0
    position_bins: int = 16
    length_bins: int = 4
    local_state_cap: int = 4


def create_solver(config, cost_path, settings):
    """Construct a persistent solver without consulting environment settings."""
    from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
    from sglang.srt.mem_cache.convreplay_unified_value import (
        RESTORE_CURVE,
        UnifiedValuePlanner,
    )
    from sglang.srt.mem_cache.full_factor.full_factor_linear_planner import (
        FullFactorLinearHullPlanner,
    )
    from sglang.srt.mem_cache.full_factor.linear_state_prior import LinearStatePriorConfig

    config = replace(
        config,
        max_local_budget_state_equivalents=settings.local_state_cap,
    )
    core = UnifiedValuePlanner(restore_table=RESTORE_CURVE, config=config)
    if core.config.enable_factors:
        raise ValueError("linear_hull formal arm requires online_state_only")
    return FullFactorLinearHullPlanner(
        core,
        cost_path,
        settings.recovery_cost_path,
        settings.prefill_cost_path,
        settings.chain_cost_path,
        demand_config=DemandPosteriorConfig(
            mode=settings.demand_mode,
            strength=settings.demand_strength,
            position_bins=settings.position_bins,
            length_bins=settings.length_bins,
        ),
        state_prior_config=LinearStatePriorConfig(
            mode=settings.state_prior_mode,
            strength=settings.state_prior_strength,
        ),
    )


def solve_job(solver, job):
    """Return the existing async result schema with a fixed Factor mode."""
    from sglang.srt.mem_cache.convreplay_async_planner import solve_snapshot
    from sglang.srt.mem_cache.full_factor.full_factor_grid_planner import (
        logical_grid_positions,
    )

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
        factor_aware_mode="factor",
        state_planner="linear_hull",
        state_lattice=state_lattice,
        demand_posterior_diagnostics=dict(solver.demand_posterior_diagnostics),
        linear_state_prior=asdict(solver.state_prior_config),
        state_prior_diagnostics=dict(solver.state_prior_diagnostics),
    )
    return result


def worker(requests, results, config, cost_path, *, settings):
    """Reuse one single-threaded CPU solver until shutdown or an error."""
    try:
        import torch

        torch.set_num_threads(1)
        solver = create_solver(config, cost_path, settings)
        while True:
            job = requests.get()
            if job is None:
                return
            results.put(solve_job(solver, job))
    except BaseException:
        results.put(dict(error=traceback.format_exc()))
