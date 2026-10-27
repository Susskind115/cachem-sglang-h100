"""CPU worker for the opt-in covered-prefix State valuation experiment."""

import os
import traceback


def worker(requests, results, config, cost_path):
    try:
        import torch
        torch.set_num_threads(1)
        from sglang.srt.mem_cache.convreplay_ab_planner import ABIntervalPlanner
        from sglang.srt.mem_cache.convreplay_async_planner import solve_snapshot
        from sglang.srt.mem_cache.convreplay_unified_value import RESTORE_CURVE, UnifiedValuePlanner

        mode = os.environ["FACTOR_AWARE_MODE"]
        core = UnifiedValuePlanner(restore_table=RESTORE_CURVE, config=config)
        if mode == "factor":
            from sglang.srt.mem_cache.full_factor.factor_aware_value import FactorAwareABPlanner
            solver = FactorAwareABPlanner(core, cost_path, os.environ["FACTOR_AWARE_RECOVERY_COST"])
        elif mode == "prefill":
            solver = ABIntervalPlanner(core, cost_path)
        else:
            raise ValueError(mode)
        while True:
            job = requests.get()
            if job is None:
                return
            if mode == "factor":
                solver.set_coverage(job["factor_coverage"])
            result = solve_snapshot(solver, job)
            result.update(factor_coverage=job["factor_coverage"],
                          coverage_witnesses=job["coverage_witnesses"],
                          factor_aware_mode=mode,
                          demand_posterior_diagnostics=dict(
                              solver.demand_posterior_diagnostics))
            results.put(result)
    except BaseException:
        results.put(dict(error=traceback.format_exc()))
