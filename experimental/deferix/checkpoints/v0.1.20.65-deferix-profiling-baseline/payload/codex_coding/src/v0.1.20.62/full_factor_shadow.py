"""Isolated AB mirror and State-only shadow evaluation on frozen CPU jobs."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import time
import traceback


def encoded_allocation(allocation):
    return {group: asdict(option) for group, option in allocation.items()}


class RequestTap:
    def __init__(self, channel):
        self.channel = channel
        self.job = None

    def get(self):
        self.job = self.channel.get()
        return self.job


class ResultTap:
    def __init__(self, channel, requests):
        self.channel, self.requests = channel, requests

    def put(self, result):
        job = self.requests.job
        if job is not None and "_shadow_id" in job:
            result = dict(result, _shadow_id=job["_shadow_id"],
                          _shadow_measured=job["_shadow_measured"])
        self.channel.put(result)


def traced_active_worker(requests, results, config, cost_path):
    # Delegate all active solving to the unchanged production worker.
    from chunk_prefill_planner import worker
    tapped = RequestTap(requests)
    worker(tapped, ResultTap(results, tapped), config, cost_path)


def make_solvers(config, settings):
    from chunk_prefill_planner import ChunkPrefillFactorAwarePlanner
    from full_factor_state_planner import FullFactorStatePlanner
    from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
    from sglang.srt.mem_cache.convreplay_unified_value import RESTORE_CURVE, UnifiedValuePlanner

    args = (settings["cost_path"], settings["recovery_cost_path"],
            settings["prefill_cost_path"], settings["chain_cost_path"])
    demand = DemandPosteriorConfig(**settings["demand_config"])
    mirror = ChunkPrefillFactorAwarePlanner(
        UnifiedValuePlanner(restore_table=RESTORE_CURVE, config=config), *args)
    mirror.demand_posterior_config = demand
    candidate_kind = settings.get("candidate_solver", "a_only")
    if candidate_kind == "linear_hull":
        from full_factor_linear_planner import FullFactorLinearHullPlanner
        candidate_class = FullFactorLinearHullPlanner
    elif candidate_kind == "bucket_fast":
        from full_factor_bucket_planner import FullFactorBucketPlanner
        candidate_class = FullFactorBucketPlanner
    elif candidate_kind == "grid_replace":
        from full_factor_grid_planner import FullFactorGridPlanner
        candidate_class = FullFactorGridPlanner
    elif candidate_kind == "state_dp":
        from full_factor_state_dp import FullFactorStateDPPlanner
        candidate_class = FullFactorStateDPPlanner
    elif candidate_kind == "a_only":
        candidate_class = FullFactorStatePlanner
    else:
        raise ValueError(f"Unknown shadow candidate solver: {candidate_kind}")
    candidate = candidate_class(
        UnifiedValuePlanner(restore_table=RESTORE_CURVE, config=config), *args,
        demand_config=demand)
    return mirror, candidate


def evaluate_job(job, mirror, candidate):
    from full_factor_state_planner import evaluate_layout
    from sglang.srt.mem_cache.convreplay_async_planner import solve_snapshot

    started = time.perf_counter()
    grid = getattr(candidate, "candidate_policy", None) == "grid_replace"
    if grid:
        from full_factor_grid_guard import verify_frozen_prefix_identities
        verdict = verify_frozen_prefix_identities(job)
        if not verdict["valid"] or not verdict["checked"]:
            return dict(type="shadow_rejected", snapshot_id=job["_shadow_id"],
                        measured=job["_shadow_measured"], reason="prefix_identity",
                        candidate_class=type(candidate).__name__, rejection=verdict)
    outputs = {}
    for name, solver in (("mirror", mirror), ("candidate", candidate)):
        solver.set_coverage(job["factor_coverage"])
        result = solve_snapshot(solver, job)
        allocation = result["allocation"]
        rescored, objective_rescored = {}, {}
        linear = name == "candidate" and hasattr(solver, "linear_cost_metadata")
        for group, option in allocation.items():
            data, runtime = job["inputs"][group]
            rescored[group] = evaluate_layout(
                mirror, data, runtime, option.states,
                allow_existing_nonaligned=grid)
            objective_rescored[group] = evaluate_layout(
                solver, data, runtime, option.states,
                allow_existing_nonaligned=grid) if linear else rescored[group]
        feasible = set(allocation) == set(job["inputs"]) and all(
            not option.factors
            and tuple(sorted(set(option.states))) == option.states
            and all(0 < s <= job["inputs"][g][0].current_prefix_limit
                    and (s % 64 == 0 or (grid and s in (
                        set(job["inputs"][g][1].states) | job["inputs"][g][1].pending_states)))
                    for s in option.states)
            and len(option.states) <= solver.core.config.max_local_budget_state_equivalents
            and option.resource_eighths == 8 * len(option.states)
            for g, option in allocation.items())
        feasible = feasible and sum(len(o.states) for o in allocation.values()) <= job["budget"]
        if grid and name == "candidate":
            from full_factor_grid_planner import validate_grid_layouts
            validate_grid_layouts(solver, job["inputs"], allocation, budget=job["budget"])
        score_errors = {g: objective_rescored[g].score_ms - o.score_ms
                        for g, o in allocation.items()
                        if abs(objective_rescored[g].score_ms - o.score_ms) > 1e-7}
        outputs[name] = dict(allocation=encoded_allocation(allocation),
                             rescored=encoded_allocation(rescored), feasible=feasible,
                             score_errors=score_errors, solve_ms=result["solve_ms"],
                             cpu_ms=result["cpu_ms"])
        if linear:
            outputs[name].update(
                score_model="linear_q_v2",
                objective_rescored=encoded_allocation(objective_rescored),
                linear_cost_metadata=solver.linear_cost_metadata)
    states = lambda options: {g: tuple(o["states"]) for g, o in options.items()}
    report = dict(type="shadow", snapshot_id=job["_shadow_id"],
                candidate_class=type(candidate).__name__,
                measured=job["_shadow_measured"], epoch=job["epoch"],
                revision=job["revision"], observed=job["observed"],
                ab_a=encoded_allocation(mirror.last_a), ab_b=encoded_allocation(mirror.last_b),
                same_layout=states(outputs["mirror"]["allocation"]) == states(outputs["candidate"]["allocation"]),
                candidate_matches_a=states(outputs["candidate"]["allocation"]) ==
                {g: o.states for g, o in mirror.last_a.items()},
                queue_ms=(started-job["_shadow_submitted_at"])*1000,
                age_ms=(time.perf_counter()-job["_shadow_submitted_at"])*1000,
                **outputs)
    if grid:
        report["grid_diagnostics"] = candidate.grid_diagnostics
        if hasattr(candidate, "bucket_diagnostics"):
            report["bucket_diagnostics"] = candidate.bucket_diagnostics
        report["legacy_runtime_lattice_compatible"] = {
            group: not option["states"] or all(
                (s-option["states"][0]) % 64 == 0 for s in option["states"])
            for group, option in outputs["candidate"]["allocation"].items()}
    return report


def shadow_worker(requests, results, config, settings):
    try:
        import torch
        torch.set_num_threads(1)
        mirror, candidate = make_solvers(config, settings)
        output = Path(settings["output"])
        (output / "snapshots").mkdir(parents=True, exist_ok=True)
        count = 0
        with (output / "shadow_results.jsonl").open("a", buffering=1) as log:
            while True:
                job = requests.get()
                if job is None:
                    return
                payload = pickle.dumps(job, protocol=5)
                digest = hashlib.sha256(payload).hexdigest()
                if count < 128:
                    (output / "snapshots" / (job["_shadow_id"] + ".pkl")).write_bytes(payload)
                count += 1
                before = payload
                try:
                    result = evaluate_job(job, mirror, candidate)
                except ValueError as exc:
                    from full_factor_grid_planner import GridInventoryConflict
                    if not isinstance(exc, GridInventoryConflict):
                        raise
                    result = dict(type="shadow_rejected", snapshot_id=job["_shadow_id"],
                                  measured=job["_shadow_measured"], reason="grid_inventory_conflict",
                                  candidate_class=type(candidate).__name__,
                                  rejection=dict(group=exc.group, anchor=exc.anchor,
                                                 endpoints=exc.endpoints, reason=exc.reason))
                result["input_sha256"] = digest
                result.update(epoch=job["epoch"], revision=job["revision"], observed=job["observed"])
                result["input_unchanged"] = before == pickle.dumps(job, protocol=5)
                log.write(json.dumps(result) + "\n")
                results.put(result)
    except BaseException:
        results.put(dict(type="error", error=traceback.format_exc()))
