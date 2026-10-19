"""Optional read-only shadow hooks at the active worker dispatch boundary."""

import atexit
from dataclasses import asdict
from collections import OrderedDict
import functools
import hashlib
import json
import os
from pathlib import Path
import time

from full_factor_shadow import encoded_allocation, shadow_worker, traced_active_worker


def install(output, hooks, *, candidate_solver="a_only"):
    import sglang.srt.mem_cache.convreplay_async_planner as module
    from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
    from planner_shadow_transport import ShadowWorker

    if candidate_solver not in ("a_only", "state_dp", "grid_replace", "bucket_fast", "linear_hull"):
        raise ValueError(f"Unknown shadow candidate solver: {candidate_solver}")
    if getattr(module, "_full_factor_shadow_installed", False):
        if module._full_factor_shadow_solver != candidate_solver:
            raise ValueError("Cannot change an installed shadow solver")
        return
    module._full_factor_shadow_installed = True
    module._full_factor_shadow_solver = candidate_solver
    module._worker = traced_active_worker
    original_init = module.AsyncABWorker.__init__
    original_dispatch = module.AsyncABWorker._dispatch
    original_advance = module.AsyncABWorker.advance
    original_close = module.AsyncABWorker.close
    original_clear = module.AsyncABWorker.clear_pending
    instances = []

    def record(instance, event):
        if len(instance._shadow_events) < 2048:
            instance._shadow_events.append(event)
        else:
            instance._shadow_event_drops += 1

    def failure(instance, exc):
        record(instance, dict(type="error", error=repr(exc)))
        if instance._shadow is not None:
            shadow = instance._shadow
            instance._shadow = None
            try:
                shadow.close()
            except Exception as cleanup_error:
                record(instance, dict(type="error", error=repr(cleanup_error)))

    def poll(instance):
        if instance._shadow is not None:
            result = instance._shadow.advance()
            if result is not None:
                record(instance, result)
                if candidate_solver in ("grid_replace", "bucket_fast", "linear_hull") and result.get("type") == "shadow":
                    from full_factor_grid_guard import assess_grid_inventory
                    from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption
                    snapshot = instance._shadow_inventories.pop(result["snapshot_id"], None)
                    runtime = getattr(hooks, "RUNTIME", None)
                    if snapshot is None or runtime is None:
                        verdict = dict(valid=False, requires_replan=True,
                                       conflicts=[dict(reason="missing_inventory_context")])
                    else:
                        allocation = {g: LayoutOption(**dict(o, states=tuple(o["states"]), factors=()))
                                      for g, o in result["candidate"]["allocation"].items()}
                        verdict = assess_grid_inventory(snapshot, runtime.planner_inventory(), allocation)
                    record(instance, dict(type="grid_inventory_check", snapshot_id=result["snapshot_id"],
                                          measured=result["measured"], **verdict))

    @functools.wraps(original_init)
    def initialize(instance, config, cost_path):
        instance._shadow = None
        instance._shadow_events = []
        instance._shadow_event_drops = 0
        instance._shadow_sequence = 0
        instance._shadow_inventories = OrderedDict()
        instance._shadow_hook_ms = 0.0
        instance._shadow_output = Path(output) / f"worker_{os.getpid()}"
        original_init(instance, config, cost_path)
        instances.append(instance)
        try:
            if hooks.rank() != 0:
                raise RuntimeError("Shadow worker is restricted to TP rank zero")
            settings = dict(output=str(instance._shadow_output), cost_path=str(cost_path),
                            candidate_solver=candidate_solver,
                            recovery_cost_path=os.environ["FACTOR_AWARE_RECOVERY_COST"],
                            prefill_cost_path=os.environ["PREFILL_CHUNK_COST"],
                            chain_cost_path=os.environ.get("FACTOR_CHAIN_COST"),
                            demand_config=asdict(DemandPosteriorConfig.from_env()))
            settings["cost_hashes"] = {
                name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for name, path in settings.items() if name.endswith("_path") and path}
            instance._shadow_output.mkdir(parents=True, exist_ok=False)
            (instance._shadow_output / "settings.json").write_text(
                json.dumps(dict(settings=settings, config=asdict(config)), indent=2) + "\n")
            instance._shadow = ShadowWorker(shadow_worker, (config, settings))
        except Exception as exc:
            failure(instance, exc)

    @functools.wraps(original_dispatch)
    def dispatch(instance):
        job = instance.pending if not instance.busy else None
        if job is not None and instance._shadow is not None:
            instance._shadow_sequence += 1
            job = dict(job, _shadow_id=f"{os.getpid()}-{instance._shadow_sequence:06d}",
                       _shadow_measured=bool(hooks.ENABLED),
                       _shadow_submitted_at=time.perf_counter())
            instance.pending = job
        original_dispatch(instance)
        if job is not None and instance._shadow is not None:
            started = time.perf_counter()
            try:
                accepted = instance._shadow.submit(job)
                if accepted and candidate_solver in ("grid_replace", "bucket_fast", "linear_hull"):
                    # The active planner already deep-copied these CPU inventory
                    # objects into its job; no live pool/tree is retained here.
                    instance._shadow_inventories[job["_shadow_id"]] = {
                        group: runtime for group, (_, runtime) in job["inputs"].items()}
                    while len(instance._shadow_inventories) > 128:
                        instance._shadow_inventories.popitem(last=False)
                record(instance, dict(type="submit", snapshot_id=job["_shadow_id"],
                                     measured=job["_shadow_measured"], epoch=job["epoch"],
                                     revision=job["revision"], observed=job["observed"],
                                     accepted=accepted,
                                     errors=list(instance._shadow.errors)))
            except Exception as exc:
                failure(instance, exc)
            instance._shadow_hook_ms += (time.perf_counter()-started)*1000

    @functools.wraps(original_advance)
    def advance(instance):
        result = original_advance(instance)
        started = time.perf_counter()
        try:
            if result is not None and "_shadow_id" in result:
                record(instance, dict(type="active", snapshot_id=result["_shadow_id"],
                                     measured=result["_shadow_measured"],
                                     allocation=encoded_allocation(result.get("allocation", {})),
                                     solve_ms=result.get("solve_ms"), cpu_ms=result.get("cpu_ms"),
                                     coverage_stale=result.get("coverage_stale"), error=result.get("error")))
            poll(instance)
        except Exception as exc:
            failure(instance, exc)
        instance._shadow_hook_ms += (time.perf_counter()-started)*1000
        return result

    def flush(instance, stop=False):
        try:
            poll(instance)
            stats = dict(instance._shadow.stats) if instance._shadow is not None else {}
            event = dict(type="shutdown" if stop else "status", stats=stats,
                         event_drops=instance._shadow_event_drops, hook_ms=instance._shadow_hook_ms,
                         errors=list(instance._shadow.errors) if instance._shadow is not None else [])
            instance._shadow_output.mkdir(parents=True, exist_ok=True)
            with (instance._shadow_output / f"parent_{os.getpid()}.jsonl").open("w") as stream:
                for row in (*instance._shadow_events, event):
                    stream.write(json.dumps(row) + "\n")
        except Exception as exc:
            failure(instance, exc)

    @functools.wraps(original_close)
    def close(instance):
        try:
            flush(instance, stop=True)
            if instance._shadow is not None:
                shadow = instance._shadow
                instance._shadow = None
                try:
                    shadow.close()
                except Exception as exc:
                    record(instance, dict(type="error", error=repr(exc)))
        finally:
            original_close(instance)

    @functools.wraps(original_clear)
    def clear(instance):
        original_clear(instance)
        # Shadow results stay labeled by the old snapshot and cannot apply.
        record(instance, dict(type="clear", measured=bool(hooks.ENABLED)))

    module.AsyncABWorker.__init__ = initialize
    module.AsyncABWorker._dispatch = dispatch
    module.AsyncABWorker.advance = advance
    module.AsyncABWorker.clear_pending = clear
    module.AsyncABWorker.close = close
    original_request = hooks.Req.init_next_round_input

    @functools.wraps(original_request)
    def request(req, *args, **kwargs):
        command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
        result = original_request(req, *args, **kwargs)
        if command == "stop":
            for instance in instances:
                flush(instance)
        return result

    hooks.Req.init_next_round_input = request
    atexit.register(lambda: [flush(instance) for instance in instances])
