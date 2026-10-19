"""Startup-only inline execution of the existing planner snapshot protocol."""

from functools import wraps
import logging
import time
import traceback


logger = logging.getLogger(__name__)


class InlineSnapshotExecutor:
    """One replaceable pending snapshot, solved only at the common batch boundary."""

    execution_mode = "sync"

    def __init__(self, config, cost_path, *, solver_factory, solve_job,
                 prepare_snapshot, validate_result):
        self.pending = None
        self.busy = False
        self.submitted = 0
        self.replaced = 0
        self.closed = False
        self._solve_job = solve_job
        self._prepare_snapshot = prepare_snapshot
        self._validate_result = validate_result
        self._initial_error = None
        try:
            self.solver = solver_factory(config, cost_path)
        except Exception:
            self.solver = None
            self._initial_error = traceback.format_exc()

    def submit(self, job):
        if self.closed:
            raise RuntimeError("Inline planner is closed")
        if self.pending is not None:
            self.replaced += 1
        try:
            self.pending = self._prepare_snapshot(self, job)
        except Exception:
            self.pending = dict(_inline_error=traceback.format_exc())

    def advance(self):
        if self.closed or self.pending is None:
            return None
        job, self.pending = self.pending, None
        self.submitted += 1
        self.busy = True
        try:
            if self._initial_error:
                return dict(error=self._initial_error)
            if "_inline_error" in job:
                return dict(error=job["_inline_error"])
            result = self._solve_job(self.solver, job)
            return self._validate_result(result)
        except Exception:
            return dict(error=traceback.format_exc())
        finally:
            self.busy = False

    def clear_pending(self):
        self.pending = None

    def close(self):
        self.clear_pending()
        self.closed = True


def flush_before_capture(runtime):
    """Every rank enters, including when rank zero has no pending snapshot."""
    started = time.perf_counter()
    planner = runtime._online_planner
    group = runtime.model_runner.tp_group
    packet = None
    if group.rank_in_group == 0:
        executor = runtime._async_worker
        try:
            if executor is None:
                raise RuntimeError("Inline planner executor missing on TP rank zero")
            result = executor.advance()
            packet = dict(result=result, active=bool(executor.busy or executor.pending is not None),
                          submitted=executor.submitted, replaced=executor.replaced)
        except Exception:
            packet = dict(result=dict(error=traceback.format_exc()), active=False,
                          submitted=getattr(executor, "submitted", 0),
                          replaced=getattr(executor, "replaced", 0))
    packet = group.broadcast_object(packet)
    runtime._async_work = packet["active"]
    stats = getattr(runtime, "_planner_execution_stats", None)
    if stats is None:
        stats = dict(boundaries=0, empty=0, results=0, accepted=0, rejected=0,
                     errors=0, wall_ms=0.0, solve_ms=0.0)
        runtime._planner_execution_stats = stats
    stats["boundaries"] += 1
    planner.async_stats.update(submitted=packet["submitted"], replaced=packet["replaced"])
    result = packet["result"]
    try:
        if result is None:
            stats["empty"] += 1
            return
        if "error" in result:
            stats["errors"] += 1
            raise RuntimeError(result["error"])
        stats["results"] += 1
        stats["solve_ms"] += result["solve_ms"]
        envelope = planner.accept_async(result)
        if envelope is not None:
            runtime._apply_online_envelope(envelope, planner_cpu_ms=result["solve_ms"])
            stats["accepted"] += 1
        else:
            stats["rejected"] += 1
        logger.info(
            "ConvReplay sync result revision=%d accepted=%s age_requests=%d solve_ms=%.4f cpu_ms=%.4f",
            result["revision"], envelope is not None,
            planner._async_observed - result["observed"], result["solve_ms"], result["cpu_ms"],
        )
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        stats["wall_ms"] += elapsed
        planner.async_stats["main_ms"] += elapsed


def validate_sync_contract(server_args):
    if (getattr(server_args, "enable_dp_attention", False)
            or getattr(server_args, "dp_size", 1) != 1
            or getattr(server_args, "pp_size", 1) != 1
            or not getattr(server_args, "disable_overlap_schedule", True)):
        raise ValueError("Sync linear execution requires pure TP, dp_size=pp_size=1, "
                         "no DP attention and disabled overlap scheduling")


def install_runtime_boundary(runtime_class, async_worker_module, *, executor_factory):
    """Reuse snapshot generation/acceptance; only execution and its boundary change."""
    if runtime_class.__dict__.get("_planner_execution") is not None:
        raise RuntimeError("Planner execution mode is fixed at startup")
    original_poll = runtime_class.poll_async_plan
    original_prepare = runtime_class.prepare_state_only_batch

    @wraps(original_poll)
    def poll(runtime):
        # Consuming at the old batch-start poll would miss newly admitted jobs.
        return None

    @wraps(original_prepare)
    def prepare(runtime, requests):
        validate_sync_contract(runtime.model_runner.server_args)
        flush_before_capture(runtime)
        return original_prepare(runtime, requests)

    async_worker_module.AsyncABWorker = executor_factory
    runtime_class.poll_async_plan = poll
    runtime_class.prepare_state_only_batch = prepare
    runtime_class._planner_execution = "sync"


def execution_report(runtime, mode):
    executor = getattr(runtime, "_async_worker", None)
    return dict(mode=mode, snapshot_protocol="versioned_snapshot",
                local_executor=(getattr(executor, "execution_mode", "async")
                                if executor is not None else None),
                background_worker=bool(executor is not None and mode == "async"),
                counters=dict(getattr(runtime, "_planner_execution_stats", {})))
