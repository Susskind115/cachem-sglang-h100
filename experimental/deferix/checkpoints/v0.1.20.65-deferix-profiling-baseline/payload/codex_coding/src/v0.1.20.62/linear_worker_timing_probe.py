"""Opt-in CPU clocks for the current lazy launcher's linear async worker.

Usage: import launch_lazy_candidate_pressure as base; probe = install(base).
Output precedence: explicit directory, DEFERIX_TIMING_OUTPUT, LIFECYCLE_OUTPUT.
Each PID writes planner_clock_pid<PID>.jsonl, without GPU calls or large payloads.
Queue.put returning is a host boundary, not evidence of byte readability.
desired_update_end includes StatePlanTransition.update's reconciliation work.
"""

import atexit
from contextvars import ContextVar
import functools
import json
import os
from pathlib import Path
import time
import weakref


_KEYS = ("epoch", "revision", "observed")


def _tag(payload=None):
    return {key: payload.get(key) if isinstance(payload, dict) else None
            for key in _KEYS}


class PlannerClock:
    """Line-buffered per-PID output; diagnostic I/O errors never replace work."""

    def __init__(self, output_dir, rank):
        self.output_dir = Path(output_dir).resolve()
        self.rank = rank
        self.error = None
        self._stream = None
        self._pid = None

    def emit(self, phase, tag=None, **fields):
        if self.error is not None:
            return
        try:
            row = dict(kind="planner_clock", phase=phase,
                       time_ns=time.perf_counter_ns(), pid=os.getpid(),
                       rank=self.rank() if callable(self.rank) else self.rank,
                       **_tag(tag), **fields)
            if self._pid != row["pid"]:
                self._stream = None
                self._pid = row["pid"]
            if self._stream is None:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                path = self.output_dir / f"planner_clock_pid{self._pid}.jsonl"
                self._stream = path.open("a", buffering=1, encoding="ascii")
            self._stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        except Exception as exc:
            self.error = type(exc).__name__

    def flush(self):
        try:
            if self._stream is not None:
                self._stream.flush()
        except Exception as exc:
            self.error = type(exc).__name__

    def close(self):
        self.flush()
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception as exc:
                self.error = type(exc).__name__
            self._stream = None


class _QueueProxy:
    def __init__(self, channel):
        self.channel = channel

    def __getattr__(self, name):
        return getattr(self.channel, name)


def worker(requests, results, config, cost_path, *, original_worker,
           output_dir, rank):
    """Spawn-safe wrapper carrying the captured callable, never the patched target.

    In particular, a child importing this module does not resolve _worker again
    and cannot accidentally select the old factor_aware_async AB implementation.
    """
    clock = PlannerClock(output_dir, rank)
    context = _tag()
    get_id = 0

    class Requests(_QueueProxy):
        def get(self, *args, **kwargs):
            nonlocal context, get_id
            get_id += 1
            context = _tag()
            clock.emit("worker_get_begin", get_id=get_id)
            error = None
            try:
                job = self.channel.get(*args, **kwargs)
                context = _tag(job)
                return job
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                clock.emit("worker_get_end", context, get_id=get_id, error=error)

    class Results(_QueueProxy):
        def put(self, result, *args, **kwargs):
            tag = _tag(result) if isinstance(result, dict) and "epoch" in result else context
            clock.emit("result_put_begin", tag)
            error = None
            try:
                return self.channel.put(result, *args, **kwargs)
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                clock.emit("result_put_end", tag, error=error)

    import linear_planner_job as jobs
    original_solve = jobs.solve_job

    @functools.wraps(original_solve)
    def solve(solver, job):
        tag = _tag(job)
        clock.emit("solve_job_begin", tag)
        error = None
        try:
            return original_solve(solver, job)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            clock.emit("solve_job_end", tag, error=error)

    jobs.solve_job = solve
    try:
        return original_worker(Requests(requests), Results(results), config, cost_path)
    finally:
        jobs.solve_job = original_solve
        clock.close()


def install(base, output_dir=None):
    """Install once on launch_lazy_candidate_pressure itself; return a flush handle.

    Calling install is the opt-in; importing this module alone has no effects.
    The launcher must call it before constructing any AsyncABWorker instances.
    Ordinary runtime poll/NVTX spans belong to the launcher's host-span probe.
    """
    directory = (output_dir or os.environ.get("DEFERIX_TIMING_OUTPUT")
                 or os.environ.get("LIFECYCLE_OUTPUT"))
    if not directory:
        raise ValueError("Provide output_dir, DEFERIX_TIMING_OUTPUT or LIFECYCLE_OUTPUT")
    if (not base.linear or base.options.planner_execution != "async"
            or os.environ.get("FULL_FACTOR_STATE_PLANNER") != "linear_hull"):
        raise ValueError("Timing probe requires the current linear_hull async launcher")

    observer = base.base.configured.base
    hooks = base.base.budget.hooks
    asynchronous = observer.async_module
    Worker = asynchronous.AsyncABWorker
    previous = getattr(Worker, "_linear_worker_timing_probe", None)
    if previous is not None:
        if previous.output_dir != Path(directory).resolve():
            raise ValueError("Cannot change an installed timing output directory")
        return previous

    # Preserve partial arguments (including the immutable State prior) for spawn.
    original_worker = asynchronous._worker
    leaf = original_worker
    while isinstance(leaf, functools.partial):
        leaf = leaf.func
    import chunk_prefill_planner as chunk
    if leaf is not chunk.worker and leaf is not chunk._linear_hull_worker:
        raise ValueError("Expected the current chunk_prefill_planner linear worker")

    clock = PlannerClock(directory, hooks.rank)
    target = functools.partial(worker, original_worker=original_worker,
                               output_dir=str(clock.output_dir), rank=None)
    original_init = Worker.__init__

    @functools.wraps(original_init)
    def initialize(instance, *args, **kwargs):
        # Installation can precede distributed init; capture the owner rank now.
        previous_target = asynchronous._worker
        asynchronous._worker = functools.partial(target, rank=hooks.rank())
        try:
            value = original_init(instance, *args, **kwargs)
        finally:
            asynchronous._worker = previous_target
        instance._planner_clock_inflight = _tag()

        class Requests(_QueueProxy):
            def put_nowait(self, job):
                tag = _tag(job)
                clock.emit("dispatch_begin", tag)
                error = None
                try:
                    result = self.channel.put_nowait(job)
                    instance._planner_clock_inflight = tag
                    return result
                except BaseException as exc:
                    error = type(exc).__name__
                    raise
                finally:
                    clock.emit("dispatch_end", tag, error=error)

        class Results(_QueueProxy):
            def get_nowait(self):
                result = self.channel.get_nowait()
                tag = (_tag(result) if isinstance(result, dict) and "epoch" in result
                       else instance._planner_clock_inflight)
                clock.emit("advance_result", tag,
                           error="worker_error" if isinstance(result, dict) and "error" in result else None)
                return result

        instance.requests = Requests(instance.requests)
        instance.results = Results(instance.results)
        return value

    original_submit = Worker.submit

    @functools.wraps(original_submit)
    def submit(instance, job):
        tag = _tag(job)
        clock.emit("submit_begin", tag)
        error = None
        try:
            return original_submit(instance, job)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            clock.emit("submit_end", tag, error=error)

    accepted = weakref.WeakKeyDictionary()
    applying = ContextVar("linear_worker_timing_apply", default=None)
    Planner = observer.ConvReplayOnlinePlanner
    original_accept = Planner.accept_async

    @functools.wraps(original_accept)
    def accept(planner, result):
        tag = _tag(result)
        clock.emit("accept_begin", tag)
        envelope = None
        error = None
        try:
            envelope = original_accept(planner, result)
            if envelope is not None:
                accepted[planner] = (envelope, tag)
            return envelope
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            clock.emit("accept_end", tag, accepted=envelope is not None, error=error)

    Runtime = hooks.Runtime
    original_apply = Runtime._apply_online_envelope

    @functools.wraps(original_apply)
    def apply(runtime, envelope, *args, **kwargs):
        prior = accepted.get(runtime._online_planner)
        tag = prior[1] if prior is not None and prior[0] is envelope else _tag()
        token = applying.set(tag)
        clock.emit("apply_begin", tag)
        error = None
        try:
            return original_apply(runtime, envelope, *args, **kwargs)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            clock.emit("apply_end", tag, error=error)
            applying.reset(token)

    Transition = observer.StatePlanTransition
    original_update = Transition.update

    @functools.wraps(original_update)
    def update(transition, generation, desired):
        tag = applying.get()
        if tag is None:
            return original_update(transition, generation, desired)
        clock.emit("desired_update_begin", tag, generation=generation)
        error = None
        try:
            return original_update(transition, generation, desired)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            clock.emit("desired_update_end", tag, generation=generation, error=error)

    original_flush = hooks.flush

    @functools.wraps(original_flush)
    def flush(*args, **kwargs):
        try:
            return original_flush(*args, **kwargs)
        finally:
            clock.flush()

    asynchronous._worker = target
    Worker.__init__ = initialize
    Worker.submit = submit
    Planner.accept_async = accept
    Runtime._apply_online_envelope = apply
    Transition.update = update
    hooks.flush = flush
    Worker._linear_worker_timing_probe = clock
    atexit.register(clock.close)
    return clock
