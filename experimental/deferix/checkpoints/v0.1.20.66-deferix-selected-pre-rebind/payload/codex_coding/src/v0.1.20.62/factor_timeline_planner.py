"""Opt-in host-side timeline around the unchanged Factor-aware async worker.

The launcher supplies factor_timeline_events (emit/flush) and calls install(base)
after importing launch_factor_aware_planner as base. Worker events are flushed
once per result because AsyncABWorker.close terminates the spawned process.
"""

import builtins
import functools
import os
import sys
import time


def _tag(payload):
    if not isinstance(payload, dict):
        return {}
    return {key: payload[key] for key in ("epoch", "revision", "observed")
            if key in payload}


class _QueueProxy:
    def __init__(self, channel):
        self.channel = channel

    def __getattr__(self, name):
        return getattr(self.channel, name)


def worker(requests, results, config, cost_path):
    """Spawn target: observe original worker without copying its solve loop."""
    entered_ns = time.perf_counter_ns()
    import factor_timeline_events as events
    from factor_aware_async import worker as original_worker

    mode = os.environ.get("FACTOR_AWARE_MODE")
    events.emit("worker_target_entry", time_ns=entered_ns, mode=mode)
    context = {}
    first_get = True
    previous_flush_ns = None
    original_import = builtins.__import__

    class Requests(_QueueProxy):
        def get(self, *args, **kwargs):
            nonlocal first_get
            if first_get:
                builtins.__import__ = original_import
                events.emit("worker_ready", mode=mode)
                first_get = False
            events.emit("worker_job_get_begin", mode=mode)
            job = self.channel.get(*args, **kwargs)
            context.clear()
            context.update(_tag(job))
            events.emit("worker_job_get_end", mode=mode, shutdown=job is None, **context)
            return job

    class Results(_QueueProxy):
        def put(self, result, *args, **kwargs):
            nonlocal previous_flush_ns
            tag = _tag(result) or context
            started = time.perf_counter_ns()
            events.emit("worker_result_put_begin", mode=mode, error="error" in result,
                        previous_flush_ns=previous_flush_ns, **tag)
            value = self.channel.put(result, *args, **kwargs)
            events.emit("worker_result_put_end", mode=mode, error="error" in result,
                        put_call_ns=time.perf_counter_ns() - started, **tag)
            flush_started = time.perf_counter_ns()
            events.flush()
            previous_flush_ns = time.perf_counter_ns() - flush_started
            return value

    restored = []
    imports_ended = False
    wrapped = set()

    def wrap_init(cls, label):
        if cls in wrapped:
            return
        wrapped.add(cls)
        original = cls.__init__

        @functools.wraps(original)
        def initialize(instance, *args, **kwargs):
            events.emit(label + "_ctor_begin", mode=mode)
            try:
                return original(instance, *args, **kwargs)
            finally:
                events.emit(label + "_ctor_end", mode=mode)

        cls.__init__ = initialize
        restored.append((cls, original))

    original_solve = None
    async_module = None

    def traced_import(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal original_solve, async_module, imports_ended
        fromlist = fromlist or ()
        factor_import = name == "factor_aware_value" and "FactorAwareABPlanner" in fromlist
        if factor_import:
            events.emit("worker_factor_import_begin", mode=mode)
        module = original_import(name, globals, locals, fromlist, level)
        if (name == "sglang.srt.mem_cache.convreplay_async_planner"
                and "solve_snapshot" in fromlist and async_module is None):
            async_module = module
            original_solve = module.solve_snapshot

            @functools.wraps(original_solve)
            def solve(solver, job):
                tag = _tag(job)
                events.emit("worker_solve_begin", mode=mode, **tag)
                try:
                    return original_solve(solver, job)
                finally:
                    events.emit("worker_solve_end", mode=mode, **tag)

            module.solve_snapshot = solve
        elif (name == "sglang.srt.mem_cache.convreplay_unified_value"
              and "UnifiedValuePlanner" in fromlist):
            wrap_init(module.UnifiedValuePlanner, "worker_core")
            if mode == "prefill" and not imports_ended:
                events.emit("worker_imports_end", mode=mode)
                imports_ended = True
                wrap_init(sys.modules["sglang.srt.mem_cache.convreplay_ab_planner"].ABIntervalPlanner,
                          "worker_solver")
        elif factor_import and not imports_ended:
            events.emit("worker_imports_end", mode=mode)
            imports_ended = True
            wrap_init(module.FactorAwareABPlanner, "worker_solver")
        return module

    builtins.__import__ = traced_import
    events.emit("worker_imports_begin", mode=mode)
    try:
        return original_worker(Requests(requests), Results(results), config, cost_path)
    finally:
        builtins.__import__ = original_import
        for cls, original in reversed(restored):
            cls.__init__ = original
        if async_module is not None:
            async_module.solve_snapshot = original_solve


def install(base):
    """Layer timeline hooks outside launch_factor_aware_planner's existing hooks."""
    import factor_timeline_events as events
    from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity

    rank = base.hooks.rank
    asynchronous = base.async_module
    asynchronous._worker = worker
    Worker = asynchronous.AsyncABWorker
    original_init = Worker.__init__

    @functools.wraps(original_init)
    def initialize(instance, *args, **kwargs):
        events.emit("parent_worker_init_begin", rank=rank())
        value = original_init(instance, *args, **kwargs)
        events.emit("parent_worker_init_end", rank=rank(), worker_pid=instance.process.pid)
        return value

    Worker.__init__ = initialize
    original_submit = Worker.submit

    @functools.wraps(original_submit)
    def submit(instance, job):
        events.emit("parent_submit_begin", rank=rank(), busy=instance.busy,
                    replaced_pending=_tag(instance.pending) if instance.pending else None,
                    **_tag(job))
        value = original_submit(instance, job)
        events.emit("parent_submit_end", rank=rank(), busy=instance.busy,
                    pending=_tag(instance.pending) if instance.pending else None,
                    **_tag(job))
        return value

    Worker.submit = submit
    original_dispatch = Worker._dispatch

    @functools.wraps(original_dispatch)
    def dispatch(instance):
        job = instance.pending if instance.pending is not None and not instance.busy else None
        if job is None:
            return original_dispatch(instance)
        tag = _tag(job)
        events.emit("parent_dispatch_begin", rank=rank(), **tag)
        value = original_dispatch(instance)
        events.emit("parent_dispatch_end", rank=rank(), busy=instance.busy,
                    submitted=instance.submitted, **tag)
        return value

    Worker._dispatch = dispatch
    original_advance = Worker.advance

    @functools.wraps(original_advance)
    def advance(instance):
        poll_enter_ns = time.perf_counter_ns()
        result = original_advance(instance)
        if result is not None:
            events.emit("parent_advance_received", rank=rank(), poll_enter_ns=poll_enter_ns,
                        coverage_stale=result.get("coverage_stale"),
                        error=result.get("error"), **_tag(result))
        return result

    Worker.advance = advance
    Planner = base.ConvReplayOnlinePlanner
    original_accept = Planner.accept_async

    @functools.wraps(original_accept)
    def accept(planner, result):
        events.emit("parent_accept_begin", rank=rank(), coverage_stale=result.get("coverage_stale"),
                    **_tag(result))
        value = original_accept(planner, result)
        events.emit("parent_accept_end", rank=rank(), accepted=value is not None,
                    applied_revision=planner._async_applied,
                    applied_observed=planner._async_observed,
                    age_requests=planner.async_stats["last_age_requests"],
                    generation=planner.generation, **_tag(result))
        return value

    Planner.accept_async = accept
    Store = base.full.FullFactorCache
    original_store_init = Store.__init__

    @functools.wraps(original_store_init)
    def initialize_store(store, *args, **kwargs):
        value = original_store_init(store, *args, **kwargs)
        previous = store.trace_restore

        def trace(rid, record, endpoint, source, source_route, promote, reused_from):
            if source == 0 and base.hooks.ENABLED and rid.startswith("life_"):
                try:
                    transition = store.runtime._get_state_transition()
                    identities = {}

                    def identity(position):
                        if position not in identities:
                            identities[position] = _token_prefix_identity(record.tokens[:position])
                        return identities[position]

                    def describe(route, wanted, phase, owner=None, ref=None):
                        position = route[1]
                        within = position <= endpoint
                        return {"route": route, "identity": wanted, "phase": phase,
                                "owner": owner,
                                "slot": ref.slot_id if ref is not None else None,
                                "slot_generation": ref.generation if ref is not None else None,
                                "within_endpoint": within,
                                "compatible": within and wanted == identity(position)}

                    entries = [describe(route, ticket.identity, ticket.phase,
                                        ticket.owner, ticket.ref)
                               for route, ticket in transition.entries.items()]
                    desired = [describe(route, wanted, "desired")
                               for route, wanted in transition.desired.items()]
                    promotions = {str(position): [{"route": route, "identity": wanted}
                                                  for route, wanted in rows]
                                  for position, rows in promote.items()}
                    events.emit("source0_inventory", rank=rank(), rid=rid, endpoint=endpoint,
                                source_route=source_route, reused_from=reused_from,
                                record_group=record.group,
                                record_generation=record.generation,
                                transition_generation=transition.generation,
                                entries=entries, desired=desired, promotions=promotions)
                except Exception as exc:  # noqa: BLE001 - diagnostics must not abort restore
                    events.emit("source0_inventory_error", rank=rank(), rid=rid,
                                error=repr(exc))
            if previous is not None:
                return previous(rid, record, endpoint, source, source_route,
                                promote, reused_from)

        store.trace_restore = trace
        return value

    Store.__init__ = initialize_store
    Transition = base.StatePlanTransition
    original_record = Transition._record

    @functools.wraps(original_record)
    def record(transition, action, ticket):
        recorded_ns = time.perf_counter_ns()
        value = original_record(transition, action, ticket)
        events.emit("state_lifecycle", rank=rank(), time_ns=recorded_ns, action=action,
                    route=ticket.route, identity=ticket.identity, phase=ticket.phase,
                    owner=ticket.owner, slot=ticket.ref.slot_id,
                    slot_generation=ticket.ref.generation,
                    transition_generation=transition.generation)
        return value

    Transition._record = record
