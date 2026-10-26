"""Opt-in Factor-aware State placement; execution and observation stay frozen."""

from collections import Counter
from contextvars import ContextVar
import functools
import json
import os
from pathlib import Path
import sys
import time

import launch_long_restore_serving as base
from factor_aware_async import worker
from factor_aware_coverage import CoverageIndex, build_coverage, coverage_still_valid
import sglang.srt.mem_cache.convreplay_async_planner as async_module
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition

MODE = os.environ["FACTOR_AWARE_MODE"]
if MODE not in ("prefill", "factor") or os.environ.get("LONG_RESTORE_MODE") != "bucket8192":
    raise ValueError("Expected prefill/factor valuation and bucket8192 recovery")
hooks = base.accounting.hooks
full = base.accounting.accounting.full
STATS = dict(mode=MODE, snapshot_count=0, snapshot_ms=0.0,
             coverage_index_update_ms=0.0, coverage_index_updates=0,
             coverage_stale_rejected=0, routes=[], accepted=[], lifecycle=Counter(),
             planner_events=[], request_events=[], state_events=[], factor_events=[],
             timeline_events=[])
async_module._worker = worker
_FACTOR_PREPARE_CONTEXT = ContextVar("factor_prepare_context", default=None)


def _route_dict(route):
    if not isinstance(route, (tuple, list)) or len(route) != 2:
        return None
    return dict(group=str(route[0]), endpoint=int(route[1]))


def _state_inventory():
    """Return a small READY/pending State snapshot without token payloads."""
    store = getattr(full, "STORE", None)
    runtime = getattr(store, "runtime", None)
    transition = None
    if runtime is not None:
        getter = getattr(runtime, "_get_state_transition", None)
        if getter is not None:
            transition = getter()
    if transition is None:
        return dict(available=False)
    entries = []
    for route, ticket in transition.entries.items():
        route_data = _route_dict(route)
        if route_data is None:
            continue
        entries.append(dict(
            **route_data,
            phase=str(ticket.phase),
            owner=str(ticket.owner),
            generation=int(getattr(ticket.ref, "generation", -1)),
            identity=str(ticket.identity),
        ))
    desired = []
    for route, identity in transition.desired.items():
        route_data = _route_dict(route)
        if route_data is not None:
            desired.append(dict(**route_data, identity=str(identity)))
    return dict(
        available=True,
        generation=int(transition.generation),
        ready=[item for item in entries if item["phase"] == "ready"],
        pending=[item for item in entries if item["phase"] in ("reserved", "captured")],
        retiring=[item for item in entries if item["phase"] == "retiring"],
        desired=desired,
    )


def _factor_inventory():
    """Summarize live Factor coverage while avoiding token/GPU object serialization."""
    store = getattr(full, "STORE", None)
    if store is None:
        return dict(available=False)
    live = {}
    for record in getattr(store, "records", {}).values():
        if not getattr(record, "valid", False):
            continue
        binding = getattr(record, "binding", None)
        live[str(record.group)] = dict(
            generation=int(record.generation),
            endpoint=len(record.tokens),
            slots=len(record.slots),
            source=None if binding is None else int(binding.source),
            stop=None if binding is None else int(binding.stop),
        )
    capacity = getattr(store, "capacity", None)
    free = getattr(store, "free", None)
    return dict(
        available=True,
        live_records=len(live),
        pending_records=len(getattr(store, "pending", {})),
        used_tokens=None if capacity is None or free is None else int(capacity - len(free)),
        capacity_tokens=None if capacity is None else int(capacity),
        live_by_group=live,
    )


def _planner_context(planner):
    return dict(
        generation=int(getattr(planner, "generation", -1)),
        async_epoch=int(getattr(planner, "_async_epoch", -1)),
        async_observed=int(getattr(planner, "_async_observed", -1)),
        async_applied=int(getattr(planner, "_async_applied", -1)),
        layouts={str(group): list(layout)
                 for group, layout in getattr(planner, "_global_layouts", {}).items()},
    )


def _allocation_summary(allocation):
    result = {}
    for group, option in (allocation or {}).items():
        result[str(group)] = dict(
            states=[int(value) for value in option.states],
            factors=[dict(source=int(f.source), stop=int(f.stop)) for f in option.factors],
            resource_eighths=int(option.resource_eighths),
        )
    return result


def _job_runtime_inventory(job):
    """Serialize the logical inventory used to build one planner snapshot."""
    result = {}
    for group, (_, runtime) in job.get("inputs", {}).items():
        def spans(values):
            rows = []
            for key, item in getattr(values, "items", lambda: ())():
                rows.append(dict(
                    source=int(key[0]), stop=int(key[1]),
                    pages=int(getattr(item, "pages", 0)),
                ))
            return rows

        result[str(group)] = dict(
            states=[int(value) for value in getattr(runtime, "states", ())],
            pending_states=[int(value) for value in getattr(runtime, "pending_states", ())],
            factors=spans(getattr(runtime, "factors", {})),
            pending_factors=spans(getattr(runtime, "pending_factors", {})),
        )
    return result


def _request_timing(req, phase):
    row = dict(
        kind="request",
        phase=phase,
        rid=str(req.rid),
        time_ns=time.perf_counter_ns(),
        input_len=len(getattr(req, "origin_input_ids", ())),
        cached_tokens=int(getattr(req, "cached_tokens", 0)),
        already_computed=int(getattr(req, "already_computed", 0)),
        state_inventory=_state_inventory(),
        factor_inventory=_factor_inventory(),
    )
    stats = getattr(req, "time_stats", None)
    if phase == "finish" and stats is not None:
        wait_start = float(getattr(stats, "wait_queue_entry_time", 0.0))
        forward_start = float(getattr(stats, "forward_entry_time", 0.0))
        finish = float(getattr(stats, "completion_time", 0.0))
        row.update(
            wait_queue_entry_time=wait_start,
            forward_entry_time=forward_start,
            completion_time=finish,
            queue_duration_ms=(forward_start - wait_start) * 1000
            if wait_start > 0 and forward_start > 0 else None,
            forward_duration_ms=(finish - forward_start) * 1000
            if forward_start > 0 and finish > 0 else None,
        )
    return row


def _factor_counters(store):
    """Read scalar Factor-management counters for a before/after delta."""
    pool = getattr(store, "pool", None)
    available_pages = getattr(pool, "available_pages", None)
    capacity_pages = getattr(pool, "page_capacity", None)
    if available_pages is None:
        free = getattr(store, "free", None)
        available_pages = None if free is None else len(free) // 16
    if capacity_pages is None:
        capacity = getattr(store, "capacity", None)
        capacity_pages = None if capacity is None else int(capacity) // 16
    stats = getattr(store, "stats", {})
    tree = getattr(store, "tree_stats", {})
    value_stats = getattr(getattr(store, "value_adapter", None), "_stats", {})
    tail = getattr(store, "tail_stats", {})
    return dict(
        available_pages=None if available_pages is None else int(available_pages),
        capacity_pages=None if capacity_pages is None else int(capacity_pages),
        used_pages=None if available_pages is None or capacity_pages is None
        else int(capacity_pages - available_pages),
        reclaim_calls=int(stats.get("reclaim_calls", 0)),
        reclaim_freed_tokens=int(stats.get("reclaim_freed_tokens", 0)),
        reclaim_ms=float(stats.get("reclaim_ms", 0.0)),
        prepare_ms=float(stats.get("prepare_ms", 0.0)),
        restore_ms=float(stats.get("restore_ms", 0.0)),
        publish_ms=float(stats.get("publish_ms", 0.0)),
        candidate_updates=int(tree.get("candidate_updates", 0)),
        candidate_maintenance_ms=float(tree.get("candidate_maintenance_ms", 0.0)),
        value_snapshot_ms=float(value_stats.get("snapshot_ms", 0.0)),
        value_refresh_ms=float(value_stats.get("refresh_ms", 0.0)),
        value_snapshot_captures=int(value_stats.get("snapshot_captures", 0)),
        tail_attempts=int(tail.get("attempts", 0)),
        tail_fallbacks=int(tail.get("fallbacks", 0)),
    )


def _counter_delta(before, after):
    result = {}
    for key, value in after.items():
        old = before.get(key)
        if isinstance(value, (int, float)) and isinstance(old, (int, float)):
            result[key] = value - old
    return result


def _prepare_rids():
    context = _FACTOR_PREPARE_CONTEXT.get()
    return [] if context is None else list(context.get("rids", ()))


def _timeline(kind, started, **details):
    if not hooks.ENABLED:
        return
    row = dict(kind=kind, time_ns=time.perf_counter_ns(),
               start_ns=started, end_ns=time.perf_counter_ns(),
               wall_ms=(time.perf_counter_ns() - started) / 1e6,
               rids=_prepare_rids())
    row.update(details)
    STATS["timeline_events"].append(row)


def save():
    if hooks.RUNTIME is not None:
        path = Path(os.environ["LIFECYCLE_OUTPUT"]) / f"factor_aware_rank{hooks.rank()}.json"
        path.write_text(json.dumps(STATS, indent=2) + "\n")


original_submit = async_module.AsyncABWorker.submit


def prepare_snapshot(instance, job):
    started = time.perf_counter()
    limits = {group: data.current_prefix_limit for group, (data, _) in job["inputs"].items()}
    depths, witnesses = build_coverage(full.STORE, job["prefixes"], limits)
    job = dict(job, factor_coverage=depths, coverage_witnesses=witnesses)
    if hooks.ENABLED:
        STATS["snapshot_count"] += 1
        STATS["snapshot_ms"] += (time.perf_counter() - started) * 1000
        STATS["planner_events"].append(dict(
            kind="submit",
            time_ns=time.perf_counter_ns(),
            epoch=int(job["epoch"]),
            revision=int(job["revision"]),
            observed=int(job["observed"]),
            budget=int(job["budget"]),
            factor_coverage={str(k): int(v) for k, v in depths.items()},
            coverage_witnesses=witnesses,
            current_layouts={str(k): list(v) for k, v in job.get("layouts", {}).items()},
            logical_inventory=_job_runtime_inventory(job),
            worker_state=dict(
                busy=bool(getattr(instance, "busy", False)),
                submitted=int(getattr(instance, "submitted", 0)),
                replaced=int(getattr(instance, "replaced", 0)),
                pending=bool(getattr(instance, "pending", None) is not None),
            ),
            state_inventory=_state_inventory(),
            factor_inventory=_factor_inventory(),
        ))
    return job


@functools.wraps(original_submit)
def submit(instance, job):
    return original_submit(instance, prepare_snapshot(instance, job))


async_module.AsyncABWorker.submit = submit
original_advance = async_module.AsyncABWorker.advance


def validate_result(result):
    if result is not None and "error" not in result:
        # Rank zero determines the verdict before the existing TP broadcast.
        result["coverage_stale"] = MODE == "factor" and not coverage_still_valid(
            full.STORE, result["coverage_witnesses"], result["prefixes"])
    return result


@functools.wraps(original_advance)
def advance(instance):
    return validate_result(original_advance(instance))


async_module.AsyncABWorker.advance = advance
original_accept = ConvReplayOnlinePlanner.accept_async


@functools.wraps(original_accept)
def accept(planner, result):
    age_requests = int(getattr(planner, "_async_observed", 0) - result.get("observed", 0))
    reason = None
    if result.get("coverage_stale"):
        reason = "coverage_stale"
        planner.async_stats["discarded"] += 1
        if hooks.ENABLED:
            STATS["coverage_stale_rejected"] += 1
            STATS["planner_events"].append(dict(
                kind="accept",
                time_ns=time.perf_counter_ns(),
                accepted=False,
                discard_reason=reason,
                age_requests=age_requests,
                epoch=result.get("epoch"),
                revision=result.get("revision"),
                observed=result.get("observed"),
                allocation=_allocation_summary(result.get("allocation")),
                planner_inventory=_planner_context(planner),
                state_inventory=_state_inventory(),
                factor_inventory=_factor_inventory(),
            ))
        return None
    if result.get("epoch") != getattr(planner, "_async_epoch", None):
        reason = "epoch"
    elif result.get("revision", -1) <= getattr(planner, "_async_applied", -1):
        reason = "revision"
    elif result.get("budget") != getattr(planner, "budget_state_equivalents", None):
        reason = "budget"
    envelope = original_accept(planner, result)
    accepted = envelope is not None
    if not accepted and reason is None:
        reason = "no_accepted_plan"
    if hooks.ENABLED:
        STATS["accepted"].append(dict(revision=result["revision"],
            accepted=accepted, observed=result["observed"],
            applied_observed=planner._async_observed, generation=planner.generation,
            states={g: list(v[0]) for g, v in planner._global_layouts.items()},
            solve_ms=result["solve_ms"], cpu_ms=result["cpu_ms"],
            coverage=result.get("factor_coverage", {}),
            epoch=result.get("epoch"), budget=result.get("budget"),
            age_requests=age_requests, discard_reason=reason,
            allocation=_allocation_summary(result.get("allocation"))))
        if "linear_state_prior" in result:
            STATS["accepted"][-1].update(
                linear_state_prior=result["linear_state_prior"],
                state_prior_diagnostics=result.get("state_prior_diagnostics", {}))
        STATS["planner_events"].append(dict(
            kind="accept",
            time_ns=time.perf_counter_ns(),
            accepted=accepted,
            discard_reason=reason,
            age_requests=age_requests,
            epoch=result.get("epoch"),
            revision=result.get("revision"),
            observed=result.get("observed"),
            allocation=_allocation_summary(result.get("allocation")),
            planner_inventory=_planner_context(planner),
            state_inventory=_state_inventory(),
            factor_inventory=_factor_inventory(),
        ))
    return envelope


ConvReplayOnlinePlanner.accept_async = accept
original_init = full.FullFactorCache.__init__


@functools.wraps(original_init)
def initialize(store, *args, **kwargs):
    original_init(store, *args, **kwargs)
    store.coverage_index = CoverageIndex(store)

    def trace(rid, record, endpoint, source, source_route, promote, reused_from):
        if hooks.ENABLED and rid.startswith("life_"):
            STATS["routes"].append(dict(rid=rid, source=source, endpoint=endpoint,
                restore_tokens=endpoint-source, promotions=sum(len(v) for v in promote.values()),
                source_route=source_route, record_group=record.group,
                time_ns=time.perf_counter_ns(), state_inventory=_state_inventory(),
                factor_inventory=_factor_inventory()))

    store.trace_restore = trace


full.FullFactorCache.__init__ = initialize
original_publish = full.FullFactorCache.publish
original_invalidate = full.FullFactorCache.invalidate
original_clear = full.FullFactorCache.clear


@functools.wraps(original_publish)
def publish(store, tree, req, tokens):
    pending = store.pending.get(req.rid)
    result = original_publish(store, tree, req, tokens)
    if hooks.ENABLED and req.rid.startswith("life_") and pending is not None:
        STATS["factor_events"].append(dict(
            kind="publish", rid=str(req.rid), time_ns=time.perf_counter_ns(),
            record_group=str(pending.group), generation=int(pending.generation),
            endpoint=len(pending.tokens), valid=bool(pending.valid),
            factor_inventory=_factor_inventory(), state_inventory=_state_inventory(),
        ))
    if pending is not None and pending.valid:
        started = time.perf_counter()
        store.coverage_index.published(pending)
        if hooks.ENABLED:
            STATS["coverage_index_updates"] += 1
            STATS["coverage_index_update_ms"] += (time.perf_counter()-started)*1000
    return result


@functools.wraps(original_invalidate)
def invalidate(store, binding):
    result = original_invalidate(store, binding)
    record = store.records.get(binding.group)
    if record is None or not record.valid:
        started = time.perf_counter()
        store.coverage_index.invalidate(binding.group)
        if hooks.ENABLED:
            STATS["coverage_index_updates"] += 1
            STATS["coverage_index_update_ms"] += (time.perf_counter()-started)*1000
    return result


@functools.wraps(original_clear)
def clear(store):
    result = original_clear(store)
    store.coverage_index.clear()
    return result


full.FullFactorCache.publish = publish
full.FullFactorCache.invalidate = invalidate
full.FullFactorCache.clear = clear

if os.environ.get("FULL_FACTOR_RECLAIM_MODE") == "tree":
    from tree_factor_cache import TreeFullFactorCache
    from reclaim_incremental_records import register_coverage_invalidator

    if full.FullFactorCache is TreeFullFactorCache:
        register_coverage_invalidator(invalidate, original_invalidate)


def _install_factor_timeline_hooks():
    cache_class = full.FullFactorCache
    original_prepare = getattr(cache_class, "prepare", None)
    if original_prepare is not None and not getattr(original_prepare, "_factor_timeline", False):
        @functools.wraps(original_prepare)
        def prepare(store, requests, *args, **kwargs):
            requests = list(requests)
            shapes = []
            for req in requests:
                prefix = len(getattr(req, "prefix_indices", ()))
                extend = int(getattr(getattr(req, "extend_range", None), "length", 0))
                required = (prefix + extend + 15) // 16 - prefix // 16
                shapes.append(dict(rid=str(req.rid), prefix=prefix, extend=extend,
                                   required_pages=required))
            before = _factor_counters(store)
            started = time.perf_counter_ns()
            token = _FACTOR_PREPARE_CONTEXT.set({
                "rids": [str(req.rid) for req in requests],
                "started": started,
            })
            try:
                return original_prepare(store, requests, *args, **kwargs)
            finally:
                _FACTOR_PREPARE_CONTEXT.reset(token)
                if hooks.ENABLED:
                    end = time.perf_counter_ns()
                    after = _factor_counters(store)
                    STATS["timeline_events"].append(dict(
                        kind="factor_prepare", start_ns=started, end_ns=end,
                        time_ns=end, wall_ms=(end - started) / 1e6,
                        rids=[str(req.rid) for req in requests],
                        shapes=shapes, before=before, after=after,
                        delta=_counter_delta(before, after),
                    ))

        prepare._factor_timeline = True
        cache_class.prepare = prepare

    def wrap_method(method, kind, detail):
        original = getattr(cache_class, method, None)
        if original is None or getattr(original, "_factor_timeline", False):
            return

        @functools.wraps(original)
        def wrapped(store, *args, **kwargs):
            before = _factor_counters(store)
            started = time.perf_counter_ns()
            result = None
            error = None
            try:
                result = original(store, *args, **kwargs)
                return result
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                if hooks.ENABLED:
                    end = time.perf_counter_ns()
                    after = _factor_counters(store)
                    row = dict(kind=kind, start_ns=started, end_ns=end,
                               time_ns=end, wall_ms=(end-started)/1e6,
                               rids=_prepare_rids(), before=before, after=after,
                               delta=_counter_delta(before, after),
                               error=error)
                    row.update(detail(args, kwargs, result))
                    STATS["timeline_events"].append(row)

        wrapped._factor_timeline = True
        setattr(cache_class, method, wrapped)

    wrap_method(
        "_maintain_candidates", "factor_candidate_maintenance",
        lambda args, kwargs, result: {},
    )
    wrap_method(
        "select_reclaim_record", "factor_select_reclaim",
        lambda args, kwargs, result: dict(
            required_pages=int(args[0]) if args else None,
            selected_group=None if result is None else str(getattr(result, "group", None)),
            selected_generation=None if result is None else int(getattr(result, "generation", -1)),
        ),
    )
    wrap_method(
        "reclaim_record", "factor_reclaim",
        lambda args, kwargs, result: dict(
            record_group=None if not args else str(getattr(args[0], "group", None)),
            required_pages=int(args[1]) if len(args) > 1 else None,
        ),
    )
    wrap_method(
        "restore", "factor_restore",
        lambda args, kwargs, result: dict(
            batch_rids=[str(rid) for rid in getattr(args[0], "rids", ())]
            if args else [],
            endpoints=[None if endpoint is None else int(endpoint) for endpoint in
                       (getattr(args[0], "convreplay_restore_endpoints", None) or ())]
            if args else [],
        ),
    )
    wrap_method(
        "publish", "factor_publish",
        lambda args, kwargs, result: dict(
            rid=None if not args else str(getattr(args[1], "rid", None)),
        ),
    )

    try:
        from factor_reclaim_value import FactorReclaimValueAdapter
    except ImportError:
        FactorReclaimValueAdapter = None
    if FactorReclaimValueAdapter is not None:
        original_refresh = FactorReclaimValueAdapter.refresh
        if not getattr(original_refresh, "_factor_timeline", False):
            @functools.wraps(original_refresh)
            def refresh(adapter, *args, **kwargs):
                store = getattr(adapter, "store", None)
                before = _factor_counters(store) if store is not None else {}
                started = time.perf_counter_ns()
                result = original_refresh(adapter, *args, **kwargs)
                if hooks.ENABLED:
                    end = time.perf_counter_ns()
                    after = _factor_counters(store) if store is not None else {}
                    STATS["timeline_events"].append(dict(
                        kind="factor_value_refresh", start_ns=started, end_ns=end,
                        time_ns=end, wall_ms=(end-started)/1e6,
                        rids=_prepare_rids(), changed=bool(result),
                        before=before, after=after,
                        delta=_counter_delta(before, after),
                    ))
                return result

            refresh._factor_timeline = True
            FactorReclaimValueAdapter.refresh = refresh


_install_factor_timeline_hooks()
original_record = StatePlanTransition._record


@functools.wraps(original_record)
def record(transition, action, ticket):
    result = original_record(transition, action, ticket)
    if hooks.ENABLED:
        STATS["lifecycle"][action] += 1
        route = _route_dict(ticket.route)
        STATS["state_events"].append(dict(
            kind="state_lifecycle", action=str(action), time_ns=time.perf_counter_ns(),
            route=route, owner=str(ticket.owner), phase=str(ticket.phase),
            generation=int(getattr(ticket.ref, "generation", -1)),
            identity=str(ticket.identity), entries=len(transition.entries),
        ))
    return result


StatePlanTransition._record = record
original_request = hooks.Req.init_next_round_input


@functools.wraps(original_request)
def request(req, *args, **kwargs):
    command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
    if command == "start":
        STATS.update(snapshot_count=0, snapshot_ms=0.0, coverage_stale_rejected=0,
                     coverage_index_update_ms=0.0, coverage_index_updates=0,
                     routes=[], accepted=[], lifecycle=Counter(), planner_events=[],
                     request_events=[], state_events=[], factor_events=[], timeline_events=[])
    result = original_request(req, *args, **kwargs)
    if hooks.ENABLED and str(req.rid).startswith("life_"):
        STATS["request_events"].append(_request_timing(req, "prepare_hook"))
    if command == "stop":
        save()
    return result


hooks.Req.init_next_round_input = request
original_log_time_stats = getattr(hooks.Req, "log_time_stats", None)
if original_log_time_stats is not None:
    @functools.wraps(original_log_time_stats)
    def log_time_stats(req, *args, **kwargs):
        result = original_log_time_stats(req, *args, **kwargs)
        if hooks.ENABLED and str(req.rid).startswith("life_"):
            STATS["request_events"].append(_request_timing(req, "finish"))
        return result

    hooks.Req.log_time_stats = log_time_stats


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        save()
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
