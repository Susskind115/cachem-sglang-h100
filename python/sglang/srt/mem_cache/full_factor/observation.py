"""Explicit Deferix observation, without installing runtime hooks.

CPU-only contract checks (``python -B -m doctest observation.py``):

>>> from types import SimpleNamespace as NS
>>> class FakeObserver(DeferixObserver):
...     def _memory_snapshot(self):
...         return {"peak_state_slots": self.peak_state_slots}
...     def _write_json(self, name, payload):
...         self.writes[name] = payload.copy()
>>> planner = NS(families={}, refresh_count=0, deferred_count=0, generation=2,
...     async_stats={"discarded": 1}, _async_observed=5, _async_epoch=1,
...     _async_applied=2, budget_state_equivalents=3, _global_layouts={})
>>> runtime = NS(model_runner=NS(ps=NS(tp_rank=0)), _online_planner=planner,
...     _states={}, _factors={}, _state_transition=None, _factor_transition=None,
...     shared_factor_pool=NS(page_capacity=8, available_pages=8),
...     restore_count=0, restored_requests=0, capture_count=0)
>>> observer = FakeObserver(runtime, None); observer.writes = {}
>>> req = NS(rid="life_0", sampling_params=NS(custom_params={"lifecycle_control": "start"}),
...     time_stats=NS(wait_queue_entry_time=1, forward_entry_time=2, completion_time=3))
>>> observer.before_request(req); observer.after_request(req); observer.request_finished(req)
>>> observer.enabled, [row['phase'] for row in observer.stats['request_events']]
(True, ['prepare_hook', 'finish'])
>>> store = NS(stats={}, tree_stats={})
>>> observer.invoke(store, "candidate", lambda: 7)
7
>>> observer.invoke(store, "select", lambda pages: NS(group='g', generation=1), 2).group
'g'
>>> observer.invoke(store, "reclaim", lambda record, pages: None, NS(group='g'), 2)
>>> observer.invoke(store, "restore", lambda batch: None, NS(rids=['life_0']))
>>> observer.invoke(store, "publish", lambda tree, req: None, None, req)
>>> def fail():
...     raise ValueError('expected')
>>> try:
...     observer.invoke(store, "candidate", fail)
... except ValueError:
...     pass
>>> observer.stats['timeline_events'][-1]['error']
'ValueError'
>>> observer.value_refresh(NS(store=store), lambda: True)
True
>>> count = len(observer.stats['timeline_events'])
>>> try:
...     observer.value_refresh(NS(store=store), fail)
... except ValueError:
...     pass
>>> len(observer.stats['timeline_events']) == count
True
>>> observer.planner_submit(NS(), dict(inputs={}, epoch=1, revision=3, observed=4,
...     budget=3, factor_coverage={'g': 16}, coverage_witnesses={}), time.perf_counter())
>>> observer.stats['snapshot_count'], observer.stats['planner_events'][-1]['factor_coverage']
(1, {'g': 16})
>>> observer.planner_accept(planner, dict(coverage_stale=True, revision=3), None)
>>> observer.stats['coverage_stale_rejected'], planner.async_stats['discarded']
(1, 1)
>>> observer.planner_accept(planner, dict(epoch=1, revision=3, observed=4,
...     budget=3, solve_ms=1, cpu_ms=2), object())
>>> observer.stats['accepted'][-1]['accepted']
True
>>> transition = NS(pool=NS(capacity=8, available_size=lambda: 5), entries={})
>>> ticket = NS(route=('g', 16), owner='x', phase='ready', ref=NS(generation=2), identity='i')
>>> observer.state_record(transition, 'ready', ticket)
>>> observer.peak_state_slots, observer.stats['lifecycle']['ready']
(3, 1)
>>> observer.trace_restore('life_0', NS(group='g'), 16, 0, None, {'g': [16]}, None)
>>> for _ in range(64):
...     observer.cache_finished(req)
>>> observer.completed, observer.rows[-1]['kind']
(64, 'inventory')
>>> req.sampling_params.custom_params['lifecycle_control'] = 'stop'
>>> observer.before_request(req); observer.after_request(req)
>>> observer.enabled, sorted(observer.writes)
(False, ['factor_aware_rank0.json', 'memory_rank0_start.json', 'memory_rank0_stop.json'])
"""

from collections import Counter
import json
from pathlib import Path
import time


def _route_dict(route):
    if isinstance(route, (tuple, list)) and len(route) == 2:
        return dict(group=str(route[0]), endpoint=int(route[1]))
    return None


def _allocation_summary(allocation):
    return {str(group): dict(
        states=[int(v) for v in option.states],
        factors=[dict(source=int(f.source), stop=int(f.stop)) for f in option.factors],
        resource_eighths=int(option.resource_eighths),
    ) for group, option in (allocation or {}).items()}


def _factor_counters(store):
    pool = getattr(store, "pool", None)
    available = getattr(pool, "available_pages", None)
    capacity = getattr(pool, "page_capacity", None)
    if available is None:
        free = getattr(store, "free", None)
        available = None if free is None else len(free) // 16
    if capacity is None:
        tokens = getattr(store, "capacity", None)
        capacity = None if tokens is None else int(tokens) // 16
    stats, tree = getattr(store, "stats", {}), getattr(store, "tree_stats", {})
    value = getattr(getattr(store, "value_adapter", None), "_stats", {})
    tail = getattr(store, "tail_stats", {})
    result = dict(available_pages=available, capacity_pages=capacity,
                  used_pages=None if available is None or capacity is None else capacity - available)
    for name in ("reclaim_calls", "reclaim_freed_tokens"):
        result[name] = int(stats.get(name, 0))
    for name in ("reclaim_ms", "prepare_ms", "restore_ms", "publish_ms"):
        result[name] = float(stats.get(name, 0.0))
    result.update(candidate_updates=int(tree.get("candidate_updates", 0)),
                  candidate_maintenance_ms=float(tree.get("candidate_maintenance_ms", 0.0)),
                  value_snapshot_ms=float(value.get("snapshot_ms", 0.0)),
                  value_refresh_ms=float(value.get("refresh_ms", 0.0)),
                  value_snapshot_captures=int(value.get("snapshot_captures", 0)),
                  tail_attempts=int(tail.get("attempts", 0)),
                  tail_fallbacks=int(tail.get("fallbacks", 0)))
    return result


def _counter_delta(before, after):
    return {key: value - before[key] for key, value in after.items()
            if isinstance(value, (int, float)) and isinstance(before.get(key), (int, float))}


class DeferixObserver:
    def __init__(self, runtime, output):
        self.runtime, self.output = runtime, None if output is None else Path(output)
        self.enabled = False
        self.stats = self._new_stats()
        self.peak_state_slots = 0
        self.head_stats = dict(calls=0, hits=0, builds=0, uncached=0, cached_bytes=0)
        self.kv_reclaim_calls = dict(device_leaf=0, demote=0, drop_subtree=0)
        self.plan_measurements = {name: dict(calls=0, wall_ms=0.0, cpu_ms=0.0)
                                  for name in ("build", "accept", "apply")}
        self.rows = []
        self.completed = 0

    def _new_stats(self):
        return dict(mode="factor", snapshot_count=0, snapshot_ms=0.0,
                    coverage_index_update_ms=0.0, coverage_index_updates=0,
                    coverage_stale_rejected=0, routes=[], accepted=[], lifecycle=Counter(),
                    planner_events=[], request_events=[], state_events=[], factor_events=[],
                    timeline_events=[])

    @property
    def rank(self):
        return self.runtime.model_runner.ps.tp_rank

    def _write_json(self, name, payload):
        if self.output is not None:
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / name).write_text(json.dumps(payload, indent=2) + "\n")

    def _memory_snapshot(self):
        from .reporting import memory_snapshot
        return memory_snapshot(self.runtime)

    def _snapshot(self):
        runtime, planner = self.runtime, self.runtime._online_planner
        result = dict(
            families=len(planner.families) if planner is not None else 0,
            refreshes=planner.refresh_count if planner is not None else 0,
            deferred=planner.deferred_count if planner is not None else 0,
            generation=planner.generation if planner is not None else runtime._tree_state_events.generation,
            async_stats=dict(planner.async_stats) if planner is not None else {}, states=len(runtime._states),
            factor_records=len(runtime._factors),
            factor_pages=runtime.shared_factor_pool.page_capacity - runtime.shared_factor_pool.available_pages,
            restores=runtime.restore_count, restored_requests=runtime.restored_requests,
            captures=runtime.capture_count,
            state_lifecycle=dict(runtime._state_transition.counts) if runtime._state_transition else {},
            factor_lifecycle=dict(runtime._factor_transition.counts) if runtime._factor_transition else {})
        store = getattr(runtime, "_full_factor_store", None)
        if store is not None:
            result.update(full_factor=store.report(), head_cache=dict(self.head_stats), skip_legacy_install=True)
        return result

    def _state_inventory(self):
        getter = getattr(self.runtime, "_get_state_transition", None)
        transition = getter() if getter is not None else getattr(self.runtime, "_state_transition", None)
        if transition is None:
            return dict(available=False)
        entries, desired = [], []
        for route, ticket in transition.entries.items():
            route = _route_dict(route)
            if route is not None:
                entries.append(dict(**route, phase=str(ticket.phase), owner=str(ticket.owner),
                                    generation=int(getattr(ticket.ref, "generation", -1)),
                                    identity=str(ticket.identity)))
        for route, identity in transition.desired.items():
            route = _route_dict(route)
            if route is not None:
                desired.append(dict(**route, identity=str(identity)))
        return dict(available=True, generation=int(transition.generation), desired=desired,
                    ready=[e for e in entries if e["phase"] == "ready"],
                    pending=[e for e in entries if e["phase"] in ("reserved", "captured")],
                    retiring=[e for e in entries if e["phase"] == "retiring"])

    def _factor_inventory(self):
        store = getattr(self.runtime, "_full_factor_store", None)
        if store is None:
            return dict(available=False)
        live = {}
        for record in getattr(store, "records", {}).values():
            if getattr(record, "valid", False):
                binding = getattr(record, "binding", None)
                live[str(record.group)] = dict(
                    generation=int(record.generation), endpoint=len(record.tokens), slots=len(record.slots),
                    source=None if binding is None else int(binding.source),
                    stop=None if binding is None else int(binding.stop))
        capacity, free = getattr(store, "capacity", None), getattr(store, "free", None)
        return dict(available=True, live_records=len(live), live_by_group=live,
                    pending_records=len(getattr(store, "pending", {})),
                    used_tokens=None if capacity is None or free is None else int(capacity - len(free)),
                    capacity_tokens=None if capacity is None else int(capacity))

    def _inventories(self):
        return dict(state_inventory=self._state_inventory(), factor_inventory=self._factor_inventory())

    def _request_timing(self, req, phase):
        row = dict(kind="request", phase=phase, rid=str(req.rid), time_ns=time.perf_counter_ns(),
                   input_len=len(getattr(req, "origin_input_ids", ())),
                   cached_tokens=int(getattr(req, "cached_tokens", 0)),
                   already_computed=int(getattr(req, "already_computed", 0)), **self._inventories())
        stats = getattr(req, "time_stats", None)
        if phase == "finish" and stats is not None:
            wait, forward, finish = (float(getattr(stats, key, 0.0)) for key in
                                     ("wait_queue_entry_time", "forward_entry_time", "completion_time"))
            row.update(wait_queue_entry_time=wait, forward_entry_time=forward, completion_time=finish,
                       queue_duration_ms=(forward - wait) * 1000 if wait > 0 and forward > 0 else None,
                       forward_duration_ms=(finish - forward) * 1000 if forward > 0 and finish > 0 else None)
        return row

    def before_request(self, req):
        command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
        if command not in ("start", "stop"):
            return
        if command == "start":
            self.stats.update(self._new_stats())
            self.peak_state_slots = 0
            for row in self.plan_measurements.values():
                row.update(calls=0, wall_ms=0.0, cpu_ms=0.0)
        backing = getattr(getattr(self.runtime, "hot_arena", None), "backing", None)
        if backing is not None and backing.is_cuda:
            import torch

            torch.cuda.synchronize()
            if command == "start":
                torch.cuda.reset_peak_memory_stats()
        self._write_json(f"memory_rank{self.rank}_{command}.json", self._memory_snapshot())
        if command == "start":
            self.enabled = True
        self.emit(dict(kind=command, time_ns=time.perf_counter_ns(), snapshot=self._snapshot()))
        if command == "stop":
            self.enabled = False
            self.flush()

    def after_request(self, req):
        if self.enabled and str(req.rid).startswith("life_"):
            self.stats["request_events"].append(self._request_timing(req, "prepare_hook"))
        if (req.sampling_params.custom_params or {}).get("lifecycle_control") == "stop":
            self.save()

    def request_finished(self, req):
        if self.enabled and str(req.rid).startswith("life_"):
            self.stats["request_events"].append(self._request_timing(req, "finish"))

    def cache_finished(self, req):
        if self.enabled and str(req.rid).startswith("life_"):
            self.completed += 1
            if self.completed % 64 == 0:
                self.emit(dict(kind="inventory", time_ns=time.perf_counter_ns(),
                               completed=self.completed, snapshot=self._snapshot()))
                self.flush()

    def state_record(self, transition, action, ticket):
        pool = transition.pool
        self.peak_state_slots = max(self.peak_state_slots, pool.capacity - pool.available_size())
        if self.enabled:
            self.stats["lifecycle"][action] += 1
            self.stats["state_events"].append(dict(
                kind="state_lifecycle", action=str(action), time_ns=time.perf_counter_ns(),
                route=_route_dict(ticket.route), owner=str(ticket.owner), phase=str(ticket.phase),
                generation=int(getattr(ticket.ref, "generation", -1)), identity=str(ticket.identity),
                entries=len(transition.entries)))

    def planner_submit(self, worker, job, started):
        if not self.enabled:
            return
        self.stats["snapshot_count"] += 1
        self.stats["snapshot_ms"] += (time.perf_counter() - started) * 1000
        logical = {}
        for group, (_, runtime) in job.get("inputs", {}).items():
            logical[str(group)] = dict(states=list(getattr(runtime, "states", ())),
                                      pending_states=list(getattr(runtime, "pending_states", ())))
            for name in ("factors", "pending_factors"):
                logical[str(group)][name] = [dict(source=int(key[0]), stop=int(key[1]),
                    pages=int(getattr(item, "pages", 0)))
                    for key, item in getattr(runtime, name, {}).items()]
        self.stats["planner_events"].append(dict(
            kind="submit", time_ns=time.perf_counter_ns(),
            **{key: int(job[key]) for key in ("epoch", "revision", "observed", "budget")},
            factor_coverage={str(k): int(v) for k, v in job["factor_coverage"].items()},
            coverage_witnesses=job["coverage_witnesses"], logical_inventory=logical,
            current_layouts={str(k): list(v) for k, v in job.get("layouts", {}).items()},
            worker_state=dict(busy=bool(getattr(worker, "busy", False)),
                submitted=int(getattr(worker, "submitted", 0)), replaced=int(getattr(worker, "replaced", 0)),
                pending=getattr(worker, "pending", None) is not None), **self._inventories()))

    def planner_accept(self, planner, result, envelope):
        if not self.enabled:
            return
        age = int(getattr(planner, "_async_observed", 0) - result.get("observed", 0))
        accepted, reason = envelope is not None, None
        if result.get("coverage_stale"):
            reason = "coverage_stale"
            self.stats["coverage_stale_rejected"] += 1
        elif result.get("epoch") != getattr(planner, "_async_epoch", None):
            reason = "epoch"
        elif result.get("revision", -1) <= getattr(planner, "_async_applied", -1) and not accepted:
            reason = "revision"
        elif result.get("budget") != getattr(planner, "budget_state_equivalents", None):
            reason = "budget"
        if not accepted and reason is None:
            reason = "no_accepted_plan"
        allocation = _allocation_summary(result.get("allocation"))
        if reason != "coverage_stale":
            row = dict(revision=result["revision"], accepted=accepted, observed=result["observed"],
                applied_observed=planner._async_observed, generation=planner.generation,
                states={g: list(v[0]) for g, v in planner._global_layouts.items()},
                solve_ms=result["solve_ms"], cpu_ms=result["cpu_ms"],
                coverage=result.get("factor_coverage", {}), epoch=result.get("epoch"),
                budget=result.get("budget"), age_requests=age, discard_reason=reason, allocation=allocation)
            if "linear_state_prior" in result:
                row.update(linear_state_prior=result["linear_state_prior"],
                           state_prior_diagnostics=result.get("state_prior_diagnostics", {}))
            self.stats["accepted"].append(row)
        context = {key: int(getattr(planner, attr, -1)) for key, attr in
                   (("generation", "generation"), ("async_epoch", "_async_epoch"),
                    ("async_observed", "_async_observed"), ("async_applied", "_async_applied"))}
        context["layouts"] = {str(g): list(v) for g, v in planner._global_layouts.items()}
        self.stats["planner_events"].append(dict(kind="accept", time_ns=time.perf_counter_ns(),
            accepted=accepted, discard_reason=reason, age_requests=age, epoch=result.get("epoch"),
            revision=result.get("revision"), observed=result.get("observed"), allocation=allocation,
            planner_inventory=context, **self._inventories()))

    def trace_restore(self, rid, record, endpoint, source, source_route, promote, reused_from):
        if self.enabled and rid.startswith("life_"):
            self.stats["routes"].append(dict(rid=rid, source=source, endpoint=endpoint,
                restore_tokens=endpoint - source, promotions=sum(len(v) for v in promote.values()),
                source_route=source_route, record_group=record.group,
                time_ns=time.perf_counter_ns(), **self._inventories()))

    def invoke(self, store, kind, callback, *args):
        kind = {"candidate": "factor_candidate_maintenance", "select": "factor_select_reclaim",
                "reclaim": "factor_reclaim", "restore": "factor_restore", "publish": "factor_publish"}.get(kind, kind)
        before, started = _factor_counters(store), time.perf_counter_ns()
        result, error = None, None
        try:
            result = callback(*args)
            return result
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            if self.enabled:
                end, after = time.perf_counter_ns(), _factor_counters(store)
                row = dict(kind=kind, start_ns=started, end_ns=end, time_ns=end,
                    wall_ms=(end - started) / 1e6, rids=[], before=before, after=after,
                    delta=_counter_delta(before, after), error=error)
                if kind == "factor_select_reclaim":
                    row.update(required_pages=int(args[0]) if args else None,
                        selected_group=None if result is None else str(getattr(result, "group", None)),
                        selected_generation=None if result is None else int(getattr(result, "generation", -1)))
                elif kind == "factor_reclaim":
                    row.update(record_group=str(getattr(args[0], "group", None)) if args else None,
                               required_pages=int(args[1]) if len(args) > 1 else None)
                elif kind == "factor_restore":
                    row.update(batch_rids=[str(r) for r in getattr(args[0], "rids", ())] if args else [],
                        endpoints=[None if e is None else int(e) for e in
                                   (getattr(args[0], "convreplay_restore_endpoints", None) or ())] if args else [])
                elif kind == "factor_publish":
                    row["rid"] = str(getattr(args[1], "rid", None)) if len(args) > 1 else None
                self.stats["timeline_events"].append(row)

    def value_refresh(self, adapter, callback):
        store = getattr(adapter, "store", None)
        before = _factor_counters(store) if store is not None else {}
        started = time.perf_counter_ns()
        result = callback()
        if self.enabled:
            end = time.perf_counter_ns()
            after = _factor_counters(store) if store is not None else {}
            self.stats["timeline_events"].append(dict(kind="factor_value_refresh",
                start_ns=started, end_ns=end, time_ns=end, wall_ms=(end - started) / 1e6,
                rids=[], changed=bool(result), before=before, after=after, delta=_counter_delta(before, after)))
        return result

    def save(self):
        store = getattr(self.runtime, "_full_factor_store", None)
        index = getattr(store, "coverage_index", None)
        self.stats["coverage_view"] = index.report() if hasattr(index, "report") else {}
        planner = self.runtime._online_planner
        cache = getattr(planner, "_runtime_plan_reuse", None)
        if cache is None:
            report = {}
        else:
            from .runtime_plan_reuse import get_report
            report = get_report(planner)
        self.stats["coverage_mode"] = "cached"
        self.stats["runtime_plan_reuse"] = dict(mode="reuse", measurements=self.plan_measurements, cache=report)
        self._write_json(f"factor_aware_rank{self.rank}.json", self.stats)

    def measure(self, name, callback, *args, **kwargs):
        if not self.enabled:
            return callback(*args, **kwargs)
        started, cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            return callback(*args, **kwargs)
        finally:
            row = self.plan_measurements[name]
            row["calls"] += 1
            row["wall_ms"] += (time.perf_counter_ns() - started) / 1e6
            row["cpu_ms"] += (time.thread_time_ns() - cpu) / 1e6

    def emit(self, row):
        self.rows.append(row)

    def flush(self):
        if self.rows and self.output is not None:
            self.output.mkdir(parents=True, exist_ok=True)
            with (self.output / f"events_rank{self.rank}.jsonl").open("a") as stream:
                stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in self.rows)
            self.rows.clear()
