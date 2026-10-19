"""Opt-in request and State observability for the SPC exact serving path."""

import argparse
import functools
import os
import sys
import time


# The formal SPC launcher keeps lifecycle instrumentation disabled. This module
# is selected only by the explicit runner flag and enables the existing hooks.
os.environ["LIFECYCLE_INSTRUMENT"] = "1"
os.environ["LIFECYCLE_NSYS"] = "0"
os.environ["LIFECYCLE_TRACE_CONTINUOUS"] = "0"

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--candidate-maintenance", choices=("spc",), required=True)
options, remaining = parser.parse_known_args(sys.argv[1:])

from custom_ar32_config import configure_env

configured = configure_env(dict(os.environ), extended=True)
for key in os.environ.keys() - configured.keys():
    os.environ.pop(key, None)
os.environ.update(configured)

# Import after the environment and lifecycle hook mode are fixed. The imported
# chain is the same SPC State-only chain used by launch_lazy_candidate_pressure.
import launch_toolmind_paged_full as base
from launch_reclaim_strategy_confirmation import install_runtime_snapshot

install_runtime_snapshot(base)
hooks = base.budget.hooks
original_snapshot = hooks.snapshot


@functools.wraps(original_snapshot)
def snapshot(runtime):
    result = original_snapshot(runtime)
    # Buffered control events must not retain mutable lifecycle counters.
    for name in ("state_lifecycle", "factor_lifecycle"):
        result[name] = dict(result[name])
    return result


hooks.snapshot = snapshot


def _state_inventory(runtime):
    transition = getattr(runtime, "_state_transition", None)
    entries = [] if transition is None else [
        dict(
            group=str(route[0]), endpoint=int(route[1]), phase=str(ticket.phase),
            owner=str(ticket.owner),
            generation=int(getattr(ticket.ref, "generation", -1)),
            identity=str(ticket.identity),
        )
        for route, ticket in transition.entries.items()
    ]
    desired = [] if transition is None else [
        dict(group=str(route[0]), endpoint=int(route[1]), identity=str(identity))
        for route, identity in transition.desired.items()
    ]
    return dict(
        available=transition is not None,
        generation=-1 if transition is None else int(transition.generation),
        ready=[item for item in entries if item["phase"] == "ready"],
        pending=[item for item in entries if item["phase"] in ("reserved", "captured")],
        retiring=[item for item in entries if item["phase"] == "retiring"],
        desired=desired,
    )


def _planner_snapshot(planner):
    return dict(
        mode="spc_state_only",
        factor_applicable=False,
        asynchronous=False,
        generation=int(planner.generation),
        refresh_count=int(planner.refresh_count),
        deferred_count=int(planner.deferred_count),
        families=len(planner.families),
        layouts={str(group): list(layout)
                 for group, layout in planner._global_layouts.items()},
    )


def _request_row(req, phase):
    row = dict(
        kind="spc_request",
        phase=phase,
        rid=str(req.rid),
        time_ns=time.perf_counter_ns(),
        input_len=len(getattr(req, "origin_input_ids", ())),
        cached_tokens=int(getattr(req, "cached_tokens", 0)),
        already_computed=int(getattr(req, "already_computed", 0)),
        factor_applicable=False,
        state_inventory=_state_inventory(hooks.RUNTIME),
    )
    stats = getattr(req, "time_stats", None)
    if phase == "finish" and stats is not None:
        wait_start = float(getattr(stats, "wait_queue_entry_time", 0.0))
        forward_start = float(getattr(stats, "forward_entry_time", 0.0))
        finish = float(getattr(stats, "completion_time", 0.0))
        row.update(
            queue_duration_ms=(forward_start - wait_start) * 1000
            if wait_start > 0 and forward_start > 0 else None,
            forward_duration_ms=(finish - forward_start) * 1000
            if forward_start > 0 and finish > 0 else None,
        )
    return row


from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
)

original_prepare = Req.init_next_round_input


@functools.wraps(original_prepare)
def prepare(req, *args, **kwargs):
    result = original_prepare(req, *args, **kwargs)
    command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
    if hooks.ENABLED and str(req.rid).startswith("life_"):
        hooks.emit(_request_row(req, "prepare_hook"))
    if command == "stop":
        hooks.flush()
    return result


Req.init_next_round_input = prepare
original_finish = getattr(Req, "log_time_stats", None)
if original_finish is not None:
    @functools.wraps(original_finish)
    def finish(req, *args, **kwargs):
        result = original_finish(req, *args, **kwargs)
        if hooks.ENABLED and str(req.rid).startswith("life_"):
            hooks.emit(_request_row(req, "finish"))
        return result

    Req.log_time_stats = finish


original_observe = ConvReplayOnlinePlanner.observe


@functools.wraps(original_observe)
def observe(planner, *args, **kwargs):
    result = original_observe(planner, *args, **kwargs)
    if hooks.ENABLED:
        plans = None if result is None else [
            dict(
                group=str(plan.group_id),
                states=[int(value) for value in plan.selected_lattice_states],
                factors=[dict(source=int(f.source), stop=int(f.stop))
                         for f in plan.factors],
            )
            for plan in result.plans
        ]
        hooks.emit(dict(
            kind="spc_planner_observe",
            time_ns=time.perf_counter_ns(),
            rids=list(hooks.STACK.get()[-1]["rids"])
            if hooks.STACK.get() else [],
            planner=_planner_snapshot(planner),
            event=dict(planner.last_event or {}),
            plans=plans,
            state_inventory=_state_inventory(hooks.RUNTIME),
        ))
    return result


ConvReplayOnlinePlanner.observe = observe
original_plan_update = StatePlanTransition.update


@functools.wraps(original_plan_update)
def plan_update(transition, generation, desired):
    result = original_plan_update(transition, generation, desired)
    if hooks.ENABLED:
        hooks.emit(dict(
            kind="spc_plan_accept",
            time_ns=time.perf_counter_ns(),
            generation=int(generation),
            desired=[dict(group=str(route[0]), endpoint=int(route[1]),
                           identity=str(identity))
                     for route, identity in transition.desired.items()],
            state_inventory=_state_inventory(hooks.RUNTIME),
        ))
    return result


StatePlanTransition.update = plan_update
original_state_record = StatePlanTransition._record


@functools.wraps(original_state_record)
def state_record(transition, action, ticket):
    result = original_state_record(transition, action, ticket)
    if hooks.ENABLED:
        hooks.emit(dict(
            kind="spc_state_lifecycle",
            time_ns=time.perf_counter_ns(),
            action=str(action),
            route=dict(group=str(ticket.route[0]), endpoint=int(ticket.route[1])),
            owner=str(ticket.owner), phase=str(ticket.phase),
            generation=int(getattr(ticket.ref, "generation", -1)),
            identity=str(ticket.identity), entries=len(transition.entries),
            state_inventory=_state_inventory(hooks.RUNTIME),
        ))
    return result


StatePlanTransition._record = state_record
runtime_cls = ReplaySSMConvReplayRuntimeManager
original_restore = runtime_cls.restore


@functools.wraps(original_restore)
def restore(runtime, forward_batch, *args, **kwargs):
    if hooks.ENABLED:
        groups = list(getattr(forward_batch, "convreplay_restore_groups", None) or ())
        endpoints = list(getattr(forward_batch, "convreplay_restore_endpoints", None) or ())
        if any(endpoint is not None for endpoint in endpoints):
            hooks.emit(dict(
                kind="spc_state_restore",
                phase="restore_intent",
                gpu_completion_observed=False,
                route_kind="state",
                time_ns=time.perf_counter_ns(),
                rids=[str(rid) for rid in (getattr(forward_batch, "rids", None) or ())],
                groups=[None if group is None else str(group) for group in groups],
                endpoints=[None if endpoint is None else int(endpoint) for endpoint in endpoints],
                state_inventory=_state_inventory(runtime),
                factor_applicable=False,
            ))
    return original_restore(runtime, forward_batch, *args, **kwargs)


runtime_cls.restore = restore


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(remaining))
    finally:
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
