"""Host-only facts linking online placement, readiness and chosen restore source."""

from collections import Counter
import functools
import os
import sys
import time

import launch_long_restore_serving as base
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager as Runtime, _token_prefix_identity,
)

hooks = base.accounting.hooks
Store = base.accounting.accounting.full.FullFactorCache
GROUPS = {}


def emit(kind, **values):
    if hooks.ENABLED:
        hooks.emit(dict(kind=kind, time_ns=time.perf_counter_ns(), **values))


original_init = Store.__init__


@functools.wraps(original_init)
def initialize(store, *args, **kwargs):
    original_init(store, *args, **kwargs)

    def route(rid, record, endpoint, source, source_route, promote, reused_from):
        if not hooks.ENABLED or not rid.startswith("life_"):
            return
        transition = store.runtime._get_state_transition()
        details = None
        if source == 0:
            identities = {}

            def identity(position):
                if position not in identities:
                    identities[position] = _token_prefix_identity(record.tokens[:position])
                return identities[position]

            candidates = []
            for ticket in transition.entries.values():
                position = ticket.route[1]
                compatible = position <= endpoint and ticket.identity == identity(position)
                candidates.append(dict(route=ticket.route, identity=ticket.identity, phase=ticket.phase,
                    owner=ticket.owner, within_endpoint=position <= endpoint, compatible=compatible))
            desired = [dict(route=key, identity=value, compatible=key[1] <= endpoint and value == identity(key[1]))
                       for key,value in transition.desired.items()]
            assert not any(c["compatible"] and c["phase"] == "ready" for c in candidates)
            details = dict(entries=candidates, desired=desired)
        emit("anchor_route", rid=rid, planner_group=GROUPS.get(rid), endpoint=endpoint,
             transition_generation=transition.generation,
             source=source, source_route=source_route, restore_tokens=endpoint-source,
             promotions={str(position):[list(r) for r,_ in rows] for position,rows in promote.items()},
             record_group=record.group, record_generation=record.generation,
             ready_entries=sum(t.phase == "ready" for t in transition.entries.values()),
             ticket_phases=dict(Counter(t.phase for t in transition.entries.values())),
             zero_source_details=details)

    store.trace_restore = route


Store.__init__ = initialize
original_restore = Store.restore


@functools.wraps(original_restore)
def restore(store, batch, readers):
    rids = list(getattr(batch, "rids", ()) or ())
    if any(rid.startswith("life_") for rid in rids):
        emit("anchor_batch", rids=rids, B=len(rids), raw_tokens=batch.input_ids.numel(),
             groups=batch.convreplay_restore_groups, endpoints=batch.convreplay_restore_endpoints)
    return original_restore(store, batch, readers)


Store.restore = restore
original_prepare = Runtime.prepare_natural_route


@functools.wraps(original_prepare)
def prepare(runtime, req, *args, **kwargs):
    was_observed = getattr(req, "_convreplay_online_observed", False)
    result = original_prepare(runtime, req, *args, **kwargs)
    if req.rid.startswith("life_") and not was_observed:
        custom = req.sampling_params.custom_params or {}
        group = custom.get("convreplay_online_group")
        GROUPS[req.rid] = group
        planner = runtime._online_planner
        family = planner.families.get(group)
        frozen = planner._refresh_inputs.get(group)
        emit("anchor_observation", rid=req.rid, group=group,
             group_arrivals=family.request_count if family else None,
             demand_version=frozen.demand_snapshot.version if frozen and frozen.demand_snapshot else None,
             applied_generation=planner.generation, observed=planner._async_observed,
             refreshes=planner.refresh_count, async_stats=dict(planner.async_stats))
    return result


Runtime.prepare_natural_route = prepare
original_update = StatePlanTransition.update


@functools.wraps(original_update)
def update(transition, generation, desired):
    result = original_update(transition, generation, desired)
    emit("anchor_desired", generation=generation,
         desired=[dict(route=key, identity=value) for key,value in desired.items()])
    return result


StatePlanTransition.update = update
original_record = StatePlanTransition._record


@functools.wraps(original_record)
def record(transition, action, ticket):
    result = original_record(transition, action, ticket)
    emit("anchor_lifecycle", action=action, route=ticket.route, identity=ticket.identity,
         phase=ticket.phase, owner=ticket.owner, slot=ticket.ref.slot_id,
         generation=ticket.ref.generation)
    return result


StatePlanTransition._record = record


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
