"""CPU reproduction of route identity versus content identity in State lifetime."""

import json
from pathlib import Path
import torch

from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMStateReplicaPool

ROOT = Path(__file__).resolve().parents[3]


def fixture():
    pool = ReplaySSMStateReplicaPool(capacity=4, active_temporal=torch.zeros(1,8,2,2),
                                    active_conv=[torch.zeros(1,8,2,4)])
    actions = []
    transition = StatePlanTransition(pool,4,
        detach=lambda t: actions.append(dict(action="detach",route=t.route,identity=t.identity)),
        release=lambda t: actions.append(dict(action="release",route=t.route,identity=t.identity)))
    return transition,pool,actions


def install(transition,route,identity,owner):
    ticket=transition.reserve(route,identity,owner)
    assert ticket is not None
    transition.pool.publish_reserved(ticket.ref)
    assert transition.captured(ticket)
    assert transition.publish(ticket)
    return ticket


def main():
    left,right=("group-a",896),("group-b",896)
    identity="identical-prefix-through-896"
    report={}
    t,p,actions=fixture()
    t.update(0,{left:identity})
    first=install(t,left,identity,"producer")
    t.update(1,{left:identity})
    assert t.entries[left] is first and first.phase=="ready" and not actions
    report["same_route_keep"]=dict(retired=t.counts["retired"],ready_objects=len(t.entries))

    t,p,actions=fixture()
    t.update(0,{left:identity})
    first=install(t,left,identity,"producer")
    available_before=p.available_size()
    t.update(1,{right:identity})
    assert not t.entries and t.counts["retired"]==t.counts["released"]==1
    assert available_before==3 and p.available_size()==4
    report["route_rename_same_content"]=dict(free_before=available_before,free_after=p.available_size(),
        ready_objects_after_update=len(t.entries),actions=actions,
        conclusion="Content required by the new route is retired despite free capacity; no reserve pressure is necessary.")

    t,p,actions=fixture()
    t.update(0,{left:identity})
    first=install(t,left,identity,"producer-a")
    t.update(1,{left:identity,right:identity})
    second=install(t,right,identity,"producer-b")
    assert first.ref!=second.ref and len(t.entries)==2 and p.available_size()==2
    report["two_routes_same_content"]=dict(ready_objects=len(t.entries),free_slots=p.available_size(),
        distinct_references=first.ref!=second.ref,
        conclusion="The transition admits two physical reservations for identical prefix content under different routes.")
    report["limits"]="Uses the real transition and a small CPU State pool. It reproduces lifetime semantics, not online performance or a proposed fix."
    path=ROOT / "codex_coding/results/v0.1.20.62/anchor_handoff/identity_transition_repro.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
