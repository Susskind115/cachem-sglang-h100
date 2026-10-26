"""Experimental joint State/Factor interval DP; not an online engine patch.

An entry at source s has paid for State@s and completed all preceding
intervals. An edge to t completes [s,t), picks one Factor page prefix,
and pays for State@t unless t is the terminal node. Equal node, occupancy,
and State-count entries have identical future choices. Affine objectives
keep one scalar winner; otherwise keep the active/extra-cost Pareto frontier.
"""

from dataclasses import dataclass
from math import floor
import time

import numpy as np

from audit_quality_comb_planner_cpu import ROOT
from sglang.srt.mem_cache.convreplay_unified_value import (
    BATCH_CURVE, LayoutOption, batch_ms, restore_ms,
)


class NonseparableInventory(ValueError):
    pass


@dataclass(slots=True)
class Label:
    active: float
    extra: float
    states: tuple
    factors: tuple
    restore: float
    action: float


def canonical(label):
    return (len(label.states), tuple(-s for s in label.states),
            tuple((f.source,f.stop) for f in label.factors))


def check_inventory(runtime):
    owners = {}
    for item in runtime.factors.values():
        key = item.page_ids[0] if item.page_ids else (item.source,item.stop)
        if key in owners and owners[key] != item.source:
            raise NonseparableInventory("A retirement chain has multiple sources")
        owners[key] = item.source


def solve_joint(model, data, runtime, *, force_pareto=False, require_factor=False):
    started = time.perf_counter()
    check_inventory(runtime)
    config = model.config
    if config.factor_generation == "greedy" and config.enable_factors:
        raise ValueError("The joint prototype enumerates page prefixes, not greedy stops")
    rows,native = model.posterior_demand(data)
    sites = tuple(range(64,data.current_prefix_limit+1,64))
    budget = floor(config.max_local_budget_state_equivalents*8)
    max_states = min(model._state_budget(),len(sites))
    if not rows or not max_states:
        return [], dict(total_ms=(time.perf_counter()-started)*1000)
    future = config.base_future_consumers+data.effective_sample_size
    if future < 0:
        raise ValueError("Expected consumers cannot be negative")
    baseline = model.baseline_active(rows,expected_native=native)
    mass = sum(row.weight for row in rows)
    upper = baseline+max(0,config.illegal_endpoint_penalty_tokens)*mass
    slope = None
    if not force_pareto and upper <= BATCH_CURVE[1][0]:
        slope = future*(BATCH_CURVE[1][1]-BATCH_CURVE[0][1])/(BATCH_CURVE[1][0]-BATCH_CURVE[0][0])
    elif any(b[1]<a[1] for a,b in zip(BATCH_CURVE,BATCH_CURVE[1:])):
        raise ValueError("Pareto pruning requires monotonic prefill costs")
    empty_action = model._action_cost(runtime,(),(),capture_row_available=data.capture_row_available)
    state_actions = {s:model._action_cost(runtime,(s,),(),capture_row_available=data.capture_row_available)-empty_action
                     for s in sites}
    ep = np.asarray([row.endpoint for row in rows],dtype=np.int64)
    weights = np.asarray([row.weight for row in rows],dtype=np.float64)
    cdf = np.concatenate(([0.0],np.cumsum(weights)))
    positions = [int(np.searchsorted(ep,s,side="left")) for s in sites]+[len(rows)]
    max_span = min(data.current_prefix_limit, max(0,budget-8)*16)
    lookup = np.asarray([restore_ms(model.restore_table,n) for n in range(max_span+1)])
    edges = {}
    candidate_count = 0
    for i,source in enumerate(sites):
        factors = model.factor_prefix_candidates(rows,source,data.current_prefix_limit,budget-8,runtime) if config.enable_factors else []
        candidate_count += len(factors)
        factor_costs = []
        for factor in factors:
            targets = np.minimum(ep,factor.stop)
            valid = targets > max(source,native)
            active = -np.where(valid,targets-max(source,native),0)*weights
            restore = np.where(valid,lookup[np.clip(targets-source,0,max_span)],0)*weights
            action = model._action_cost(runtime,(),(factor,),capture_row_available=data.capture_row_available)-empty_action
            factor_costs.append((factor,np.concatenate(([0.0],np.cumsum(active))),
                np.concatenate(([0.0],np.cumsum(restore))),action))
        for j in range(i+1,len(sites)+1):
            stop_limit = sites[j] if j<len(sites) else data.current_prefix_limit
            boundary = positions[j]
            state_delta = -max(0,source-native)*(cdf[boundary]-cdf[positions[i]])
            choices = [(0,float(state_delta),0.0,None,0.0,0.0)]
            for factor,active,restore,action in factor_costs:
                if factor.stop <= stop_limit:
                    r = float(restore[boundary])
                    choices.append((factor.pages,float(state_delta+active[boundary]),
                                    future*r+action,factor,r,action))
            edges[i,j] = choices
    geometry_ms = (time.perf_counter()-started)*1000
    tables = [{} for _ in range(len(sites)+1)]
    for i,source in enumerate(sites):
        key = (8,1,False) if require_factor else (8,1)
        tables[i][key] = [Label(config.illegal_endpoint_penalty_tokens*float(cdf[positions[i]]),
            state_actions[source],(source,),(),0.0,state_actions[source])]
    attempts = accepted = 0
    peak_frontier = 1

    def insert(bucket, active, extra, parent, factor, target, restore, action):
        nonlocal accepted,peak_frontier
        if slope is not None and bucket:
            score,old_score = slope*active+extra,slope*bucket[0].active+bucket[0].extra
            if score > old_score+1e-10:
                return
        elif slope is None:
            if any(old.active<=active and old.extra<=extra and
                   (old.active<active or old.extra<extra) for old in bucket):
                return
        states = parent.states+((target,) if target is not None else ())
        factors = parent.factors+((factor,) if factor is not None else ())
        item = Label(active,extra,states,factors,parent.restore+restore,parent.action+action)
        if slope is not None:
            if bucket and abs(score-old_score)<=1e-10 and canonical(bucket[0])<=canonical(item):
                return
            bucket[:] = [item]
        else:
            if any(old.active==active and old.extra==extra and canonical(old)<=canonical(item) for old in bucket):
                return
            bucket[:] = [old for old in bucket if not (active<=old.active and extra<=old.extra)]
            bucket.append(item)
        accepted += 1
        peak_frontier = max(peak_frontier,len(bucket))

    for i in range(len(sites)):
        for key,labels in tables[i].items():
            used,count = key[:2]
            had_factor = key[2] if require_factor else False
            for j in range(i+1,len(sites)+1):
                terminal = j==len(sites)
                new_count = count+int(not terminal)
                if new_count > max_states:
                    continue
                target = None if terminal else sites[j]
                state_cost = 0.0 if terminal else state_actions[target]
                for pages,active,extra,factor,restore,action in edges[i,j]:
                    new_used = used+pages+(0 if terminal else 8)
                    if new_used > budget:
                        continue
                    new_key = (new_used,new_count,had_factor or factor is not None) if require_factor else (new_used,new_count)
                    bucket = tables[j].setdefault(new_key,[])
                    for parent in labels:
                        attempts += 1
                        insert(bucket,parent.active+active,parent.extra+extra+state_cost,
                               parent,factor,target,restore,action+state_cost)
    exploration = min(config.exploration_bonus_ms,config.exploration_bonus_ms*data.exploration_score)
    options = {}
    for key,labels in tables[-1].items():
        used = key[0]
        if require_factor and not key[2]:
            continue
        for label in labels:
            active = baseline+label.active
            action = empty_action+label.action
            score = future*(batch_ms(active)-batch_ms(baseline))+future*label.restore+action-exploration
            option = LayoutOption(label.states,label.factors,used/8,score,baseline,active,
                                  label.restore,action,exploration)
            old = options.get(used)
            if old is None or score < old.score_ms-1e-10 or (
                abs(score-old.score_ms)<=1e-10 and canonical(label)<
                (len(old.states),tuple(-s for s in old.states),tuple((f.source,f.stop) for f in old.factors))):
                options[used] = option
    return [options[k] for k in sorted(options)], dict(total_ms=(time.perf_counter()-started)*1000,
        geometry_ms=geometry_ms,algorithm="affine" if slope is not None else "pareto",
        legal_sites=len(sites),intervals=len(edges),factor_prefixes=candidate_count,
        transition_attempts=attempts,accepted_labels=accepted,peak_frontier=peak_frontier,
        occupied_cells=sum(len(t) for t in tables))
