"""Independent exhaustive checks and real-demand CPU comparisons for joint DP."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations, product
import json
import logging
import math
from pathlib import Path
import random
import statistics
import time

import audit_quality_comb_planner_cpu as audit
from joint_interval_dp_prototype import NonseparableInventory, solve_joint
from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput, FactorRuntime, LayoutOption, RESTORE_CURVE,
    UnifiedFamilyStats, UnifiedPlannerConfig, UnifiedRuntimeFamily, UnifiedValuePlanner, batch_ms,
)

OUT = audit.ROOT / "codex_coding/results/v0.1.20.60/joint_interval_dp"


def save(name, data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(data,indent=2)+"\n")


def direct_option(model,data,stock,rows,native,states,factors):
    baseline = model.baseline_active(rows,expected_native=native)
    active = model._portfolio_active(rows,states,factors,expected_native=native,
        illegal_endpoint_penalty_tokens=model.config.illegal_endpoint_penalty_tokens)
    restore = model._portfolio_restore(rows,states,factors,expected_native=native)
    action = model._action_cost(stock,states,factors,capture_row_available=data.capture_row_available)
    exploration = min(model.config.exploration_bonus_ms,model.config.exploration_bonus_ms*data.exploration_score)
    future = model.config.base_future_consumers+data.effective_sample_size
    return LayoutOption(states,factors,len(states)+sum(f.pages for f in factors)/8,
        future*(batch_ms(active)-batch_ms(baseline))+future*restore+action-exploration,
        baseline,active,restore,action,exploration)


def brute_force(model,data,stock,*,require_factor=False):
    rows,native = model.posterior_demand(data)
    sites = tuple(range(64,data.current_prefix_limit+1,64))
    budget = int(model.config.max_local_budget_state_equivalents*8)
    winners = {}
    layouts = 0
    for count in range(1,min(model._state_budget(),len(sites))+1):
        for states in combinations(sites,count):
            remaining = budget-count*8
            menus = [[None]+(model.factor_prefix_candidates(rows,s,
                states[i+1] if i+1<len(states) else data.current_prefix_limit,remaining,stock)
                if model.config.enable_factors else []) for i,s in enumerate(states)]
            for selected in product(*menus):
                factors = tuple(f for f in selected if f is not None)
                if require_factor and not factors:
                    continue
                used = count*8+sum(f.pages for f in factors)
                if used>budget:
                    continue
                layouts += 1
                option = direct_option(model,data,stock,rows,native,states,factors)
                if used not in winners or option.score_ms < winners[used].score_ms:
                    winners[used] = option
    return winners,layouts


def close(a,b,context):
    assert math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-11),(context,a,b)


def verify_option(model,data,stock,option):
    rows,native = model.posterior_demand(data)
    exact = direct_option(model,data,stock,rows,native,option.states,option.factors)
    for field in ("score_ms","layout_active_tokens","restore_ms","action_cost_ms"):
        close(getattr(option,field),getattr(exact,field),field)


def correctness():
    rng = random.Random(602560)
    cases = []
    for index in range(80):
        limit = (128,192,256,319)[index%4]
        suffixes = (1,64,900,1800,5000)
        config = UnifiedPlannerConfig(global_budget_state_equivalents=18,
            max_local_budget_state_equivalents=2+(index%3==0),
            max_state_count=1 if index%11==0 else None,
            prior_strength=0 if index%2 else 4,
            max_factor_tokens=(64,128,256)[index%3],
            enable_factors=index%9!=0,
            retire_cost_ms=(.05,2)[index%2])
        counts = {(rng.randint(1,limit),suffixes[index%len(suffixes)]):rng.randint(1,9) for _ in range(7)}
        counts[64,suffixes[index%len(suffixes)]] = 3
        data = FamilyPlanInput(UnifiedFamilyStats(f"g{index}",16,counts),limit,
            (0,64,128)[index%3:index%3+1],16,.1,index%2==0)
        stock = UnifiedRuntimeFamily(data.family.family_id)
        if index%3:
            stock.states[64] = 0
        if index%4==0:
            stock.pending_states.add(128)
        if index%5==0:
            for stop in (91,112):
                stock.factors[64,stop] = FactorRuntime(64,stop,math.ceil((stop-64)/16),{stop},0,
                    page_ids=("shared-source64",),continuous=True)
        if index%7==0:
            stock.pending_factors[64,103] = FactorRuntime(64,103,3,{103},0,continuous=True)
        model = UnifiedValuePlanner(config=config,restore_table=RESTORE_CURVE)
        expected,layouts = brute_force(model,data,stock)
        options,stats = solve_joint(model,data,stock)
        assert set(expected)=={o.resource_eighths for o in options},index
        for option in options:
            verify_option(model,data,stock,option)
            close(option.score_ms,expected[option.resource_eighths].score_ms,(index,option.resource_eighths))
        if stats["algorithm"]=="affine":
            generic,_ = solve_joint(model,data,stock,force_pareto=True)
            assert len(generic)==len(options)
            for a,b in zip(options,generic):
                close(a.score_ms,b.score_ms,(index,"affine_vs_pareto"))
        factor_expected,_ = brute_force(model,data,stock,require_factor=True)
        factor_options,_ = solve_joint(model,data,stock,require_factor=True)
        assert set(factor_expected)=={o.resource_eighths for o in factor_options}
        for option in factor_options:
            assert option.factors
            verify_option(model,data,stock,option)
            close(option.score_ms,factor_expected[option.resource_eighths].score_ms,(index,"factor_required"))
        cases.append(dict(index=index,brute_layouts=layouts,verified_budgets=len(expected),**stats))
    shared = UnifiedRuntimeFamily("cross-source")
    shared.factors[64,96] = FactorRuntime(64,96,2,{96},0,page_ids=("cross",))
    shared.factors[128,160] = FactorRuntime(128,160,2,{160},0,page_ids=("cross",))
    try:
        solve_joint(model,data,shared)
    except NonseparableInventory:
        pass
    else:
        raise AssertionError("Cross-source retirement coupling was not rejected")
    result = dict(cases=cases,case_count=len(cases),
        brute_layouts=sum(c["brute_layouts"] for c in cases),
        verified_budget_optima=sum(c["verified_budgets"] for c in cases),
        algorithms=dict(Counter(c["algorithm"] for c in cases)),cross_source_rejected=True,
        factor_required_cases_checked=len(cases))
    save("correctness.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}),flush=True)


def real_replay():
    events,_ = audit.read_trace("dp")
    planner,snapshots = audit.reconstruct(events)
    old = planner._unified_planner
    records = []
    for position,(index,data) in enumerate(snapshots):
        stock = UnifiedRuntimeFamily(data.family.family_id)
        options,stats = None,None
        for mode in (("old","joint") if position%2==0 else ("joint","old")):
            started = time.perf_counter()
            if mode=="old":
                old_options = old.build_family_options(data,stock)
                old_ms = (time.perf_counter()-started)*1000
                old_search = dict(old.last_state_search)
            else:
                options,stats = solve_joint(old,data,stock)
                joint_ms = (time.perf_counter()-started)*1000
        by_units = {o.resource_eighths:o for o in options}
        better = different = 0
        for option in options:
            verify_option(old,data,stock,option)
        for option in old_options:
            new = by_units[option.resource_eighths]
            assert new.score_ms <= option.score_ms+1e-8,(index,option,new)
            if old_search["algorithm"]=="factor_exhaustive_skeletons":
                close(new.score_ms,option.score_ms,(index,"exhaustive",option.resource_eighths))
            better += new.score_ms < option.score_ms-1e-8
            different += (new.states,tuple(f.key for f in new.factors)) != (option.states,tuple(f.key for f in option.factors))
        # The current engine caches both producer modes on a cold solve. Report
        # a second prototype solve explicitly to avoid hiding that difference.
        started = time.perf_counter()
        other_options,other_stats = solve_joint(old,replace(data,capture_row_available=not data.capture_row_available),stock)
        other_ms = (time.perf_counter()-started)*1000
        records.append(dict(index=index,group=data.family.family_id,arrivals=data.family.arrivals,
            prefix=data.current_prefix_limit,old_ms=old_ms,joint_ms=joint_ms,
            joint_both_modes_ms=joint_ms+other_ms,old_search=old_search,
            compared_budgets=len(old_options),strictly_better_budgets=better,
            different_layout_budgets=different,joint_stats=stats))
        if position%40==0:
            save("replay_partial.json",records)
            print(json.dumps(dict(progress=position+1,total=len(snapshots),old_ms=old_ms,joint_ms=joint_ms)),flush=True)
    save("replay.json",records)
    summary = dict(observations=len(events),refresh_inputs=len(snapshots),
        timings={name:dict(mean_ms=statistics.mean(r[name] for r in records),
            median_ms=statistics.median(r[name] for r in records),total_ms=sum(r[name] for r in records))
            for name in ("old_ms","joint_ms","joint_both_modes_ms")},
        compared_budgets=sum(r["compared_budgets"] for r in records),
        strictly_better_budgets=sum(r["strictly_better_budgets"] for r in records),
        different_layout_budgets=sum(r["different_layout_budgets"] for r in records),
        max_pareto_frontier=max(r["joint_stats"]["peak_frontier"] for r in records),
        algorithms=dict(Counter(r["joint_stats"]["algorithm"] for r in records)),
        limits=["CPU replay with recorded demand and controlled empty inventory, not online speedup.",
            "Prototype searches all legal State combinations implicitly; old large-site path supplies a restricted skeleton menu.",
            "Equal-cost tie layouts may differ and require a production tie policy before integration.",
            "Both-modes time solves twice; prototype has no persistent caches.",
            "Cross-source shared retirement chains are explicitly unsupported; same-source shared views are validated."])
    save("summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


def inspect_improvements():
    records = json.loads((OUT/"replay.json").read_text())
    selected = {r["index"] for r in records if r["strictly_better_budgets"]}
    events,_ = audit.read_trace("dp")
    planner,snapshots = audit.reconstruct(events)
    model = planner._unified_planner
    improved = []
    capacity_improvements = []
    for index,data in snapshots:
        if index not in selected:
            continue
        stock = UnifiedRuntimeFamily(data.family.family_id)
        old = model.build_family_options(data,stock)
        search = dict(model.last_state_search)
        new,_ = solve_joint(model,data,stock)
        by_units = {o.resource_eighths:o for o in new}
        for capacity in range(1,int(model.config.max_local_budget_state_equivalents*8)+1):
            old_best = min([0.0]+[o.score_ms for o in old if o.resource_eighths<=capacity])
            new_best = min([0.0]+[o.score_ms for o in new if o.resource_eighths<=capacity])
            if old_best-new_best>1e-8:
                capacity_improvements.append(dict(index=index,capacity_units=capacity,
                    score_improvement_ms=old_best-new_best))
        for option in old:
            candidate = by_units[option.resource_eighths]
            gain = option.score_ms-candidate.score_ms
            if gain>1e-8:
                assert search["algorithm"]!="factor_exhaustive_skeletons"
                improved.append(dict(index=index,budget_units=option.resource_eighths,
                    score_improvement_ms=gain,old_search=search,
                    old=asdict(option),joint=asdict(candidate)))
    assert len(improved)==sum(r["strictly_better_budgets"] for r in records)
    output = dict(improved_refresh_inputs=len(selected),improved_budget_options=len(improved),
        equal_cost_different_layouts=sum(r["different_layout_budgets"]-r["strictly_better_budgets"] for r in records),
        improved_at_most_capacity_count=len(capacity_improvements),
        capacity_improvements=capacity_improvements,
        largest_improvements=sorted(improved,key=lambda r:-r["score_improvement_ms"])[:5],
        limitations=["Score improvements concern per-group budget menus, not observed serving latency or global allocation gains."])
    save("improvements.json",output)
    print(json.dumps(output,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--inspect",action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if args.inspect:
        inspect_improvements()
    else:
        correctness()
        if args.replay:
            real_replay()
