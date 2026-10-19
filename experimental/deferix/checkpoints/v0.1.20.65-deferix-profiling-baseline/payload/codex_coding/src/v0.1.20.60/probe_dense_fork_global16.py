"""Eight independent dense-fork groups sharing a 16-State global budget."""

from collections import Counter
from dataclasses import asdict,replace
import csv
import hashlib
import json
import logging
import math
import random
import statistics
import subprocess
import time

import audit_quality_comb_planner_cpu as audit
from joint_interval_dp_prototype import solve_joint
from skeleton_compression_prototype import solve_compression
from validate_joint_interval_dp import close,verify_option
from validate_skeleton_compression import EMPTY,best
from sglang.srt.mem_cache.convreplay_global_allocator import allocate_options_exact,layout_key
from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput,UnifiedFamilyStats,UnifiedPlannerConfig,UnifiedRuntimeFamily,
    UnifiedValuePlanner,RESTORE_CURVE,BATCH_CURVE,batch_ms,
)

ROOT=audit.ROOT
OUT=ROOT/"codex_coding/results/v0.1.20.60/dense_fork_global16"
SOURCE=ROOT/"codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json"
TRUNKS=ROOT/"codex_coding/results/v0.1.20.60/quality_comb/sources.json"


def save(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(value,indent=2)+"\n")


def lcp(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def workload():
    original=json.loads(SOURCE.read_text())
    families=json.loads(TRUNKS.read_text())["families"]
    assert len(families)==8
    trunks=[f["trunk_tokens"] for f in families]
    assert all(len(t)==1024 for t in trunks)
    assert all(lcp(a,b)<256 for i,a in enumerate(trunks) for b in trunks[:i])
    pool=list(original["jobs"])
    random.Random(602562).shuffle(pool)
    jobs=[]
    for g,trunk in enumerate(trunks):
        endpoints=list(range(897,997))
        random.Random(602563+g).shuffle(endpoints)
        for e in endpoints:
            for index,old in enumerate(pool):
                suffix=old["tokens"][old["endpoint"]:]
                if suffix and suffix[0]!=trunk[e]:
                    pool.pop(index)
                    break
            else:
                raise AssertionError("Not enough distinct valid suffixes")
            tokens=trunk[:e]+suffix
            assert lcp(tokens,trunk)==e and 1<=len(suffix)<=64
            jobs.append(dict(group=f"dense-{g}",family=g,endpoint=e,tokens=tokens,
                suffix_tokens=len(suffix),source_original_index=old["original_index"],
                quality_id=families[g]["id"],sharegpt_id=old["sharegpt_id"],
                sharegpt_row_index=old["sharegpt_row_index"]))
    assert len(jobs)==len({tuple(j["tokens"]) for j in jobs})==len({j["sharegpt_row_index"] for j in jobs})==800
    for g in range(8):
        assert Counter(j["endpoint"] for j in jobs if j["family"]==g)==Counter(range(897,997))
    value=dict(jobs=jobs,contract=dict(groups=8,observations_per_group=100,
        endpoint_range_inclusive=[897,996],trunk_tokens=1024,suffix_cap=64,
        global_state_equivalents=16,global_units=128,local_menu_cap_state_equivalents=4,
        source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        jobs_sha256=hashlib.sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest(),
        group_identity="Explicit independent groups for controlled mature-demand valuation; not live observer output",
        suffix_seed=602562,endpoint_order_seeds=list(range(602563,602571)),
        empirical_histogram="Equal weight at each of 100 endpoints; retain default posterior prior",
        input_order="Grouped for metadata construction only; not a serving arrival schedule"))
    path=OUT/"workload.json"
    if path.exists():
        assert json.loads(path.read_text())==value
    else:
        save("workload.json",value)
    return value


def scalar_global_oracle(menus,budget=128):
    dp=[math.inf]*(budget+1)
    dp[0]=0.0
    for group in sorted(menus):
        new=[math.inf]*(budget+1)
        for used,score in enumerate(dp):
            if not math.isfinite(score):
                continue
            for option in menus[group]:
                total=used+option.resource_eighths
                if total<=budget:
                    new[total]=min(new[total],score+option.score_ms)
        dp=new
    return min(dp)


def allocation_report(allocation,inputs):
    groups={}
    weighted_active=weighted_restore=weighted_service=total_consumers=0.0
    for group,option in allocation.items():
        future=1.25+inputs[group].effective_sample_size
        total_consumers+=future
        weighted_active+=future*option.layout_active_tokens
        weighted_restore+=future*option.restore_ms
        weighted_service+=future*(batch_ms(option.layout_active_tokens)+option.restore_ms)
        groups[group]=dict(units=option.resource_eighths,states=list(option.states),
            factors=[dict(source=f.source,stop=f.stop,pages=f.pages) for f in option.factors],
            active_tokens=option.layout_active_tokens,restore_ms=option.restore_ms,
            action_ms=option.action_cost_ms,score_ms=option.score_ms)
    return dict(groups=groups,used_units=sum(o.resource_eighths for o in allocation.values()),
        states=sum(len(o.states) for o in allocation.values()),
        factor_chains=sum(len(o.factors) for o in allocation.values()),
        factor_pages=sum(f.pages for o in allocation.values() for f in o.factors),
        covered_groups=sum(bool(o.states) for o in allocation.values()),
        score_ms=sum(o.score_ms for o in allocation.values()),
        action_ms=sum(o.action_cost_ms for o in allocation.values()),
        future_consumers=total_consumers,weighted_active_tokens=weighted_active/total_consumers,
        weighted_restore_ms=weighted_restore/total_consumers,
        weighted_service_ms=weighted_service/total_consumers)


def main():
    logging.disable(logging.CRITICAL)
    fixture=workload()
    inputs={}
    for g in range(8):
        group=f"dense-{g}"
        jobs=[j for j in fixture["jobs"] if j["group"]==group]
        counts=dict(Counter((j["endpoint"],j["suffix_tokens"]) for j in jobs))
        inputs[group]=FamilyPlanInput(UnifiedFamilyStats(group,100,counts),1024,
            (0,),100,4/104*100/101,True)
    config=UnifiedPlannerConfig(global_budget_state_equivalents=16,
        max_local_budget_state_equivalents=4,max_factor_tokens=256,factor_generation="cross")
    core=UnifiedValuePlanner(config=config,restore_table=RESTORE_CURVE)
    previous_path=OUT/"summary.json"
    if previous_path.exists() and not (OUT/"initial_menu_filtered_summary.json").exists():
        save("initial_menu_filtered_summary.json",dict(
            superseded_reason="Conditional Factor diagnostic initially filtered the unconstrained winners; it could miss a dominated Factor option at the same occupancy. Unconstrained global results were unaffected.",
            report=json.loads(previous_path.read_text())))
    save("config.json",dict(config=asdict(config),batch_curve=BATCH_CURVE,restore_curve=RESTORE_CURVE,
        engine_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"main_lib/sglang",text=True).strip()))
    results={}
    csv_rows=[]
    for inventory in ("empty","source896_ready"):
        stocks={g:UnifiedRuntimeFamily(g) for g in inputs}
        if inventory=="source896_ready":
            for stock in stocks.values():
                stock.states[896]=0
        methods=("state_only","merge64","merge128","joint")
        timings={name:[] for name in methods}
        menus={}
        reports={}
        signatures={}
        for repetition in range(3):
            for name in (methods if repetition%2==0 else tuple(reversed(methods))):
                started=time.perf_counter()
                current={}
                for group,data in inputs.items():
                    model=UnifiedValuePlanner(config=replace(config,enable_factors=name!="state_only"),restore_table=RESTORE_CURVE)
                    if name=="state_only":
                        options=model.build_family_options(data,stocks[group])
                    elif name=="joint":
                        options,_=solve_joint(model,data,stocks[group])
                    else:
                        options,_,_=solve_compression(model,data,stocks[group],max_merge_span=int(name[5:]))
                    current[group]=options+[EMPTY]
                local_ms=(time.perf_counter()-started)*1000
                allocation_started=time.perf_counter()
                selected=allocate_options_exact(current,global_budget_state_equivalents=16)
                global_ms=(time.perf_counter()-allocation_started)*1000
                signature={group:layout_key(option) for group,option in selected.items()}
                if name in signatures:
                    assert signature==signatures[name]
                signatures[name]=signature
                timings[name].append(dict(local_ms=local_ms,global_ms=global_ms,total_ms=local_ms+global_ms))
                menus[name]=current
                reports[name]=allocation_report(selected,inputs)
                assert reports[name]["used_units"]<=128
        for name in methods:
            close(reports[name]["score_ms"],scalar_global_oracle(menus[name]),(inventory,name,"global oracle"))
            for group,options in menus[name].items():
                for option in options:
                    if option.states:
                        verify_option(core,inputs[group],stocks[group],option)
            assert reports[name]["score_ms"]>=reports["joint"]["score_ms"]-1e-8
        # This conditional optimum measures the opportunity cost of using
        # Factor. It is not an override of the unconstrained planner decision.
        conditional=[]
        factor_menus={}
        for group,data in inputs.items():
            factor_options,_=solve_joint(core,data,stocks[group],require_factor=True)
            if not factor_options:
                continue
            factor_menus[group]=factor_options
            altered={**menus["joint"],group:factor_options}
            selected=allocate_options_exact(altered,global_budget_state_equivalents=16)
            report=allocation_report(selected,inputs)
            assert report["factor_chains"]>0
            close(report["score_ms"],scalar_global_oracle(altered),"conditional global oracle")
            conditional.append(report)
        alternative=min(conditional,key=lambda r:r["score_ms"])
        alternative["score_gap_from_unconstrained_ms"]=alternative["score_ms"]-reports["joint"]["score_ms"]
        alternative["gap_amortized_over_future_requests_ms"]=alternative["score_gap_from_unconstrained_ms"]/alternative["future_consumers"]
        # Preserve the user's all-groups continuous-coverage candidate and let
        # the global allocator spend its remaining eight units optimally.
        factor_floor={}
        for group,data in inputs.items():
            rows,native=core.posterior_demand(data)
            from validate_joint_interval_dp import direct_option
            fixed=next(f for f in core.factor_prefix_candidates(rows,896,1008,7,stocks[group]) if f.stop==1008)
            candidate=direct_option(core,data,stocks[group],rows,native,(896,),(fixed,))
            factor_floor[group]=candidate
        all_factor=allocation_report(factor_floor,inputs)
        all_factor["free_units"]=128-all_factor["used_units"]
        all_factor["score_gap_from_unconstrained_ms"]=all_factor["score_ms"]-reports["joint"]["score_ms"]
        all_groups_required=allocation_report(allocate_options_exact(factor_menus,global_budget_state_equivalents=16),inputs)
        assert all_groups_required["factor_chains"]>=8
        close(all_groups_required["score_ms"],scalar_global_oracle(factor_menus),"all groups Factor oracle")
        all_groups_required["score_gap_from_unconstrained_ms"]=all_groups_required["score_ms"]-reports["joint"]["score_ms"]
        upgrades={g:[base]+[o for o in menus["joint"][g] if o.resource_eighths>=base.resource_eighths and o.score_ms<base.score_ms]
                  for g,base in factor_floor.items()}
        upgraded=allocation_report(allocate_options_exact(upgrades,global_budget_state_equivalents=16),inputs)
        marginal=[]
        for group in inputs:
            one=best(menus["state_only"][group],8)
            two=best(menus["state_only"][group],16)
            three=best(menus["state_only"][group],24)
            factor=factor_floor[group]
            marginal.append(dict(group=group,
                second_state_score_gain_ms=one.score_ms-two.score_ms,
                third_state_score_gain_ms=two.score_ms-three.score_ms,
                factor7_score_gain_over_one_state_ms=one.score_ms-factor.score_ms,
                state2_score_gain_over_factor7_ms=factor.score_ms-two.score_ms))
        result=dict(conditional_factor_search="Joint DP tracks Factor presence before pruning; each group is required in turn and global minima are compared",
            allocations=reports,timings={name:dict(
            local_median_ms=statistics.median(r["local_ms"] for r in samples),
            global_median_ms=statistics.median(r["global_ms"] for r in samples),
            total_median_ms=statistics.median(r["total_ms"] for r in samples),samples=samples)
            for name,samples in timings.items()},best_with_at_least_one_factor=alternative,
            all_groups_state896_factor1008=all_factor,
            best_with_factor_in_every_group=all_groups_required,
            spending_remaining_units=upgraded,marginal_values=marginal)
        results[inventory]=result
        save(f"{inventory}_menus.json",{name:{g:[asdict(o) for o in options] for g,options in menu.items()}
            for name,menu in menus.items()})
        for name,report in reports.items():
            for group,row in report["groups"].items():
                csv_rows.append(dict(inventory=inventory,method=name,group=group,**{
                    key:json.dumps(value) if isinstance(value,list) else value for key,value in row.items()}))
        print(json.dumps(dict(inventory=inventory,allocations={name:{k:v for k,v in report.items() if k!="groups"}
            for name,report in reports.items()},best_factor_alternative_gap_ms=alternative["score_gap_from_unconstrained_ms"],
            all_factor_gap_ms=all_factor["score_gap_from_unconstrained_ms"],
            remaining_units_result={k:v for k,v in upgraded.items() if k!="groups"}),indent=2),flush=True)
    summary=dict(status="completed",groups=8,global_state_equivalents=16,global_units=128,
        local_menu_cap_state_equivalents=4,observations=800,results=results,
        limitations=["Controlled mature-demand CPU experiment, not online TTFT or causal installation replay.",
            "Eight groups are explicit independent QuALITY prefixes, not identities discovered by the live observer.",
            "Global allocation is free to give unequal resources; no two-State cap is imposed per group.",
            "The existing local four-State-equivalent cap remains; global optimality is relative to supplied menus.",
            "All groups have equal demand mass and the same endpoint distribution, with distinct natural suffix samples.",
            "Default posterior prior and cost curves are unchanged; small-prefill costs are extrapolated.",
            "Producer availability is assumed for valuation; no GPU execution or installation was performed.",
            "Conditional Factor alternatives are diagnostics, never installation overrides."])
    save("summary.json",summary)
    with (OUT/"allocations.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__=="__main__":
    main()
