"""Check bounded skeleton compression and compare its budget envelopes."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations
import json
import logging
import math
import random
import statistics
import time

import audit_quality_comb_planner_cpu as audit
from joint_interval_dp_prototype import solve_joint
from skeleton_compression_prototype import partitions,solve_compression
from validate_joint_interval_dp import close,verify_option
from sglang.srt.mem_cache.convreplay_global_allocator import allocate_options_exact,layout_key
from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput,FactorRuntime,LayoutOption,RESTORE_CURVE,UnifiedFamilyStats,
    UnifiedPlannerConfig,UnifiedRuntimeFamily,UnifiedValuePlanner,
)

OUT = audit.ROOT/"codex_coding/results/v0.1.20.60/skeleton_compression"
EMPTY = LayoutOption((),(),0,0,0,0,0,0,0)


def save(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(data,indent=2)+"\n")


def independent_partitions(states,limit):
    result = set()
    for mask in range(1<<max(0,len(states)-1)):
        blocks,block = [],[states[0]]
        for i,s in enumerate(states[1:]):
            if mask & (1<<i):
                blocks.append(block)
                block = []
            block.append(s)
        blocks.append(block)
        if any(b[-1]-b[0]>limit or 8+(b[-1]-b[0]+15)//16>8*len(b) for b in blocks):
            continue
        result.add((tuple(b[0] for b in blocks),tuple((b[0],b[-1]) for b in blocks if len(b)>1)))
    return result


def best(options,budget):
    return min([EMPTY]+[o for o in options if o.resource_eighths<=budget],
               key=lambda o:(o.score_ms,o.resource_eighths,layout_key(o)))


def validate():
    count = 0
    for size in range(1,5):
        for states in combinations(range(64,385,64),size):
            for limit in (64,128,256):
                assert set(partitions(states,limit))==independent_partitions(states,limit)
                count += 1
    rng = random.Random(602561)
    checked = 0
    for index in range(36):
        limit = (192,256,319)[index%3]
        suffix = (16,64,900,1800)[index%4]
        counts = {(rng.randint(1,limit),suffix):rng.randint(1,9) for _ in range(8)}
        data = FamilyPlanInput(UnifiedFamilyStats(f"fixture{index}",16,counts),limit,
                              (0,),16,.1,bool(index%2))
        model = UnifiedValuePlanner(restore_table=RESTORE_CURVE,config=UnifiedPlannerConfig(
            global_budget_state_equivalents=18,max_local_budget_state_equivalents=4,
            max_factor_tokens=256,prior_strength=4 if index%2 else 0))
        stock = UnifiedRuntimeFamily(data.family.family_id)
        if index%2:
            stock.states[64] = 0
        if index%3==0:
            stock.pending_states.add(128)
        if index%4==0:
            for stop in (91,112):
                stock.factors[64,stop] = FactorRuntime(64,stop,math.ceil((stop-64)/16),{stop},0,
                    page_ids=("shared",),continuous=True)
        reference,_ = solve_joint(model,data,stock)
        for span in (64,128):
            options,stats,seeds = solve_compression(model,data,stock,max_merge_span=span)
            for option in options:
                verify_option(model,data,stock,option)
            for capacity in range(8,33):
                r,c,s = best(reference,capacity),best(options,capacity),best(seeds,capacity)
                assert c.score_ms>=r.score_ms-1e-8
                assert c.score_ms<=s.score_ms+1e-8
                checked += 1
    result = dict(partition_cases=count,valuation_cases=72,capacity_checks=checked,
        properties=["Every contiguous partition checked against independent cut-mask enumeration.",
            "Every seed boundary remains physically or logically covered; memory never increases.",
            "Scores match direct full-demand evaluation, including consumers beyond the Factor endpoint.",
            "Compression never worsens the State-only budget envelope; joint DP is no worse than compression."])
    save("validation.json",result)
    print(json.dumps(result),flush=True)


def allocation_summary(options):
    return dict(score_ms=sum(o.score_ms for o in options.values()),
        used_units=sum(o.resource_eighths for o in options.values()),
        covered_groups=sum(bool(o.states) for o in options.values()),
        states=sum(len(o.states) for o in options.values()),
        factor_chains=sum(len(o.factors) for o in options.values()),
        factor_pages=sum(f.pages for o in options.values() for f in o.factors))


def replay():
    events,_ = audit.read_trace("dp")
    planner,snapshots = audit.reconstruct(events)
    model = planner._unified_planner
    records,quality,globals_rows = [],[],[]
    menus = {name:{} for name in ("joint","merge64","merge128","state_only")}
    previous = {name:{} for name in menus}
    worst = []
    for pos,(index,data) in enumerate(snapshots):
        stock = UnifiedRuntimeFamily(data.family.family_id)
        methods = ("joint","merge64","merge128")
        if pos%2:
            methods = tuple(reversed(methods))
        outputs,timings,metrics = {},{},{}
        for name in methods:
            started = time.perf_counter()
            if name=="joint":
                outputs[name],metrics[name] = solve_joint(model,data,stock)
            else:
                span = int(name.removeprefix("merge"))
                outputs[name],metrics[name],seeds = solve_compression(model,data,stock,max_merge_span=span)
                outputs["state_only"] = seeds
            timings[name] = (time.perf_counter()-started)*1000
        for capacity in range(8,33):
            joint = best(outputs["joint"],capacity)
            state = best(outputs["state_only"],capacity)
            for name in ("merge64","merge128"):
                option = best(outputs[name],capacity)
                gap = max(0,option.score_ms-joint.score_ms)
                assert option.score_ms>=joint.score_ms-1e-8,(index,name,capacity)
                assert option.score_ms<=state.score_ms+1e-8,(index,name,capacity)
                quality.append(dict(index=index,method=name,capacity=capacity,gap_ms=gap,
                    relative_benefit_loss=gap/max(1e-12,-joint.score_ms),
                    factor_selected=bool(option.factors),state_only_improvement_ms=state.score_ms-option.score_ms))
                if gap>1e-8:
                    worst.append(dict(index=index,method=name,capacity_units=capacity,gap_ms=gap,
                        seeds=metrics[name]["seed_states"],joint=asdict(joint),compressed=asdict(option)))
        for name,options in outputs.items():
            menus[name][data.family.family_id] = options+[EMPTY]
        allocations = {}
        for name in menus:
            allocation = allocate_options_exact(menus[name],global_budget_state_equivalents=18,
                                               current_layouts=previous[name])
            previous[name] = {group:layout_key(option) for group,option in allocation.items()}
            allocations[name] = allocation_summary(allocation)
            assert allocations[name]["used_units"]<=144
        for name in ("merge64","merge128"):
            assert allocations[name]["score_ms"]>=allocations["joint"]["score_ms"]-1e-8
            assert allocations[name]["score_ms"]<=allocations["state_only"]["score_ms"]+1e-8
        globals_rows.append(dict(index=index,**allocations))
        records.append(dict(index=index,timings=timings,metrics=metrics))
        if pos%60==0:
            print(json.dumps(dict(progress=pos+1,total=len(snapshots),timings=timings)),flush=True)
    save("replay.json",records)
    save("budget_quality.json",quality)
    save("global_allocations.json",globals_rows)
    save("largest_gaps.json",sorted(worst,key=lambda r:-r["gap_ms"])[:6])
    result = dict(observations=len(events),refreshes=len(snapshots),
        timings={name:dict(mean_ms=statistics.mean(r["timings"][name] for r in records),
            median_ms=statistics.median(r["timings"][name] for r in records),
            p99_ms=sorted(r["timings"][name] for r in records)[round(.99*(len(records)-1))])
            for name in ("joint","merge64","merge128")},quality={},global_comparison={},
        limits=["CPU metadata replay, with actual observed demands but empty inventory throughout; not serving acceleration.",
            "All timings are for one producer mode, include seed construction and scoring, and use no persistent result cache.",
            "Compression preserves all seed checkpoints and can only bridge existing State sites; no arbitrary Factor tail extension.",
            "Per-group budget comparisons allow unused memory and the empty layout.",
            "Global replay keeps each group's latest measured menu and uses the same exact allocator at 144 units; it is not a lifecycle replay."])
    for name in ("merge64","merge128"):
        selected = [r for r in quality if r["method"]==name]
        result["quality"][name] = dict(capacity_comparisons=len(selected),
            equal_cost=sum(r["gap_ms"]<=1e-8 for r in selected),
            worse_cost=sum(r["gap_ms"]>1e-8 for r in selected),
            mean_relative_benefit_loss=statistics.mean(r["relative_benefit_loss"] for r in selected),
            max_relative_benefit_loss=max(r["relative_benefit_loss"] for r in selected),
            factor_selected=sum(r["factor_selected"] for r in selected),
            beats_state_only=sum(r["state_only_improvement_ms"]>1e-8 for r in selected),
            max_layouts=max(r["metrics"][name]["layouts"] for r in records),
            mean_layouts=statistics.mean(r["metrics"][name]["layouts"] for r in records))
        gaps = [max(0,r[name]["score_ms"]-r["joint"]["score_ms"]) for r in globals_rows]
        result["global_comparison"][name] = dict(equal_cost=sum(g<=1e-8 for g in gaps),
            worse_cost=sum(g>1e-8 for g in gaps),max_score_gap_ms=max(gaps),
            max_relative_benefit_loss=max(g/max(1e-12,-r["joint"]["score_ms"]) for g,r in zip(gaps,globals_rows)),
            refreshes_with_factor=sum(r[name]["factor_chains"]>0 for r in globals_rows),
            final=globals_rows[-1][name])
    result["final_joint"] = globals_rows[-1]["joint"]
    result["final_state_only"] = globals_rows[-1]["state_only"]
    save("summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    validate()
    if args.replay:
        replay()
