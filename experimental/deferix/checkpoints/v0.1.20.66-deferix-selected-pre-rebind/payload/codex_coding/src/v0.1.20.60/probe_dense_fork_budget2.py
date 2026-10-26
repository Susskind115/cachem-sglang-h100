"""CPU valuation of 100 dense fork sites under two-State memory budgets."""

from collections import Counter
from dataclasses import asdict, replace
import csv
import hashlib
import json
import logging
import random
import statistics
import subprocess
import time

import audit_quality_comb_planner_cpu as audit
from joint_interval_dp_prototype import solve_joint
from skeleton_compression_prototype import solve_compression
from validate_joint_interval_dp import direct_option, verify_option, close
from validate_skeleton_compression import best
from sglang.srt.mem_cache.convreplay_unified_value import (
    BATCH_CURVE, RESTORE_CURVE, FamilyPlanInput, UnifiedFamilyStats,
    UnifiedPlannerConfig, UnifiedRuntimeFamily, UnifiedValuePlanner, batch_ms,
)

ROOT = audit.ROOT
OUT = ROOT/"codex_coding/results/v0.1.20.60/dense_fork_budget2"
SOURCE = ROOT/"codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json"
TRUNKS = ROOT/"codex_coding/results/v0.1.20.60/quality_comb/sources.json"


def save(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(value,indent=2)+"\n")


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def workload():
    source = json.loads(SOURCE.read_text())
    family = json.loads(TRUNKS.read_text())["families"][0]
    trunk = family["trunk_tokens"]
    assert len(trunk)==1024
    candidates = list(source["jobs"])
    random.Random(602562).shuffle(candidates)
    endpoints = list(range(897,997))
    random.Random(602563).shuffle(endpoints)
    jobs = []
    for endpoint in endpoints:
        for position,old in enumerate(candidates):
            suffix = old["tokens"][old["endpoint"]:]
            if suffix and suffix[0]!=trunk[endpoint]:
                candidates.pop(position)
                break
        else:
            raise AssertionError("Insufficient nonfork-colliding ShareGPT suffixes")
        tokens = trunk[:endpoint]+suffix
        assert 1<=len(suffix)<=64 and tokens[endpoint]!=trunk[endpoint]
        jobs.append(dict(endpoint=endpoint,tokens=tokens,suffix_tokens=len(suffix),
            source_original_index=old["original_index"],sharegpt_id=old["sharegpt_id"],
            sharegpt_row_index=old["sharegpt_row_index"],quality_id=family["id"]))
    assert Counter(j["endpoint"] for j in jobs)==Counter(range(897,997))
    assert len({tuple(j["tokens"]) for j in jobs})==100
    value = dict(jobs=jobs,contract=dict(
        mode="controlled_mature_demand_fixture_not_cold_serving",
        observation="One equal-weight count at each reference-trunk fork; not measured UnifiedTree observations",
        quality_id=family["id"],trunk_tokens=trunk,endpoint_min=897,endpoint_max=996,
        suffix_source=str(SOURCE),suffix_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        suffix_seeding=602562,endpoint_order_seeding=602563,
        jobs_sha256=digest(jobs),suffix_mean=statistics.mean(j["suffix_tokens"] for j in jobs),
        empirical_counts_decay="none: static equal-weight histogram",posterior_prior_strength=4,
        current_prefix_limit=1024,expected_native_depth=0,
        producer_available=True,producer_note="Assumed for installation valuation; no physical capture was executed"))
    path=OUT/"workload.json"
    if path.exists():
        assert json.loads(path.read_text())==value,"Refusing to overwrite different fixture"
    else:
        save("workload.json",value)
    return value


def describe(option,model,data,stock):
    value = asdict(option)
    future = model.config.base_future_consumers+data.effective_sample_size
    value.update(prefill_ms=batch_ms(option.layout_active_tokens),
        service_ms_per_future_request=batch_ms(option.layout_active_tokens)+option.restore_ms,
        expected_future_consumers=future,install_cost_ms=model.config.state_capture_cost_ms*sum(
            s not in stock.states and s not in stock.pending_states for s in option.states)
            +model.config.factor_install_cost_ms_per_page*sum(f.pages for f in option.factors),
        retire_cost_ms=model.config.retire_cost_ms*len(set(stock.states)-set(option.states)))
    return value


def main():
    logging.disable(logging.CRITICAL)
    fixture = workload()
    jobs = fixture["jobs"]
    config = UnifiedPlannerConfig(global_budget_state_equivalents=2,
        max_local_budget_state_equivalents=2,max_factor_tokens=256,factor_generation="cross")
    data = FamilyPlanInput(UnifiedFamilyStats("dense-fork-100",100,
        dict(Counter((j["endpoint"],j["suffix_tokens"]) for j in jobs))),
        1024,(0,),100,4/104*100/101,True)
    core = UnifiedValuePlanner(config=config,restore_table=RESTORE_CURVE)
    rows,native = core.posterior_demand(data)
    save("inputs.json",dict(config=asdict(config),input=asdict(replace(data,
        family=UnifiedFamilyStats(data.family.family_id,100,{}))),
        posterior=[asdict(row) for row in rows],batch_curve=BATCH_CURVE,restore_curve=RESTORE_CURVE,
        engine_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"main_lib/sglang",text=True).strip()))
    results,table = {},[]
    for inventory in ("empty","source896_ready"):
        stock = UnifiedRuntimeFamily(data.family.family_id)
        if inventory=="source896_ready":
            stock.states[896]=0
        methods=("state_only","merge64","merge128","joint")
        timing={name:[] for name in methods}
        outputs={}
        signatures={}
        for repetition in range(7):
            for name in (methods if repetition%2==0 else tuple(reversed(methods))):
                model=UnifiedValuePlanner(config=replace(config,enable_factors=name!="state_only"),restore_table=RESTORE_CURVE)
                started=time.perf_counter()
                if name=="state_only":
                    options=model.build_family_options(data,stock)
                elif name=="joint":
                    options,_=solve_joint(model,data,stock)
                else:
                    options,_,_=solve_compression(model,data,stock,max_merge_span=int(name[5:]))
                timing[name].append((time.perf_counter()-started)*1000)
                signature=[(o.resource_eighths,o.states,tuple(f.key for f in o.factors),o.score_ms) for o in options]
                if name in signatures:
                    assert signature==signatures[name]
                signatures[name]=signature
                outputs[name]=options
        # At <=16 units any nonempty Factor layout has exactly one State.
        # Enumerating them directly is a complete independent Factor check.
        factor_options=[]
        for source in range(64,1025,64):
            for factor in core.factor_prefix_candidates(rows,source,1024,8,stock):
                factor_options.append(direct_option(core,data,stock,rows,native,(source,),(factor,)))
        for capacity in range(8,17):
            oracle=best(outputs["state_only"]+factor_options,capacity)
            joint=best(outputs["joint"],capacity)
            close(joint.score_ms,oracle.score_ms,(inventory,capacity,"exhaustive"))
        for options in outputs.values():
            for option in options:
                verify_option(core,data,stock,option)
        budgets=[]
        for capacity in (8,12,15,16):
            choices={name:best(options,capacity) for name,options in outputs.items()}
            state=choices["state_only"]
            factor=min((f for f in factor_options if f.resource_eighths<=capacity),
                       key=lambda f:(f.score_ms,f.resource_eighths,f.states),default=None)
            comparison=None
            if factor is not None:
                future=config.base_future_consumers+data.effective_sample_size
                prefill_saving=batch_ms(state.layout_active_tokens)-batch_ms(factor.layout_active_tokens)
                action_saving=state.action_cost_ms-factor.action_cost_ms
                threshold=prefill_saving+action_saving/future
                gap=factor.score_ms-state.score_ms
                close(gap,future*(factor.restore_ms-prefill_saving)-action_saving,"score decomposition")
                comparison=dict(best_factor=describe(factor,core,data,stock),
                    active_tokens_saved=state.layout_active_tokens-factor.layout_active_tokens,
                    prefill_saved_ms_per_request=prefill_saving,
                    added_restore_ms_per_request=factor.restore_ms,
                    action_saved_ms=action_saving,
                    action_saved_ms_amortized=action_saving/future,
                    factor_minus_state_score_ms=gap,
                    break_even_restore_ms=threshold,
                    break_even_restore_scale=threshold/factor.restore_ms if factor.restore_ms else None,
                    factor_wins=gap < -1e-8)
            budgets.append(dict(capacity_units=capacity,state_equivalents=capacity/8,
                choices={name:describe(option,core,data,stock) for name,option in choices.items()},
                factor_vs_state=comparison))
            for name,option in choices.items():
                table.append(dict(inventory=inventory,capacity_units=capacity,method=name,
                    actual_units=option.resource_eighths,states=str(option.states),
                    factors=str([(f.source,f.stop) for f in option.factors]),
                    active_tokens=option.layout_active_tokens,restore_ms=option.restore_ms,
                    action_ms=option.action_cost_ms,score_ms=option.score_ms,
                    solver_median_ms=statistics.median(timing[name])))
        results[inventory]=dict(timings={name:dict(median_ms=statistics.median(v),samples_ms=v)
            for name,v in timing.items()},factor_layouts_exhaustively_checked=len(factor_options),budgets=budgets)
    report=dict(status="completed",scope="CPU mature-demand valuation only",
        uniform_empirical_endpoints=100,empirical_suffix_mean=fixture["contract"]["suffix_mean"],
        posterior_rows=len(rows),posterior_mass_in_empirical_window=sum(r.weight for r in rows if 897<=r.endpoint<=996),
        results=results,
        limitations=["No GPU, serving, installation or real online overlap collection in this experiment.",
            "Observed endpoint histogram is exactly uniform; existing four-pseudocount prior remains, so posterior is not uniform.",
            "Current prefix limit and producer availability are assumed metadata, not guaranteed by a cold request sequence.",
            "Prefill curve below 512 active tokens is extrapolated. Restore is the current model estimate, not a new measurement.",
            "Budget is an upper bound including the existing source; unused units are allowed and not given an artificial reward.",
            "All timings cover local solving for the complete two-State budget menu, not one independent timing per budget row."])
    save("summary.json",report)
    with (OUT/"budget_summary.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps(dict(suffix_mean=report["empirical_suffix_mean"],
        posterior_empirical_mass=report["posterior_mass_in_empirical_window"],
        table=table),indent=2),flush=True)


if __name__=="__main__":
    main()
