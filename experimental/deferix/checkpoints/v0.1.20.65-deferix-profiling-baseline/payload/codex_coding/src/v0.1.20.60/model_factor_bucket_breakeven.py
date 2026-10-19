"""Fixed-cost Factor break-even with measured piecewise prefill costs."""

import ast
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import re

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
CAL=Path(os.environ.get("BUCKET_COST_OUTPUT",str(ROOT/"codex_coding/results/v0.1.20.60/prefill_bucket_cost_20260926")))
OUT=Path(os.environ.get("BUCKET_MODEL_OUTPUT",str(ROOT/"codex_coding/results/v0.1.20.60/factor_bucket_breakeven_20260926")))
BUCKETS=np.array([16,32,64,128,256,512,1024,2048,4096])


def save(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(data,indent=2)+"\n")


def calibration():
    assert json.loads((CAL/"status.json").read_text())["status"]=="completed"
    log=(CAL/"server/server.log").read_text(errors="replace")
    events={}
    pattern=r"TP(\d+)\] DENSE_GPU rids=(\[.*?\]) total_ms=([\d.]+) restore_ms=([\d.]+) remainder_ms=([\d.]+) cpu_ms=([\d.]+) batch=(\d+) raw=(\d+) graph=(True|False) bucket=(\d+)"
    for rank,raw_ids,total,restore,remainder,cpu,batch,raw,graph,bucket in re.findall(pattern,log):
        ids=tuple(ast.literal_eval(raw_ids))
        events.setdefault(ids,{})[int(rank)]=dict(total=float(total),restore=float(restore),
            remainder=float(remainder),batch=int(batch),raw=int(raw),graph=graph=="True",bucket=int(bucket))
    records=[json.loads(line) for line in (CAL/"requests.jsonl").read_text().splitlines()]
    points={}
    rejected=[]
    for record in records:
        if record["repeat"]<0:
            continue
        ranks=events.get(tuple(record["rids"]),{})
        if set(ranks)!={0,1,2,3}:
            rejected.append(dict(case=record["case"],repeat=record["repeat"],reason="split_or_missing_batch"))
            continue
        for row in ranks.values():
            assert row["batch"]==record["batch"] and row["raw"]==record["raw"]
            assert row["graph"] and row["bucket"]==record["bucket"],(record,row)
        value=max(ranks.values(),key=lambda row:row["total"])["remainder"]
        points.setdefault((record["batch"],record["raw"],record["bucket"]),[]).append(value)
    table=[]
    for (batch,raw,bucket),values in sorted(points.items()):
        assert len(values)>=3,(batch,raw,values)
        table.append(dict(batch=batch,raw=raw,bucket=bucket,samples_ms=values,
            median_ms=float(np.median(values)),p25_ms=float(np.quantile(values,.25)),
            p75_ms=float(np.quantile(values,.75))))
    assert len(table)==108,len(table)
    save("calibration.json",dict(points=table,rejected=rejected,
        notes=["Each sample verifies actual batch size, raw token count and replay bucket on all four TP ranks.",
            "Cost is the longest-forward rank's GPU-event interval minus State restore, including launch gaps.",
            "Balanced request lengths and 896-token history; arbitrary raggedness and longer histories remain approximations."]))
    return table


class Curve:
    def __init__(self,table,batch):
        self.points=[p for p in table if p["batch"]==batch]

    def cost(self,raw,field="median_ms"):
        raw=np.asarray(raw)
        assert raw.min()>=self.points[0]["raw"] and raw.max()<=4096
        buckets=BUCKETS[np.searchsorted(BUCKETS,raw)]
        result=np.empty(raw.shape,dtype=float)
        for bucket in np.unique(buckets):
            p=[p for p in self.points if p["bucket"]==int(bucket)]
            mask=buckets==bucket
            result[mask]=np.interp(raw[mask],[r["raw"] for r in p],[r[field] for r in p])
        return result


def intervals(lengths):
    spans=[]
    for length in sorted(lengths):
        if spans and length==spans[-1][1]+16:
            spans[-1][1]=length
        else:
            spans.append([length,length])
    return spans


def main():
    table=calibration()
    rng=np.random.default_rng(602580)
    samples=4096
    detail=[]
    for width in (64,100,128,256):
        for batch in (1,2,4,8):
            curve=Curve(table,batch)
            for suffix in (16,64):
                dense_t=rng.integers(1,width+1,size=(samples,batch))
                for sharing in ("same_endpoint","dense_one_group","dense_distinct_groups"):
                    exact=sharing=="same_endpoint" or batch==1
                    t=np.repeat(np.arange(1,width+1)[:,None],batch,axis=1) if exact else dense_t
                    group_count=batch if sharing=="dense_distinct_groups" else 1
                    baselines={}
                    # Choose the State placement by measured expected batch cost,
                    # keeping the same compulsory source for both representations.
                    for state_count in (1,2,3):
                        candidates=[]
                        for count in range(min(state_count-1,width//64)+1):
                            for extra in combinations(range(64,width+1,64),count):
                                recovered=np.zeros_like(t)
                                for s in extra:
                                    recovered=np.where(t>=s,s,recovered)
                                active=(suffix+t-recovered).sum(axis=1)
                                costs=curve.cost(active)
                                candidates.append((float(costs.mean()),extra,active,costs))
                        baselines[state_count]=min(candidates,key=lambda row:(row[0],len(row[1]),row[1]))
                    for length in range(16,257,16):
                        recovered=np.minimum(t,length)
                        active=(suffix+t-recovered).sum(axis=1)
                        factor_cost=curve.cost(active)
                        if sharing=="dense_distinct_groups":
                            restores=np.full(len(t),batch)
                        else:
                            targets=np.sort(recovered,axis=1)
                            restores=1+(targets[:,1:]!=targets[:,:-1]).sum(axis=1)
                        for baseline in ("source_only","two_states","matched_memory"):
                            count=1 if baseline=="source_only" else 2 if baseline=="two_states" else 1+length//128
                            _,extra,raw_state,state_cost=baselines[count]
                            gross=state_cost-factor_cost
                            conservative=curve.cost(raw_state,"p25_ms")-curve.cost(active,"p75_ms")
                            buckets_state=BUCKETS[np.searchsorted(BUCKETS,raw_state)]
                            buckets_factor=BUCKETS[np.searchsorted(BUCKETS,active)]
                            for restore_fixed in (2.91,.67):
                                for reuse_batches in (1,100):
                                    install=1.0*group_count/reuse_batches
                                    gains=gross-restores*restore_fixed-install
                                    conservative_gain=float((conservative-restores*restore_fixed-install).mean())
                                    detail.append(dict(width=width,batch=batch,suffix=suffix,sharing=sharing,
                                        baseline=baseline,length=length,state_positions=[0,*extra],
                                        factor_state_equivalents=1+length/128,
                                        feasible_with_two_state_budget=length<=128,
                                        within_covered_window=length<=16*((width+15)//16),
                                        restore_fixed_ms=restore_fixed,install_fixed_ms=1.0,reuse_batches=reuse_batches,
                                        mean_restore_calls=float(restores.mean()),mean_tokens_saved=float((raw_state-active).mean()),
                                        lower_bucket_fraction=float((buckets_factor<buckets_state).mean()),
                                        gross_forward_saved_ms=float(gross.mean()),net_saved_ms=float(gains.mean()),
                                        expectation="exact_uniform" if exact else "monte_carlo",
                                        net_saved_ms_mc_se=0.0 if exact else float(gains.std(ddof=1)/np.sqrt(samples)),
                                        interquartile_conservative_net_ms=conservative_gain,
                                        gain_positive=bool(gains.mean()>0)))
    save("sweep.json",detail)
    rows=[]
    for width in (64,100,128,256):
        for batch in (1,2,4,8):
            for suffix in (16,64):
                for sharing in ("same_endpoint","dense_one_group","dense_distinct_groups"):
                    for baseline in ("source_only","two_states","matched_memory"):
                        for r in (2.91,.67):
                            selected=[x for x in detail if x["width"]==width and x["batch"]==batch and x["suffix"]==suffix
                                and x["sharing"]==sharing and x["baseline"]==baseline and x["restore_fixed_ms"]==r
                                and x["reuse_batches"]==100 and x["within_covered_window"]]
                            if baseline=="two_states":
                                selected=[x for x in selected if x["feasible_with_two_state_budget"]]
                            winner=max(selected,key=lambda x:x["net_saved_ms"])
                            groups=batch if sharing=="dense_distinct_groups" else 1
                            threshold=lambda x:(x["gross_forward_saved_ms"]-groups/100)/x["mean_restore_calls"]
                            threshold_winner=max(selected,key=threshold)
                            rows.append(dict(width=width,batch=batch,suffix=suffix,sharing=sharing,baseline=baseline,
                                restore_fixed_ms=r,positive_length_intervals=intervals([x["length"] for x in selected if x["gain_positive"]]),
                                conservative_positive_intervals=intervals([x["length"] for x in selected if x["interquartile_conservative_net_ms"]>0]),
                                best_length=winner["length"],best_net_saved_ms=winner["net_saved_ms"],
                                best_restore_threshold_length=threshold_winner["length"],
                                max_supported_restore_ms=threshold(threshold_winner),
                                mean_restore_calls=winner["mean_restore_calls"],bucket_drop_fraction=winner["lower_bucket_fraction"]))
    save("intervals.json",rows)
    with (OUT/"intervals.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    primary=[r for r in rows if r["width"]==100 and r["restore_fixed_ms"]==2.91 and r["baseline"]=="two_states"]
    example_curve=Curve(table,8)
    boundary_example=dict(batch=8,shared_endpoint=True,suffix=64,saved_tokens_each=1,
        factor_length=16,raw_before=520,raw_after=512,
        forward_saved_ms=float(example_curve.cost(np.array([520]))[0]-example_curve.cost(np.array([512]))[0]))
    boundary_example["net_saved_ms"]=boundary_example["forward_saved_ms"]-2.91-.01
    report=dict(status="completed",calibration_source=str(CAL),calibration_points=len(table),monte_carlo_batches=samples,sweep_rows=len(detail),
        boundary_example=boundary_example,
        current_cost_primary=primary,
        constants=dict(restore_ms=2.91,restore_source="Previous measured incremental restore interval, held constant per distinct group/target",
            install_ms=1.0,install_source="Explicit assumed net installation cost per chain, not a measured fit",
            reuse_batches=100,optimistic_restore_ms=.67),
        formula="E[C_B(sum active_state)-C_B(sum active_factor)-R*distinct(group,min(endpoint,L))]-I*groups/H",
        memory="1 State + ceil(L/16)/8 State equivalents; with 8 source States and total16, sum pages <=64, mean L<=128",
        limits=["This is a measured-prefill, assumed-fixed-Factor-cost model, not a serving speedup measurement.",
            "Piecewise interpolation stays within each actual graph bucket; it does not smooth over bucket jumps.",
            "Input concurrency is modeled as requests actually co-batched, not nominal arrival rate.",
            "Per-endpoint restore costs are assumed additive; shared restoration requires the same group and exact recovery target.",
            "Balanced calibration lengths approximate variable-length dense batches; longer cached contexts are not calibrated here.",
            "Interquartile bands are sensitivity bounds, not confidence intervals. Monte Carlo SE excludes timing/model uncertainty.",
            "Positive ranges are evaluated on 16-token pages. source_only is a marginal-gain reference, not a memory-matched competitor.",
            "Two-State ranges exclude L>128. matched_memory lets the State competitor use additional checkpoints as Factor memory grows.",
            "Finite support gives no coverage benefit past ceil(width/16)*16 under fixed costs; storage still grows."])
    save("summary.json",report)
    print(json.dumps(primary,indent=2),flush=True)


if __name__=="__main__":
    main()
