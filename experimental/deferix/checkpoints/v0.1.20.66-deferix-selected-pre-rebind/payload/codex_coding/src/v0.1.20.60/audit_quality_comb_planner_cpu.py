"""CPU attribution using recorded overlap evidence, with controlled inventories."""

import argparse
import copy
import cProfile
from dataclasses import replace
import json
import logging
from pathlib import Path
import pstats
import re
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import (
    UnifiedRuntimeFamily, UnifiedValuePlanner,
)

OUT = ROOT / "codex_coding/results/v0.1.20.60/quality_comb_cpu_audit"
RUNS = ROOT / "codex_coding/results/v0.1.20.60/factor_selection_diagnosis"


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n")


def distribution(values):
    ordered = sorted(values)
    return dict(count=len(values), total_ms=sum(values), mean_ms=statistics.mean(values),
                median_ms=statistics.median(values), p99_ms=ordered[round(.99*(len(values)-1))],
                max_ms=max(values)) if values else dict(count=0, total_ms=0)


def read_trace(allocator):
    folder = RUNS / allocator / "runs/rate8/deferix"
    result = json.loads((folder / "result.json").read_text())
    window = result["log_window"]
    text = (folder / "server/server.log").read_bytes()[window["start"]:window["end"]].decode()
    lines = [line for line in text.splitlines() if " TP0]" in line]
    events, requests, allocations = [], [], []
    for line in lines:
        if "planner_cpu_ms=" in line:
            values = dict(re.findall(r"(\w+)=([^ ]+)", line))
            events.append(dict(group=values["group"], reason=values["observation"],
                matched=int(values["matched"]), ms=float(values["planner_cpu_ms"]),
                refresh="online plan generation=" in line))
        found = re.search(r"QC_STRUCT rid=(\S+) x=(\d+) c=(\d+) prompt=(\d+)", line)
        if found:
            requests.append(found.groups())
        found = re.search(r"global allocation .*cpu_ms=([\d.]+)", line)
        if found:
            allocations.append(float(found[1]))
    assert len(events) == len(requests) == len(result["rows"]) == 1024
    by_rid = {row["rid"]: row for row in result["rows"]}
    workload = json.loads((ROOT / "codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json").read_text())
    jobs = {job["original_index"]: job for job in workload["jobs"]}
    for event, (rid, matched, depth, prompt) in zip(events, requests):
        event["rid"] = rid
        event["tokens"] = jobs[by_rid[rid]["original_index"]]["tokens"]
        assert len(event["tokens"]) == int(prompt)
    summary = dict(requests=len(events), refresh=distribution([e["ms"] for e in events if e["refresh"]]),
        deferred=distribution([e["ms"] for e in events if not e["refresh"]]),
        all_requests=distribution([e["ms"] for e in events]), allocation=distribution(allocations))
    summary["quarters"] = [distribution([e["ms"] for e in events[i:i+256]]) for i in range(0,1024,256)]
    return events, summary


def reconstruct(events):
    planner = ConvReplayOnlinePlanner(policy="unified", budget_state_equivalents=18,
        min_join_tokens=256, max_factor_tokens=256, refresh_interval=8, refresh_warmup_requests=8)
    snapshots = []
    # Allocation is deliberately omitted during history reconstruction. Demand
    # and family identities are checked against every recorded observation.
    with patch.object(planner._unified_planner, "build_family_options", return_value=[]):
        for index, event in enumerate(events):
            previous = planner.refresh_count
            planner.observe(event["tokens"], evidence=PrefixMatchEvidence(event["matched"], event["reason"]),
                            native_depth=0, runtimes={})
            assert planner.last_event["family_id"] == event["group"], (index, planner.last_event, event["group"])
            refreshed = previous != planner.refresh_count
            assert refreshed == event["refresh"], index
            if refreshed:
                snapshots.append((index, copy.deepcopy(planner._refresh_inputs[event["group"]])))
    return planner, snapshots


class Meter:
    def __init__(self, model):
        self.model = model
        self.current = {}
        self.patches = []
        for name in ("posterior_demand", "_state_skeletons", "_prepare_factor_geometry", "_factor_frontier"):
            original = getattr(model, name)

            def measured(*args, _name=name, _original=original, **kwargs):
                start = time.perf_counter()
                result = _original(*args, **kwargs)
                elapsed = (time.perf_counter() - start) * 1000
                self.current[_name] = self.current.get(_name, 0) + elapsed
                if _name == "_state_skeletons":
                    self.current["search"] = dict(model.last_state_search)
                elif _name == "_prepare_factor_geometry":
                    rows, skeletons, data, runtime, native, future = args
                    states = [s for values in skeletons.values() for s in values]
                    domains = {(s, ss[i+1] if i+1<len(ss) else None,
                        min(data.current_prefix_limit, ss[i+1] if i+1<len(ss) else data.current_prefix_limit))
                        for ss in states if len(ss)<model.config.max_local_budget_state_equivalents
                        for i,s in enumerate(ss)}
                    page_budget = (model.config.max_local_budget_state_equivalents-1)*8
                    partial = {(f.source,f.stop,f.pages) for f in (*runtime.factors.values(),*runtime.pending_factors.values())}
                    self.current.update(rows=len(rows), domains=len(domains),
                        estimated_cells=(len(states)+len(domains)*(page_budget+len(partial)))*len(rows),
                        geometry_fallback=not any(isinstance(k,tuple) and k[0]=="base" for k in result),
                        geometry_templates=len(model._factor_geometry_cache))
                return result

            p = patch.object(model, name, measured)
            p.start()
            self.patches.append(p)

    def solve(self, data, stock):
        self.current = {}
        start = time.perf_counter()
        result = self.model.build_family_options(data, stock)
        self.current["total_ms"] = (time.perf_counter()-start)*1000
        self.current["family_cache_hit"] = "search" not in self.current
        self.current["options"] = len(result)
        self.current["factor_options"] = sum(bool(o.factors) for o in result)
        return dict(self.current), result

    def close(self):
        for p in reversed(self.patches):
            p.stop()


def signature(options):
    return [(o.states, [(f.source,f.stop,f.pages) for f in o.factors], o.score_ms) for o in options]


def main(args):
    logging.disable(logging.CRITICAL)
    events, online = read_trace("dp")
    _, greedy = read_trace("greedy")
    save("online_timings.json", dict(dp=online, greedy=greedy))
    print(json.dumps(dict(online_dp=online, online_greedy=greedy)), flush=True)
    planner, snapshots = reconstruct(events)
    save("reconstruction.json", dict(verified_observations=len(events), families=len(planner.families),
        refreshes=len(snapshots), snapshot_sizes=[dict(index=i,group=d.family.family_id,
            arrivals=d.family.arrivals,prefix=d.current_prefix_limit,bins=len(d.demand_snapshot.joint_counts))
            for i,d in snapshots]))
    print(f"Verified {len(events)} observations, {len(snapshots)} refresh snapshots, {len(planner.families)} groups", flush=True)
    records = []
    config = planner._unified_planner.config
    for enabled in (True,False):
        model = UnifiedValuePlanner(restore_table=planner._unified_planner.restore_table,
            config=replace(config,enable_factors=enabled))
        meter = Meter(model)
        for index,data in snapshots:
            row,_ = meter.solve(data,UnifiedRuntimeFamily(data.family.family_id))
            row.update(index=index,group=data.family.family_id,arrivals=data.family.arrivals,
                prefix=data.current_prefix_limit,factors_enabled=enabled)
            records.append(row)
        meter.close()
        subset = [r for r in records if r["factors_enabled"]==enabled]
        print(json.dumps(dict(factors_enabled=enabled,timing=distribution([r["total_ms"] for r in subset]),
            fallback=sum(r.get("geometry_fallback",False) for r in subset))), flush=True)
        save("stage_measurements.json",records)
    worst = sorted([r for r in records if r["factors_enabled"]],key=lambda r:-r["total_ms"])[:3]
    profiles, controls = [], []
    by_index = dict(snapshots)
    for row in worst:
        data = by_index[row["index"]]
        model = UnifiedValuePlanner(restore_table=planner._unified_planner.restore_table,config=config)
        stock = UnifiedRuntimeFamily(data.family.family_id)
        profiler = cProfile.Profile()
        options = profiler.runcall(model.build_family_options,data,stock)
        stats = pstats.Stats(profiler)
        profiles.append(dict(index=row["index"],functions=sorted([
            dict(file=file,line=line,function=name,calls=v[1],self_ms=v[2]*1000,cumulative_ms=v[3]*1000)
            for (file,line,name),v in stats.stats.items() if "convreplay" in file
        ],key=lambda r:-r["self_ms"])[:20]))
        meter = Meter(model)
        hit, repeated = meter.solve(data,stock)
        assert signature(options)==signature(repeated)
        # Change only forecast horizon: identical endpoint geometry but a fresh
        # valuation is mandatory, so this cannot use the complete-result cache.
        changed = replace(data,effective_sample_size=data.effective_sample_size+1)
        weight_only,_ = meter.solve(changed,stock)
        meter.close()
        controls.append(dict(index=row["index"],same_input=hit,changed_horizon=weight_only))
    save("profiles.json",profiles)
    save("cache_controls.json",controls)
    summary = dict(online_dp=online,online_greedy=greedy,
        reconstruction=dict(observations=len(events),refreshes=len(snapshots),families=len(planner.families)),
        comparisons={},worst=worst,controls=controls,
        limitations=["CPU-only replay; no serving or engine changes.",
            "Local solves use recorded demand with identical empty inventories; not exact online installation/lifecycle replay.",
            "Only current-group refresh inputs are timed, not all inventory-invalidated group solves in each online refresh.",
            "Instrumented wall times include Python hook overhead; cProfile totals are separate and not latency measurements."])
    for enabled in (True,False):
        rows = [r for r in records if r["factors_enabled"]==enabled]
        summary["comparisons"][str(enabled)] = dict(timing=distribution([r["total_ms"] for r in rows]),
            amortized_ms_per_observed_request=sum(r["total_ms"] for r in rows)/len(events),
            phase_totals_ms={k:sum(r.get(k,0) for r in rows) for k in
                ("posterior_demand","_state_skeletons","_prepare_factor_geometry","_factor_frontier")},
            geometry_fallbacks=sum(r.get("geometry_fallback",False) for r in rows),
            skeleton_counts=sorted(set(r.get("search",{}).get("skeletons",0) for r in rows)))
    save("summary.json",summary)
    print(json.dumps(summary["comparisons"],indent=2),flush=True)


if __name__ == "__main__":
    main(argparse.ArgumentParser().parse_args())
