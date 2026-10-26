"""A/B skeleton interval menus with measured B=1 bucket/restore costs.

The mature eight-group fixture is deliberately unchanged. This prototype
preserves A checkpoints logically and compares compression plus refill jointly.
"""

from collections import defaultdict
from dataclasses import asdict
import ast
import hashlib
import json
from math import ceil
from pathlib import Path
import re
import statistics
import time

import numpy as np

import audit_quality_comb_planner_cpu as audit
from sglang.srt.mem_cache.convreplay_global_allocator import allocate_options_exact
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption, FactorCandidate

ROOT = audit.ROOT
OUT = ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving"
FIXTURE = ROOT / "codex_coding/results/v0.1.20.60/dense_fork_global16/workload.json"
CALIBRATION = ROOT / "codex_coding/results/v0.1.20.60/factor_bucket_breakeven_20260926_interleaved/calibration.json"
HISTORY = ROOT / "codex_coding/results/v0.1.20.60/factor_settlement_optimization/serving"


class Costs:
    def __init__(self):
        points = json.loads(CALIBRATION.read_text())["points"]
        buckets = defaultdict(list)
        for p in points:
            if p["batch"] == 1:
                buckets[p["bucket"]].append(p["median_ms"])
        self.raw_buckets = {b: statistics.median(xs) for b, xs in sorted(buckets.items())}
        self.buckets = {}
        floor = 0.0
        for b, value in self.raw_buckets.items():
            floor = max(floor, value)
            self.buckets[b] = floor
        text = (HISTORY / "server/server.log").read_text(errors="replace")
        times = defaultdict(list)
        for raw, restore in re.findall(r"TP0\] DENSE_GPU rids=(\[.*?\]) total_ms=[\d.]+ restore_ms=([\d.]+)", text):
            for rid in ast.literal_eval(raw):
                times[rid].append(float(restore))
        state, factor = [], defaultdict(list)
        for phase in (0, 2, 3, 5):
            for row in json.loads((HISTORY / f"phase{phase}_profiles.json").read_text()):
                sample = statistics.median(times[row["rid"]])
                if phase in (0, 5):
                    state.append(sample)
                else:
                    factor[row["endpoint"] - 896].append(sample)
        self.state_restore = statistics.median(state)
        self.restore_curve = {d: max(0.0, statistics.median(xs) - self.state_restore)
                              for d, xs in sorted(factor.items())}
        self.restore_keys = sorted(self.restore_curve)
        self.prefill_table = np.asarray([self.prefill(raw) for raw in range(max(self.buckets)+1)])
        self.restore_table = np.asarray([0.0] + [self.restore(distance) for distance in range(1,2049)])

    def prefill(self, raw):
        return next(value for bucket, value in self.buckets.items() if max(1, raw) <= bucket)

    def restore(self, distance):
        keys = self.restore_keys
        if distance <= keys[0]:
            return self.restore_curve[keys[0]]
        if distance >= keys[-1]:
            return self.restore_curve[keys[-1]]
        for a, b in zip(keys, keys[1:]):
            if a <= distance <= b:
                return self.restore_curve[a] + (distance-a)/(b-a)*(self.restore_curve[b]-self.restore_curve[a])


def resume(states, factors, endpoint):
    target = max((s for s in states if s <= endpoint), default=0)
    distance = 0
    for f in factors:
        end = min(endpoint, f.stop)
        if f.source <= endpoint and end > target:
            target, distance = end, end - f.source
    return target, distance


def evaluate(jobs, states, factors, costs):
    endpoints = np.asarray([r["endpoint"] for r in jobs])
    totals = np.asarray([len(r["tokens"]) for r in jobs])
    targets = np.zeros(len(jobs), dtype=np.int64)
    distances = np.zeros_like(targets)
    for source in states:
        targets = np.maximum(targets, np.where(endpoints >= source, source, 0))
    for factor in factors:
        end = np.minimum(endpoints, factor.stop)
        mask = (endpoints >= factor.source) & (end > targets)
        targets = np.where(mask, end, targets)
        distances = np.where(mask, end-factor.source, distances)
    raw = totals-targets
    extra = costs.restore_table[distances]
    active, restore = float(raw.sum()), float(extra.sum())
    service = float((costs.prefill_table[raw]+extra).sum())
    n = len(jobs)
    action = 2.0 * len(states) + .15 * sum(f.pages for f in factors)
    return LayoutOption(tuple(states), tuple(factors),
                        len(states) + sum(f.pages for f in factors)/8,
                        service + action, statistics.mean(len(r["tokens"]) for r in jobs),
                        active/n, restore/n, action, 0.0)


def local_menu(jobs, sites, costs, mandatory=(), factors=True, cap=32):
    """Interval DP over useful ideal sites, preserving A checkpoints.

    Within this mature snapshot there is no resident inventory. Action costs
    are additive and each request belongs to one retained-State interval.
    """
    n = len(jobs)
    endpoints = np.asarray([r["endpoint"] for r in jobs])
    totals = np.asarray([len(r["tokens"]) for r in jobs])
    tables = [dict() for _ in sites]
    attempts = 0
    terminal = {}
    for i, source in enumerate(sites):
        if any(s < source for s in mandatory):
            continue
        before = float(costs.prefill_table[totals[endpoints < source]].sum())
        tables[i][8] = (before + 2.0, (source,), (), float(totals[endpoints < source].sum()), 0.0)
    for i, source in enumerate(sites):
        for j in range(i+1, len(sites)+1):
            end = sites[j] if j < len(sites) else ceil(max(r["endpoint"] for r in jobs)/16)*16
            domain = [r for r in jobs if r["endpoint"] >= source and (j == len(sites) or r["endpoint"] < end)]
            mask = (endpoints >= source) & ((endpoints < end) if j < len(sites) else True)
            domain_endpoints, domain_totals = endpoints[mask], totals[mask]
            required = max((s for s in mandatory if source < s and (j == len(sites) or s < end)), default=source)
            max_pages = min((end-source)//16, cap-8) if factors else 0
            for pages in range(max_pages+1):
                stop = source + 16*pages
                if stop < required:
                    continue
                f = FactorCandidate(source, stop, pages, tuple(sorted({r["endpoint"] for r in domain if r["endpoint"] <= stop}))) if pages else None
                targets = np.minimum(domain_endpoints, stop)
                raw = domain_totals-targets
                restore = costs.restore_table[targets-source]
                edge = .15*pages + float((costs.prefill_table[raw]+restore).sum())
                edge_active, edge_restore = float(raw.sum()), float(restore.sum())
                is_end = j == len(sites)
                for used, (score, states, spans, active_sum, restore_sum) in tables[i].items():
                    total = used + pages + (0 if is_end else 8)
                    if total > cap:
                        continue
                    attempts += 1
                    value = (score+edge+(0 if is_end else 2.0), states+(() if is_end else (end,)),
                             spans+((f,) if f else ()), active_sum+edge_active, restore_sum+edge_restore)
                    destination = terminal if is_end else tables[j]
                    if total not in destination or value[0] < destination[total][0]-1e-10:
                        destination[total] = value
    result = []
    if not mandatory:
        result.append(evaluate(jobs, (), (), costs))
    for used, (score, states, spans, active_sum, restore_sum) in sorted(terminal.items()):
        action = 2.0*len(states)+.15*sum(f.pages for f in spans)
        option = LayoutOption(states,spans,used/8,score,float(totals.mean()),
                              active_sum/n,restore_sum/n,action,0.0)
        assert used == option.resource_eighths
        assert all(s in states or any(f.source <= s <= f.stop for f in spans) for s in mandatory)
        result.append(option)
    return result, dict(sites=len(sites), intervals=len(sites)*(len(sites)+1)//2,
                        transitions=attempts, options=len(result), rows=n)


def packed(allocation):
    return {g: asdict(o) | {"units": o.resource_eighths} for g, o in allocation.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(FIXTURE.read_text())
    jobs = {f"dense-{i}": [r for r in fixture["jobs"] if r["family"] == i] for i in range(8)}
    costs = Costs()
    # Earlier legal sites have identical demand domains and are dominated by
    # their deepest representative under a nondecreasing measured cost curve.
    sites = {g: tuple(sorted({r["endpoint"]//64*64 for r in rows})) for g, rows in jobs.items()}
    report = dict(status="running", costs=dict(raw_buckets=costs.raw_buckets, monotonic_buckets=costs.buckets,
                  restore_increment=costs.restore_curve, state_restore_reference_ms=costs.state_restore,
                  calibration=str(CALIBRATION), restore_source=str(HISTORY),
                  install_cost_assumptions=dict(state_ms=2.0, factor_page_ms=.15),
                  amortization_requests=100), sites=sites, budgets={},
                  fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                  limits=["Mature eight-group snapshot, not cold online demand discovery.",
                          "Measured bucket medians with cumulative maximum to suppress nonmonotone timing noise.",
                          "Factor restore cost is the measured increment over physical restore, not old 2.91ms overhead.",
                          "B=1 has no inter-request shared-prefix fusion; existing production paged restore is used.",
                          "A checkpoints are preserved physically or logically; global DP reallocates released page units.",
                          "Useful ideal sites on this fixture are only896 and960; timing does not establish arbitrary-distribution scalability."])
    for budget in (16, 10):
        timings = []
        for repetition in range(7):
            start = time.perf_counter()
            state_menus = {g: local_menu(rows, sites[g], costs, factors=False)[0] for g, rows in jobs.items()}
            a = allocate_options_exact(state_menus, global_budget_state_equivalents=budget)
            b = {g: min(options, key=lambda o: o.score_ms) for g, options in state_menus.items()}
            seed_end = time.perf_counter()
            menus, diagnostics = {}, {}
            for g, rows in jobs.items():
                candidates = tuple(sorted(set(a[g].states) | set(b[g].states)))
                menus[g], diagnostics[g] = local_menu(rows, candidates, costs, mandatory=a[g].states)
                assert any(o.states == a[g].states and not o.factors for o in menus[g])
            menu_end = time.perf_counter()
            selected = allocate_options_exact(menus, global_budget_state_equivalents=budget)
            end = time.perf_counter()
            assert sum(o.resource_eighths for o in selected.values()) <= 8*budget
            assert sum(o.score_ms for o in selected.values()) <= sum(o.score_ms for o in a.values())+1e-8
            timings.append(dict(seed_ms=(seed_end-start)*1000, menus_ms=(menu_end-seed_end)*1000,
                                global_ms=(end-menu_end)*1000, total_ms=(end-start)*1000))
        report["budgets"][str(budget)] = dict(A=packed(a), B=packed(b), selected=packed(selected),
                    diagnostics=diagnostics, timing_samples=timings,
                    timing_median_ms={key: statistics.median(r[key] for r in timings) for key in timings[0]})
        print(json.dumps(dict(budget=budget, timing=report["budgets"][str(budget)]["timing_median_ms"],
                              selected={g: dict(states=o.states, factors=[(f.source,f.stop) for f in o.factors],units=o.resource_eighths) for g,o in selected.items()})), flush=True)
    report["status"] = "completed"
    initial_path = OUT/"planning.json"
    if initial_path.exists():
        initial = json.loads(initial_path.read_text())
        for budget in ("16","10"):
            for kind in ("A","B","selected"):
                for group, row in report["budgets"][budget][kind].items():
                    old = initial["budgets"][budget][kind][group]
                    assert tuple(row["states"]) == tuple(old["states"])
                    assert [(f["source"],f["stop"]) for f in row["factors"]] == [(f["source"],f["stop"]) for f in old["factors"]]
                    assert abs(row["score_ms"]-old["score_ms"]) < 1e-7
        report["matches_scalar_initial_plans"] = True
        path = OUT/"planning_fast.json"
    else:
        path = initial_path
    path.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
