"""Fixed-demand State DP under full recompute versus continuous Factor costs.

This is an offline counterfactual, not an online observer or TTFT benchmark.
Only experimental scripts/results are written; the serving planner is unchanged.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
from sglang.srt.mem_cache.convreplay_ab_planner import ABIntervalPlanner
from sglang.srt.mem_cache.convreplay_global_allocator import allocate_options_exact
from sglang.srt.mem_cache.convreplay_unified_value import (
    LayoutOption, UnifiedPlannerConfig, UnifiedRuntimeFamily, UnifiedValuePlanner,
)

FIXTURE = ROOT / "codex_coding/results/v0.1.20.60/dense_fork_global16/workload.json"
COSTS = ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"
OUT = ROOT / "codex_coding/results/v0.1.20.61/factor_state_valuation"


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def load_jobs():
    jobs = json.loads(FIXTURE.read_text())["jobs"]
    random.Random(602564).shuffle(jobs)
    # These are fixture endpoints, not a reconstruction of live tree observations.
    return jobs


def make_device():
    import torch
    from token_restore_probe import TokenRestoreLibrary
    from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayTensorSpec
    from sglang.srt.model_executor.convreplay_transfer_graph import ConvReplayTransferGraph

    torch.set_num_threads(1)
    torch.manual_seed(61901)
    spec = ReplaySSMConvReplayTensorSpec(30, 2048, 8, beta_dtype=torch.float32)
    device, cap = torch.device("cuda:0"), 32768
    pool = SimpleNamespace(
        spec=spec, device=device,
        conv_inputs=torch.randn(30, 2048, cap, device=device, dtype=torch.bfloat16) * .1,
        factor_g=torch.full((30, 8, cap), -.01, device=device),
        factor_beta=torch.full((30, 8, cap), .1, device=device),
    )
    weights = torch.randn(30, 2048, 4, device=device, dtype=torch.bfloat16) * .1
    bias = torch.randn(30, 2048, device=device, dtype=torch.bfloat16) * .01
    library = TokenRestoreLibrary(pool, weights, bias)
    library.warm()
    states = torch.randn(30, 16, 8, 128, 128, device=device) * .1
    windows = torch.randn(30, 16, 2048, 3, device=device, dtype=torch.bfloat16) * .1
    active = torch.zeros(30, 8, 8, 128, 128, device=device)
    conv = torch.zeros(30, 8, 2048, 3, device=device, dtype=torch.bfloat16)
    transfer = ConvReplayTransferGraph(active, conv)
    zero_t, zero_c = torch.zeros_like(states[:, 0]), torch.zeros_like(windows[:, 0])
    slots = [(i // 256) * 4096 + i % 256 for i in range(1024)]

    def operation(length, origin=False, source_position=0, family=0):
        temporal = zero_t if origin else states[:, family % 16]
        window = zero_c if origin else windows[:, family % 16]
        if length:
            temporal, window = library.restore(
                temporal, window, slots[source_position:source_position + length]
            )
        transfer.copy(temporal, window, active, conv, [0])

    return operation, dict(
        gpu=torch.cuda.get_device_name(), layers=30, heads_per_rank=8,
        head_dim=128, conv_dim=2048, arena_tokens=cap,
        graph_templates=len(library.graphs), state_pool_slots=16,
        factor_payload_bytes=sum(t.numel() * t.element_size() for t in
                                 (pool.conv_inputs, pool.factor_g, pool.factor_beta)),
    )


def time_one(fn):
    import torch
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    cpu, wall = time.thread_time(), time.perf_counter()
    fn()
    host_ms = (time.perf_counter() - wall) * 1000
    cpu_ms = (time.thread_time() - cpu) * 1000
    end.record()
    end.synchronize()
    return dict(cuda_event_span_ms=begin.elapsed_time(end), host_ms=host_ms, cpu_ms=cpu_ms)


def calibrate(args):
    from measure_full_factor_restore import segments
    jobs = load_jobs()
    endpoints = sorted({r["endpoint"] for r in jobs})
    sites = sorted({e // 64 * 64 for e in endpoints})
    lengths = sorted({0, 1, 16, 32, 63, 64, 65, 100, 128, 255, 256, 257, 512}
                     | {e - s for e in endpoints for s in sites if s <= e})
    cases = [(False, length) for length in lengths] + [(True, e) for e in endpoints]
    operation, shape = make_device()
    samples = {f"{int(origin)}:{length}": [] for origin, length in cases}
    for origin, length in cases:
        operation(length, origin)
    for turn in range(args.rounds):
        order = list(cases)
        random.Random(61902 + turn).shuffle(order)
        for origin, length in order:
            rows = [time_one(lambda: operation(length, origin)) for _ in range(args.repeats)]
            samples[f"{int(origin)}:{length}"].append({
                k: statistics.median(r[k] for r in rows) for k in rows[0]
            })
        save("calibration_partial.json", dict(shape=shape, samples=samples))
        print("calibration round", turn + 1, "cases", len(cases), flush=True)
    curves = {key: {k: statistics.median(row[k] for row in rows) for k in rows[0]}
              for key, rows in samples.items()}
    baseline = curves["0:0"]["cuda_event_span_ms"]
    for key, row in curves.items():
        row["increment_ms"] = max(0., row["cuda_event_span_ms"] - baseline)
        row["segments"] = segments(int(key.split(":")[1]))
    save("calibration.json", dict(
        shape=shape, rounds=args.rounds, repeats=args.repeats, curves=curves, samples=samples,
        limits=["Single A100 at TP4 per-rank geometry; synthetic Factor values and weights.",
                "CUDA-event spans include host submission gaps, not pure kernel time.",
                "Includes actual direct restore and final State transfer; excludes tree/leases/publication and TP synchronization.",
                "No interpolation, no monotonic smoothing; real canonical segment boundaries are retained.",
                "Zero-origin uses contiguous zeros; resident source uses the real strided State layout."],
    ))


class Objective:
    def __init__(self, calibration, mode, install):
        self.mode, self.install = mode, install
        costs = json.loads(COSTS.read_text())["costs"]
        self.buckets = sorted((int(k), v) for k, v in costs["monotonic_buckets"].items())
        self.curves = calibration["curves"]

    def prefill(self, raw):
        return next(v for k, v in self.buckets if max(1, raw) <= k)

    def recovery(self, endpoint, source):
        return self.curves[f"{int(source == 0)}:{endpoint - source}"]["increment_ms"]

    def request(self, row, source):
        if self.mode == "recompute":
            return self.prefill(len(row["tokens"]) - source)
        return self.prefill(len(row["tokens"]) - row["endpoint"]) + self.recovery(row["endpoint"], source)

    def score(self, rows, states, horizon=True):
        service = sum(self.request(r, max((s for s in states if s <= r["endpoint"]), default=0)) for r in rows)
        return service * ((len(rows) + 1.25) / len(rows) if horizon else 1) + self.install * len(states)


def interval_menu(rows, sites, objective):
    """Same State interval shortest-path DP, with only the edge cost replaced."""
    horizon = (len(rows) + 1.25) / len(rows)
    positions = (0, *sites)
    tables = [{0: (0., ())}] + [{} for _ in sites]
    terminal = {}
    for i, source in enumerate(positions):
        for j in range(i + 1, len(positions) + 1):
            final = j == len(positions)
            stop = float("inf") if final else positions[j]
            edge_rows = [r for r in rows if source <= r["endpoint"] < stop]
            edge = horizon * sum(objective.request(r, source) for r in edge_rows)
            if not final:
                edge += objective.install
            target = terminal if final else tables[j]
            for used, (score, states) in tables[i].items():
                count = used + (not final)
                if count > 4:
                    continue
                candidate = (score + edge, states if final else states + (stop,))
                if count not in target or candidate < target[count]:
                    target[count] = candidate
    options = []
    for used, (score, states) in sorted(terminal.items()):
        assert abs(score - objective.score(rows, states)) < 1e-7
        options.append(LayoutOption(states, (), used, score, 0, 0, 0,
                                    objective.install * used, 0))
    return options


def validate_menu(rows, sites, objective, menu):
    oracle = {}
    for count in range(min(4, len(sites)) + 1):
        oracle[count] = min((objective.score(rows, states), states)
                            for states in combinations(sites, count))
    for option in menu:
        assert abs(option.score_ms - oracle[len(option.states)][0]) < 1e-7
    if objective.mode == "recompute":
        core = UnifiedValuePlanner(restore_table=((1, 0.),), config=UnifiedPlannerConfig(
            enable_factors=False, state_capture_cost_ms=objective.install))
        production = ABIntervalPlanner(core, str(COSTS))
        counts = Counter((r["endpoint"], len(r["tokens"]) - r["endpoint"]) for r in rows)
        weighted = tuple((e, s, n / len(rows)) for (e, s), n in sorted(counts.items()))
        data = SimpleNamespace(current_prefix_limit=max(r["endpoint"] for r in rows),
                               effective_sample_size=len(rows), capture_row_available=True)
        reference = production.menu(weighted, 0, data, UnifiedRuntimeFamily("audit"),
                                    tuple(sites), cap=32)
        offset = objective.score(rows, ())
        by_count = {len(o.states): o for o in reference}
        for option in menu:
            assert abs(option.score_ms - offset - by_count[len(option.states)].score_ms) < 1e-7


def evaluate(jobs, layout, objective):
    values, replay, raw = [], [], []
    for row in jobs:
        source = max((s for s in layout[row["group"]] if s <= row["endpoint"]), default=0)
        values.append(objective.request(row, source))
        replay.append(objective.recovery(row["endpoint"], source))
        raw.append(len(row["tokens"]) - source)
    return dict(modeled_service_ms=statistics.mean(values),
                recovery_increment_ms=statistics.mean(replay),
                state_only_active_tokens=statistics.mean(raw),
                full_factor_active_tokens=statistics.mean(len(r["tokens"]) - r["endpoint"] for r in jobs))


def solve():
    jobs = load_jobs()
    calibration = json.loads((OUT / "calibration.json").read_text())
    copy_only = calibration["curves"]["0:0"]["cuda_event_span_ms"]
    report = dict(status="running", cases=[], checks=[], histograms={}, marginal_values={},
        input_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    (Path(__file__), COSTS, OUT / "calibration.json",
                     Path(__file__).with_name("token_restore_probe.py"))},
        commands=[
            "CUDA_VISIBLE_DEVICES=4 PYTHONDONTWRITEBYTECODE=1 /home/wuhang/miniconda3/envs/cachem/bin/python codex_coding/src/v0.1.20.61/compare_factor_state_valuation.py " + phase
            for phase in ("calibrate", "solve", "validate")
        ],
        configuration=dict(budgets=[10, 16], state_units=8, local_cap=4,
                           order_seed=602564, prior_strength=0, future="n + 1.25",
                           native_depth=0, resident_inventory="empty",
                           full_factor_coverage="fixed and available from zero for all fixture endpoints",
                           installation_ms=dict(legacy=2., sunk=0., copy_only=copy_only)),
        limits=["Fixture endpoint/suffix empirical histograms, not serialized live observer posteriors.",
                "prefix128 uses only the first128 jobs for layout; next128 are held out. Coverage availability is assumed fixed.",
                "prefix256 and mature800 are retrospective fixed-demand snapshots, not online policy results.",
                "Candidate sites exactly follow current AB endpoint-floor64 rule:896 and960.",
                "Factor storage/capture is fixed outside State budget; no equal-memory or serving-TTFT claim.",
                "Installation2ms is the existing model assumption; zero is sunk cost; copy_only excludes pool bookkeeping and replay splitting.",
                "Historical prefill buckets and fresh direct-restore costs have different calibration dates.",
                "B=1 additive cost ignores batch coupling, shared recovery and TP synchronization."],
    )
    for label, train, test in (("prefix128", jobs[:128], jobs[128:256]),
                               ("prefix256", jobs[:256], jobs[:256]),
                               ("mature800", jobs, jobs)):
        groups = {g: [r for r in train if r["group"] == g] for g in sorted({r["group"] for r in train})}
        sites = {g: sorted({r["endpoint"] // 64 * 64 for r in rows}) for g, rows in groups.items()}
        report["histograms"][label] = {
            g: [dict(endpoint=e, suffix=s, count=n) for (e, s), n in sorted(
                Counter((r["endpoint"], len(r["tokens"]) - r["endpoint"]) for r in rows).items())]
            for g, rows in groups.items()
        }
        marginal = {}
        for g, rows in groups.items():
            marginal[g] = {}
            for mode in ("recompute", "full_factor"):
                objective = Objective(calibration, mode, 0.)
                per_request = {name: objective.score(rows, states, horizon=False) / len(rows)
                               for name, states in (("zero", ()), ("one", (896,)), ("two", (896, 960)))}
                second = per_request["one"] - per_request["two"]
                marginal[g][mode] = dict(
                    per_request_ms=per_request,
                    first_checkpoint_saving_ms=per_request["zero"] - per_request["one"],
                    second_checkpoint_saving_ms=second,
                    requests_to_amortize_2ms=2. / second if second > 0 else None,
                )
        report["marginal_values"][label] = marginal
        for action, install in (("legacy", 2.), ("sunk", 0.), ("copy_only", copy_only)):
            menus, objectives = {}, {}
            for mode in ("recompute", "full_factor"):
                objective = Objective(calibration, mode, install)
                objectives[mode] = objective
                menus[mode] = {g: interval_menu(rows, sites[g], objective) for g, rows in groups.items()}
                for g, rows in groups.items():
                    validate_menu(rows, sites[g], objective, menus[mode][g])
            for budget in (10, 16):
                plans = {}
                for mode, menu in menus.items():
                    begin = time.perf_counter()
                    selected = allocate_options_exact(menu, global_budget_state_equivalents=budget)
                    elapsed = (time.perf_counter() - begin) * 1000
                    # Independent enumeration is small: three local layouts per group.
                    brute = min(sum(o.score_ms for o in choice) for choice in product(*menu.values())
                                if sum(o.resource_eighths for o in choice) <= budget * 8)
                    assert abs(sum(o.score_ms for o in selected.values()) - brute) < 1e-7
                    layout = {g: list(o.states) for g, o in selected.items()}
                    plans[mode] = dict(layout=layout, states=sum(map(len, layout.values())),
                                       allocation_cpu_ms=elapsed,
                                       training_objective_ms=sum(o.score_ms for o in selected.values()),
                                       factor_evaluation=evaluate(test, layout, objectives["full_factor"]),
                                       recompute_evaluation=evaluate(test, layout, objectives["recompute"]))
                case = dict(snapshot=label, installation=action, install_ms=install, budget=budget,
                            train_requests=len(train), eval_requests=len(test), sites=sites,
                            counts={g: len(r) for g, r in groups.items()}, plans=plans,
                            changed_groups=[g for g in groups if plans["recompute"]["layout"][g] != plans["full_factor"]["layout"][g]],
                            factor_recovery_saving_ms=plans["recompute"]["factor_evaluation"]["recovery_increment_ms"] - plans["full_factor"]["factor_evaluation"]["recovery_increment_ms"])
                report["cases"].append(case)
                print(json.dumps({k: case[k] for k in ("snapshot", "installation", "budget", "changed_groups", "factor_recovery_saving_ms")}), flush=True)
        report["checks"].append(dict(snapshot=label, local_enumeration=True,
                                     global_enumeration=True, production_ab_recompute_menu=True))
    report["status"] = "completed"
    save("comparison.json", report)


def validate_gpu(args):
    report = json.loads((OUT / "comparison.json").read_text())
    jobs = load_jobs()
    operation, shape = make_device()
    output = dict(shape=shape, cases=[], limits=[
        "Frozen B=1 recovery and transfer only, not a serving/TTFT measurement.",
        "Synthetic values, actual geometry and direct restore implementation; no installation in this validation.",
        "Each invocation completes before the next; paired alternating order reduces drift.",
    ])
    for case in report["cases"]:
        if case["snapshot"] != "prefix128" or case["installation"] == "copy_only":
            continue
        test = jobs[128:256]
        results = {mode: [] for mode in case["plans"]}
        for turn in range(args.rounds):
            totals = {mode: [] for mode in results}
            for index, row in enumerate(test):
                modes = list(results)
                if (index + turn) % 2:
                    modes.reverse()
                for mode in modes:
                    states = case["plans"][mode]["layout"][row["group"]]
                    source = max((s for s in states if s <= row["endpoint"]), default=0)
                    sample = time_one(lambda: operation(row["endpoint"] - source, source == 0,
                                                       source, row["family"]))
                    totals[mode].append(sample)
            for mode in results:
                results[mode].append({k: statistics.mean(r[k] for r in totals[mode]) for k in totals[mode][0]})
        summary = {mode: {k: statistics.median(r[k] for r in rows) for k in rows[0]} for mode, rows in results.items()}
        result = dict(snapshot=case["snapshot"], installation=case["installation"], budget=case["budget"],
                      layouts={m: v["layout"] for m, v in case["plans"].items()},
                      modeled_saving_ms=case["factor_recovery_saving_ms"], rounds=results, medians=summary,
                      measured_saving_ms=summary["recompute"]["cuda_event_span_ms"] - summary["full_factor"]["cuda_event_span_ms"])
        output["cases"].append(result)
        save("gpu_validation.json", output)
        print("validation", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("calibrate", "solve", "validate"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.phase == "calibrate":
        calibrate(args)
    elif args.phase == "solve":
        solve()
    else:
        validate_gpu(args)
