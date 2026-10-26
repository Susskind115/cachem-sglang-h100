"""CPU-only differential benchmark against the frozen pre-optimization engine."""

import argparse
import ast
import copy
import cProfile
from dataclasses import asdict, is_dataclass
import json
import math
from pathlib import Path
import pstats
import random
import statistics
import subprocess
import sys
import time
import types
import xml.etree.ElementTree as ET
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
from sglang.srt.mem_cache import convreplay_unified_value as current_value
from sglang.srt.mem_cache import convreplay_online_planner as current_online
from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence

BASE = "befb18485"
TRACE = ROOT / "codex_coding/results/v0.1.20.60/p4_family_8b_budget18"
OUT = ROOT / "codex_coding/results/v0.1.20.60/p5_planner_cpu"


def reference_module(name):
    path = f"python/sglang/srt/mem_cache/{name}.py"
    source = subprocess.check_output(
        ["git", "show", f"{BASE}:{path}"], cwd=ROOT / "main_lib/sglang", text=True
    )
    module = types.ModuleType(f"sglang.srt.mem_cache._reference_{name}")
    module.__package__ = "sglang.srt.mem_cache"
    sys.modules[module.__name__] = module
    exec(compile(source, f"git-{BASE}/{name}.py", "exec"), module.__dict__)
    return module


def references():
    value = reference_module("convreplay_unified_value")
    online = reference_module("convreplay_online_planner")
    for name in (
        "FamilyPlanInput",
        "LayoutOption",
        "RESTORE_CURVE",
        "UnifiedFamilyStats",
        "UnifiedPlannerConfig",
        "UnifiedRuntimeFamily",
        "UnifiedValuePlanner",
        "allocate_options_globally",
    ):
        online.__dict__[name] = value.__dict__[name]
    return value, online


def equivalent(a, b, path="result"):
    if is_dataclass(a):
        a, b = asdict(a), asdict(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            equivalent(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            equivalent(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9), (path, a, b)
    else:
        assert a == b, (path, a, b)


def history(factory):
    workload = json.loads((TRACE / "workload.json").read_text())
    result = json.loads((TRACE / "deferix/result.json").read_text())
    window = result["log_window"]
    text = (
        (TRACE / "deferix/server/server.log")
        .read_bytes()[window["start"] : window["end"]]
        .decode(errors="replace")
    )
    observations = re_observations(text)
    planner = factory(
        budget_state_equivalents=18,
        enable_factors=True,
        policy="unified",
        min_join_tokens=256,
        max_factor_tokens=256,
    )
    jobs = {}
    with mock.patch.object(
        planner._unified_planner, "build_family_options", return_value=[]
    ):
        for rid, reason, matched, group in observations:
            job = workload["jobs"][int(rid.rsplit("_", 1)[-1])]
            evidence = PrefixMatchEvidence(int(matched), reason)
            planner.observe(
                job["tokens"], evidence=evidence, native_depth=0, runtimes={}
            )
            assert planner.last_event["family_id"] == group
            jobs[group] = job["tokens"], evidence
    stock = {g: current_value.UnifiedRuntimeFamily(g) for g in planner.families}
    import re

    for action, group, endpoint in re.findall(
        r"TP0\] ConvReplay State lifecycle action=(\w+) group=(\S+) endpoint=(\d+)",
        text,
    ):
        if action == "ready":
            stock[group].states[int(endpoint)] = 0
        elif action == "released":
            stock[group].states.pop(int(endpoint), None)
    for field in (
        "_unified_options_cache",
        "_runtime_inventory_keys",
        "_plan_inventory_keys",
        "_unified_plan_cache",
    ):
        getattr(planner, field).clear()
    return planner, stock, jobs


def re_observations(text):
    import re

    evidence = re.findall(
        r"TP0\] ConvReplay online plan generation=\d+.*observation=(\S+) matched=(\d+) planning_limit=\d+ group=(\S+) planner_cpu_ms=",
        text,
    )
    rids = []
    for batch in re.findall(
        r"TP0\] \[E107H-ATTR\] stage=init_new rids=(\[.*?\])", text
    ):
        rids.extend(ast.literal_eval(batch))
    assert len(rids) == len(evidence) == 1040 and len(set(rids)) == 1040
    return [(rid, *row) for rid, row in zip(rids, evidence)]


def timed_cases(prepared, repeats):
    seed, stock, jobs = prepared
    groups = list(jobs)
    cases = (
        ("cold_eight", groups[0]),
        ("switch_family", groups[1]),
        ("same_family", groups[1]),
    )
    samples = {name: [] for name, _ in cases}
    searches = {}
    results = {}
    for _ in range(repeats):
        planner = copy.deepcopy(seed)
        for name, group in cases:
            tokens, evidence = jobs[group]
            with mock.patch.object(
                planner._unified_planner,
                "_state_skeletons",
                wraps=planner._unified_planner._state_skeletons,
            ) as count:
                start = time.perf_counter()
                result = planner.observe(
                    tokens, evidence=evidence, native_depth=0, runtimes=stock
                )
                elapsed = (time.perf_counter() - start) * 1000
            samples[name].append(elapsed)
            searches[name] = count.call_count
            results[name] = result
    return {
        name: {
            "median_ms": statistics.median(values),
            "samples_ms": values,
            "numerical_searches": searches[name],
        }
        for name, values in samples.items()
    }, results


def profile_one(prepared):
    planner, stock, jobs = copy.deepcopy(prepared)
    group = next(iter(jobs))
    tokens, evidence = jobs[group]
    profiler = cProfile.Profile()
    profiler.runcall(
        planner.observe, tokens, evidence=evidence, native_depth=0, runtimes=stock
    )
    stats = pstats.Stats(profiler)
    rows = [
        {
            "function": name,
            "calls": values[1],
            "self_ms": values[2] * 1000,
            "cumulative_ms": values[3] * 1000,
        }
        for (file, line, name), values in stats.stats.items()
        if "convreplay" in file
    ]
    return sorted(rows, key=lambda x: -x["self_ms"])[:14]


def differential(value_ref):
    checked = 0
    rng = random.Random(6018)
    for index in range(72):
        limit = (256, 512, 1152)[index % 3]
        config = current_value.UnifiedPlannerConfig(
            max_local_budget_state_equivalents=(2, 3, 4)[index % 3],
            max_state_count=(2, 3, 4)[index % 3],
            prior_strength=(0, 4)[index % 2],
            state_capture_cost_ms=(0, 2)[index % 2],
            retire_cost_ms=(0, 0.05)[index % 2],
            factor_install_cost_ms_per_page=(0, 0.15)[index % 2],
            max_factor_tokens=256,
            factor_generation=("prefix", "cross", "greedy")[index % 3],
        )
        states = rng.sample(list(range(64, limit + 1, 64)), 2)
        suffixes = (1, 64, 256) if index < 36 else (900, 1200, 4096)
        counts = {
            (e, rng.choice(suffixes)): rng.randint(1, 12)
            for e in rng.sample(list(range(64, limit + 1, 16)), 6)
        }
        data = current_value.FamilyPlanInput(
            current_value.UnifiedFamilyStats("g", 32, counts),
            limit,
            (0,),
            32,
            0.1,
            True,
        )
        stock = current_value.UnifiedRuntimeFamily(
            "g", states={states[0]: 0}, pending_states={states[1]}
        )
        if states[0] + 32 <= limit:
            stock.factors[(states[0], states[0] + 32)] = current_value.FactorRuntime(
                states[0], states[0] + 32, 2, {states[0] + 32}, 0
            )
        old = value_ref.UnifiedValuePlanner(
            restore_table=value_ref.RESTORE_CURVE, config=config
        )
        new = current_value.UnifiedValuePlanner(
            restore_table=current_value.RESTORE_CURVE, config=config
        )
        for step in range(5):
            data.capture_row_available = step % 2 == 0
            if step == 3:
                data.family.endpoint_suffix_counts[(128, 64)] = 30
            if step == 4:
                stock.states.clear()
                stock.pending_states.clear()
            equivalent(
                old.build_family_options(data, stock),
                new.build_family_options(data, stock),
                f"matrix[{index},{step}]",
            )
            checked += 1
    return checked


def evolving_replay(before, after):
    old, stock, jobs = copy.deepcopy(before)
    new, _, _ = copy.deepcopy(after)
    groups = list(jobs)
    for step in range(40):
        group = groups[step % len(groups)]
        if step % 5 == 0:
            stock[group].states = {320: 0}
        if step % 7 == 0:
            stock[group].pending_states = {384}
        if step % 11 == 0:
            stock[group].states[384] = 0
            stock[group].pending_states.clear()
        tokens, evidence = jobs[group]
        a = old.observe(tokens, evidence=evidence, native_depth=0, runtimes=stock)
        b = new.observe(tokens, evidence=evidence, native_depth=0, runtimes=stock)
        equivalent(a, b, f"evolving[{step}]")
    return 40


def current_work_counts(prepared):
    planner, stock, jobs = copy.deepcopy(prepared)
    group = next(iter(jobs))
    model = planner._unified_planner
    counts = {
        "segment_valuations": 0,
        "frontiers": 0,
        "portfolio_rows": 0,
        "budget_buckets": 0,
    }
    original_segment = model.factor_prefix_candidates
    original_frontier = model._factor_frontier

    def segment(*args, **kwargs):
        counts["segment_valuations"] += 1
        return original_segment(*args, **kwargs)

    def frontier(*args, **kwargs):
        result = original_frontier(*args, **kwargs)
        counts["frontiers"] += 1
        counts["portfolio_rows"] += sum(len(v) for v in result[2].values())
        counts["budget_buckets"] += len(result[2])
        return result

    original_build = model.build_family_options

    def build(data, runtime):
        return original_build(data, runtime) if data.family.family_id == group else []

    with (
        mock.patch.object(model, "factor_prefix_candidates", side_effect=segment),
        mock.patch.object(model, "_factor_frontier", side_effect=frontier),
        mock.patch.object(model, "build_family_options", side_effect=build),
    ):
        tokens, evidence = jobs[group]
        planner.observe(tokens, evidence=evidence, native_depth=0, runtimes=stock)
    return counts


def main(args):
    if args.verify_only:
        report = json.loads((OUT / "optimized.json").read_text())
        cases = ET.parse(OUT / "tests.xml").getroot().findall(".//testcase")
        assert all(c.find("failure") is None and c.find("error") is None for c in cases)
        assert report["plans_equal"] and report["differential_comparisons"] == 360
        assert report["evolving_plan_comparisons"] == 40
        assert report["after"]["switch_family"]["numerical_searches"] == 1
        summary = {
            "stage": "v0.1.20.60",
            "base_commit": BASE,
            "tests_passed": len(cases),
            "new_cpu_planning_tests": sum(
                "test_convreplay_cpu_planning" in c.get("classname", "") for c in cases
            ),
            "differential_budget_comparisons": 360,
            "evolving_plan_comparisons": 40,
            "sample_counts_before": {"segment_valuations": 76, "portfolio_rows": 5500},
            "sample_counts_after": report["optimized_sample_counts"],
            "timings": {
                name: {
                    "before_median_ms": report["before"][name]["median_ms"],
                    "after_median_ms": report["after"][name]["median_ms"],
                    "speedup": report["before"][name]["median_ms"]
                    / report["after"][name]["median_ms"],
                }
                for name in report["before"]
            },
            "cache_contract": "At most 64 latest per-family entries; two producer modes; keys include posterior rows, native depth, prefix bound, horizon, exploration, full runtime inventory and cost/config parameters.",
            "limits": [
                "CPU metadata replay, not an online TTFT result; no serving test in this task.",
                "Seven timing samples per case; one optimized switch sample was 333ms. Median is reported and every raw sample is retained; the outlier cause was not isolated.",
                "Scalar DP applies only when the reachable active-token interval stays in the first affine batch-cost piece. Other cases retain the general Pareto algorithm.",
                "Near ties are retained; the old plan IDs and placements matched exactly, and numeric fields matched at rtol=1e-12/atol=1e-9 in the differential checks.",
                "Global budget allocation, demand model, cost curves and planning cadence are unchanged.",
                "The cache cap does not cap observed families; eviction causes recomputation.",
                "The initial combined suite failed to collect because the existing test utility indexed an empty CUDA_VISIBLE_DEVICES string; the final suite passed with authorized GPU4 visible.",
            ],
        }
        (OUT / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return
    old_value, old_online = references()
    before = history(old_online.ConvReplayOnlinePlanner)
    after = history(current_online.ConvReplayOnlinePlanner)
    old_times, old_plans = timed_cases(before, args.repeats)
    new_times, new_plans = timed_cases(after, args.repeats)
    equivalent(old_plans, new_plans)
    report = {
        "base_commit": BASE,
        "stage": "v0.1.20.60",
        "processor": "CPU",
        "before": old_times,
        "after": new_times,
        "plans_equal": True,
        "differential_comparisons": differential(old_value),
        "evolving_plan_comparisons": evolving_replay(before, after),
        "optimized_sample_counts": current_work_counts(after),
        "before_profile": profile_one(before),
        "after_profile": profile_one(after),
        "limits": [
            "Metadata replay uses observed demand history and final inventory, not serving TTFT.",
            "Numeric fields compared with abs tolerance 1e-9; placements and plan IDs must match exactly.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("before", "after", "plans_equal", "differential_comparisons")
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="optimized")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--verify-only", action="store_true")
    main(parser.parse_args())
