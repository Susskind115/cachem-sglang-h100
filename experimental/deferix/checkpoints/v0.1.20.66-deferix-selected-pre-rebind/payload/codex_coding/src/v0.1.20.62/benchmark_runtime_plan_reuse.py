"""CPU-only plan-builder replay from trusted early-anchor solver snapshots.

Captured jobs contain solver inputs and chosen allocations, not a simultaneous
copy of each mutable live _OnlineFamily histogram. Here the captured solver
histogram is the initial family histogram; repeats and edits are synthetic.
No online latency or live-histogram parity is claimed.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import pickle
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))

from sglang.srt.mem_cache.convreplay_online_planner import (
    ConvReplayOnlinePlanner, _OnlineFamily,
)

from runtime_plan_reuse import get_report, install

DEFAULT_INPUT = (ROOT / "codex_coding/results/v0.1.20.62"
                 / "early_anchor_valuation/run/solver_snapshots.pkl")
DEFAULT_OUTPUT = (ROOT / "codex_coding/results/v0.1.20.62"
                  / "runtime_plan_reuse/benchmark.json")


def captured_pairs(path, limit, groups):
    # Local experiment capture only. Never unpickle untrusted files.
    with path.open("rb") as stream:
        data = pickle.load(stream)
    jobs = {row["job"]["revision"]: row["job"]
            for row in data["records"] if row["kind"] == "dispatch"}
    pairs = []
    for row in data["records"]:
        if row["kind"] != "result":
            continue
        result = row["result"]
        job = jobs.get(result["revision"])
        if job is None or "allocation" not in result:
            continue
        selected = [(group, option) for group, option in result["allocation"].items()
                    if option.states and group in job["inputs"] and group in job["prefixes"]]
        if selected:
            pairs.append((job, selected[:groups]))
        if len(pairs) >= limit:
            break
    if not pairs:
        raise ValueError("No paired dispatched job and nonempty result allocations")
    return pairs


def benchmark(path, result_limit, group_limit, rounds):
    original = ConvReplayOnlinePlanner._build_unified_plan

    class LocalPlanner(ConvReplayOnlinePlanner):
        pass

    install(LocalPlanner)
    planner = LocalPlanner(policy="unified", enable_factors=False)
    timings = {name: {"original_ms": [], "reuse_ms": []}
               for name in ("captured_input", "unchanged", "synthetic_histogram_edit")}
    parity = 0
    visited = []

    def measure(family, option, category):
        nonlocal parity
        start = time.perf_counter_ns()
        expected = original(planner, family, option)
        original_ms = (time.perf_counter_ns() - start) / 1e6
        start = time.perf_counter_ns()
        actual = planner._build_unified_plan(family, option)
        reuse_ms = (time.perf_counter_ns() - start) / 1e6
        if asdict(expected) != asdict(actual):
            raise AssertionError(f"all-field parity failed: {category} {family.family_id}")
        timings[category]["original_ms"].append(original_ms)
        timings[category]["reuse_ms"].append(reuse_ms)
        parity += 1
        planner.generation += 1

    for job, selected in captured_pairs(path, result_limit, group_limit):
        for group, option in selected:
            input_data = job["inputs"][group][0]
            prefix = list(job["prefixes"][group])
            counts = dict(input_data.family.endpoint_suffix_counts)
            family = planner.families.get(group)
            if family is None:
                family = _OnlineFamily(group, group, prefix,
                                       planning_prefix=prefix,
                                       endpoint_suffix_counts=counts)
                planner.families[group] = family
            else:
                family.planning_prefix = prefix
                family.endpoint_suffix_counts = counts
            visited.append((job["revision"], group))
            measure(family, option, "captured_input")
            for repeat in range(rounds):
                # Scores are refreshed without changing the structural plan.
                current = replace(option, score_ms=option.score_ms + repeat + 1,
                                  layout_active_tokens=option.layout_active_tokens + repeat + 1,
                                  restore_ms=option.restore_ms + repeat + 1)
                measure(family, current, "unchanged")
            if counts:
                key = next(iter(counts))
                family.endpoint_suffix_counts[key] += 1
                measure(family, option, "synthetic_histogram_edit")

    summary = {}
    for category, modes in timings.items():
        summary[category] = {
            "calls": len(modes["original_ms"]),
            "original_median_ms": statistics.median(modes["original_ms"]) if modes["original_ms"] else None,
            "reuse_median_ms_including_key": statistics.median(modes["reuse_ms"]) if modes["reuse_ms"] else None,
            "original_total_ms": sum(modes["original_ms"]),
            "reuse_total_ms_including_key": sum(modes["reuse_ms"]),
        }
    report = get_report(planner)
    assert parity == report["calls"] == report["hits"] + report["misses"]
    assert report["misses"] == report["builds"]
    return {
        "source": str(path), "source_kind": "trusted captured solver inputs and allocations",
        "histogram_provenance": "captured solver input histogram, not contemporaneous live family histogram",
        "repeat_kind": "synthetic identical groups plus cost refresh",
        "edit_kind": "synthetic +1 to first existing histogram count per selected group",
        "scope": "CPU plan builder only; no GPU, acceptance, apply, or online latency timing",
        "results_considered": result_limit, "groups_per_result_limit": group_limit,
        "unchanged_repeats_per_group": rounds,
        "selected_revision_groups": visited,
        "all_field_parity_calls": parity,
        "builder_report": report, "timings": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--results", type=int, default=3)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.results, args.groups, args.rounds) < 1:
        parser.error("results, groups and rounds must be positive")
    report = benchmark(args.input, args.results, args.groups, args.rounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({**report["builder_report"], "parity": report["all_field_parity_calls"],
                      "timings": report["timings"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
