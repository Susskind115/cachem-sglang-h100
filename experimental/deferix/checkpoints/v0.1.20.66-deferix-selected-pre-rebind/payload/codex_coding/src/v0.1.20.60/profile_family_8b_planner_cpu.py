"""Replay observed demands, then isolate cold/switch/same-family solve counts."""

import ast
import json
from pathlib import Path
import re
import sys
import time
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import UnifiedRuntimeFamily

OUT = ROOT / "codex_coding/results/v0.1.20.60/p4_family_8b_budget18"


def main():
    workload = json.loads((OUT / "workload.json").read_text())
    result = json.loads((OUT / "deferix/result.json").read_text())
    window = result["log_window"]
    text = (
        (OUT / "deferix/server/server.log")
        .read_bytes()[window["start"] : window["end"]]
        .decode(errors="replace")
    )
    evidence = re.findall(
        r"TP0\] ConvReplay online plan generation=(\d+).*observation=(\S+) matched=(\d+) planning_limit=(\d+) group=(\S+) planner_cpu_ms=",
        text,
    )
    rids = []
    for batch in re.findall(
        r"TP0\] \[E107H-ATTR\] stage=init_new rids=(\[.*?\])", text
    ):
        rids.extend(ast.literal_eval(batch))
    assert len(rids) == len(evidence) == 1040 and len(set(rids)) == 1040
    planner = ConvReplayOnlinePlanner(
        budget_state_equivalents=18,
        enable_factors=True,
        policy="unified",
        min_join_tokens=256,
        max_factor_tokens=256,
    )
    family_jobs = {}
    checked = 0
    # Build the observed demand history without paying for 1040 unrelated solves.
    with mock.patch.object(
        planner._unified_planner, "build_family_options", return_value=[]
    ):
        for rid, (_, reason, matched, _, group) in zip(rids, evidence):
            job = workload["jobs"][int(rid.rsplit("_", 1)[-1])]
            planner.observe(
                job["tokens"],
                evidence=PrefixMatchEvidence(int(matched), reason),
                native_depth=0,
                runtimes={},
            )
            assert planner.last_event["family_id"] == group, (
                rid,
                group,
                planner.last_event,
            )
            family_jobs[group] = (job, PrefixMatchEvidence(int(matched), reason))
            checked += 1
    stock = {g: UnifiedRuntimeFamily(g) for g in planner.families}
    for action, group, endpoint in re.findall(
        r"TP0\] ConvReplay State lifecycle action=(\w+) group=(\S+) endpoint=(\d+)",
        text,
    ):
        if action == "ready":
            stock[group].states[int(endpoint)] = 0
        elif action == "released":
            stock[group].states.pop(int(endpoint), None)
    planner._unified_options_cache.clear()
    planner._runtime_inventory_keys.clear()
    planner._plan_inventory_keys.clear()
    planner._unified_plan_cache.clear()
    groups = list(family_jobs)
    cases = []
    for label, group in (
        ("empty_candidate_cache", groups[0]),
        ("switch_family", groups[1]),
        ("same_family", groups[1]),
    ):
        calls = []
        original = planner._unified_planner.build_family_options

        def measured(data, runtime):
            start = time.perf_counter()
            options = original(data, runtime)
            calls.append(
                {
                    "family": data.family.family_id,
                    "producer_available": data.capture_row_available,
                    "ms": (time.perf_counter() - start) * 1000,
                    "options": len(options),
                }
            )
            return options

        job, event = family_jobs[group]
        start = time.perf_counter()
        with mock.patch.object(
            planner._unified_planner, "build_family_options", side_effect=measured
        ):
            planner.observe(
                job["tokens"], evidence=event, native_depth=0, runtimes=stock
            )
        cases.append(
            {
                "case": label,
                "total_cpu_ms": (time.perf_counter() - start) * 1000,
                "family_solves": len(calls),
                "solve_cpu_ms": sum(c["ms"] for c in calls),
                "calls": calls,
            }
        )
    assert [c["family_solves"] for c in cases] == [8, 2, 1]
    report = {
        "verified_trace_family_assignments": checked,
        "cases": cases,
        "limits": [
            "CPU diagnostic with actual demand history and final State inventory; not a serving latency replay.",
            "Historical solving was disabled while reconstructing demand; only the three measured calls use the real solver.",
            "Final Factor inventory is empty; this experiment isolates candidate-cache invalidation, not capture timing.",
        ],
    }
    (OUT / "cpu_cache_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
