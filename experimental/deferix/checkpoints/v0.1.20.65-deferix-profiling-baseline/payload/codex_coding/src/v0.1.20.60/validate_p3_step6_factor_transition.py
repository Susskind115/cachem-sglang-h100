"""Factor lifecycle evidence, CPU solver profile, and one cold online smoke."""

import argparse
import asyncio
import cProfile
import json
import pstats
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))
for version in ("55", "57", "58", "59", "60"):
    sys.path.insert(0, str(ROOT / f"codex_coding/src/v0.1.20.{version}"))

from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput,
    UnifiedFamilyStats,
    UnifiedPlannerConfig,
    UnifiedRuntimeFamily,
    UnifiedValuePlanner,
    RESTORE_CURVE,
)

OUT = ROOT / "codex_coding/results/v0.1.20.60/p3_step6_factor_transition"


def verify():
    cases = ET.parse(OUT / "tests.xml").getroot().findall(".//testcase")
    regression_count = len(cases)
    final_cases = (
        ET.parse(OUT / "final_factor_tests.xml").getroot().findall(".//testcase")
    )
    combined = {(c.get("classname"), c.get("name")): c for c in cases}
    combined.update({(c.get("classname"), c.get("name")): c for c in final_cases})
    cases = list(combined.values())
    assert all(c.find("failure") is None and c.find("error") is None for c in cases)
    gpu = json.loads((OUT / "gpu_lifecycle.json").read_text())
    serving = json.loads((OUT / "serving_validation.json").read_text())
    before = json.loads((OUT / "cpu_solver_profile_before_cache.json").read_text())
    after = json.loads((OUT / "cpu_solver_profile.json").read_text())
    timings = [
        {
            "prefix_limit": b["prefix_limit"],
            "before_ms": b["solver_median_ms"],
            "after_ms": a["solver_median_ms"],
        }
        for a, b in zip(after["samples"], before["samples"])
        if a["factors"]
    ]
    report = {
        "stage": "v0.1.20.60",
        "step": "P3 step6 State+Factor lifecycle",
        "base_engine_commit": "fa72452e6",
        "tests_passed": len(cases),
        "regression_suite_passed": regression_count,
        "final_factor_suite_passed": len(final_cases),
        "factor_specific_tests": sum(
            "test_convreplay_factor_transition" in c.get("classname", "") for c in cases
        ),
        "factor_budget_exhaustive_comparisons": 24 * 9,
        "final_test_device_mask": "CUDA_VISIBLE_DEVICES=4",
        "device_note": "Initial tree fixtures automatically used the default visible GPU; subsequent and final suites explicitly used authorized GPU4.",
        "gpu_lifecycle": gpu,
        "solver_cache_comparison": timings,
        "serving_requests": serving["summary"]["requests"],
        "serving_factor_routes": len(serving["logical_routes"]),
        "serving_plans_with_factor": serving["plans_with_factor"],
        "serving_factor_actions": serving["factor_lifecycle_counts"],
        "serving_planner_cpu_mean_ms": serving["planner_cpu_ms_mean"],
        "limits": [
            "CPU planner remains in production; no GPU solver or CPU/GPU solver speedup has been demonstrated.",
            "The cold Family B smoke selected no Factors. Real managed installation, CUDA scatter graph, interior restore and retirement were exercised separately using a specified synthetic layout.",
            "The final interior-node publication/reader-collision fixes are covered by targeted tree tests and the later GPU probe; the no-Factor serving smoke predates those fixes.",
            "Large joint State+Factor skeleton search remains approximate; per-skeleton Factor page allocation is checked against exhaustive products.",
            "Ordinary UnifiedTree Mamba inventory and the native-depth scoring proxy are unchanged.",
            "KV invalidation conservatively retires overlapping Factor chains; precise partial-chain salvage is not implemented.",
            "A new Factor waits for a valid source State and a natural producer traversing the span; no shallower restoration is forced for capture.",
            "No end-to-end speedup or numerical-equivalence certification is claimed.",
        ],
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "tests_passed": len(cases),
                "factor_tests": report["factor_specific_tests"],
                "gpu_probe": gpu["production_install_entry"],
            }
        )
    )


def cpu_profile():
    samples = []
    for factors in (False, True):
        for limit in (512, 4096, 16384):
            model = UnifiedValuePlanner(
                restore_table=RESTORE_CURVE,
                config=UnifiedPlannerConfig(
                    enable_factors=factors,
                    prior_strength=0,
                    max_factor_tokens=256,
                ),
            )
            counts = {(limit - 176 + 16 * i, 64): 10 for i in range(8)}
            data = FamilyPlanInput(
                UnifiedFamilyStats("g", 80, counts), limit, (), 32, 0, True
            )
            stock = UnifiedRuntimeFamily("g", states={limit - 192: 0})
            durations = []
            for _ in range(3):
                start = time.perf_counter()
                options = model.build_family_options(data, stock)
                durations.append((time.perf_counter() - start) * 1000)
            profiler = cProfile.Profile()
            profiler.runcall(model.build_family_options, data, stock)
            stats = pstats.Stats(profiler)
            hot = [
                {"function": name, "self_ms": entry[2] * 1000, "calls": entry[1]}
                for (file, line, name), entry in stats.stats.items()
                if "convreplay" in file
            ]
            samples.append(
                {
                    "factors": factors,
                    "prefix_limit": limit,
                    "histogram_bins": 8,
                    "solver_ms": durations,
                    "solver_median_ms": statistics.median(durations),
                    "options": len(options),
                    "state_search": model.last_state_search,
                    "cpu_self_time_top": sorted(hot, key=lambda x: -x["self_ms"])[:8],
                    "best": asdict(min(options, key=lambda x: x.score_ms)),
                }
            )
    report = {
        "processor": "CPU / Python",
        "samples": samples,
        "gpu_evaluated": False,
        "limits": [
            "Synthetic per-family solves; these times do not equal serving TTFT.",
            "GPU benefit requires measuring marshaling, transfers, launch, synchronization and contention with inference.",
            "Pareto DP verifies Factor selection for a supplied skeleton; large joint State+Factor search remains approximate.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cpu_solver_profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            [
                {
                    k: s[k]
                    for k in ("factors", "prefix_limit", "solver_median_ms", "options")
                }
                for s in samples
            ]
        ),
        flush=True,
    )


def analyze():
    root = OUT / "serving/deferix"
    result = json.loads((root / "result.json").read_text())
    window = result["server_log_window"]
    log = (
        (root / "server/server.log")
        .read_bytes()[window["start"] : window["end"]]
        .decode(errors="replace")
    )
    events = re.findall(
        r"TP0\] ConvReplay Factor lifecycle action=(\w+) group=(\S+) source=(\d+) stop=(\d+) generation=(\d+)",
        log,
    )
    timings = [
        float(x)
        for x in re.findall(
            r"TP0\] ConvReplay online plan .*planner_cpu_ms=([\d.]+)", log
        )
    ]
    report = {
        "summary": result["summary"],
        "prefill_tokens": result["prefill_tokens"],
        "factor_lifecycle_counts": dict(Counter(e[0] for e in events)),
        "factor_events": events,
        "logical_routes": result["logical_routes"],
        "plans_with_factor": sum(
            event["factor_groups"] > 0 for event in result["online_plan_events"]
        ),
        "planner_cpu_ms_mean": statistics.mean(timings) if timings else None,
        "planner_cpu_ms_max": max(timings) if timings else None,
        "limits": [
            "One cold integration smoke, not a fair end-to-end comparison.",
            "Existing numerical discrepancies remain deferred.",
        ],
    }
    (OUT / "serving_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("factor_events", "logical_routes")
            },
            indent=2,
        ),
        flush=True,
    )
    assert result["summary"]["requests"] == 130


async def serving():
    import run_e107h15_family_b_cold as baseline

    baseline.OUT = OUT / "serving"
    baseline.OUT.mkdir(parents=True, exist_ok=True)
    workload = baseline.make_workload()
    (baseline.OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
    await baseline.run_point("deferix", workload)
    analyze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serving", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify()
    elif args.analyze_only:
        analyze()
    else:
        if not args.serving or not (OUT / "cpu_solver_profile.json").exists():
            cpu_profile()
        if args.serving:
            asyncio.run(serving())
