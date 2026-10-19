"""Same-code greedy versus global DP serving at 144 units and cadence8."""

import argparse
import asyncio
from collections import Counter
import json
import re
import statistics
import subprocess
import xml.etree.ElementTree as ET

import run_family_8b_budget18 as runner

OUT = runner.ROOT / "codex_coding/results/v0.1.20.60/p9_global_dp_serving"


def analyze(algorithm):
    folder = OUT / algorithm / "deferix"
    result = json.loads((folder / "result.json").read_text())
    window = result["log_window"]
    log = (
        (folder / "server/server.log")
        .read_bytes()[window["start"] : window["end"]]
        .decode(errors="replace")
    )
    allocated = re.findall(
        r"TP0\] ConvReplay global allocation algorithm=(\w+) groups=(\d+) covered=(\d+) budget_units=(\d+) used_units=(\d+) cpu_ms=([\d.]+)",
        log,
    )
    rank_layouts={rank:re.findall(rf"TP{rank}\] ConvReplay budget snapshot .*plans=(.*)",log) for rank in range(4)}
    assert rank_layouts[0] and all(rank_layouts[r]==rank_layouts[0] for r in range(1,4))
    assert allocated and all(
        a == algorithm and int(b) == 144 and int(u) <= 144
        for a, _, _, b, u, _ in allocated
    )
    refresh = [
        float(x)
        for x in re.findall(
            r"TP0\] ConvReplay online plan .*planner_cpu_ms=([\d.]+)", log
        )
    ]
    deferred = [
        float(x)
        for x in re.findall(
            r"TP0\] ConvReplay deferred observation .*planner_cpu_ms=([\d.]+)", log
        )
    ]
    assert (
        len(refresh) == len(allocated) == 184 and len(refresh) + len(deferred) == 1040
    )
    consumers = [r for r in result["rows"] if r["role"] == "consumer"]
    phases=re.findall(r"TP0\] ReqTimeStats\(rid=e107h2d_\d+.*queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms",log)
    assert len(phases)==1040
    report = {
        "algorithm": algorithm,
        "tp_rank_layouts_identical":True,
        "summary": result["summary"],
        "phases": result["phases"],
        "prefill_tokens": result["prefill_tokens"],
        "state_actions": result["state_action_counts"],
        "factor_actions": result["factor_action_counts"],
        "factor_routes": len(result["logical_routes"]),
        "cpu_planner_ms_per_request": sum(refresh + deferred) / 1040,
        "cpu_planner_ms_per_refresh": statistics.mean(refresh),
        "cpu_global_ms_per_refresh": statistics.mean(
            float(row[-1]) for row in allocated
        ),
        "logged_queue_mean_ms":statistics.mean(float(row[0]) for row in phases),
        "logged_forward_mean_ms":statistics.mean(float(row[1]) for row in phases),
        "covered_group_histogram": dict(
            Counter(int(row[2]) for row in allocated if int(row[1]) == 8)
        ),
        "final_covered_groups": int(allocated[-1][2]),
        "global_budget_units": 144,
        "peak_persistent_units": result["budget_peak_units"],
        "native_state_peak": result["native_retained_state_peak"],
        "cache_miss_requests": sum(r["cached_tokens"] == 0 for r in result["rows"]),
        "consumer_exact_endpoint_fraction": sum(
            r["cached_tokens"] == r["endpoint"] for r in consumers
        )
        / len(consumers),
        "per_family_active_tokens": {
            str(g): statistics.mean(
                r["prompt_tokens"] - r["cached_tokens"]
                for r in result["rows"]
                if r["family"] == g
            )
            for g in range(8)
        },
    }
    (OUT / f"{algorithm}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def verify():
    reports = {a: json.loads((OUT / f"{a}.json").read_text()) for a in ("greedy", "dp")}
    details = {
        a: json.loads((OUT / a / "deferix/result.json").read_text()) for a in reports
    }
    commands = {
        a: json.loads((OUT / a / "deferix/server/launch.json").read_text())["argv"]
        for a in reports
    }
    for a, command in commands.items():
        assert command[command.index("--convreplay-online-global-allocator") + 1] == a
        command[command.index("--convreplay-online-global-allocator") + 1] = "ALLOCATOR"
        assert command[command.index("--convreplay-online-refresh-interval") + 1] == "8"
        assert (
            reports[a]["peak_persistent_units"] <= 18
            and reports[a]["native_state_peak"] == 0
        )
    assert commands["dp"] == commands["greedy"]
    assert [
        (r["original_index"], r["arrival_offset_s"]) for r in details["greedy"]["rows"]
    ] == [(r["original_index"], r["arrival_offset_s"]) for r in details["dp"]["rows"]]
    cases = ET.parse(OUT / "tests.xml").getroot().findall(".//testcase")
    assert all(c.find("failure") is None and c.find("error") is None for c in cases)
    old, new = reports["greedy"], reports["dp"]
    comparison = {
        "stage": "v0.1.20.60",
        "tests_passed": len(cases),
        "budget_state_equivalents": 18,
        "budget_page_units": 144,
        "refresh_interval": 8,
        "warmup_requests": 8,
        "reports": reports,
        "ttft_speedup": old["summary"]["ttft_mean_ms"] / new["summary"]["ttft_mean_ms"],
        "ttft_reduction":1-new["summary"]["ttft_mean_ms"]/old["summary"]["ttft_mean_ms"],
        "active_token_reduction": 1
        - new["prefill_tokens"]["active_tokens_per_request_mean"]
        / old["prefill_tokens"]["active_tokens_per_request_mean"],
        "late_ttft_speedup": old["phases"]["late"]["ttft_mean_ms"]
        / new["phases"]["late"]["ttft_mean_ms"],
        "output_token_differences": sum(
            a["output_token_ids"] != b["output_token_ids"]
            for a, b in zip(details["greedy"]["rows"], details["dp"]["rows"])
        ),
        "limits": [
            "One cold run per allocator, same code/arrival sequence and budget. Only global allocator differs.",
            "DP is optimal for the supplied additive candidate menus, not for all physical placements or cross-group sharing.",
            "Known output precision differences remain deferred; this is not a numerical-equivalence certification.",
            "18 State equivalents bound persistent dominant payload. Full-KV, active scratch, ConvWindow and gate sidecars are separately managed.",
        ],
    }
    (OUT / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps({k: v for k, v in comparison.items() if k != "reports"}, indent=2))


async def main(args):
    workload = json.loads((runner.OUT / "workload.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "engine.patch").write_bytes(
        subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=runner.ROOT / "main_lib/sglang"
        )
    )
    for algorithm in args.algorithms:
        runner.OUT = OUT / algorithm
        runner.REFRESH_INTERVAL = 8
        runner.GLOBAL_ALLOCATOR = algorithm
        runner.OUT.mkdir(parents=True, exist_ok=True)
        (runner.OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
        (OUT / "status.json").write_text(
            json.dumps({"status": "running", "algorithm": algorithm}) + "\n"
        )
        try:
            await runner.run_point("deferix", workload)
        except BaseException as error:
            (OUT / "status.json").write_text(
                json.dumps(
                    {"status": "failed", "algorithm": algorithm, "error": repr(error)}
                )
                + "\n"
            )
            raise
        analyze(algorithm)
    (OUT / "status.json").write_text(
        json.dumps({"status": "completed", "algorithms": args.algorithms}) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithms", nargs="+", choices=("greedy", "dp"), default=["greedy", "dp"]
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify()
    elif args.analyze_only:
        for a in args.algorithms:
            analyze(a)
    else:
        asyncio.run(main(args))
