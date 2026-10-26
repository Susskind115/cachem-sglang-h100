"""Paired cadence1/cadence8 cold Family8B, identical code/workload/budget."""

import argparse
import asyncio
import json
import re
import statistics
import xml.etree.ElementTree as ET

import run_family_8b_budget18 as runner

OUT = runner.ROOT / "codex_coding/results/v0.1.20.60/p7_refresh_cadence"


def verify():
    reports = {
        interval: json.loads((OUT / f"serving_n{interval}.json").read_text())
        for interval in (1, 8)
    }
    data = {
        interval: json.loads(
            (OUT / f"serving_n{interval}/deferix/result.json").read_text()
        )
        for interval in (1, 8)
    }
    args = {
        interval: json.loads(
            (OUT / f"serving_n{interval}/deferix/server/launch.json").read_text()
        )["argv"]
        for interval in (1, 8)
    }
    for interval in (1, 8):
        assert (
            int(
                args[interval][
                    args[interval].index("--convreplay-online-refresh-interval") + 1
                ]
            )
            == interval
        )
        args[interval][
            args[interval].index("--convreplay-online-refresh-interval") + 1
        ] = "N"
        assert reports[interval]["budget_peak_units"] <= 18
        assert reports[interval]["native_retained_state_peak"] == 0
    assert args[1] == args[8]
    assert [(r["original_index"], r["arrival_offset_s"]) for r in data[1]["rows"]] == [
        (r["original_index"], r["arrival_offset_s"]) for r in data[8]["rows"]
    ]
    cases = {}
    for name in ("tests.xml", "cadence_tests.xml"):
        for case in ET.parse(OUT / name).getroot().findall(".//testcase"):
            cases[(case.get("classname"), case.get("name"))] = case
    assert all(
        c.find("failure") is None and c.find("error") is None for c in cases.values()
    )
    old, new = reports[1], reports[8]
    report = {
        "stage": "v0.1.20.60",
        "base_commit": "467e6f7cf",
        "tests_passed": len(cases),
        "default_interval": 1,
        "tested_warmup_requests": 8,
        "refresh_schedule_n8": "per group: requests 1..8, then 16,24,...,128",
        "serving": reports,
        "fair_pair": "same code, workload, arrival schedule and budget; interval is the only launch argument change",
        "mean_ttft_speedup": old["summary"]["ttft_mean_ms"]
        / new["summary"]["ttft_mean_ms"],
        "mean_ttft_reduction": 1
        - new["summary"]["ttft_mean_ms"] / old["summary"]["ttft_mean_ms"],
        "planner_cpu_reduction": 1
        - new["cpu_ms_per_request"] / old["cpu_ms_per_request"],
        "active_token_reduction": 1
        - new["prefill_tokens"]["active_tokens_per_request_mean"]
        / old["prefill_tokens"]["active_tokens_per_request_mean"],
        "late_ttft_speedup": old["phases"]["late"]["ttft_mean_ms"]
        / new["phases"]["late"]["ttft_mean_ms"],
        "output_token_differences": sum(
            a["output_token_ids"] != b["output_token_ids"]
            for a, b in zip(data[1]["rows"], data[8]["rows"])
        ),
        "limitations": [
            "One serving run per cadence; not a statistically established steady-state speedup.",
            "Known numerical-output discrepancies remain deferred and are counted separately.",
            "Metadata sweep uses fixed overlap observations and ideal immediate captures; its coverage numbers are not a serving prediction.",
            "A brief CPU default-parity and unit-test check overlapped the early portion of N1; late-period results are reported separately.",
            "Interval16 has metadata evidence only; no claim that it is the best online interval.",
            "Global allocator, Factor valuation and full-KV eviction policy were not changed.",
        ],
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "serving"}, indent=2
        )
    )


def analyze(interval):
    folder = OUT / f"serving_n{interval}/deferix"
    result = json.loads((folder / "result.json").read_text())
    window = result["log_window"]
    log = (
        (folder / "server/server.log")
        .read_bytes()[window["start"] : window["end"]]
        .decode(errors="replace")
    )
    deferred = [
        float(v)
        for v in re.findall(
            r"TP0\] ConvReplay deferred observation .*planner_cpu_ms=([\d.]+)", log
        )
    ]
    refresh = [
        float(v)
        for v in re.findall(
            r"TP0\] ConvReplay online plan .*planner_cpu_ms=([\d.]+)", log
        )
    ]
    assert len(deferred) + len(refresh) == 1040
    expected = 8 * (8 + (130 - 8) // interval)
    assert len(refresh) == expected, (interval, len(refresh), expected)
    report = {
        "interval": interval,
        "refreshes": len(refresh),
        "deferred": len(deferred),
        "cpu_ms_per_request": sum(refresh + deferred) / 1040,
        "cpu_ms_per_refresh_mean": statistics.mean(refresh),
        "cpu_ms_per_deferred_mean": statistics.mean(deferred) if deferred else 0,
        "summary": result["summary"],
        "prefill_tokens": result["prefill_tokens"],
        "phases": result["phases"],
        "factor_actions": result["factor_action_counts"],
        "factor_routes": len(result["logical_routes"]),
        "state_actions": result["state_action_counts"],
        "budget_peak_units": result["budget_peak_units"],
        "native_retained_state_peak": result["native_retained_state_peak"],
        "limits": [
            "One run per cadence at rate4; known output precision differences remain deferred.",
            "Refresh CPU mean omits fast deferrals; use cpu_ms_per_request for amortized cost.",
        ],
    }
    (OUT / f"serving_n{interval}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


async def main(args):
    workload = json.loads((runner.OUT / "workload.json").read_text())
    for interval in args.intervals:
        runner.OUT = OUT / f"serving_n{interval}"
        runner.REFRESH_INTERVAL = interval
        runner.OUT.mkdir(parents=True, exist_ok=True)
        (runner.OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
        (OUT / "status.json").write_text(
            json.dumps({"status": "running", "interval": interval}) + "\n"
        )
        try:
            await runner.run_point("deferix", workload)
        except BaseException as error:
            (OUT / "status.json").write_text(
                json.dumps(
                    {"status": "failed", "interval": interval, "error": repr(error)}
                )
                + "\n"
            )
            raise
        analyze(interval)
    (OUT / "status.json").write_text(
        json.dumps({"status": "complete", "intervals": args.intervals}) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--intervals", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify()
    elif args.analyze_only:
        for interval in args.intervals:
            analyze(interval)
    else:
        asyncio.run(main(args))
