"""Compare fresh synchronous/asynchronous A/B runs and audit TP/budget evidence."""

import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.61"


def main():
    result = dict(
        lanes={},
        limits=[
            "256 cold requests, one run per mode; same seed, costs, budget, arrival rate and GPU allocation.",
            "Asynchrony changes publication timing, batching and installed layouts; it does not guarantee equal hit rates.",
            "Main-thread observe time is a wall measurement; async poll/apply includes TP communication and publication.",
            "A/B uses the explicitly supplied historical B=1 cost calibration, not a new graph-era calibration.",
        ],
    )
    for lane in ("state_plain", "factor_plain"):
        rows = {}
        for mode, tag in (("sync", "ab_sync_control"), ("async", "ab_async_online")):
            folder = OUT / tag
            summary = json.loads((folder / "summary.json").read_text())["lanes"][lane]
            log = (folder / lane / "server/server.log").read_text(errors="replace")
            budgets = re.findall(
                r"TP0\] ConvReplay budget snapshot budget=(\d+) states=(\d+) factor_pages=(\d+).*?plans=(.*)",
                log,
            )
            for budget, states, pages, plans in budgets:
                assert int(states) * 8 + int(pages) <= int(budget) * 8
                units = sum(
                    len(s) * 8 + sum((stop - source + 15) // 16 for source, stop in fs)
                    for _, s, fs in ast.literal_eval(plans)
                )
                assert units <= int(budget) * 8
            rows[mode] = dict(
                ttft_ms=summary["ttft_ms"],
                active_tokens=summary["active_tokens"]["mean"],
                queue_ms=summary["queue_ms"]["mean"],
                forward_ms=summary["forward_stage_ms"]["mean"],
                observe_ms=summary["planner_logged_wall_ms"]["mean"],
                async_poll_apply_ms=summary.get("async", {}).get(
                    "poll_apply_ms_per_request", 0
                ),
                lifecycle=summary["final_snapshot"],
                logical_routes=summary["logical_route_records"],
                budget_snapshots_checked=len(budgets),
                async_details=summary.get("async"),
            )
        rows["ttft_reduction_percent"] = 100 * (
            1 - rows["async"]["ttft_ms"]["mean"] / rows["sync"]["ttft_ms"]["mean"]
        )
        result["lanes"][lane] = rows
    destination = OUT / "ab_async_online/comparison.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
