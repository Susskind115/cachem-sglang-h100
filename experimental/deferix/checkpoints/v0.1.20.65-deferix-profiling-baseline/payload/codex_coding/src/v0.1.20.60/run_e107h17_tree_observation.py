"""Validate the tree-observation change on the unchanged cold Family B trace."""

import argparse
import asyncio
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import run_e107h15_family_b_cold as baseline
from prefill_token_metrics import summarize_prefill_tokens

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.60/e107h17_tree_observation"
PREVIOUS = ROOT / "codex_coding/results/v0.1.20.60/e107h15_family_b_cold_rate4"


async def main():
    workload = json.loads((PREVIOUS / "workload.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
    (OUT / "sglang.patch").write_text(
        subprocess.check_output(
            ["git", "diff", "HEAD"],
            cwd=ROOT / "main_lib/sglang",
            text=True,
        )
    )
    baseline.OUT = OUT
    await baseline.run_point("deferix", workload)
    analyze()


def analyze():
    before = json.loads((PREVIOUS / "deferix/result.json").read_text())
    after = json.loads((OUT / "deferix/result.json").read_text())
    for result in (before, after):
        result["prefill_tokens"] = summarize_prefill_tokens(
            result["rows"], result["prefill_graph"]
        )
    after["experiment"] = (
        "E107H.17 UnifiedTree observations, cold online Family B rate4"
    )
    (OUT / "deferix/result.json").write_text(json.dumps(after, indent=2) + "\n")
    assert before["contract"]["workload_sha256"] == after["contract"]["workload_sha256"]
    window = after["server_log_window"]
    log = (
        (OUT / "deferix/server/server.log")
        .read_bytes()[window["start"] : window["end"]]
        .decode(errors="replace")
    )
    observations = re.findall(
        r"TP0\] ConvReplay online plan generation=(\d+).*?observation=(\S+) matched=(\d+) planning_limit=(\d+) group=(\S+)",
        log,
    )
    assert len(observations) == 130
    report = {
        "before": before["summary"],
        "after": after["summary"],
        "prefill_tokens": {
            "before": before["prefill_tokens"],
            "after": after["prefill_tokens"],
        },
        "logical_routes_before": len(before["logical_routes"]),
        "logical_routes_after": len(after["logical_routes"]),
        "cached_token_gain_by_role": {
            role: sum(
                a["cached_tokens"] - b["cached_tokens"]
                for a, b in zip(after["rows"], before["rows"])
                if a["role"] == role
            )
            for role in ("source", "producer", "consumer")
        },
        "plan_generations_without_factors": sum(
            event["factor_groups"] == 0 for event in after["online_plan_events"]
        ),
        "factor_publications_before": before["factor_publications_tp0"],
        "factor_publications_after": after["factor_publications_tp0"],
        "first_token_differences": sum(
            a["output_token_ids"] != b["output_token_ids"]
            for a, b in zip(after["rows"], before["rows"])
        ),
        "serving_exact_endpoint_histogram": dict(
            Counter(
                int(e)
                for _, reason, e, _, _ in observations
                if reason == "token_divergence"
            )
        ),
        "serving_observation_reasons": dict(
            Counter(reason for _, reason, _, _, _ in observations)
        ),
        "logical_routes_by_endpoint": dict(
            Counter(r["endpoint"] for r in after["logical_routes"])
        ),
        "serving_observations": observations,
        "prefill_graph": after["prefill_graph"],
        "limitations": [
            "Single diagnostic serving comparison against the saved earlier run.",
            "Existing output precision issues are deferred; this is not a correctness-certified speedup.",
        ],
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("serving_observations", "prefill_graph")
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true")
    if parser.parse_args().analyze_only:
        analyze()
    else:
        asyncio.run(main())
