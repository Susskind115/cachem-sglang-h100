"""One cold rate-32 Family B serving run per system, with identical arrival schedules."""

import argparse
import asyncio
import json
import math
import re
from collections import Counter
from pathlib import Path

import run_e107h15_family_b_cold as runner

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.60/e107h18_family_b_cold_rate32"
PREVIOUS = ROOT / "codex_coding/results/v0.1.20.60/e107h15_family_b_cold_rate4"
CURRENT_RATE4 = (
    ROOT
    / "codex_coding/results/v0.1.20.60/e107h17_tree_observation/deferix/result.json"
)
SYSTEMS = ("sglang", "state_only", "deferix")


def analyze():
    reports = {
        name: json.loads((OUT / name / "result.json").read_text()) for name in SYSTEMS
    }
    previous = json.loads(CURRENT_RATE4.read_text())
    reference = reports["sglang"]["rows"]
    systems = {}
    for name, result in reports.items():
        assert result["contract"]["rate"] == 32
        assert (
            result["contract"]["workload_sha256"]
            == reports["sglang"]["contract"]["workload_sha256"]
        )
        assert len(result["rows"]) == len(previous["rows"]) == 130
        assert result["prefill_tokens"]["logged_active_tokens_match_request_total"]
        for row, ref, old in zip(result["rows"], reference, previous["rows"]):
            assert (
                row["original_index"] == ref["original_index"] == old["original_index"]
            )
            assert row["prompt_tokens"] == ref["prompt_tokens"] == old["prompt_tokens"]
            assert row["arrival_offset_s"] == ref["arrival_offset_s"]
            assert math.isclose(
                row["arrival_offset_s"] * 8, old["arrival_offset_s"], rel_tol=1e-12
            )
        window = result["server_log_window"]
        log = (
            (OUT / name / "server/server.log")
            .read_bytes()[window["start"] : window["end"]]
            .decode(errors="replace")
        )
        observations = re.findall(
            r"TP0\] ConvReplay online plan generation=\d+.*?observation=(\S+) matched=(\d+)",
            log,
        )
        timings = re.findall(
            r"TP0\] ReqTimeStats\(rid=(e107h2d_\d+),.*?queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms",
            log,
        )
        assert len(timings) == len({rid for rid, _, _ in timings}) == 130
        result["experiment"] = "E107H.18 cold online Family B rate32"
        (OUT / name / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        systems[name] = {
            "summary": result["summary"],
            "prefill_tokens": result["prefill_tokens"],
            "server_request_timing": {
                "requests": len(timings),
                "queue_mean_ms": sum(float(q) for _, q, _ in timings) / len(timings),
                "forward_mean_ms": sum(float(f) for _, _, f in timings) / len(timings),
                "definition": "ReqTimeStats host-observed request stages; forward is not pure GPU kernel time",
            },
            "graph_batches": result["prefill_graph"]["graph_batch_count"],
            "eager_batches": result["prefill_graph"]["eager_batch_count"],
            "factor_publications": result["factor_publications_tp0"],
            "logical_routes": len(result["logical_routes"]),
            "logical_routes_by_endpoint": dict(
                Counter(r["endpoint"] for r in result["logical_routes"])
            ),
            "plan_generations": len(result["online_plan_events"]),
            "plan_generations_without_factors": sum(
                e["factor_groups"] == 0 for e in result["online_plan_events"]
            ),
            "observation_reasons": dict(Counter(reason for reason, _ in observations)),
            "exact_endpoint_histogram": dict(
                Counter(
                    int(e) for reason, e in observations if reason == "token_divergence"
                )
            ),
            "first_token_mismatches_vs_sglang": [
                a["original_index"]
                for a, b in zip(result["rows"], reference)
                if a["output_token_ids"] != b["output_token_ids"]
            ],
            "endpoint_groups": {
                str(e): {
                    "requests": len(rows),
                    "mean_active_tokens": sum(
                        r["prompt_tokens"] - r["cached_tokens"] for r in rows
                    )
                    / len(rows),
                    "mean_ttft_ms": sum(r["e2e_latency_ms"] for r in rows) / len(rows),
                }
                for e in range(336, 449, 16)
                if (
                    rows := [
                        r
                        for r in result["rows"]
                        if r["role"] == "consumer" and r["endpoint"] == e
                    ]
                )
            },
        }
    report = {
        "stage": "v0.1.20.60",
        "experiment": "E107H.18 cold online Family B rate32",
        "systems": systems,
        "deferix_rate4_reference": {
            "path": str(CURRENT_RATE4),
            "summary": previous["summary"],
            "prefill_tokens": previous["prefill_tokens"],
            "logical_routes": len(previous["logical_routes"]),
        },
        "deferix_mean_ttft_change_percent": {
            name: 100
            * (
                systems["deferix"]["summary"]["ttft_mean_ms"]
                / systems[name]["summary"]["ttft_mean_ms"]
                - 1
            )
            for name in ("sglang", "state_only")
        },
        "validation": {
            "same_prompts_and_schedule_across_systems": True,
            "rate4_arrival_intervals_divided_by_eight": True,
            "prefill_token_totals_reconcile": True,
        },
        "limitations": [
            "One cold run per system; 130 requests are a short diagnostic trace, not a steady-state capacity test.",
            "No unmeasured workload producers. Higher arrival rate can change cache readiness and batching.",
            "Readonly SGLang lacks the padding override; only main-library lanes enable it.",
            "Output token differences are recorded; precision work remains deferred.",
            "Rate-4 reference is an earlier, non-contemporaneous DefeRix run with the same implementation.",
        ],
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {k: v for k, v in data.items() if k != "endpoint_groups"}
                for name, data in systems.items()
            },
            indent=2,
        ),
        flush=True,
    )


async def main():
    OUT.mkdir(parents=True, exist_ok=False)
    workload = json.loads((PREVIOUS / "workload.json").read_text())
    workload["contract"]["rate"] = 32
    (OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
    runner.OUT = OUT
    for name in SYSTEMS:
        (OUT / "status.json").write_text(
            json.dumps({"status": "running", "system": name}) + "\n"
        )
        try:
            await runner.run_point(name, workload)
        except BaseException as error:
            (OUT / "status.json").write_text(
                json.dumps({"status": "failed", "system": name, "error": repr(error)})
                + "\n"
            )
            raise
    analyze()
    (OUT / "status.json").write_text(json.dumps({"status": "completed"}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true")
    if parser.parse_args().analyze_only:
        analyze()
    else:
        asyncio.run(main())
