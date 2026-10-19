"""Ablation evidence including cache hits, precision, and deployment variance."""

import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.61/full_factor_gpu_options"


def main():
    report = dict(
        rounds={},
        limits=[
            "Cold-cache online runs: 256 requests, rate8, TP4 GPU4-7, same workload and planner configuration.",
            "Order base/head/skip/both followed by both/skip/head/base; deployments still exhibit timing variability.",
            "Legacy Factor slots are skipped only in bounded State-only planning; real full-Factor and flattened State capture remain enabled.",
            "FP32 head weights are cached using the existing version/identity checks and weight-update invalidation.",
            "All methods retain the extra full-Factor cache. This experiment only isolates the two GPU options.",
        ],
    )
    for repeat in (1, 2):
        values, requests = {}, {}
        for mode in ("base", "head", "skip", "both"):
            folder = OUT / f"{mode}_r{repeat}"
            data = json.loads((folder / "summary.json").read_text())["lanes"][
                "state_plain"
            ]
            rows = json.loads((folder / "state_plain/requests.json").read_text())
            requests[mode] = rows
            snapshot = data["final_snapshot"]
            cache = snapshot["head_cache"]
            enabled = mode in ("head", "both")
            assert cache["enabled"] == enabled
            assert snapshot["skip_legacy_install"] == (mode in ("skip", "both"))
            if enabled:
                assert cache["hits"] == cache["calls"] and cache["uncached"] == 0
            full = snapshot["full_factor"]
            assert full["restore_mode"] == "direct" and full["direct_graphs"] == 31
            assert full["skipped_capacity"] == full["skipped_unbacked_prefix"] == 0
            for rank in (1, 2, 3):
                events = [
                    json.loads(line)
                    for line in (folder / f"state_plain/events_rank{rank}.jsonl")
                    .read_text()
                    .splitlines()
                ]
                other = next(
                    r["snapshot"] for r in reversed(events) if r["kind"] == "stop"
                )
                assert other["head_cache"] == cache
                for key in (
                    "captured_tokens",
                    "restored_requests",
                    "replay_tokens",
                    "promotions",
                    "used_tokens",
                    "published",
                ):
                    assert other["full_factor"][key] == full[key]
            values[mode] = dict(
                ttft_ms=data["ttft_ms"],
                active_tokens=data["active_tokens"]["mean"],
                queue_ms=data["queue_ms"]["mean"],
                forward_ms=data["forward_stage_ms"]["mean"],
                observe_ms=data["planner_logged_wall_ms"]["mean"],
                poll_apply_ms=data["async"]["poll_apply_ms_per_request"],
                restore_host_ms=full["restore_ms"] / 256,
                head_cache=cache,
                full_factor=full,
                tp_counters_and_plans_match=True,
            )
        for mode in ("head", "skip", "both"):
            assert [r["original_index"] for r in requests[mode]] == [
                r["original_index"] for r in requests["base"]
            ]
            values[mode]["cached_token_differences_vs_base"] = sum(
                a["cached_tokens"] != b["cached_tokens"]
                for a, b in zip(requests[mode], requests["base"])
            )
            values[mode]["first_token_differences_vs_base"] = sum(
                a["output_token_ids"] != b["output_token_ids"]
                for a, b in zip(requests[mode], requests["base"])
            )
        report["rounds"][repeat] = values
    trace_path = OUT / "both_trace/detailed_breakdown.json"
    if trace_path.exists():
        trace = json.loads(trace_path.read_text())["gpu"]
        previous = json.loads(
            (
                OUT.parent / "full_factor_latest_profile/detailed_breakdown.json"
            ).read_text()
        )["gpu"]
        for rank in trace["ranks"]:
            counts = rank["capture_kernel_counts"]
            assert counts["_capture_conv_and_base"] == counts["_capture_gates"] == 0
            assert (
                counts["capture_raw"]
                == counts["capture_gates"]
                == counts["_capture_flattened_state"]
                > 0
            )
            assert rank["phase_kernel_counts"]["head_weight"] == 0
        old = previous["rank_mean_categories_ms_per_request"]
        new = trace["rank_mean_categories_ms_per_request"]
        report["gpu_trace_verification"] = dict(
            legacy_factor_kernels_removed=True,
            actual_factor_and_state_capture_preserved=True,
            head_weight_conversion_kernels=0,
            legacy_capture_slots_gpu_ms_before=old["legacy_capture_slots"],
            legacy_capture_slots_gpu_ms_after=new["legacy_capture_slots"],
            head_weight_conversion_gpu_ms_before=old["fp32_head_weight_conversion"],
            head_weight_conversion_gpu_ms_after=new.get(
                "fp32_head_weight_conversion", 0
            ),
            note="Separate instrumented runs, with slightly different batch counts. Remaining legacy capture time is the preserved flattened State path.",
        )
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for repeat, rows in report["rounds"].items():
        print(
            repeat,
            json.dumps(
                {
                    mode: {
                        key: data[key]
                        for key in (
                            "ttft_ms",
                            "observe_ms",
                            "restore_host_ms",
                            "head_cache",
                        )
                    }
                    for mode, data in rows.items()
                }
            ),
        )


if __name__ == "__main__":
    main()
