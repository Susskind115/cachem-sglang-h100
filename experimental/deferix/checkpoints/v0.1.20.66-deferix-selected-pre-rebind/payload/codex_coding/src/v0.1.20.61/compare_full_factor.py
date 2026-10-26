"""Report real full-Factor overhead and coverage against a fresh async control."""

import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.61"


def compare(control_tag, full_tag):
    report = dict(
        lanes={},
        limits=[
            "One 256-request cold run per method, rate8, TP4 GPU4-7, same workload seed and historical B=1 planner costs.",
            "Full Factor uses an additional separately budgeted token arena; this is not an equal-memory comparison.",
            "Planner still uses the existing State-only valuation; checkpoint values are not recalibrated for full Factor coverage.",
            "Full restore currently gathers token-addressed payloads and replays <=256-token graph segments.",
            "Capture payload parity was tested; whole-model output equivalence remains unproven.",
        ],
    )
    all_rows = {}
    for name, tag in (("state_only", control_tag), ("full_factor", full_tag)):
        folder = OUT / tag
        summary = json.loads((folder / "summary.json").read_text())["lanes"][
            "state_plain"
        ]
        rows = json.loads((folder / "state_plain/requests.json").read_text())
        all_rows[name] = rows
        first = {}
        for i, row in enumerate(rows):
            first.setdefault(row["family"], i)
        blocks = {}
        for start, end in ((0, 32), (32, 64), (64, 128), (128, 256), (0, 256)):
            items = rows[start:end]
            blocks[f"{start}-{end - 1}"] = dict(
                ttft_ms=statistics.mean(r["ttft_ms"] for r in items),
                active_tokens=statistics.mean(
                    r["prompt_tokens"] - r["cached_tokens"] for r in items
                ),
                deep_misses=sum(r["cached_tokens"] < 256 for r in items),
                repeat_deep_misses=sum(
                    r["cached_tokens"] < 256 and first[r["family"]] != i
                    for i, r in enumerate(rows)
                    if start <= i < end
                ),
            )
        report["lanes"][name] = dict(
            blocks=blocks,
            ttft_ms=summary["ttft_ms"],
            queue_ms=summary["queue_ms"]["mean"],
            forward_ms=summary["forward_stage_ms"]["mean"],
            main_observe_ms=summary["planner_logged_wall_ms"]["mean"],
            async_poll_apply_ms=summary["async"]["poll_apply_ms_per_request"],
            snapshot=summary["final_snapshot"],
        )
        snapshots = []
        for rank in range(4):
            events = [
                json.loads(line)
                for line in (folder / f"state_plain/events_rank{rank}.jsonl")
                .read_text()
                .splitlines()
            ]
            snapshots.append(
                next(r["snapshot"] for r in reversed(events) if r["kind"] == "stop")
            )
        if name == "full_factor":
            count_keys = (
                "captured_tokens",
                "published",
                "promotions",
                "replay_tokens",
                "restored_requests",
                "used_tokens",
            )
            assert all(
                tuple(s["full_factor"][k] for k in count_keys)
                == tuple(snapshots[0]["full_factor"][k] for k in count_keys)
                for s in snapshots
            )
            report["tp_full_factor_counts_match"] = True
    a, b = all_rows["state_only"], all_rows["full_factor"]
    assert [r["original_index"] for r in a] == [r["original_index"] for r in b]
    report["output_first_token_differences"] = sum(
        x["output_token_ids"] != y["output_token_ids"] for x, y in zip(a, b)
    )
    report["differences_not_isolated_from_batching"] = True
    path = OUT / full_tag / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    first = compare("full_factor_control", "full_factor_online_v2")
    repeat = compare("full_factor_control_r2", "full_factor_online_r2")
    result = dict(
        runs=[first, repeat],
        run_order=["full", "control", "control", "full"],
        conclusion="Coverage and latency are separate outcomes; two deployment-order comparisons do not establish universal acceleration.",
    )
    (OUT / "full_factor_online_v2/replicated_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for i, r in enumerate(result["runs"]):
        print(
            json.dumps(
                dict(
                    run=i + 1,
                    lanes={
                        name: dict(
                            ttft_ms=row["ttft_ms"],
                            blocks=row["blocks"],
                            full_factor=row["snapshot"].get("full_factor"),
                        )
                        for name, row in r["lanes"].items()
                    },
                    output_first_token_differences=r["output_first_token_differences"],
                )
            )
        )


if __name__ == "__main__":
    main()
