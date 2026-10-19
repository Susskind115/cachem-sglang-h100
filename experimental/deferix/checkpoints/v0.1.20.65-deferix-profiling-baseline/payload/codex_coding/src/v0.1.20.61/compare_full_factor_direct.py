"""Audit two reversed-order online comparisons of the restore implementation."""

import ast
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.61/full_factor_direct_eval"


def main():
    report = dict(
        rounds={},
        limits=[
            "Two 256-request cold-cache runs per method at rate8, Qwen3.5-35B-A3B TP4 on GPUs4-7.",
            "Deployment order direct/legacy/state then state/legacy/direct; CUDA graph warmup precedes server ready.",
            "Full Factor consumes an additional token arena; this is not an equal-memory comparison with State-only.",
            "Planner uses historical B=1 cost estimates; online scheduling and async publication remain active.",
            "First-token comparisons cannot prove full numerical equivalence of the model.",
        ],
    )
    for repeat in (1, 2):
        entries, requests = {}, {}
        for mode in ("state", "legacy", "direct"):
            folder = OUT / f"{mode}_r{repeat}"
            if not (folder / "summary.json").exists():
                return
            data = json.loads((folder / "summary.json").read_text())["lanes"][
                "state_plain"
            ]
            rows = json.loads((folder / "state_plain/requests.json").read_text())
            requests[mode] = rows
            snap = data["final_snapshot"]
            full = snap.get("full_factor")
            if full:
                assert full["restore_mode"] == mode
                assert full["direct_graphs"] == (31 if mode == "direct" else 0)
                assert full["skipped_capacity"] == full["skipped_unbacked_prefix"] == 0
                keys = (
                    "captured_tokens",
                    "restored_requests",
                    "replay_tokens",
                    "promotions",
                    "used_tokens",
                    "published",
                )
                for rank in (1, 2, 3):
                    events = [
                        json.loads(line)
                        for line in (folder / f"state_plain/events_rank{rank}.jsonl")
                        .read_text()
                        .splitlines()
                    ]
                    other = next(
                        r["snapshot"]["full_factor"]
                        for r in reversed(events)
                        if r["kind"] == "stop"
                    )
                    assert all(full[k] == other[k] for k in keys)
            log = (folder / "state_plain/server/server.log").read_text(errors="replace")
            for budget, states, pages, plans in re.findall(
                r"TP0\] ConvReplay budget snapshot budget=(\d+) states=(\d+) factor_pages=(\d+).*?plans=(.*)",
                log,
            ):
                assert int(states) * 8 + int(pages) <= int(budget) * 8
                assert (
                    sum(
                        len(s) * 8 + sum((end - start + 15) // 16 for start, end in fs)
                        for _, s, fs in ast.literal_eval(plans)
                    )
                    <= int(budget) * 8
                )
            families = set()
            repeat_misses = 0
            for r in rows:
                if r["family"] in families and r["cached_tokens"] < 256:
                    repeat_misses += 1
                families.add(r["family"])
            entries[mode] = dict(
                ttft_ms=data["ttft_ms"],
                active_tokens=data["active_tokens"]["mean"],
                queue_ms=data["queue_ms"]["mean"],
                forward_ms=data["forward_stage_ms"]["mean"],
                observe_ms=data["planner_logged_wall_ms"]["mean"],
                poll_apply_ms=data["async"]["poll_apply_ms_per_request"],
                restore_host_ms_per_request=full["restore_ms"] / len(rows)
                if full
                else None,
                full_factor=full,
                repeat_deep_misses=repeat_misses,
                blocks={
                    f"{a}-{b - 1}": dict(
                        ttft_ms=statistics.mean(r["ttft_ms"] for r in rows[a:b]),
                        active_tokens=statistics.mean(
                            r["prompt_tokens"] - r["cached_tokens"] for r in rows[a:b]
                        ),
                    )
                    for a, b in ((0, 32), (32, 64), (64, 128), (128, 256))
                },
            )
        for mode in ("legacy", "direct"):
            assert [r["original_index"] for r in requests[mode]] == [
                r["original_index"] for r in requests["state"]
            ]
        report["rounds"][repeat] = dict(
            methods=entries,
            direct_vs_legacy_ttft_reduction_pct=100
            * (
                1
                - entries["direct"]["ttft_ms"]["mean"]
                / entries["legacy"]["ttft_ms"]["mean"]
            ),
            direct_vs_state_ttft_reduction_pct=100
            * (
                1
                - entries["direct"]["ttft_ms"]["mean"]
                / entries["state"]["ttft_ms"]["mean"]
            ),
            cached_token_differences_direct_legacy=sum(
                a["cached_tokens"] != b["cached_tokens"]
                for a, b in zip(requests["direct"], requests["legacy"])
            ),
            output_differences_direct_legacy=sum(
                a["output_token_ids"] != b["output_token_ids"]
                for a, b in zip(requests["direct"], requests["legacy"])
            ),
            output_differences_direct_state=sum(
                a["output_token_ids"] != b["output_token_ids"]
                for a, b in zip(requests["direct"], requests["state"])
            ),
            tp_versions_layouts_and_payload_counts_match=True,
        )
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for repeat, data in report["rounds"].items():
        print(repeat, json.dumps(data))


if __name__ == "__main__":
    main()
