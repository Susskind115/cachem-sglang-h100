"""Summarize request lengths and logged prefill batch sizes without rerunning serving."""

import argparse
import json
from pathlib import Path


def summarize_prefill_tokens(rows, graph):
    batches = graph["batches"]
    prompt_total = sum(row["prompt_tokens"] for row in rows)
    active_total = sum(row["prompt_tokens"] - row["cached_tokens"] for row in rows)
    batch_raw_total = sum(batch["new_tokens"] for batch in batches)
    # Bucket sizes come from the launch configuration and logged graph decisions.
    # Eager batches use their raw lengths. This is not a kernel FLOP measurement.
    executed_total = sum(
        batch["graph_bucket"]
        if batch["graph_bucket"] is not None
        else batch["new_tokens"]
        for batch in batches
    )
    assert batch_raw_total == graph["raw_tokens_total"]
    assert executed_total == graph["graph_executed_tokens_total"]
    return {
        "requests": len(rows),
        "prompt_tokens_per_request_mean": prompt_total / len(rows) if rows else None,
        "active_tokens_per_request_mean": active_total / len(rows) if rows else None,
        "active_tokens_total": active_total,
        "prefill_batches": len(batches),
        "requests_per_prefill_batch_mean": sum(b["new_sequences"] for b in batches)
        / len(batches)
        if batches
        else None,
        "raw_tokens_per_prefill_batch_mean": batch_raw_total / len(batches)
        if batches
        else None,
        "executed_tokens_per_prefill_batch_mean": executed_total / len(batches)
        if batches
        else None,
        "executed_tokens_total": executed_total,
        "logged_active_tokens_match_request_total": batch_raw_total == active_total,
        "by_role": {
            role: {
                "requests": len(selected),
                "active_tokens_per_request_mean": sum(
                    r["prompt_tokens"] - r["cached_tokens"] for r in selected
                )
                / len(selected),
            }
            for role in sorted({row.get("role", "unspecified") for row in rows})
            if (
                selected := [
                    row for row in rows if row.get("role", "unspecified") == role
                ]
            )
        },
        "definitions": {
            "active_tokens": "prompt_tokens minus cached_tokens; excludes Factor restore work and graph padding",
            "raw_batch_tokens": "logged #new-token summed across requests in each prefill batch",
            "executed_batch_tokens": "configured graph bucket size, or raw length for eager; not FLOPs",
            "scope": "measured request window, including initial source and producer; excludes server warmup",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    for path in parser.parse_args().results:
        result = json.loads(path.read_text())
        result["prefill_tokens"] = summarize_prefill_tokens(
            result["rows"], result["prefill_graph"]
        )
        assert result["prefill_tokens"]["logged_active_tokens_match_request_total"]
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"path": str(path), **result["prefill_tokens"]}, indent=2))


if __name__ == "__main__":
    main()
