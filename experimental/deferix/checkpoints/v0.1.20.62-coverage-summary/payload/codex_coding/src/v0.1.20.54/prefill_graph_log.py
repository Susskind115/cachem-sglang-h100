"""Parse SGLang prefill CUDA Graph decisions from a bounded log segment."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PREFILL_BATCH_RE = re.compile(
    r"Prefill batch(?: \[\d+\])?, "
    r"#new-seq: (?P<new_sequences>\d+), "
    r"#new-token: (?P<new_tokens>\d+), "
    r"#cached-token: (?P<cached_tokens>\d+), .*?"
    r"cuda graph: (?P<cuda_graph>True|False),"
)


def load_prefill_graph_config(server_log: Path) -> dict:
    launch_path = server_log.parent / "launch.json"
    launch = json.loads(launch_path.read_text())
    argv = launch["argv"]
    enabled = "--disable-prefill-cuda-graph" not in argv
    buckets = launch.get("prefill_cuda_graph_buckets")
    if buckets is None and "--cuda-graph-bs-prefill" in argv:
        index = argv.index("--cuda-graph-bs-prefill") + 1
        buckets = []
        while index < len(argv) and not argv[index].startswith("--"):
            buckets.append(int(argv[index]))
            index += 1
    return {
        "enabled": enabled,
        "backend": (
            argv[argv.index("--cuda-graph-backend-prefill") + 1]
            if "--cuda-graph-backend-prefill" in argv
            else "disabled"
        ),
        "buckets": sorted(int(bucket) for bucket in (buckets or [])),
        "launch_path": str(launch_path),
    }


def _bucket_for(tokens: int, buckets: list[int]) -> int | None:
    return next((bucket for bucket in buckets if bucket >= tokens), None)


def parse_prefill_batches(
    server_log: Path,
    start_offset: int,
    end_offset: int,
    buckets: list[int],
) -> dict:
    text = server_log.read_bytes()[start_offset:end_offset].decode(errors="replace")
    batches = []
    for match in PREFILL_BATCH_RE.finditer(text):
        row = {
            "new_sequences": int(match.group("new_sequences")),
            "new_tokens": int(match.group("new_tokens")),
            "cached_tokens": int(match.group("cached_tokens")),
            "cuda_graph": match.group("cuda_graph") == "True",
        }
        row["graph_bucket"] = (
            _bucket_for(row["new_tokens"], buckets) if row["cuda_graph"] else None
        )
        row["graph_padding_tokens"] = (
            row["graph_bucket"] - row["new_tokens"]
            if row["graph_bucket"] is not None
            else 0
        )
        batches.append(row)

    graph_buckets = Counter(
        row["graph_bucket"] for row in batches if row["graph_bucket"] is not None
    )
    raw_tokens = Counter(row["new_tokens"] for row in batches)
    return {
        "start_offset": start_offset,
        "end_offset": end_offset,
        "batch_count": len(batches),
        "graph_batch_count": sum(row["cuda_graph"] for row in batches),
        "eager_batch_count": sum(not row["cuda_graph"] for row in batches),
        "raw_tokens_total": sum(row["new_tokens"] for row in batches),
        "graph_executed_tokens_total": sum(
            row["graph_bucket"] if row["graph_bucket"] is not None else row["new_tokens"]
            for row in batches
        ),
        "graph_padding_tokens_total": sum(
            row["graph_padding_tokens"] for row in batches
        ),
        "raw_token_histogram": {
            str(key): value for key, value in sorted(raw_tokens.items())
        },
        "graph_bucket_histogram": {
            str(key): value for key, value in sorted(graph_buckets.items())
        },
        "batches": batches,
    }
