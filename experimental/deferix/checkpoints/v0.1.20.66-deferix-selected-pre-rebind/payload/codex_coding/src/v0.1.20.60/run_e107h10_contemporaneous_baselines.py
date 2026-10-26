"""One cold, unprofiled rate-4 serving point for each missing control."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

SRC = Path(__file__).resolve().parents[1]
for version in ("v0.1.20.54", "v0.1.20.55", "v0.1.20.56",
                "v0.1.20.58", "v0.1.20.59"):
    sys.path.insert(0, str(SRC / version))

from prefill_graph_log import load_prefill_graph_config, parse_prefill_batches
from run_e107h2_shadow_multi_state_rate4 import (
    ARRIVAL_SEED, PORT, RATE, WORKLOAD, group_jobs,
    launch as launch_state, stop, summarize, wait_health, wait_until_ready,
)
from run_e107h2d_paired_attribution import submit

ROOT = Path(__file__).resolve().parents[3]
BASELINE_PY = Path("/home/wuhang/miniconda3/envs/basecachem/bin/python")
BASELINE_LAUNCHER = SRC / "v0.1.20.54/launch_tp4_baseline_server.py"
MODEL = Path("/home/wuhang/models/Qwen3.5-35B-A3B")
DEFAULT_OUTPUT = ROOT / "codex_coding/results/v0.1.20.60/e107h10_baselines"


def snapshot() -> dict:
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader"], text=True,
        ),
        "cpu_load": Path("/proc/loadavg").read_text().strip(),
        "git_heads": {
            name: subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT / name, text=True,
            ).strip()
            for name in ("main_lib/sglang", "lib_cite/sglang-baseline")
        },
    }


def launch_baseline(server_dir: Path) -> None:
    server_dir.mkdir(parents=True, exist_ok=False)
    argv = [
        str(BASELINE_PY), str(BASELINE_LAUNCHER),
        "--model-path", str(MODEL), "--port", str(PORT),
        "--max-running-requests", "128", "--max-mamba-cache-size", "128",
        "--max-total-tokens", "524288", "--chunked-prefill-size", "8192",
        "--enable-request-time-stats-logging", "--output-dir", str(server_dir),
    ]
    with (server_dir / "launch_driver.log").open("w", encoding="utf-8") as log:
        subprocess.run(argv, cwd=ROOT, check=True, stdout=log,
                       stderr=subprocess.STDOUT)


async def run(
    system: str, output_dir: Path, *, allow_smallest_bucket_padding: bool = False,
) -> None:
    if system == "sglang" and allow_smallest_bucket_padding:
        raise RuntimeError("Readonly SGLang does not support this option; use its native configuration")
    if os.environ.get("CONVREPLAY_NSYS_OUTPUT"):
        raise RuntimeError("Profiled runs cannot serve as latency baselines")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    os.environ["CONVREPLAY_ATTRIBUTION"] = "1"
    os.environ.pop("CONVREPLAY_DIAG", None)
    workload = json.loads(WORKLOAD.read_text(encoding="utf-8"))
    excluded = {int(g[0]["original_index"]) for g in group_jobs(workload["jobs"])}
    jobs = [j for j in workload["jobs"] if int(j["original_index"]) not in excluded]
    if len(jobs) != 188:
        raise RuntimeError(f"Unexpected workload size: {len(jobs)}")
    (output_dir / "snapshot_before.json").write_text(
        json.dumps(snapshot(), indent=2) + "\n", encoding="utf-8",
    )
    server_dir = output_dir / "server"
    if system == "sglang":
        launch_baseline(server_dir)
    else:
        launch_state(server_dir, kmax=4, state_only=True,
                     allow_smallest_bucket_padding=allow_smallest_bucket_padding)
    try:
        wait_until_ready(server_dir)
        server_log = server_dir / "server.log"
        graph_config = load_prefill_graph_config(server_log)
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=384, limit_per_host=0,
                                           force_close=True),
            trust_env=False,
            timeout=aiohttp.ClientTimeout(total=1800),
        ) as session:
            await wait_health(session, f"http://127.0.0.1:{PORT}")
            start = server_log.stat().st_size
            rows, wall_ms = await submit(
                session, jobs, {int(j["original_index"]): [] for j in jobs},
                "empty",
            )
            await asyncio.sleep(0.5)
            end = server_log.stat().st_size
    finally:
        stop(server_dir)
    graph = parse_prefill_batches(server_log, start, end, graph_config["buckets"])
    text = server_log.read_bytes()[start:end].decode(errors="replace")
    validations = {
        "requests": len(rows) == 188,
        "prefill_graph_enabled": graph["graph_batch_count"] > 0,
        "no_factor_publications": "ConvReplay Factor published" not in text,
    }
    report = {
        "stage": "v0.1.20.60", "system": system,
        "contract": {
            "workload": str(WORKLOAD), "model": str(MODEL), "tp": 4,
            "devices": "4,5,6,7", "rate": RATE, "seed": ARRIVAL_SEED,
            "runs": 1, "measured_requests": 188, "setup_producers": 0,
            "request_time_stats_logging": True,
            "allow_smallest_bucket_padding": allow_smallest_bucket_padding,
            "tree_routes": "online-default" if system == "state_only" else None,
            "profiler": False, "kmax": 4 if system == "state_only" else None,
        },
        "summary": summarize(rows, RATE, wall_ms, 500.0),
        "prefill_graph": graph, "server_log_window": {"start": start, "end": end},
        "full_prefill_graph_coverage": graph["batch_count"] == graph["graph_batch_count"],
        "validation": validations, "rows": rows,
    }
    (output_dir / "result.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    (output_dir / "snapshot_after.json").write_text(
        json.dumps(snapshot(), indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"system": system, "summary": report["summary"],
                      "validation": validations}, indent=2), flush=True)
    if not all(validations.values()):
        raise RuntimeError(f"Serving validation failed: {validations}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=("sglang", "state_only"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-smallest-bucket-padding", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.system, (args.output_dir or
                    DEFAULT_OUTPUT / args.system).resolve(),
                    allow_smallest_bucket_padding=args.allow_smallest_bucket_padding))
