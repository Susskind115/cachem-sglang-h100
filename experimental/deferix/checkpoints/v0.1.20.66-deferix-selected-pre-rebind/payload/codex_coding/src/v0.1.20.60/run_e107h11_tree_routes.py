"""Measure one cold online lane with UnifiedTree selecting the restore boundary."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import aiohttp

from run_e107h10_contemporaneous_baselines import ROOT, snapshot
from prefill_graph_log import load_prefill_graph_config, parse_prefill_batches
from run_e107h2_shadow_multi_state_rate4 import (
    ARRIVAL_SEED, PORT, RATE, WORKLOAD, group_jobs,
    launch, stop, summarize, wait_health, wait_until_ready,
)
from run_e107h2d_paired_attribution import submit

OUTPUT = ROOT / "codex_coding/results/v0.1.20.60/e107h11_tree_routes_once"
OLD = ROOT / (
    "codex_coding/results/v0.1.20.59/"
    "e107h7_after_other_gpu_stopped/eager_once/result.json"
)


async def run(
    output: Path, *, allow_smallest_bucket_padding: bool = False,
    skip_eager_materialize: bool = False,
) -> None:
    for flag in ("CONVREPLAY_NSYS_OUTPUT", "CONVREPLAY_SKIP_FACTOR_INSTALL",
                 "CONVREPLAY_SKIP_EAGER_FACTOR_MATERIALIZATION"):
        if os.environ.get(flag):
            raise RuntimeError(f"Unexpected experiment override: {flag}")
    output.mkdir(parents=True, exist_ok=False)
    os.environ["CONVREPLAY_ATTRIBUTION"] = "1"
    if skip_eager_materialize:
        os.environ["CONVREPLAY_SKIP_EAGER_FACTOR_MATERIALIZATION"] = "1"
    os.environ.pop("CONVREPLAY_DIAG", None)
    workload = json.loads(WORKLOAD.read_text(encoding="utf-8"))
    excluded = {int(g[0]["original_index"]) for g in group_jobs(workload["jobs"])}
    jobs = [j for j in workload["jobs"] if int(j["original_index"]) not in excluded]
    assert len(jobs) == 188
    contract = {
        "model": "Qwen3.5-35B-A3B", "tp": 4, "devices": "4,5,6,7",
        "rate": RATE, "seed": ARRIVAL_SEED, "kmax": 4, "runs": 1,
        "factor_enabled": True, "tree_routes": "online-default",
        "allow_smallest_bucket_padding": allow_smallest_bucket_padding,
        "skip_eager_materialize": skip_eager_materialize,
        "request_time_stats_logging": True, "setup_producers": 0,
        "route_policy": "deepest available physical or logical State in UnifiedTree",
        "source_diff_sha256": hashlib.sha256(subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=ROOT / "main_lib/sglang",
        )).hexdigest(),
    }
    (output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    (output / "snapshot_before.json").write_text(json.dumps(snapshot(), indent=2) + "\n")
    server = output / "server"
    launch(server, kmax=4, state_only=False,
           allow_smallest_bucket_padding=allow_smallest_bucket_padding)
    try:
        wait_until_ready(server)
        log = server / "server.log"
        config = load_prefill_graph_config(log)
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=384, limit_per_host=0, force_close=True),
            trust_env=False, timeout=aiohttp.ClientTimeout(total=1800),
        ) as session:
            await wait_health(session, f"http://127.0.0.1:{PORT}")
            start = log.stat().st_size
            rows, wall = await submit(
                session, jobs, {int(j["original_index"]): [] for j in jobs}, "factor",
            )
            await asyncio.sleep(0.5)
            end = log.stat().st_size
    finally:
        stop(server)
    text = log.read_bytes()[start:end].decode(errors="replace")
    graph = parse_prefill_batches(log, start, end, config["buckets"])
    logical = [
        {"group": g, "source": int(s), "endpoint": int(p), "stop": int(r)}
        for g, s, p, r in re.findall(
            r"TP0\] ConvReplay tree logical State route group=(\S+) source=(\d+) "
            r"endpoint=(\d+) stop=(\d+)", text,
        )
    ]
    old = json.loads(OLD.read_text(encoding="utf-8"))
    old_rows = {int(row["original_index"]): row for row in old["rows"]}
    validation = {
        "requests": len(rows) == 188,
        "graph_enabled": graph["graph_batch_count"] > 0,
        "no_legacy_preselection": "TP0] ConvReplay natural route candidate" not in text,
        "physical_states_published_to_tree": "TP0] ConvReplay tree physical State registered" in text,
        "eager_materialization_matches_mode": (
            ("TP0] ConvReplay materialized planned endpoint=" in text)
            == (not skip_eager_materialize)
        ),
    }
    report = {
        "stage": "v0.1.20.60", "experiment": "E107H.11 UnifiedTree-only online routes",
        "contract": contract, "summary": summarize(rows, RATE, wall, 500.0),
        "prefill_graph": graph, "validation": validation, "rows": rows,
        "server_log_window": {"start": start, "end": end},
        "logical_routes": logical,
        "factor_publications_tp0": text.count("TP0] ConvReplay Factor published"),
        "physical_tree_publications_tp0": text.count("TP0] ConvReplay tree physical State registered"),
        "token_mismatches_vs_previous_deferix": [
            row["original_index"] for row in rows
            if row["output_token_ids"] != old_rows[int(row["original_index"])]["output_token_ids"]
        ],
        "reference": str(OLD),
        "limitation": "One diagnostic run. Previously identified precision issues remain deferred.",
    }
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "snapshot_after.json").write_text(json.dumps(snapshot(), indent=2) + "\n")
    print(json.dumps({"summary": report["summary"], "validation": validation,
                      "logical_routes": len(logical),
                      "factor_publications": report["factor_publications_tp0"],
                      "physical_tree_publications": report["physical_tree_publications_tp0"]}, indent=2))
    if not all(validation.values()):
        raise RuntimeError(f"Serving validation failed: {validation}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--allow-smallest-bucket-padding", action="store_true")
    parser.add_argument("--skip-eager-materialize", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.detach:
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--output-dir", str(output)]
        if args.allow_smallest_bucket_padding:
            command.append("--allow-smallest-bucket-padding")
        if args.skip_eager_materialize:
            command.append("--skip-eager-materialize")
        with output.with_suffix(".client.log").open("x") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        output.with_suffix(".client.pid").write_text(f"{process.pid}\n")
        print(json.dumps({"pid": process.pid, "argv": command}))
    else:
        asyncio.run(run(output,
                        allow_smallest_bucket_padding=args.allow_smallest_bucket_padding,
                        skip_eager_materialize=args.skip_eager_materialize))
