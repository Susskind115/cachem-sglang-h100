"""Cold online Family B at rate four, including both initial producers."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import aiohttp

from prefill_token_metrics import summarize_prefill_tokens

from run_e107h10_contemporaneous_baselines import ROOT, launch_baseline, snapshot
from prefill_graph_log import load_prefill_graph_config, parse_prefill_batches
from run_e107h2_shadow_multi_state_rate4 import (
    ARRIVAL_SEED, PORT, RATE, launch, stop, summarize, wait_health, wait_until_ready,
)
from run_e107h2d_paired_attribution import submit
from run_e67_all_concurrent_family_b import make_consumers

OUT = ROOT / "codex_coding/results/v0.1.20.60/e107h15_family_b_cold_rate4"
SOURCE = ROOT / "codex_coding/results/v0.1.20.52/full_model_scale_probe/workload_loogle_longdep.json"
ORDER_SEED = 9401
MIN_JOIN_TOKENS = 256


def make_workload():
    original = json.loads(SOURCE.read_text())
    job = next(j for j in original["jobs"] if j.get("comb_group_id") == "loogle-longdep-scale-probe")
    base = job["tokens"]
    endpoints = list(range(336, 449, 16))
    consumers = make_consumers(base, endpoints, 64, 16)
    random.Random(ORDER_SEED).shuffle(consumers)
    jobs = [
        {"original_index": 0, "role": "source", "endpoint": 320, "tokens": base[:320]},
        {"original_index": 1, "role": "producer", "endpoint": 448, "tokens": base[:448]},
    ]
    for endpoint, consumer, tokens in consumers:
        assert tokens[endpoint] != base[endpoint]
        jobs.append({"original_index": len(jobs), "role": "consumer", "endpoint": endpoint,
                     "consumer": consumer, "tokens": tokens})
    assert len(jobs) == 130
    assert len({tuple(j["tokens"]) for j in jobs}) == 130
    return {
        "contract": {
            "source": str(SOURCE), "order_seed": ORDER_SEED, "arrival_seed": ARRIVAL_SEED,
            "rate": RATE, "requests": len(jobs), "consumers": 128,
            "endpoints": endpoints, "suffix_tokens": 64, "consumers_per_endpoint": 16,
            "min_join_tokens": MIN_JOIN_TOKENS, "family_count_limit": None,
            "cache_budget_state_equivalents": 96,
            "initial_requests_charged": 2, "unmeasured_workload_warmup_requests": 0,
            "shared_first_tokens": 320,
        },
        "jobs": jobs,
    }


async def run_point(system, workload):
    rate = float(workload["contract"]["rate"])
    output = OUT / system
    output.mkdir(parents=True, exist_ok=False)
    os.environ["CONVREPLAY_ATTRIBUTION"] = "1"
    for flag in ("CONVREPLAY_SKIP_FACTOR_INSTALL", "CONVREPLAY_SKIP_EAGER_FACTOR_MATERIALIZATION",
                 "CONVREPLAY_DIAG", "CONVREPLAY_NSYS_OUTPUT"):
        if os.environ.get(flag):
            raise RuntimeError(f"Unexpected experiment override: {flag}")
    (output / "snapshot_before.json").write_text(json.dumps(snapshot(), indent=2) + "\n")
    server = output / "server"
    if system == "sglang":
        launch_baseline(server)
    else:
        launch(server, kmax=4, state_only=system == "state_only",
               allow_smallest_bucket_padding=True, min_join_tokens=MIN_JOIN_TOKENS)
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
            jobs = workload["jobs"]
            rows, wall = await submit(session, jobs, {j["original_index"]: [] for j in jobs}, "factor", rate=rate)
            await asyncio.sleep(0.5)
            end = log.stat().st_size
    finally:
        stop(server)
    for row, job in zip(rows, jobs):
        row["role"] = job["role"]
        row["endpoint"] = job["endpoint"]
    text = log.read_bytes()[start:end].decode(errors="replace")
    graph = parse_prefill_batches(log, start, end, config["buckets"])
    logical = [{"group": g, "source": int(s), "endpoint": int(p), "stop": int(r)}
               for g, s, p, r in re.findall(
                   r"TP0\] ConvReplay tree logical State route group=(\S+) source=(\d+) endpoint=(\d+) stop=(\d+)", text)]
    plans = [{"generation": int(g), "groups": int(n), "factor_groups": int(f), "families": int(fam)}
             for g, n, f, fam in re.findall(
                 r"TP0\] ConvReplay online plan generation=(\d+) groups=(\d+) factor_groups=(\d+) families=(\d+)", text)]
    validation = {
        "requests": len(rows) == 130,
        "first_two_requests_charged": [r["role"] for r in rows[:2]] == ["source", "producer"],
        "no_legacy_preselection": "TP0] ConvReplay natural route candidate" not in text,
    }
    result = {
        "stage": "v0.1.20.60", "experiment": f"Cold online Family B rate{rate:g}", "system": system,
        "contract": {**workload["contract"], "model": "Qwen3.5-35B-A3B", "tp": 4,
                     "devices": "4,5,6,7", "padding_override": system != "sglang",
                     "online_group_threshold": MIN_JOIN_TOKENS if system != "sglang" else None,
                     "request_time_stats_logging": True, "runs": 1,
                     "workload_sha256": hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()},
        "summary": summarize(rows, rate, wall, 500.0), "rows": rows,
        "prefill_graph": graph, "server_log_window": {"start": start, "end": end},
        "prefill_tokens": summarize_prefill_tokens(rows, graph),
        "logical_routes": logical, "online_plan_events": plans,
        "factor_publications_tp0": text.count("TP0] ConvReplay Factor published"),
        "physical_tree_publications_tp0": text.count("TP0] ConvReplay tree physical State registered"),
        "validation": validation,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "snapshot_after.json").write_text(json.dumps(snapshot(), indent=2) + "\n")
    print(json.dumps({"system": system, "summary": result["summary"], "logical_routes": len(logical),
                      "factor_publications": result["factor_publications_tp0"], "validation": validation}), flush=True)
    if not all(validation.values()):
        raise RuntimeError(validation)


async def run_all():
    workload = make_workload()
    (OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
    for system in ("sglang", "state_only", "deferix"):
        (OUT / "status.json").write_text(json.dumps({"status": "running", "system": system}) + "\n")
        try:
            await run_point(system, workload)
        except BaseException as error:
            (OUT / "status.json").write_text(json.dumps({"status": "failed", "system": system,
                                                        "error": repr(error)}) + "\n")
            raise
    (OUT / "status.json").write_text(json.dumps({"status": "completed"}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if args.detach:
        OUT.mkdir(parents=True, exist_ok=False)
        with (OUT / "driver.log").open("x") as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve())], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (OUT / "driver.pid").write_text(f"{child.pid}\n")
        print(json.dumps({"pid": child.pid, "output": str(OUT)}))
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        asyncio.run(run_all())
