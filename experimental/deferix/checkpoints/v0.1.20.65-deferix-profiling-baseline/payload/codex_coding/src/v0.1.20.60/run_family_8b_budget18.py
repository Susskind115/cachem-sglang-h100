"""Cold Family 8B: eight independent reuse trees sharing 18 State equivalents."""

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
for version in ("54", "55", "56", "57", "58", "59", "60"):
    sys.path.insert(0, str(ROOT / f"codex_coding/src/v0.1.20.{version}"))

import aiohttp
from run_e67_all_concurrent_family_b import make_consumers
from run_e107h2_shadow_multi_state_rate4 import summarize, PORT, ARRIVAL_SEED
from run_e107h2d_paired_attribution import submit
from prefill_graph_log import load_prefill_graph_config, parse_prefill_batches
from prefill_token_metrics import summarize_prefill_tokens
from run_e107h10_contemporaneous_baselines import snapshot

OUT = ROOT / "codex_coding/results/v0.1.20.60/p4_family_8b_budget18"
SOURCE = (
    ROOT
    / "codex_coding/results/v0.1.20.52/full_model_scale_probe/workload_loogle_longdep.json"
)
RATE = 4
BUDGET = 18
ORDER_SEED = 9401
REFRESH_INTERVAL = 1
GLOBAL_ALLOCATOR = "dp"


def lcp(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def make_workload():
    document = json.loads(SOURCE.read_text())
    original = next(
        j["tokens"]
        for j in document["jobs"]
        if j.get("comb_group_id") == "loogle-longdep-scale-probe"
    )
    bases, offsets = [], []
    for offset in range(0, len(original) - 511, 512):
        candidate = original[offset : offset + 512]
        if all(lcp(candidate, b) < 256 for b in bases):
            bases.append(candidate)
            offsets.append(offset)
        if len(bases) == 8:
            break
    assert len(bases) == 8
    families = []
    for family, base in enumerate(bases):
        consumers = make_consumers(base, list(range(336, 449, 16)), 64, 16)
        random.Random(ORDER_SEED + family).shuffle(consumers)
        jobs = [
            dict(role="source", endpoint=320, tokens=base[:320]),
            dict(role="producer", endpoint=448, tokens=base[:448]),
        ]
        for endpoint, consumer, tokens in consumers:
            assert tokens[endpoint] != base[endpoint]
            jobs.append(
                dict(
                    role="consumer", endpoint=endpoint, consumer=consumer, tokens=tokens
                )
            )
        families.append(jobs)
    rng = random.Random(ORDER_SEED)
    jobs = []
    for ordinal in range(130):
        order = list(range(8))
        rng.shuffle(order)
        for family in order:
            jobs.append(
                {
                    **families[family][ordinal],
                    "family": family,
                    "family_ordinal": ordinal,
                    "original_index": len(jobs),
                }
            )
    assert len(jobs) == 1040 and len({tuple(j["tokens"]) for j in jobs}) == 1040
    return {
        "contract": {
            "name": "Family 8B",
            "families": 8,
            "requests": 1040,
            "requests_per_family": 130,
            "rate_global": RATE,
            "order_seed": ORDER_SEED,
            "arrival_seed": ARRIVAL_SEED,
            "budget_state_equivalents": BUDGET,
            "min_join_tokens": 256,
            "source": str(SOURCE),
            "source_offsets": offsets,
            "pairwise_lcp": [[lcp(a, b) for b in bases] for a in bases],
            "family_shape": {
                "source": 320,
                "producer": 448,
                "consumer_endpoints": list(range(336, 449, 16)),
                "suffix_tokens": 64,
                "consumers_per_endpoint": 16,
            },
            "cold_start": True,
            "business_warmup_requests": 0,
            "max_running_requests": 8,
        },
        "jobs": jobs,
    }


def set_arg(argv, name, value):
    if name in argv:
        argv[argv.index(name) + 1] = str(value)
    else:
        argv.extend([name, str(value)])


def launch(system, server):
    assert not server.exists()
    server.mkdir(parents=True)
    template = (
        ROOT
        / "codex_coding/results/v0.1.20.60/e107h18_family_b_cold_rate32/sglang/server/launch.json"
        if system == "sglang"
        else ROOT
        / "codex_coding/results/v0.1.20.60/p3_step6_factor_transition/serving/deferix/server/launch.json"
    )
    receipt = json.loads(template.read_text())
    argv = list(receipt["argv"])
    set_arg(argv, "--port", PORT)
    set_arg(argv, "--max-running-requests", 8)
    set_arg(argv, "--max-mamba-cache-size", 18 if system == "sglang" else 128)
    if "--skip-server-warmup" not in argv:
        argv.append("--skip-server-warmup")
    if system != "sglang":
        set_arg(argv, "--convreplay-online-min-join-tokens", 256)
        set_arg(argv, "--convreplay-materialized-state-capacity", 18)
        set_arg(argv, "--convreplay-factor-pool-pages", 144)
        set_arg(argv, "--convreplay-online-cache-budget", 18)
        set_arg(argv, "--convreplay-online-global-allocator", GLOBAL_ALLOCATOR)
        set_arg(argv, "--convreplay-online-refresh-interval", REFRESH_INTERVAL)
        set_arg(argv, "--convreplay-online-refresh-warmup-requests", 8)
        if system == "state_only":
            argv.append("--convreplay-online-state-only")
    environment = {
        **os.environ,
        **receipt["environment"],
        "CUDA_VISIBLE_DEVICES": "4,5,6,7",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CONVREPLAY_ATTRIBUTION": "1",
        "OMP_NUM_THREADS": "4",
    }
    for flag in (
        "CONVREPLAY_NSYS_OUTPUT",
        "CONVREPLAY_DIAG",
        "CONVREPLAY_SKIP_FACTOR_INSTALL",
    ):
        if environment.get(flag):
            raise RuntimeError(f"Unexpected override {flag}")
    repo = ROOT / (
        "lib_cite/sglang-baseline" if system == "sglang" else "main_lib/sglang"
    )
    with (server / "server.log").open("x") as log:
        process = subprocess.Popen(
            argv,
            cwd=repo,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (server / "server.pid").write_text(str(process.pid) + "\n")
    (server / "launch.json").write_text(
        json.dumps(
            {
                "argv": argv,
                "environment": {k: environment[k] for k in receipt["environment"]},
                "repository": str(repo),
                "pid": process.pid,
                "head": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=repo, text=True
                ).strip(),
                "budget_note": "18 shared active/tracking/cache Mamba slots"
                if system == "sglang"
                else "18 persistent State equivalents; active/tracking separate",
            },
            indent=2,
        )
        + "\n"
    )
    return process


async def wait_ready_without_observation(server, process):
    started = time.monotonic()
    while time.monotonic() - started < 900:
        log = (server / "server.log").read_text(errors="replace")
        if "The server is fired up and ready to roll!" in log:
            return
        if process.poll() is not None:
            raise RuntimeError(log[-6000:])
        await asyncio.sleep(1)
    raise TimeoutError("Server readiness timed out")


async def stop_process(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        await asyncio.to_thread(process.wait, timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        await asyncio.to_thread(process.wait, timeout=10)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


async def run_point(system, workload):
    output = OUT / system
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshot_before.json").write_text(
        json.dumps(snapshot(), indent=2) + "\n"
    )
    server = output / "server"
    process = launch(system, server)
    try:
        await wait_ready_without_observation(server, process)
        log = server / "server.log"
        config = load_prefill_graph_config(log)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=1800),
            trust_env=False,
            connector=aiohttp.TCPConnector(
                limit=1100, limit_per_host=0, force_close=True
            ),
        ) as session:
            # Exercise request plumbing without adding business-family statistics.
            warmup = [j["tokens"] for j in workload["jobs"] if j["role"] == "producer"][
                0
            ]
            async with session.post(
                f"http://127.0.0.1:{PORT}/generate",
                json={
                    "input_ids": warmup,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 1,
                        "ignore_eos": True,
                        "custom_params": {
                            "convreplay_disable_online_observation": True
                        },
                    },
                },
            ) as response:
                response.raise_for_status()
                await response.read()
            async with session.get(f"http://127.0.0.1:{PORT}/flush_cache") as response:
                response.raise_for_status()
                await response.read()
            start = log.stat().st_size
            rows, wall = await submit(
                session,
                workload["jobs"],
                {j["original_index"]: [] for j in workload["jobs"]},
                "factor",
                rate=RATE,
            )
            await asyncio.sleep(0.5)
            end = log.stat().st_size
    finally:
        await stop_process(process)
    for row, job in zip(rows, workload["jobs"]):
        row.update(
            {key: job[key] for key in ("family", "family_ordinal", "role", "endpoint")}
        )
    text = log.read_bytes()[start:end].decode(errors="replace")
    graph = parse_prefill_batches(log, start, end, config["buckets"])
    budget = [
        tuple(map(int, v))
        for v in re.findall(
            r"TP0\] ConvReplay budget snapshot budget=(\d+) states=(\d+) factor_pages=(\d+) hot_frames=(\d+)",
            text,
        )
    ]
    plans = [
        tuple(map(int, v))
        for v in re.findall(
            r"TP0\] ConvReplay online plan generation=(\d+) groups=(\d+) factor_groups=(\d+) families=(\d+)",
            text,
        )
    ]
    solver = [
        float(v)
        for v in re.findall(
            r"TP0\] ConvReplay online plan .*planner_cpu_ms=([\d.]+)", text
        )
    ]
    native = [
        int(v)
        for v in re.findall(
            r"TP0\] ConvReplay bounded publication native_states=(\d+)", text
        )
    ]
    factor_actions = re.findall(
        r"TP0\] ConvReplay Factor lifecycle action=(\w+) group=(\S+) source=(\d+) stop=(\d+) generation=(\d+)",
        text,
    )
    state_actions = re.findall(r"TP0\] ConvReplay State lifecycle action=(\w+)", text)
    logical = re.findall(
        r"TP0\] ConvReplay tree logical State route group=(\S+) source=(\d+) endpoint=(\d+) stop=(\d+)",
        text,
    )
    result = {
        "contract": workload["contract"],
        "system": system,
        "summary": summarize(rows, RATE, wall, 500),
        "rows": rows,
        "prefill_tokens": summarize_prefill_tokens(rows, graph),
        "prefill_graph": graph,
        "log_window": {"start": start, "end": end},
        "budget_snapshots": budget,
        "plans": plans,
        "factor_actions": factor_actions,
        "state_action_counts": dict(Counter(state_actions)),
        "factor_action_counts": dict(Counter(a[0] for a in factor_actions)),
        "logical_routes": logical,
        "planner_cpu_mean_ms": statistics.mean(solver) if solver else None,
        "planner_cpu_max_ms": max(solver) if solver else None,
        "budget_peak_units": max((s + p / 8 for _, s, p, _ in budget), default=None),
        "native_retained_state_peak": max(native, default=None),
        "phases": {
            name: {
                "requests": len(selected),
                "active_tokens_mean": statistics.mean(
                    r["prompt_tokens"] - r["cached_tokens"] for r in selected
                ),
                "ttft_mean_ms": statistics.mean(r["e2e_latency_ms"] for r in selected),
            }
            for name, selected in (
                ("early", [r for r in rows if r["family_ordinal"] < 32]),
                ("late", [r for r in rows if r["family_ordinal"] >= 32]),
            )
        },
        "limitations": [
            "Single cold rate4 run; known output precision discrepancies remain deferred.",
            "SGLang reference has 18 total Mamba slots including active/tracking. It is not an exactly equal persistent-budget comparison.",
            "State-only/DefeRix use equal 18-unit dominant-payload arenas; small ConvWindow/gate sidecars and active workspace are separate.",
        ],
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "system": system,
                "summary": result["summary"],
                "solver_ms": result["planner_cpu_mean_ms"],
                "factors": result["factor_action_counts"],
                "routes": len(logical),
                "peak_units": result["budget_peak_units"],
            }
        ),
        flush=True,
    )
    assert len(rows) == 1040
    if system != "sglang":
        assert plans and plans[-1][3] == 8, plans[-1:]
        assert budget and max(s + p / 8 for _, s, p, _ in budget) <= 18
        assert native and max(native) == 0


def compare():
    results = {
        system: json.loads((OUT / system / "result.json").read_text())
        for system in ("sglang", "state_only", "deferix")
    }
    report = {
        system: {
            "summary": r["summary"],
            "prefill_tokens": r["prefill_tokens"],
            "phases": r["phases"],
            "planner_cpu_mean_ms": r["planner_cpu_mean_ms"],
            "factor_action_counts": r["factor_action_counts"],
            "logical_routes": len(r["logical_routes"]),
            "budget_peak_units": r["budget_peak_units"],
        }
        for system, r in results.items()
    }
    report["output_token_differences_vs_sglang"] = {
        system: sum(
            a["output_token_ids"] != b["output_token_ids"]
            for a, b in zip(r["rows"], results["sglang"]["rows"])
        )
        for system, r in results.items()
        if system != "sglang"
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


async def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    workload = make_workload()
    workload["contract"]["tokens_sha256"] = hashlib.sha256(
        json.dumps(workload["jobs"], sort_keys=True).encode()
    ).hexdigest()
    (OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
    print(json.dumps(workload["contract"], indent=2), flush=True)
    if args.prepare_only:
        return
    for system in args.systems:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", PORT))
        (OUT / "status.json").write_text(
            json.dumps({"system": system, "status": "running"}) + "\n"
        )
        try:
            await run_point(system, workload)
        except BaseException as error:
            (OUT / "status.json").write_text(
                json.dumps({"system": system, "status": "failed", "error": repr(error)})
                + "\n"
            )
            raise
    (OUT / "status.json").write_text(
        json.dumps({"status": "completed", "systems": args.systems}) + "\n"
    )
    if all(
        (OUT / system / "result.json").exists()
        for system in ("sglang", "state_only", "deferix")
    ):
        compare()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--refresh-interval", type=int, default=1)
    parser.add_argument("--global-allocator", choices=("dp", "greedy"), default="dp")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=("sglang", "state_only", "deferix"),
        default=["sglang", "state_only", "deferix"],
    )
    args = parser.parse_args()
    OUT = args.output_dir
    REFRESH_INTERVAL = args.refresh_interval
    GLOBAL_ALLOCATOR = args.global_allocator
    asyncio.run(main(args))
