"""Fixed quality-comb32 paired old/new State objective experiment."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess

import run_quality_full_baseline as baseline
import run_execution_warmup as warm

ROOT = baseline.ROOT
BASE = ROOT / "codex_coding/results/v0.1.20.62/factor_aware_planner"
LAUNCH = Path(__file__).with_name("launch_factor_aware_planner.py")
runner = warm.runner
MODE = None


def launch(folder, lane, profile, args):
    frozen = baseline.read_json(baseline.BASE / "rate32/full_factor_r1/state_plain/server/launch.json")
    argv = frozen["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(runner.h.runner.PORT)
    env = os.environ.copy()
    env.update(frozen["environment"])
    added = dict(FACTOR_MEMORY_METHOD="full_factor", FULL_FACTOR_CAPACITY="32768",
        FULL_FACTOR_EVICTION="lru", MEMORY_LOCAL_CAP="4", LONG_RESTORE_MODE="bucket8192",
        FACTOR_AWARE_MODE=MODE, FACTOR_AWARE_RECOVERY_COST=str(BASE / "recovery_cost.json"),
        FULL_FACTOR_COLD_TRACE="0", FULL_FACTOR_PROFILE="0", FULL_FACTOR_BATCH_REUSE="0",
        LIFECYCLE_OUTPUT=str(folder.parent), LIFECYCLE_INSTRUMENT="0", LIFECYCLE_NSYS="0",
        LIFECYCLE_REQUESTS="1024", PYTHONDONTWRITEBYTECODE="1")
    env.update(added)
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:" + env.get("PATH", "")
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", runner.h.runner.PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(argv, cwd=ROOT / "main_lib/sglang", env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    baseline.save_new(folder / "launch.json", dict(frozen, argv=argv, pid=process.pid,
        environment={k: env[k] for k in set(frozen["environment"]) | set(added)}))
    return process


async def main(args):
    global MODE
    current = baseline.contract()
    original = baseline.read_json(baseline.BASE / "configuration.json")
    assert {k: v for k, v in current.items() if k != "receipt"} == {
        k: v for k, v in original.items() if k != "receipt"}
    costs = BASE / "recovery_cost.json"
    if not costs.is_file():
        raise FileNotFoundError(costs)
    sources = [Path(__file__), LAUNCH, costs,
        *[Path(__file__).with_name(name) for name in
          ("factor_aware_async.py", "factor_aware_coverage.py", "factor_aware_value.py")],
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_ab_planner.py"]
    config = dict(rate=32, requests=1024, rounds=2, modes=["prefill", "factor"],
        state_slots=16, factor_tokens=32768, restore_mode="bucket8192", prior_strength=4,
        source_contract=str(baseline.BASE / "configuration.json"),
        baseline_receipt=current["receipt"],
        source_changes_since_original={k: dict(before=v, now=current["receipt"]["sources"][k])
            for k, v in original["receipt"]["sources"].items()
            if v != current["receipt"]["sources"][k]},
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        limits=["B1 standalone recovery cost is a surrogate, not a batch-aware TTFT predictor.",
                "Both modes build live coverage snapshots and collect lightweight host route facts.",
                "Only Factor-aware mode depends on coverage and rejects invalidated snapshot witnesses.",
                "No shared-pool integration, identity-lifecycle repair, prior or cadence change."])
    output = BASE / "serving"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "configuration.json").exists():
        baseline.verify_existing(output / "configuration.json", config)
    else:
        baseline.save_new(output / "configuration.json", config)
    jobs = baseline.load_jobs()
    original_launch, original_send, original_out = runner.launch, runner.h.runner.send, runner.OUT
    for repeat in (1, 2):
        for mode in config["modes"] if repeat == 1 else reversed(config["modes"]):
            if repeat not in args.rounds or mode not in args.modes:
                continue
            MODE = mode
            folder = output / f"{mode}_r{repeat}"
            status = folder / "state_plain/status.json"
            if status.exists() and baseline.read_json(status)["status"] == "completed":
                print("SKIP", folder.name, flush=True)
                continue
            folder.mkdir(exist_ok=False)

            async def send(session, job, rid, *pos, **kwargs):
                if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                    job = baseline.control_job(jobs)
                row = await original_send(session, job, rid, *pos, **kwargs)
                if rid == "warmup_lifecycle":
                    await warm.prime(session, folder / "execution_warmup.json")
                return row

            runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
            print("BEGIN", folder.name, flush=True)
            try:
                with baseline.clean_environment("full_factor"):
                    await runner.run("state", False,
                        argparse.Namespace(requests=1024, rate=32, only="plain", port_base=31940),
                        jobs, baseline.offsets_for(32))
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = original_launch, original_send, original_out
            print("DONE", folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, nargs="+", choices=(1, 2), default=[1, 2])
    parser.add_argument("--modes", nargs="+", choices=("prefill", "factor"), default=["prefill", "factor"])
    asyncio.run(main(parser.parse_args()))
