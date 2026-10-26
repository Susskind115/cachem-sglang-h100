"""One unchanged quality-comb32 Factor-aware diagnostic run, fixed seed/order."""

import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import socket
import subprocess

import run_quality_full_baseline as baseline
import run_execution_warmup as warm

ROOT = baseline.ROOT
BASE = ROOT / "codex_coding/results/v0.1.20.62/factor_timeline"
LAUNCH = Path(__file__).with_name("launch_factor_timeline.py")
runner = warm.runner


def launch(folder, lane, profile, args):
    frozen = baseline.read_json(ROOT / "codex_coding/results/v0.1.20.62/factor_aware_planner/serving/factor_r1/state_plain/server/launch.json")
    argv = frozen["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(runner.h.runner.PORT)
    env = os.environ.copy()
    env.update(frozen["environment"])
    env.update(LIFECYCLE_OUTPUT=str(folder.parent), PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:" + env.get("PATH", "")
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", runner.h.runner.PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(argv, cwd=ROOT / "main_lib/sglang", env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    baseline.save_new(folder / "launch.json", dict(frozen, argv=argv, pid=process.pid,
        environment={k: env[k] for k in frozen["environment"]},
        diagnostic="host timeline plus sampled CUDA events; no synchronization in measured requests"))
    return process


async def main():
    BASE.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), LAUNCH, *[Path(__file__).with_name(name) for name in
        ("factor_timeline_events.py", "factor_timeline_ingress.py", "factor_timeline_planner.py")]]
    baseline.save_new(BASE / "configuration.json", dict(rate=32, requests=1024, tp=4,
        gpus=[4, 5, 6, 7], state_slots=16, factor_tokens=32768,
        mode="factor", restore="bucket8192", arrival_seed=25402,
        gpu_sample_request_ranges_inclusive=[[0,63], [256,287], [800,959]],
        baseline_receipt=baseline.receipt(),
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        limits=["Diagnostic only: instrumentation may alter worker startup, scheduling, batch composition and latency.",
                "CUDA events on rank0 measure stream spans including host submission gaps, not pure kernel time.",
                "The existing business sequence, nine execution warmups and cold flush remain unchanged.",
                "No change to policy, budgets, model, prior, planner cadence, overlap, graph buckets or readiness waits."]))
    jobs = baseline.load_jobs()
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT

    async def send(session, job, rid, *pos, **kwargs):
        if rid in ("warmup_lifecycle", "control_start", "control_stop"):
            job = baseline.control_job(jobs)
        result = await old_send(session, job, rid, *pos, **kwargs)
        if rid == "warmup_lifecycle":
            await warm.prime(session, BASE / "execution_warmup.json")
        return result

    runner.launch, runner.h.runner.send, runner.OUT = launch, send, BASE
    try:
        with baseline.clean_environment("full_factor"):
            await runner.run("state", False,
                argparse.Namespace(requests=1024, rate=32, only="plain", port_base=31980),
                jobs, baseline.offsets_for(32))
    finally:
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out


if __name__ == "__main__":
    asyncio.run(main())
