"""One matched diagnostic pair, unchanged input sequence and planner policies."""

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
BASE = ROOT / "codex_coding/results/v0.1.20.62/runtime_plan_timeline"
LAUNCH = Path(__file__).with_name("launch_runtime_plan_timeline.py")
runner = warm.runner
MODE = None
SOURCES = {}


def launch(folder, lane, profile, args):
    for path, value in SOURCES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == value, path
    frozen = baseline.read_json(ROOT / "codex_coding/results/v0.1.20.62/runtime_plan_reuse/serving/plain_r1/state_plain/server/launch.json")
    argv = frozen["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(runner.h.runner.PORT)
    env = os.environ.copy()
    env.update(frozen["environment"])
    env.update(RUNTIME_PLAN_REUSE_MODE=MODE, LIFECYCLE_OUTPUT=str(folder.parent),
               PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:" + env.get("PATH", "")
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", runner.h.runner.PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(argv, cwd=ROOT / "main_lib/sglang", env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    baseline.save_new(folder / "launch.json", dict(frozen, argv=argv, pid=process.pid,
        environment={k:env[k] for k in frozen["environment"]}, experiment_sources=SOURCES,
        diagnostic="matched host clocks and sampled CUDA events, not a performance/adoption comparison"))
    return process


async def main():
    global MODE, SOURCES
    paths = [Path(__file__), LAUNCH, *[Path(__file__).with_name(name) for name in
        ("launch_runtime_plan_reuse.py", "runtime_plan_reuse.py", "launch_factor_timeline.py",
         "factor_timeline_ingress.py", "factor_timeline_events.py", "factor_timeline_planner.py",
         "launch_factor_coverage_reuse.py", "factor_coverage_view.py")]]
    SOURCES = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    jobs = baseline.load_jobs()
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    for mode in ("plain", "reuse"):
        MODE = mode
        folder = BASE / mode
        folder.mkdir(parents=True, exist_ok=False)
        baseline.save_new(folder / "configuration.json", dict(rate=32, requests=1024, tp=4,
            gpus=[4,5,6,7], state_slots=16, factor_tokens=32768, mode="factor",
            runtime_plan_mode=mode,
            restore="bucket8192", coverage="cached", arrival_seed=25402,
            gpu_sample_request_ranges_inclusive=[[0,63],[256,287],[800,959]],
            baseline_receipt=baseline.receipt(), sources=SOURCES,
            limits=["One diagnostic pair with identical probes. No causal speedup or statistical stability claim.",
                    "Runtime plan build/accept/apply spans are nested; do not sum them with parent spans.",
                    "CUDA events include submission gaps; gaps only meaningful for adjacent actual batches.",
                    "Old uninstrumented results remain the performance comparison."]))

        async def send(session, job, rid, *pos, **kwargs):
            if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                job = baseline.control_job(jobs)
            result = await old_send(session, job, rid, *pos, **kwargs)
            if rid == "warmup_lifecycle":
                await warm.prime(session, folder / "execution_warmup.json")
            return result

        runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
        print("BEGIN", mode, flush=True)
        try:
            with baseline.clean_environment("full_factor"):
                await runner.run("state",False,
                    argparse.Namespace(requests=1024,rate=32,only="plain",port_base=32120),
                    jobs,baseline.offsets_for(32))
        finally:
            runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
        print("DONE", mode, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
