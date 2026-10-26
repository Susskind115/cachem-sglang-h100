"""Serial reverse-order coverage reuse comparison, unchanged Factor-aware policy."""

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
BASE = ROOT / "codex_coding/results/v0.1.20.62/factor_coverage_reuse"
LAUNCH = Path(__file__).with_name("launch_factor_coverage_reuse.py")
runner = warm.runner
MODE = None


def launch(folder, lane, profile, args):
    frozen = baseline.read_json(ROOT / "codex_coding/results/v0.1.20.62/factor_aware_planner/serving/factor_r1/state_plain/server/launch.json")
    argv = frozen["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(runner.h.runner.PORT)
    env = os.environ.copy()
    env.update(frozen["environment"])
    env.update(FACTOR_COVERAGE_MODE=MODE, LIFECYCLE_OUTPUT=str(folder.parent),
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
        environment={k:env[k] for k in set(frozen["environment"])|{"FACTOR_COVERAGE_MODE"}}))
    return process


async def main(args):
    global MODE
    output = BASE / "serving"
    output.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), LAUNCH, Path(__file__).with_name("factor_coverage_view.py"),
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/unified_radix_cache.py",
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/unified_cache/components/mamba_component.py"]
    config = dict(rate=32, requests=1024, tp=4, gpus=[4,5,6,7], rounds=2,
        modes=["indexed", "cached"], planner_mode="factor", state_slots=16, factor_tokens=32768,
        source_contract=str(ROOT / "codex_coding/results/v0.1.20.62/factor_aware_planner/serving/configuration.json"),
        baseline_receipt=baseline.receipt(),
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        limits=["Both lanes include the all-dependent-record tree invalidation fix.",
                "Only coverage query reuse differs. New indexed baseline is not the historical pre-fix run.",
                "Valid witnesses may differ at tied coverage depth; async invalidation/application timing can change.",
                "State/Factor pools, prior, cadence, arrival seed, graph buckets and nine-shape warmup unchanged."])
    path = output / "configuration.json"
    if path.exists():
        baseline.verify_existing(path, config)
    else:
        baseline.save_new(path, config)
    jobs = baseline.load_jobs()
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    for repeat in (1,2):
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
                result = await old_send(session, job, rid, *pos, **kwargs)
                if rid == "warmup_lifecycle":
                    await warm.prime(session, folder / "execution_warmup.json")
                return result

            runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
            print("BEGIN", folder.name, flush=True)
            try:
                with baseline.clean_environment("full_factor"):
                    await runner.run("state", False,
                        argparse.Namespace(requests=1024,rate=32,only="plain",port_base=32040),
                        jobs, baseline.offsets_for(32))
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
            print("DONE", folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,nargs="+",choices=(1,2),default=[1,2])
    parser.add_argument("--modes",nargs="+",choices=("indexed","cached"),default=["indexed","cached"])
    asyncio.run(main(parser.parse_args()))
