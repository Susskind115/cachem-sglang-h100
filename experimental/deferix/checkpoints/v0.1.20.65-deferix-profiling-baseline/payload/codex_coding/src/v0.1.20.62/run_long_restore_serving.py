"""Paired rate32 full-Factor serving: segmented256 versus one bucket graph."""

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
BASE = ROOT / "codex_coding/results/v0.1.20.62/long_restore_graphs/serving"
LAUNCH = Path(__file__).with_name("launch_long_restore_serving.py")
runner = warm.runner
MODE = None


def launch(folder, lane, profile, args):
    frozen = json.loads((baseline.BASE / "rate32/full_factor_r1/state_plain/server/launch.json").read_text())
    argv = frozen["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(runner.h.runner.PORT)
    env = os.environ.copy()
    env.update(frozen["environment"])
    env.update(FACTOR_MEMORY_METHOD="full_factor", FULL_FACTOR_CAPACITY="32768", FULL_FACTOR_EVICTION="lru",
               MEMORY_LOCAL_CAP="4", LONG_RESTORE_MODE=MODE, LIFECYCLE_OUTPUT=str(folder.parent),
               LIFECYCLE_INSTRUMENT="0", LIFECYCLE_NSYS="0", LIFECYCLE_REQUESTS="1024",
               PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:" + env.get("PATH", "")
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", runner.h.runner.PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(argv, cwd=ROOT / "main_lib/sglang", env=env,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    baseline.save_new(folder / "launch.json", dict(frozen, argv=argv, pid=process.pid,
        environment={k: env[k] for k in (*frozen["environment"], "LONG_RESTORE_MODE")},
        restore_mode=MODE))
    return process


async def main(args):
    global MODE
    assert baseline.contract() == baseline.read_json(baseline.BASE / "configuration.json")
    jobs = baseline.load_jobs()
    offsets = baseline.offsets_for(32)
    config = dict(rate=32, requests=1024, rounds=2, modes=["segmented256", "bucket8192"],
                  source_contract=str(baseline.BASE / "configuration.json"),
                  sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           (Path(__file__), LAUNCH, Path(__file__).with_name("long_token_restore.py"))},
                  limits=["Only restore execution changes. State16,Factor32768,A/B,warmup8,LRU and execution warmup unchanged.",
                          "Long graphs add buffers; record actual memory separately. Numerical differences are measured, not hidden."])
    BASE.mkdir(parents=True, exist_ok=True)
    path = BASE / "configuration.json"
    if path.exists():
        baseline.verify_existing(path, config)
    else:
        baseline.save_new(path, config)
    original_launch, original_send, original_out = runner.launch, runner.h.runner.send, runner.OUT
    for repeat in (1, 2):
        for mode in config["modes"] if repeat == 1 else reversed(config["modes"]):
            if repeat not in args.rounds or mode not in args.modes:
                continue
            MODE = mode
            folder = BASE / f"{mode}_r{repeat}"
            status = folder / "state_plain/status.json"
            if status.exists() and baseline.read_json(status)["status"] == "completed":
                print("SKIP", folder.name, flush=True)
                continue
            if folder.exists():
                raise FileExistsError(folder)
            folder.mkdir()

            async def send(session, job, rid, *pos, **kwargs):
                if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                    job = baseline.control_job(jobs)
                result = await original_send(session, job, rid, *pos, **kwargs)
                if rid == "warmup_lifecycle":
                    await warm.prime(session, folder / "execution_warmup.json")
                return result

            options = argparse.Namespace(requests=1024, rate=32, only="plain",
                port_base=31640 + (10 if mode == "bucket8192" else 0))
            runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
            print("BEGIN", folder.name, flush=True)
            try:
                with baseline.clean_environment("full_factor"):
                    await runner.run("state", False, options, jobs, offsets)
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = original_launch, original_send, original_out
            print("DONE", folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, nargs="+", choices=(1,2), default=[1,2])
    parser.add_argument("--modes", nargs="+", choices=("segmented256", "bucket8192"), default=["segmented256", "bucket8192"])
    asyncio.run(main(parser.parse_args()))
