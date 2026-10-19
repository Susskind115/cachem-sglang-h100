"""Replay the frozen rate32 workload with three bounded Nsight windows."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess

import run_quality_full_baseline as contract
import run_execution_warmup as warm

ROOT = contract.ROOT
BASE = ROOT / "codex_coding/results/v0.1.20.62/quality_full_breakdown"
LAUNCH = Path(__file__).with_name("launch_quality_profile.py")
runner = warm.runner
CURRENT = None
HOST_ONLY = False


def verify_exports(folder):
    receipts = []
    for index, phase in enumerate(("cold", "middle", "late"), 1):
        path = folder / f"state_profile/trace.{index}.sqlite"
        if not path.is_file():
            raise FileNotFoundError(path)
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
            count, ranks = db.execute("SELECT count(*),count(distinct globalPid) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
            assert count > 0 and ranks == 4, (path, count, ranks)
            markers = db.execute("SELECT count(*) FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id WHERE coalesce(n.text,s.value)=? AND n.end IS NOT NULL", ("QUALITY_PROFILE/"+phase,)).fetchone()[0]
            assert markers == 4, (path, markers)
        receipts.append(dict(phase=phase, path=str(path), kernels=count, ranks=ranks, markers=markers))
    contract.save_new(folder / "profile_validated.json", receipts)


def launch(folder, lane, profile, args):
    folder.mkdir(parents=True, exist_ok=False)
    plain_path = contract.BASE / f"rate32/{CURRENT}_r1/state_plain/server/launch.json"
    frozen = json.loads(plain_path.read_text())
    argv = frozen["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(runner.h.runner.PORT)
    nsys = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
            "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi", "--capture-range-end=repeat:3",
            "--kill=none", "--export=sqlite", "-o", str(folder.parent / "trace")]
    if HOST_ONLY:
        nsys = []
    env = os.environ.copy()
    env.update(frozen["environment"])
    env.update(FACTOR_MEMORY_METHOD=CURRENT, FULL_FACTOR_CAPACITY="32768", FULL_FACTOR_EVICTION="lru",
               MEMORY_LOCAL_CAP="4", LIFECYCLE_OUTPUT=str(folder.parent), LIFECYCLE_INSTRUMENT="1",
               LIFECYCLE_NSYS="0", LIFECYCLE_TRACE_CONTINUOUS="0", LIFECYCLE_REQUESTS="1024",
               PYTHONDONTWRITEBYTECODE="1")
    env["QUALITY_PROFILE_HOST_ONLY"] = str(int(HOST_ONLY))
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:"+env.get("PATH", "")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", runner.h.runner.PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(nsys+argv, cwd=ROOT / "main_lib/sglang", env=env,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    receipt = dict(frozen, argv=nsys+argv, server_argv=argv, profile=not HOST_ONLY, pid=process.pid,
                   base_launch=str(plain_path), environment={k:env[k] for k in frozen["environment"]},
                   profiler_control="Custom scheduler batch windows; old lifecycle NSYS toggles disabled")
    contract.save_new(folder / "launch.json", receipt)
    return process


async def main(args):
    global CURRENT, HOST_ONLY
    HOST_ONLY = args.host_only
    frozen = json.loads((contract.BASE / "configuration.json").read_text())
    assert contract.contract() == frozen, "Frozen baseline source/configuration changed"
    jobs = contract.load_jobs()
    offsets = contract.offsets_for(32)
    BASE.mkdir(parents=True, exist_ok=True)
    config = dict(rate=32, requests=1024, methods=list(contract.METHODS), windows=[["cold",0,32],["middle",384,416],["late",960,992]],
                  baseline=str(contract.BASE), baseline_receipt=frozen["receipt"],
                  sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),LAUNCH)},
                  limits=["Profiled TTFT is diagnostic, not the speed result.",
                          "Full batch included if it intersects a selected index window; actual rids recorded.",
                          "Window boundaries synchronize GPU and may perturb subsequent batching."])
    config["host_only"] = HOST_ONLY
    config_path = BASE / ("host_configuration.json" if HOST_ONLY else "profile_configuration.json")
    if config_path.exists():
        contract.verify_existing(config_path, config)
    else:
        contract.save_new(config_path, config)
    original_send, original_launch, original_out = runner.h.runner.send, runner.launch, runner.OUT
    for method in args.methods:
        CURRENT = method
        folder = BASE / method
        lane_dir = folder / ("state_clock" if HOST_ONLY else "state_profile")
        status = lane_dir / "status.json"
        if status.exists() and json.loads(status.read_text())["status"] == "completed":
            if not HOST_ONLY and not (folder / "profile_validated.json").exists():
                verify_exports(folder)
            print("SKIP", method, flush=True)
            continue
        if lane_dir.exists():
            raise FileExistsError(lane_dir)
        folder.mkdir(exist_ok=True)

        async def send(session, job, rid, *pos, **kwargs):
            if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                job = contract.control_job(jobs)
            result = await original_send(session, job, rid, *pos, **kwargs)
            if rid == "warmup_lifecycle":
                await warm.prime(session, folder / ("execution_warmup_clock.json" if HOST_ONLY else "execution_warmup.json"))
            return result

        runner.h.runner.send, runner.launch, runner.OUT = send, launch, folder
        options = argparse.Namespace(only="clock" if HOST_ONLY else "profile", requests=1024, rate=32,
                                     port_base=(31340 if HOST_ONLY else 31240) + (10 if method == "full_factor" else 0))
        print("BEGIN PROFILE", method, flush=True)
        try:
            with contract.clean_environment(method):
                await runner.run("state", True, options, jobs, offsets)
        finally:
            runner.h.runner.send, runner.launch, runner.OUT = original_send, original_launch, original_out
        print("DONE PROFILE", method, flush=True)
        if not HOST_ONLY:
            verify_exports(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=contract.METHODS, default=list(contract.METHODS))
    parser.add_argument("--host-only", action="store_true")
    asyncio.run(main(parser.parse_args()))
