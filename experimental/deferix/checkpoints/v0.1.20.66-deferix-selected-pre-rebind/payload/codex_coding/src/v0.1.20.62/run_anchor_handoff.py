"""One frozen quality-comb rate32 run with selected-source lifecycle facts."""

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
BASE = ROOT / "codex_coding/results/v0.1.20.62/anchor_handoff"
LAUNCH = Path(__file__).with_name("launch_anchor_handoff.py")
runner = warm.runner


def launch(folder, lane, profile, args):
    original = baseline.read_json(ROOT / "codex_coding/results/v0.1.20.62/long_restore_graphs/serving/bucket8192_r1/state_plain/server/launch.json")
    argv = original["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(runner.h.runner.PORT)
    env = os.environ.copy()
    env.update(original["environment"])
    env.update(FACTOR_MEMORY_METHOD="full_factor", LONG_RESTORE_MODE="bucket8192",
               FULL_FACTOR_CAPACITY="32768", FULL_FACTOR_EVICTION="lru", MEMORY_LOCAL_CAP="4",
               FULL_FACTOR_COLD_TRACE="0", FULL_FACTOR_PROFILE="0", LIFECYCLE_OUTPUT=str(folder.parent),
               LIFECYCLE_INSTRUMENT="0", LIFECYCLE_NSYS="0", LIFECYCLE_REQUESTS="1024",
               PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:" + env.get("PATH", "")
    folder.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",runner.h.runner.PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(argv,cwd=ROOT / "main_lib/sglang",env=env,
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   start_new_session=True)
    baseline.save_new(folder / "launch.json",dict(original,argv=argv,pid=process.pid,
        environment={key:env[key] for key in original["environment"]}))
    return process


async def main():
    if (BASE / "state_plain").exists():
        raise FileExistsError(BASE)
    BASE.mkdir(parents=True,exist_ok=True)
    jobs=baseline.load_jobs()
    config=dict(rate=32,requests=1024,restore_mode="bucket8192",state_slots=16,factor_tokens=32768,
                observation="host facts, no GPU reads, no per-function clocks, no Nsight",
                baseline_receipt=baseline.receipt(),
                sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),LAUNCH)},
                limits=["Diagnostic only: instrumentation may affect async plan application timing.",
                        "Zero-source compatibility classification is observational, not a new routing policy."])
    baseline.save_new(BASE / "configuration.json",config)
    old_launch,old_send,old_out=runner.launch,runner.h.runner.send,runner.OUT

    async def send(session,job,rid,*pos,**kwargs):
        if rid in ("warmup_lifecycle","control_start","control_stop"):
            job=baseline.control_job(jobs)
        row=await old_send(session,job,rid,*pos,**kwargs)
        if rid=="warmup_lifecycle":
            await warm.prime(session,BASE / "execution_warmup.json")
        return row

    runner.launch,runner.h.runner.send,runner.OUT=launch,send,BASE
    try:
        with baseline.clean_environment("full_factor"):
            await runner.run("state",False,argparse.Namespace(requests=1024,rate=32,only="plain",port_base=31840),
                             jobs,baseline.offsets_for(32))
    finally:
        runner.launch,runner.h.runner.send,runner.OUT=old_launch,old_send,old_out


if __name__=="__main__":
    asyncio.run(main())
