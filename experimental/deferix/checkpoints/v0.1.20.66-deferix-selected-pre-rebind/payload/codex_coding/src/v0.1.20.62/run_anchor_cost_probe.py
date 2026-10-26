"""Controlled B=1 real-prefix recovery paths, with fixed KV and suffix work."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import aiohttp
import run_quality_full_baseline as baseline
import run_execution_warmup as warm

ROOT = baseline.ROOT
BASE = ROOT / "codex_coding/results/v0.1.20.62/anchor_cost_probe"
LAUNCH = Path(__file__).with_name("launch_anchor_cost_probe.py")
client = warm.runner.h.runner
MODES = ("zero", "deep", "ideal")
PORT = 31740


def contract():
    families = baseline.read_json(ROOT / "codex_coding/results/v0.1.20.60/quality_comb/sources.json")["families"]
    family = next(row for row in families if row["family"] == 0)
    trunk = family["trunk_tokens"]
    jobs = baseline.load_jobs()
    assert len(trunk) == 1024
    suffixes = []
    for length in (25, 64):
        row = next(r for r in jobs if r["family"] == 0 and r["suffix_tokens"] == length
                   and r["tokens"][r["endpoint"]] != trunk[931])
        assert row["tokens"][:row["endpoint"]] == trunk[:row["endpoint"]]
        suffixes.append(dict(length=length, tokens=row["tokens"][row["endpoint"]:],
                             source_index=row["original_index"], sharegpt_id=row["sharegpt_id"]))
    return dict(model="Qwen3.5-35B-A3B", tp=4, gpus=[4,5,6,7], B=1,
                endpoint=931, anchor=896, trunk_tokens=trunk, quality_id=family["id"],
                suffixes=suffixes, modes=list(MODES), rounds=3, repeats=10, warmup_repeats=4,
                source_workload=str(baseline.INPUT), source_workload_sha256=baseline.digest(baseline.INPUT),
                restore="bucket8192", online_planner_observation=False,
                limits=["Mechanism probe: anchors are prepared outside timing, not a cache-budget comparison.",
                        "One outstanding request, fixed KV and prefix match931; no online arrival queue.",
                        "Each measured forward uses CUDA events and a final synchronization for attribution; client TTFT is diagnostic.",
                        "State@931 is supplied directly to the active cache; no change to the physical State lattice."])


def job(tokens, endpoint=0, index=-1, role="control"):
    return dict(tokens=tokens, family=0, original_index=index, family_ordinal=index,
                endpoint=endpoint, suffix_tokens=len(tokens)-endpoint, role=role)


def launch(data):
    template = baseline.read_json(baseline.BASE / "rate32/full_factor_r1/state_plain/server/launch.json")
    argv = template["argv"][:]
    argv[1] = str(LAUNCH)
    argv[argv.index("--port")+1] = str(PORT)
    env = os.environ.copy()
    env.update(template["environment"])
    env.update(FACTOR_MEMORY_METHOD="full_factor", LONG_RESTORE_MODE="bucket8192",
               FULL_FACTOR_CAPACITY="32768", FULL_FACTOR_EVICTION="lru", MEMORY_LOCAL_CAP="4",
               FULL_FACTOR_PROFILE="0", FULL_FACTOR_COLD_TRACE="0", FULL_FACTOR_BATCH_REUSE="0",
               LIFECYCLE_OUTPUT=str(BASE), LIFECYCLE_INSTRUMENT="0", LIFECYCLE_NSYS="0",
               LIFECYCLE_REQUESTS="180", ANCHOR_PROBE_OUTPUT=str(BASE),
               ANCHOR_PROBE_CONTRACT=str(BASE / "contract.json"), PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:"+env.get("PATH", "")
    folder = BASE / "server"
    folder.mkdir(exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(argv, cwd=ROOT / "main_lib/sglang", env=env,
                                   stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
    baseline.save_new(folder / "launch.json",dict(template, argv=argv, pid=process.pid,
        environment={k:env[k] for k in (*template["environment"], "ANCHOR_PROBE_OUTPUT", "ANCHOR_PROBE_CONTRACT", "LONG_RESTORE_MODE")},
        diagnostic_contract=data))
    return process


async def main(args):
    data = contract()
    if (BASE / "status.json").exists():
        raise FileExistsError("Preserve existing probe result directory")
    BASE.mkdir(parents=True,exist_ok=True)
    path = BASE / "contract.json"
    if path.exists():
        baseline.verify_existing(path,data)
    else:
        baseline.save_new(path,data)
    if args.dry_run:
        print(json.dumps({k:data[k] for k in ("endpoint","anchor","suffixes","rounds","repeats")},indent=2))
        return
    baseline.save_new(BASE / "source_receipt.json",dict(
        baseline_receipt=baseline.receipt(),
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (Path(__file__),LAUNCH,Path(__file__).with_name("long_token_restore.py"))}))
    client.PORT, client.URL = PORT, f"http://127.0.0.1:{PORT}"
    process = None
    try:
        with baseline.clean_environment("full_factor"):
            process = launch(data)
        client.save(BASE / "status.json",dict(status="starting"))
        await client.ready(process,BASE / "server/server.log")
        print("READY",flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await warm.prime(session,BASE / "execution_warmup.json")
            async with session.get(client.URL+"/flush_cache") as response:
                response.raise_for_status()
                await response.read()
            disabled = dict(convreplay_disable_online_observation=True)
            prep = await client.send(session,job(data["trunk_tokens"],role="producer"),"anchor_producer",0,time.perf_counter(),
                custom_params=dict(disabled,anchor_probe_role="producer"))
            baseline.save_new(BASE / "producer.json",prep)
            control = baseline.control_job([job(data["trunk_tokens"])])
            setup = await client.send(session,control,"anchor_setup",0,time.perf_counter(),
                custom_params=dict(disabled,anchor_probe_role="setup"))
            baseline.save_new(BASE / "setup_response.json",setup)
            for rank in range(4):
                assert (BASE / f"setup_rank{rank}.json").exists()
            async def consume(mode,suffix,rid,timed):
                tokens = data["trunk_tokens"][:data["endpoint"]]+suffix["tokens"]
                row=await client.send(session,job(tokens,data["endpoint"],role="consumer"),rid,0,time.perf_counter(),
                    custom_params=dict(disabled,anchor_probe_role="consumer",anchor_probe_mode=mode,anchor_probe_timed=timed))
                assert row["cached_tokens"]==data["endpoint"], (rid,row)
                return row
            for suffix in data["suffixes"]:
                for mode in MODES:
                    for repeat in range(data["warmup_repeats"]):
                        await consume(mode,suffix,f"warm_anchor_{mode}_s{suffix['length']}_r0_i{repeat}",False)
            rows=[]
            client.save(BASE / "status.json",dict(status="measuring"))
            with (BASE / "requests.jsonl").open("x") as stream:
                for turn in range(data["rounds"]):
                    modes=MODES[turn:]+MODES[:turn]
                    for suffix in data["suffixes"] if turn%2==0 else reversed(data["suffixes"]):
                        for index in range(data["repeats"]):
                            for mode in modes:
                                rid=f"anchor_{mode}_s{suffix['length']}_r{turn}_i{index}"
                                row=await consume(mode,suffix,rid,True)
                                row.update(mode=mode,suffix_length=suffix["length"],round=turn,sample=index)
                                rows.append(row)
                                stream.write(json.dumps(row)+"\n")
                                stream.flush()
                    print("DONE ROUND",turn+1,flush=True)
            baseline.save_new(BASE / "requests.json",rows)
        client.save(BASE / "status.json",dict(status="completed",requests=len(rows)))
    except BaseException as exc:
        client.save(BASE / "status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        if process is not None:
            await client.stop(process)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dry-run",action="store_true")
    asyncio.run(main(parser.parse_args()))
