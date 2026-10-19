"""Cold past-only planner comparison with and without producer GDN graphs."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import statistics
import time

import aiohttp
import run_gdn_graph_serving as harness

ROOT=harness.ROOT
runner=harness.runner
OUT=ROOT/"codex_coding/results/v0.1.20.61/gdn_graph_cold_online"
SOURCE=ROOT/"codex_coding/results/v0.1.20.60/p9_global_dp_serving/dp/workload.json"


async def run(mode,args):
    folder=OUT/mode
    runner.PORT=30150 if mode=="mask" else 30151
    runner.URL=f"http://127.0.0.1:{runner.PORT}"
    os.environ["GDN_PROBE_ONLINE"]="1"
    process=harness.launch(folder/"server",16,mode)
    jobs=json.loads(SOURCE.read_text())["jobs"][:args.requests]
    for row in jobs:
        row["suffix_tokens"]=len(row["tokens"])-row["endpoint"]
    rng=random.Random(61020)
    offsets=[]
    elapsed=0
    for _ in jobs:
        elapsed+=rng.expovariate(args.rate)
        offsets.append(elapsed)
    runner.save(folder/"contract.json",dict(mode=mode,requests=len(jobs),rate=args.rate,seed=61020,
        source=str(SOURCE),cold_start=True,online_observer=True,fixed_plan_hook=False,
        budget=16,tp=4,gpus=[4,5,6,7],prefill_max_requests=int(os.environ.get("GDN_PROBE_PREFILL_CAP","1")),
        purpose="Real observer, planner refresh, capture and retirement; no future request histogram supplied"))
    runner.save(folder/"workload.json",dict(jobs=jobs,offsets=offsets))
    runner.save(folder/"status.json",dict(status="starting"))
    try:
        await runner.ready(process,folder/"server/server.log")
        print(mode,"ready",flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await runner.send(session,jobs[0],"warmup_online",0,time.perf_counter(),warmup=True)
            async with session.get(runner.URL+"/flush_cache") as response:
                response.raise_for_status()
                await response.read()
            runner.save(folder/"status.json",dict(status="measuring"))
            epoch=time.perf_counter()
            with (folder/"requests.jsonl").open("x") as journal:
                async def one(i,row):
                    await asyncio.sleep(max(0,epoch+offsets[i]-time.perf_counter()))
                    sample=await runner.send(session,row,f"qc_online_{mode}_{i}",offsets[i],epoch)
                    journal.write(json.dumps(sample)+"\n")
                    journal.flush()
                    if (i+1)%64==0:
                        print(mode,f"{i+1}/{len(jobs)}",flush=True)
                    return sample
                tasks=[asyncio.create_task(one(i,r)) for i,r in enumerate(jobs)]
                try:
                    samples=await asyncio.gather(*tasks)
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks,return_exceptions=True)
                    raise
            runner.save(folder/"requests.json",samples)
        log=(folder/"server/server.log").read_text(errors="replace")
        assert "AB_FIXED_PLAN" not in log, "The fixed plan hook must not run"
        runner.save(folder/"status.json",dict(status="completed",mean_ttft_ms=statistics.mean(r["ttft_ms"] for r in samples)))
    except BaseException as exc:
        runner.save(folder/"status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await runner.stop(process)


async def main(args):
    for mode in args.modes:
        await run(mode,args)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--modes",nargs="+",default=["mask","gdn_tracking"])
    parser.add_argument("--requests",type=int,default=256)
    parser.add_argument("--rate",type=float,default=4)
    parser.add_argument("--output-tag",default="gdn_graph_cold_online")
    args=parser.parse_args()
    OUT=OUT.parent/args.output_tag
    asyncio.run(main(args))
