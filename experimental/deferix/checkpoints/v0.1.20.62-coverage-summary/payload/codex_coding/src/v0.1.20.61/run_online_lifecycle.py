"""Fresh-process online State-only/State+Factor lifecycle comparisons."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time

import aiohttp
import run_gdn_graph_serving as h

ROOT=h.ROOT
OUT=ROOT/"codex_coding/results/v0.1.20.61/online_lifecycle"


def launch(folder,lane,profile,args):
    folder.mkdir(parents=True,exist_ok=False)
    receipt=json.loads((ROOT/"codex_coding/results/v0.1.20.61/p0_p3_cold_batch8_bucket4096/full/server/launch.json").read_text())
    argv=receipt["argv"][:]
    argv[1]=str(Path(__file__).with_name("launch_online_lifecycle.py"))
    if args.full_factor:
        argv[1]=str(Path(__file__).with_name("launch_full_factor.py"))
    if getattr(args,"launch_entrypoint",None):
        argv[1]=str(args.launch_entrypoint)
    argv[argv.index("--port")+1]=str(h.runner.PORT)
    if getattr(args,"max_prefill_tokens",None) is not None:
        argv[argv.index("--max-prefill-tokens")+1]=str(args.max_prefill_tokens)
    if getattr(args,"global_allocator",None):
        argv[argv.index("--convreplay-online-global-allocator")+1]=args.global_allocator
    if getattr(args,"state_budget",None) is not None:
        for flag in ("--convreplay-online-cache-budget", "--convreplay-materialized-state-capacity"):
            argv[argv.index(flag)+1]=str(args.state_budget)
    if args.ab_cost_path:
        argv.extend(["--convreplay-online-ab-cost-path",args.ab_cost_path])
    if args.async_planner:
        argv.append("--convreplay-online-async-planner")
    if getattr(args,"head_weight_cache",False):
        argv.append("--enable-fp32-lm-head-weight-cache")
    if getattr(args,"ingress_overlap",False):
        argv=[arg for arg in argv if arg!="--disable-overlap-schedule"]
        argv.append("--enable-convreplay-ingress-overlap")
    if lane=="state":
        argv.append("--convreplay-online-state-only")
    nsys=profile and args.only!="clock"
    if nsys:
        argv=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
              "--cuda-graph-trace=node","--capture-range=cudaProfilerApi","--capture-range-end=repeat:2",
              "--kill=none","--export=sqlite","-o",str(folder.parent/"trace"),*argv]
    env={k:v for k,v in os.environ.items() if not k.startswith(("CONVREPLAY_","DEFERIX_","SGLANG_","GDN_PROBE_"))}
    env.update(receipt["environment"])
    env.update(LIFECYCLE_OUTPUT=str(folder.parent),LIFECYCLE_INSTRUMENT=str(int(profile)),
               LIFECYCLE_REQUESTS=str(args.requests),LIFECYCLE_NSYS=str(int(nsys)),PYTHONDONTWRITEBYTECODE="1")
    env["FULL_FACTOR_RESTORE"]=getattr(args,"full_factor_restore","legacy")
    env["FULL_FACTOR_SKIP_LEGACY_INSTALL"]=str(int(getattr(args,"skip_legacy_install",False)))
    env["FULL_FACTOR_PROFILE"]=str(int(getattr(args,"full_factor_profile",False)))
    env["FULL_FACTOR_COLD_TRACE"]=str(int(getattr(args,"cold_factor_trace",False)))
    env["FULL_FACTOR_BATCH_REUSE"]=str(int(getattr(args,"reuse_batch_restore",False)))
    env["LIFECYCLE_TRACE_CONTINUOUS"]=str(int(getattr(args,"continuous_trace",False)))
    env["PATH"]="/home/wuhang/miniconda3/envs/cachem/bin:"+env.get("PATH","")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",h.runner.PORT))
    with (folder/"server.log").open("x") as log:
        process=subprocess.Popen(argv,cwd=ROOT/"main_lib/sglang",env=env,stdout=log,stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL,start_new_session=True)
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"main_lib/sglang",text=True).strip()
    h.runner.save(folder/"launch.json",dict(argv=argv,pid=process.pid,head=head,profile=profile,
        diff=subprocess.check_output(["git","diff"],cwd=ROOT/"main_lib/sglang",text=True),
        ab_source=(ROOT/"main_lib/sglang/python/sglang/srt/mem_cache/convreplay_ab_planner.py").read_text() if args.ab_cost_path else None,
        async_source=(ROOT/"main_lib/sglang/python/sglang/srt/mem_cache/convreplay_async_planner.py").read_text() if args.async_planner else None,
        full_factor_source=Path(__file__).with_name("full_factor_cache.py").read_text() if args.full_factor else None,
        factor_reclaim_source=Path(__file__).with_name("factor_reclaim_policy.py").read_text() if args.full_factor else None,
        factor_reclaim_config={k: env.get(k) for k in ("FULL_FACTOR_CAPACITY", "FULL_FACTOR_EVICTION")},
        token_restore_source=Path(__file__).with_name("token_restore_probe.py").read_text() if args.full_factor else None,
        environment={k:env[k] for k in (*receipt["environment"],"LIFECYCLE_OUTPUT","LIFECYCLE_INSTRUMENT","LIFECYCLE_REQUESTS","LIFECYCLE_NSYS","FULL_FACTOR_RESTORE","FULL_FACTOR_PROFILE","FULL_FACTOR_COLD_TRACE","FULL_FACTOR_BATCH_REUSE","LIFECYCLE_TRACE_CONTINUOUS","FULL_FACTOR_SKIP_LEGACY_INSTALL")}))
    return process


async def run(lane,profile,args,jobs,offsets):
    folder=OUT/(lane+("_clock" if args.only=="clock" else "_profile" if profile else "_plain"))
    if (folder/"status.json").exists() and json.loads((folder/"status.json").read_text())["status"]=="completed":
        return
    h.runner.PORT=args.port_base+(lane=="factor")+2*profile
    h.runner.URL=f"http://127.0.0.1:{h.runner.PORT}"
    process=launch(folder/"server",lane,profile,args)
    h.runner.save(folder/"status.json",dict(status="starting"))
    try:
        await h.runner.ready(process,folder/"server/server.log")
        print(folder.name,"ready",flush=True)
        control=h.previous.job(jobs[0]["tokens"][:32],0,-1,0,"control")
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await h.runner.send(session,control,"warmup_lifecycle",0,time.perf_counter(),warmup=True)
            async with session.get(h.runner.URL+"/flush_cache") as response:
                response.raise_for_status()
                await response.read()
            await h.runner.send(session,control,"control_start",0,time.perf_counter(),warmup=True,
                                custom_params=dict(lifecycle_control="start"))
            h.runner.save(folder/"status.json",dict(status="measuring"))
            epoch=time.perf_counter()
            with (folder/"requests.jsonl").open("x") as journal:
                async def one(i,row):
                    await asyncio.sleep(max(0,epoch+offsets[i]-time.perf_counter()))
                    sample=await h.runner.send(session,row,f"life_{lane}_{i}",offsets[i],epoch)
                    journal.write(json.dumps(sample)+"\n")
                    journal.flush()
                    if (i+1)%64==0:
                        print(folder.name,f"{i+1}/{len(jobs)}",flush=True)
                    return sample
                tasks=[asyncio.create_task(one(i,row)) for i,row in enumerate(jobs)]
                try:
                    rows=await asyncio.gather(*tasks)
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks,return_exceptions=True)
                    raise
            h.runner.save(folder/"requests.json",rows)
            await h.runner.send(session,control,"control_stop",0,time.perf_counter(),warmup=True,
                                custom_params=dict(lifecycle_control="stop"))
        h.runner.save(folder/"status.json",dict(status="completed",requests=len(rows)))
    except BaseException as exc:
        h.runner.save(folder/"status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await h.runner.stop(process)


async def main(args):
    jobs=[h.previous.job(r["tokens"],r["family"],i,r["endpoint"],"online")
          for i,r in enumerate(json.loads(h.previous.FIXTURE.read_text())["jobs"])]
    random.Random(602564).shuffle(jobs)
    jobs=jobs[:args.requests]
    rng=random.Random(61020)
    offsets=[]
    elapsed=0
    for row in jobs:
        elapsed+=rng.expovariate(args.rate)
        offsets.append(elapsed)
    OUT.mkdir(parents=True,exist_ok=True)
    h.runner.save(OUT/"workload.json",dict(jobs=jobs,offsets=offsets))
    h.runner.save(OUT/"contract.json",dict(model="Qwen3.5-35B-A3B",tp=4,gpus=[4,5,6,7],
        ab_cost_path=args.ab_cost_path,
        async_planner=args.async_planner,
        full_factor=args.full_factor,
        full_factor_restore=getattr(args,"full_factor_restore","legacy"),
        skip_legacy_install=getattr(args,"skip_legacy_install",False),
        head_weight_cache=getattr(args,"head_weight_cache",False),
        max_prefill_tokens=getattr(args,"max_prefill_tokens",None) or 32768,
        requests=len(jobs),rate=args.rate,budget=getattr(args,"state_budget",16),
        global_dp=(getattr(args,"global_allocator",None) or "dp")=="dp",refresh_interval=8,
        refresh_warmup=8,seed_order=602564,seed_arrivals=61020,
        cold_planner=True,cold_objects=True,future_histogram=False,fixed_layout=False,
        trace_windows="continuous; profiler starts before timed arrivals" if getattr(args,"continuous_trace",False) else "first32 and final32 completions/arrivals",prefill_max_requests=8,
        plain="no per-function clocks or NVTX",profile="full host timing plus two sampled Nsight windows",
        connection="force_close=True, identical to previous measurements"))
    for profile in (False,True):
        if args.only=="plain" and profile or args.only in ("profile","clock") and not profile:
            continue
        for lane in args.lanes:
            await run(lane,profile,args,jobs,offsets)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--requests",type=int,default=800)
    parser.add_argument("--rate",type=float,default=8)
    parser.add_argument("--lanes",nargs="+",choices=["state","factor"],default=["state","factor"])
    parser.add_argument("--only",choices=["all","plain","profile","clock"],default="all")
    parser.add_argument("--output-tag",default="online_lifecycle")
    parser.add_argument("--ab-cost-path")
    parser.add_argument("--async-planner",action="store_true")
    parser.add_argument("--full-factor",action="store_true")
    parser.add_argument("--full-factor-restore",choices=["legacy","direct"],default="legacy")
    parser.add_argument("--full-factor-profile",action="store_true")
    parser.add_argument("--continuous-trace",action="store_true")
    parser.add_argument("--skip-legacy-install",action="store_true")
    parser.add_argument("--head-weight-cache",action="store_true")
    parser.add_argument("--max-prefill-tokens",type=int)
    parser.add_argument("--port-base",type=int,default=30220)
    args=parser.parse_args()
    OUT=OUT.parent/args.output_tag
    asyncio.run(main(args))
