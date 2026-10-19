"""Committed baseline: alternate copy modes within each serving process."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import time

import aiohttp
import run_gdn_graph_serving as h

ROOT=h.ROOT
OUT=ROOT/"codex_coding/results/v0.1.20.61/p0_p3_profile"


def launch(mode,folder,profile):
    folder.mkdir(parents=True,exist_ok=False)
    old=ROOT/"codex_coding/results/v0.1.20.61/p2_p3_transfer_on/budget16_full/server/launch.json"
    receipt=json.loads(old.read_text())
    argv=receipt["argv"][:]
    argv[1]=str(Path(__file__).with_name("launch_p0_p3_profile.py"))
    argv[argv.index("--port")+1]=str(h.runner.PORT)
    if mode=="gdn":
        argv.remove("--enable-prefill-mha-graph")
    if "--enable-convreplay-transfer-graph" not in argv:
        argv.append("--enable-convreplay-transfer-graph")
    if profile:
        argv=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
              "--cuda-graph-trace=node","--capture-range=cudaProfilerApi","--capture-range-end=repeat:2",
              "--kill=none","--export=sqlite","-o",str(folder.parent/"trace"),*argv]
    env={k:v for k,v in os.environ.items() if not k.startswith(("CONVREPLAY_","DEFERIX_","SGLANG_","GDN_PROBE_"))}
    env.update(receipt["environment"])
    env.update(DENSE_COST_OUTPUT=str(folder.parent),AB_PLANNING_FILE=str(h.previous.PLANNING),PYTHONDONTWRITEBYTECODE="1")
    env["PATH"]="/home/wuhang/miniconda3/envs/cachem/bin:"+env.get("PATH","")
    with (folder/"server.log").open("x") as log:
        process=subprocess.Popen(argv,cwd=ROOT/"main_lib/sglang",env=env,stdout=log,stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL,start_new_session=True)
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"main_lib/sglang",text=True).strip()
    assert not subprocess.check_output(["git","status","--short"],cwd=ROOT/"main_lib/sglang",text=True)
    h.runner.save(folder/"launch.json",dict(argv=argv,pid=process.pid,head=head,profile=profile,environment=receipt["environment"]))
    return process


async def run(mode,args):
    folder=OUT/(mode+("_nsys" if args.nsys else "_plain"))
    h.runner.PORT=30200+(mode=="full")+(2 if args.nsys else 0)
    h.runner.URL=f"http://127.0.0.1:{h.runner.PORT}"
    process=launch(mode,folder/"server",args.nsys)
    fixture=json.loads(h.previous.FIXTURE.read_text())
    jobs=[h.previous.job(r["tokens"],r["family"],i,r["endpoint"],"consumer") for i,r in enumerate(fixture["jobs"])]
    selected=[r for r in jobs if r["family"] in (0,1) and r["endpoint"] in (912,944,976,996)]
    trunks=[r["trunk_tokens"] for r in json.loads(h.previous.TRUNKS.read_text())["families"]]
    plan=json.loads(h.previous.PLANNING.read_text())
    h.runner.save(folder/"status.json",dict(status="starting"))
    try:
        await h.runner.ready(process,folder/"server/server.log")
        print(mode,"ready",args.nsys,flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await h.runner.send(session,h.previous.job(trunks[0],0,0,1024,"warmup"),"warmup_profile",0,time.perf_counter(),warmup=True)
            results=[]
            for lane in ("state16","ab16"):
                async with session.get(h.runner.URL+"/flush_cache") as response:
                    response.raise_for_status()
                    await response.read()
                for turn in range(3):
                    for group,trunk in enumerate(trunks):
                        await h.runner.send(session,h.previous.job(trunk,group,group,1024,"producer"),
                            f"qc_prep_{lane}_{turn}_{group}",0,time.perf_counter(),custom_params=dict(dense_lane=lane,dense_producer=True))
                for turn in range(4):
                    for copy in (False,True):
                        for row in selected:
                            await h.runner.send(session,row,f"warm_{lane}_{turn}_{copy}_{row['original_index']}",0,time.perf_counter(),
                                custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True,probe_transfer=copy))
                if args.nsys:
                    await h.runner.send(session,h.previous.job(trunks[0][:32],0,0,0,"control"),f"control_start_{lane}",0,time.perf_counter(),
                        custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True,ab_trace_control="start"))
                for repeat in range(2 if args.nsys else 6):
                    for row in selected:
                        for copy in ((False,True) if repeat%2==0 else (True,False)):
                            prefix="qc_trace" if args.nsys else "qc_measure"
                            rid=f"{prefix}_{lane}_{'on' if copy else 'off'}_{repeat}_{row['original_index']}"
                            result=await h.runner.send(session,row,rid,0,time.perf_counter(),
                                custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True,probe_transfer=copy))
                            assert result["cached_tokens"]==h.previous.expected_route(row,h.previous.allocation(plan,lane)[f"dense-{row['family']}"])
                            result.update(lane=lane,transfer=copy,repeat=repeat,mode=mode)
                            results.append(result)
                if not args.nsys:
                    for row in selected:
                        for copy in (False,True):
                            rid=f"qc_clock_{lane}_{'on' if copy else 'off'}_{row['original_index']}"
                            result=await h.runner.send(session,row,rid,0,time.perf_counter(),
                                custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True,probe_transfer=copy))
                            result.update(lane=lane,transfer=copy,mode=mode,clock=True)
                            results.append(result)
                else:
                    await h.runner.send(session,h.previous.job(trunks[0][:32],0,0,0,"control"),f"control_stop_{lane}",0,time.perf_counter(),
                        custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True,ab_trace_control="stop"))
                print(mode,lane,"measured",flush=True)
            h.runner.save(folder/"requests.json",results)
        h.runner.save(folder/"status.json",dict(status="completed"))
    except BaseException as exc:
        h.runner.save(folder/"status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await h.runner.stop(process)


async def main(args):
    for mode in args.modes:
        await run(mode,args)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--nsys",action="store_true")
    parser.add_argument("--modes",nargs="+",default=["gdn","full"])
    asyncio.run(main(parser.parse_args()))
