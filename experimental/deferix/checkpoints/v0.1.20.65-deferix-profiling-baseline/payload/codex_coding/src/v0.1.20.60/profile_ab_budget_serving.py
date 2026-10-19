"""Warm fixed layouts, sample real TTFT, and capture two short nsys ranges."""

import asyncio
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import aiohttp
import measure_ab_budget_serving as experiment

runner = experiment.runner
ROOT = runner.ROOT
CLOCK_ONLY = os.environ.get("AB_BREAKDOWN_CLOCK")=="1"
OUT = ROOT / ("codex_coding/results/v0.1.20.60/ab_budget_breakdown_20260927" + ("_clock" if CLOCK_ONLY else ""))


def launch(budget, folder):
    folder.mkdir(parents=True,exist_ok=False)
    previous = json.loads((experiment.OUT/f"budget{budget}/server/launch.json").read_text())
    argv = previous["argv"][:]
    argv[1] = str(Path(__file__).with_name("launch_ab_breakdown_server.py"))
    argv[argv.index("--port")+1] = str(runner.PORT)
    profile_argv = ["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
                    "--cuda-graph-trace=node","--capture-range=cudaProfilerApi",
                    "--capture-range-end=repeat:2","--kill=none","--export=sqlite",
                    "-o",str(folder.parent/"trace"),*argv]
    if CLOCK_ONLY:
        profile_argv=argv
    env = {k:v for k,v in os.environ.items() if not k.startswith(("CONVREPLAY_","DEFERIX_","SGLANG_"))}
    env.update(previous["environment"])
    env.update(DENSE_COST_OUTPUT=str(folder.parent),AB_PLANNING_FILE=str(experiment.PLANNING),PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:"+env.get("PATH","")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",runner.PORT))
    with (folder/"server.log").open("x") as log:
        process = subprocess.Popen(profile_argv,env=env,cwd=ROOT/"main_lib/sglang",stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    runner.save(folder/"launch.json",dict(argv=profile_argv,pid=process.pid,environment=previous["environment"],budget=budget))
    return process


async def run(budget,jobs,trunks,report):
    runner.PORT = (30063 if budget==10 else 30064)+(2 if CLOCK_ONLY else 0)
    runner.URL = f"http://127.0.0.1:{runner.PORT}"
    out = OUT/f"budget{budget}"
    process = launch(budget,out/"server")
    runner.save(out/"status.json",dict(status="starting",pid=process.pid))
    selected = [r for r in jobs if r["endpoint"] in (912,944,976,996)]
    assert len(selected)==32
    try:
        await runner.ready(process,out/"server/server.log")
        print(f"budget={budget} profiler server ready",flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),
                                        connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await runner.send(session,experiment.job(trunks[0],0,0,1024,"compiler_warmup"),"warmup_bd",0,time.perf_counter(),warmup=True)
            for phase,lane in enumerate((f"state{budget}",f"ab{budget}")):
                runner.save(out/"status.json",dict(status="preparing",phase=phase,lane=lane))
                allocation = experiment.allocation(report,lane)
                async with session.get(runner.URL+"/flush_cache") as response:
                    response.raise_for_status()
                    await response.read()
                for turn in range(3):
                    for group,trunk in enumerate(trunks):
                        await runner.send(session,experiment.job(trunk,group,group,1024,"producer"),
                            f"qc_prep_{phase}_{turn}_{group}",0,time.perf_counter(),custom_params=dict(dense_lane=lane,dense_producer=True))
                custom = dict(dense_probe=True,convreplay_disable_online_observation=True)
                for endpoint in range(897,997):
                    cohort=[r for r in jobs if r["endpoint"]==endpoint]
                    await asyncio.gather(*(runner.send(session,r,f"warm_{phase}_{r['original_index']}",0,time.perf_counter(),custom_params=custom) for r in cohort))
                for _ in range(2):
                    for row in selected:
                        await runner.send(session,row,f"warm_single_{phase}_{row['original_index']}",0,time.perf_counter(),custom_params=custom)

                async def control(action):
                    ctrl = experiment.job(trunks[0][:32],0,0,0,"control")
                    return await runner.send(session,ctrl,f"control_{phase}_{action}",0,time.perf_counter(),
                        custom_params=dict(custom,ab_trace_control=action) if action in ("start","stop") else
                        dict(custom,dense_snapshot=f"phase{phase}_{action}"))

                await control("before")
                before=json.loads((out/f"phase{phase}_before.json").read_text())
                expected_states=sorted((g,s) for g,r in allocation.items() for s in r["states"])
                assert sorted((r[0],r[1]) for r in before["fingerprint"]["states"])==expected_states
                expected_pages=sum(f["pages"] for r in allocation.values() for f in r["factors"])
                assert len(before["fingerprint"]["factor_pages"])==expected_pages
                samples=[]
                for mode in ("plain_before","clock" if CLOCK_ONLY else "trace","plain_after"):
                    runner.save(out/"status.json",dict(status="measuring",lane=lane,mode=mode))
                    if mode=="trace":
                        await control("start")
                    for row in selected:
                        rid=f"qc_{mode}_{lane}_{row['original_index']}" if mode in ("trace","clock") else f"qc_plain_{lane}_{mode}_{row['original_index']}"
                        sample=await runner.send(session,row,rid,0,time.perf_counter(),custom_params=custom)
                        assert sample["cached_tokens"]==experiment.expected_route(row,allocation[f"dense-{row['family']}"])
                        sample.update(lane=lane,mode=mode)
                        samples.append(sample)
                    if mode=="trace":
                        await control("stop")
                    print(f"budget={budget} lane={lane} {mode} completed",flush=True)
                runner.save(out/f"phase{phase}_samples.json",samples)
                await control("after")
                after=json.loads((out/f"phase{phase}_after.json").read_text())
                assert before["fingerprint"]==after["fingerprint"]
    except BaseException as exc:
        runner.save(out/"status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await runner.stop(process)
    runner.save(out/"status.json",dict(status="completed"))


async def main():
    jobs=[experiment.job(r["tokens"],r["family"],i,r["endpoint"],"consumer")
          for i,r in enumerate(json.loads(experiment.FIXTURE.read_text())["jobs"])]
    trunks=[r["trunk_tokens"] for r in json.loads(experiment.TRUNKS.read_text())["families"]]
    report=json.loads(experiment.PLANNING.read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    budgets=[int(b) for b in os.environ.get("AB_BREAKDOWN_BUDGETS","10,16").split(",")]
    runner.save(OUT/"contract.json",dict(model="Qwen3.5-35B-A3B",tp=4,gpus=[4,5,6,7],budget_order=budgets,
        selected_endpoints=[912,944,976,996],groups=8,requests_per_lane_per_mode=32,
        modes=["plain_before","clock" if CLOCK_ONLY else "trace","plain_after"],
        scope="Fixed warmed plans; NVTX traces distinguish kernels, copies, eager breaks and graph segments.",
        source_experiment=str(experiment.OUT),engine_changes=False))
    for budget in budgets:
        await run(budget,jobs,trunks,report)


if __name__=="__main__":
    asyncio.run(main())
