"""Three-way TP4 test: current path, padding mask, padding mask plus GDN graph."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import aiohttp

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"codex_coding/src/v0.1.20.60"))
import measure_ab_budget_serving as previous
runner=previous.runner
OUT=ROOT/"codex_coding/results/v0.1.20.61/gdn_graph_tp4"


def launch(folder,budget,mode):
    folder.mkdir(parents=True,exist_ok=False)
    receipt=json.loads((previous.OUT/f"budget{budget}/server/launch.json").read_text())
    argv=receipt["argv"][:]
    argv[1]=str(Path(__file__).with_name("launch_gdn_graph_probe.py"))
    argv[argv.index("--port")+1]=str(runner.PORT)
    # All lanes use the same bucket list; this workload never needs8192.
    start=argv.index("--cuda-graph-bs-prefill")+1
    end=start
    while end<len(argv) and not argv[end].startswith("--"):
        end+=1
    max_bucket=int(os.environ.get("GDN_PROBE_MAX_BUCKET","1024"))
    argv[start:end]=[str(n) for n in (16,32,64,128,256,512,1024,2048,4096) if n<=max_bucket]
    if mode in ("mask","gdn","gdn_tracking","full"):
        argv.append("--enable-prefill-moe-padding-mask")
    if mode in ("gdn","gdn_tracking","full"):
        argv.append("--enable-prefill-gdn-graph")
    # B=1 latency study; apply the same admission limit in every lane.
    argv.extend(["--prefill-max-requests",os.environ.get("GDN_PROBE_PREFILL_CAP","1")])
    if mode in ("gdn_tracking","full"):
        argv.append("--enable-prefill-state-capture-graph")
    if mode=="full":
        argv.append("--enable-prefill-mha-graph")
    if os.environ.get("GDN_PROBE_TRANSFER")=="on":
        argv.append("--enable-convreplay-transfer-graph")
    env={k:v for k,v in os.environ.items() if not k.startswith(("CONVREPLAY_","DEFERIX_","SGLANG_"))}
    env.update(receipt["environment"])
    env.update(DENSE_COST_OUTPUT=str(folder.parent),AB_PLANNING_FILE=str(previous.PLANNING),PYTHONDONTWRITEBYTECODE="1")
    env["PATH"]="/home/wuhang/miniconda3/envs/cachem/bin:"+env.get("PATH","")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",runner.PORT))
    with (folder/"server.log").open("x") as log:
        process=subprocess.Popen(argv,env=env,cwd=ROOT/"main_lib/sglang",stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    runner.save(folder/"launch.json",dict(argv=argv,pid=process.pid,mode=mode,budget=budget,
        environment={k:env[k] for k in receipt["environment"]},
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"main_lib/sglang",text=True).strip(),
        diff=subprocess.check_output(["git","diff"],cwd=ROOT/"main_lib/sglang",text=True)))
    return process


async def run(budget,mode,args):
    folder=OUT/f"budget{budget}_{mode}"
    if (folder/"status.json").exists() and json.loads((folder/"status.json").read_text())["status"]=="completed":
        print(f"Preserve completed {folder.name}",flush=True)
        return
    runner.PORT=30100+(16-budget)*5+("base","mask","gdn","gdn_tracking","full").index(mode)
    runner.URL=f"http://127.0.0.1:{runner.PORT}"
    process=launch(folder/"server",budget,mode)
    runner.save(folder/"status.json",dict(status="starting"))
    fixture=json.loads(previous.FIXTURE.read_text())
    jobs=[previous.job(r["tokens"],r["family"],i,r["endpoint"],"consumer") for i,r in enumerate(fixture["jobs"])]
    selected=jobs if args.all_requests else [r for r in jobs if r["endpoint"] in (912,944,976,996)]
    warm_jobs=[r for r in jobs if r["endpoint"] in (912,944,976,996)]
    trunks=[r["trunk_tokens"] for r in json.loads(previous.TRUNKS.read_text())["families"]]
    plan=json.loads(previous.PLANNING.read_text())
    runner.save(folder/"contract.json",dict(budget=budget,mode=mode,requests=len(selected),repeats=args.repeats,
        scope="Warmed fixed layouts, identical request inputs across modes; installation excluded; no nsys",
        gpus=[4,5,6,7],tp=4,seed=42,buckets=[16,32,64,128,256,512,1024]))
    try:
        await runner.ready(process,folder/"server/server.log")
        print(f"budget={budget} mode={mode} ready",flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await runner.send(session,previous.job(trunks[0],0,0,1024,"warmup"),"warmup_gdn",0,time.perf_counter(),warmup=True)
            for phase,lane in enumerate((f"state{budget}",f"ab{budget}")):
                allocation=previous.allocation(plan,lane)
                async with session.get(runner.URL+"/flush_cache") as response:
                    response.raise_for_status()
                    await response.read()
                preparation=[]
                for turn in range(3):
                    for group,trunk in enumerate(trunks):
                        preparation.append(await runner.send(session,previous.job(trunk,group,group,1024,"producer"),
                            f"qc_prep_{lane}_{turn}_{group}",0,time.perf_counter(),custom_params=dict(dense_lane=lane,dense_producer=True)))
                runner.save(folder/f"{lane}_preparation.json",preparation)
                custom=dict(dense_probe=True,convreplay_disable_online_observation=True)
                async def snapshot(tag):
                    name=f"{lane}_{tag}"
                    await runner.send(session,previous.job(trunks[0][:32],0,0,0,"control"),f"control_{name}",0,time.perf_counter(),
                        custom_params=dict(custom,dense_snapshot=name))
                    return json.loads((folder/f"{name}.json").read_text())
                before=await snapshot("before")
                assert sorted((r[0],r[1]) for r in before["fingerprint"]["states"])==sorted((g,s) for g,o in allocation.items() for s in o["states"])
                assert len(before["fingerprint"]["factor_pages"])==sum(f["pages"] for o in allocation.values() for f in o["factors"])
                for warm in range(3):
                    for r in warm_jobs:
                        row=await runner.send(session,r,f"warm_{lane}_{warm}_{r['original_index']}",0,time.perf_counter(),custom_params=custom)
                        assert row["cached_tokens"]==previous.expected_route(r,allocation[f"dense-{r['family']}"])
                samples=[]
                runner.save(folder/"status.json",dict(status="measuring",lane=lane))
                with (folder/f"{lane}_requests.jsonl").open("x") as journal:
                    for turn in range(args.repeats+1):
                        clock=turn==args.repeats
                        current=warm_jobs if clock else selected
                        for r in current if turn%2==0 else reversed(current):
                            rid=f"qc_clock_{lane}_{r['original_index']}" if clock else f"qc_measure_{lane}_{turn}_{r['original_index']}"
                            row=await runner.send(session,r,rid,0,time.perf_counter(),custom_params=custom)
                            assert row["cached_tokens"]==previous.expected_route(r,allocation[f"dense-{r['family']}"])
                            row.update(lane=lane,mode=mode,turn=turn,clock=clock)
                            journal.write(json.dumps(row)+"\n")
                            journal.flush()
                            samples.append(row)
                        print(f"{folder.name} {lane} turn={turn} clock={clock}",flush=True)
                runner.save(folder/f"{lane}_requests.json",samples)
                after=await snapshot("after")
                assert before["fingerprint"]==after["fingerprint"]
    except BaseException as exc:
        runner.save(folder/"status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await runner.stop(process)
    runner.save(folder/"status.json",dict(status="completed"))


async def main(args):
    for budget in args.budgets:
        for mode in args.modes:
            await run(budget,mode,args)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--budgets",nargs="+",type=int,default=[16])
    parser.add_argument("--modes",nargs="+",choices=["base","mask","gdn","gdn_tracking","full"],default=["base","mask","gdn"])
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--all-requests",action="store_true")
    parser.add_argument("--output-tag",default="gdn_graph_tp4")
    args=parser.parse_args()
    OUT=OUT.parent/args.output_tag
    asyncio.run(main(args))
