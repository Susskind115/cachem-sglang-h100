"""Serve fixed eight-group layouts and measure the actual cost tradeoff."""

import asyncio
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time

import aiohttp
import run_quality_comb_rates as runner

ROOT=runner.ROOT
OUT=Path(os.environ.get("DENSE_COST_OUTPUT",str(ROOT/"codex_coding/results/v0.1.20.60/dense_fork_cost_measurement_20260926")))
FIXTURE=ROOT/"codex_coding/results/v0.1.20.60/dense_fork_global16/workload.json"
TRUNKS=ROOT/"codex_coding/results/v0.1.20.60/quality_comb/sources.json"
runner.PORT=30061
runner.URL="http://127.0.0.1:30061"


def save(name,value):
    runner.save(OUT/name,value)


def job(tokens,group,index,endpoint,role):
    return dict(tokens=tokens,family=group,original_index=index,family_ordinal=index,
                endpoint=endpoint,suffix_tokens=len(tokens)-endpoint,role=role)


def launch():
    folder=OUT/"server"
    folder.mkdir(parents=True,exist_ok=False)
    receipt=json.loads((ROOT/"codex_coding/results/v0.1.20.60/factor_selection_diagnosis/dp/runs/rate8/deferix/server/launch.json").read_text())
    argv=receipt["argv"][2:]
    for key,value in (("--port",30061),("--convreplay-online-cache-budget",16),
        ("--convreplay-materialized-state-capacity",16),("--convreplay-factor-pool-pages",128)):
        argv[argv.index(key)+1]=str(value)
    argv=[receipt["argv"][0],str(Path(__file__).with_name("launch_dense_cost_server.py")),*argv]
    env={k:v for k,v in os.environ.items() if not k.startswith(("CONVREPLAY_","DEFERIX_","SGLANG_"))}
    env.update(receipt["environment"])
    env.update(DENSE_COST_OUTPUT=str(OUT),PYTHONDONTWRITEBYTECODE="1")
    env["PATH"]="/home/wuhang/miniconda3/envs/cachem/bin:"+env.get("PATH","")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",30061))
    with (folder/"server.log").open("x") as log:
        process=subprocess.Popen(argv,env=env,cwd=ROOT/"main_lib/sglang",stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save("server/launch.json",dict(argv=argv,pid=process.pid,environment={k:env[k] for k in receipt["environment"]},
        hook_script=str(Path(__file__).with_name("launch_dense_cost_server.py")),
        budget_units=128,fixed_layout_experiment=True,online_planner_search_measured=False,
        full_kv_policy="Both producer lanes retain through token 1024",
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"main_lib/sglang",text=True).strip(),
        worktree_status=subprocess.check_output(["git","status","--short"],cwd=ROOT/"main_lib/sglang",text=True)))
    return process


async def main():
    OUT.mkdir(parents=True,exist_ok=True)
    fixture=json.loads(FIXTURE.read_text())
    trunks=[r["trunk_tokens"] for r in json.loads(TRUNKS.read_text())["families"]]
    jobs=[job(r["tokens"],r["family"],i,r["endpoint"],"consumer") for i,r in enumerate(fixture["jobs"])]
    random.Random(602564).shuffle(jobs)
    lanes=tuple(os.environ.get("DENSE_COST_LANES","state,factor,factor,state").split(","))
    limit=min(len(jobs),int(os.environ.get("DENSE_MEASURE_LIMIT","800")))
    save("contract.json",dict(fixture=str(FIXTURE),requests_per_lane=limit,groups=8,
        phases=lanes,arrival="closed_loop_single_outstanding",
        purpose="Fixed-layout restore and prefill cost comparison; no online optimization claim",
        full_kv_equal_through=1024,model="Qwen3.5-35B-A3B",tp=4,gpus=[4,5,6,7],
        persistent_budget_units=128,state_lane_units=128,factor_lane_units=120,
        preparation_and_warmup_excluded_from_consumer_ttft=True))
    process=launch()
    save("status.json",dict(status="starting",pid=process.pid))
    try:
        await runner.ready(process,OUT/"server/server.log")
        print("Server ready",flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),
            connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            initial=job(trunks[0],0,0,1024,"compiler_warmup")
            await runner.send(session,initial,"warmup_dense",0,time.perf_counter(),warmup=True)
            for phase,lane in enumerate(lanes):
                print(f"phase={phase} lane={lane} preparation",flush=True)
                save("status.json",dict(status="preparing",phase=phase,lane=lane,pid=process.pid))
                async with session.get(runner.URL+"/flush_cache") as response:
                    response.raise_for_status()
                    await response.read()
                preparation=[]
                for turn in range(2):
                    for group,trunk in enumerate(trunks):
                        p=job(trunk,group,group,1024,"producer")
                        row=await runner.send(session,p,f"qc_prep_{phase}_{turn}_{group}",0,time.perf_counter(),
                            custom_params=dict(dense_lane=lane,dense_producer=True))
                        preparation.append(row)
                save(f"phase{phase}_preparation.json",preparation)
                control=job(trunks[0][:32],0,0,0,"control")

                async def take_snapshot(suffix):
                    name=f"phase{phase}_{suffix}"
                    await runner.send(session,control,f"control_{name}",0,time.perf_counter(),custom_params=dict(
                        dense_probe=True,dense_snapshot=name,convreplay_disable_online_observation=True))
                    return json.loads((OUT/f"{name}.json").read_text())

                before=await take_snapshot("before")
                state_count=len(before["fingerprint"]["states"])
                pages=len(before["fingerprint"]["factor_pages"])
                assert (state_count,pages)==((16,0) if lane=="state" else (8,56)),before
                assert before["registered_states"]==state_count,before
                if lane.startswith("factor"):
                    assert before["registered_factors"]>=8,before
                print(f"phase={phase} inventory ready states={state_count} factor_pages={pages}",flush=True)
                by_endpoint={e:[j for j in jobs if j["endpoint"]==e] for e in range(897,997)}
                # Warm all endpoint views in eight-group cohorts, then warm the
                # single-request prefill shapes used by the latency samples.
                for e,cohort in by_endpoint.items():
                    await asyncio.gather(*(runner.send(session,j,f"warm_{phase}_{j['original_index']}",0,time.perf_counter(),
                        custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True)) for j in cohort))
                for j in (j for j in jobs if j["family"]==0):
                    await runner.send(session,j,f"warm_single_{phase}_{j['original_index']}",0,time.perf_counter(),
                        custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True))
                warm=await take_snapshot("warm")
                assert before["fingerprint"]==warm["fingerprint"],"Warmup changed persistent inventory"
                save("status.json",dict(status="measuring",phase=phase,lane=lane,pid=process.pid))
                samples=[]
                with (OUT/f"phase{phase}_requests.jsonl").open("x") as journal:
                    for index,j in enumerate(jobs[:int(os.environ.get("DENSE_MEASURE_LIMIT","800"))]):
                        row=await runner.send(session,j,f"qc_measure_{phase}_{j['original_index']}",0,time.perf_counter(),
                            custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True))
                        expected=(896 if j["endpoint"]<960 else 960) if lane=="state" else j["endpoint"]
                        assert row["cached_tokens"]==expected,(lane,j["endpoint"],row)
                        row.update(phase=phase,lane=lane)
                        journal.write(json.dumps(row)+"\n")
                        journal.flush()
                        samples.append(row)
                        if (index+1)%200==0:
                            print(f"phase={phase} lane={lane} requests={index+1}/800",flush=True)
                save(f"phase{phase}_requests.json",samples)
                profiles=[]
                for j in jobs:
                    if j["endpoint"] not in (897,912,928,944,960,976,992,996):
                        continue
                    row=await runner.send(session,j,f"qc_profile_{phase}_{j['original_index']}",0,time.perf_counter(),
                        custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True))
                    profiles.append(row)
                save(f"phase{phase}_profiles.json",profiles)
                after=await take_snapshot("after")
                assert before["fingerprint"]==after["fingerprint"],"Probe changed persistent inventory"
                save(f"phase{phase}_complete.json",dict(lane=lane,requests=len(samples),profile_requests=len(profiles),
                    inventory_unchanged=True,expected_cache_routes_verified=True))
                print(f"phase={phase} lane={lane} completed",flush=True)
    except BaseException as exc:
        save("status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await runner.stop(process)
    save("status.json",dict(status="completed",phases=len(lanes)))


if __name__=="__main__":
    asyncio.run(main())
