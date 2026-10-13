"""Same eight-group fixed-layout streaming benchmark at 16/10 State budgets."""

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

ROOT = runner.ROOT
OUT = ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving"
PLANNING = OUT / "planning.json"
FIXTURE = ROOT / "codex_coding/results/v0.1.20.60/dense_fork_global16/workload.json"
TRUNKS = ROOT / "codex_coding/results/v0.1.20.60/quality_comb/sources.json"
runner.PORT = 30061
runner.URL = "http://127.0.0.1:30061"


def job(tokens, group, index, endpoint, role):
    return dict(tokens=tokens, family=group, original_index=index, family_ordinal=index,
                endpoint=endpoint, suffix_tokens=len(tokens)-endpoint, role=role)


def allocation(report, lane):
    budget = int(lane.replace("state", "").replace("ab", ""))
    result = report["budgets"][str(budget)]["A" if lane.startswith("state") else "selected"]
    if lane == "state16":
        result = {g: {**r, "states": [896,960], "factors": []} for g, r in result.items()}
    return result


def expected_route(row, layout):
    depth = max((s for s in layout["states"] if s <= row["endpoint"]), default=0)
    for f in layout["factors"]:
        if f["source"] <= row["endpoint"]:
            depth = max(depth, min(row["endpoint"], f["stop"]))
    return depth


def launch(folder, budget):
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder/"launch.json").exists(), "Preserve previous server evidence"
    receipt = json.loads((ROOT / "codex_coding/results/v0.1.20.60/factor_selection_diagnosis/dp/runs/rate8/deferix/server/launch.json").read_text())
    argv = receipt["argv"][2:]
    for key, value in (("--port", runner.PORT), ("--convreplay-online-cache-budget", budget),
                       ("--convreplay-materialized-state-capacity", budget),
                       ("--convreplay-factor-pool-pages", budget*8)):
        argv[argv.index(key)+1] = str(value)
    argv = [receipt["argv"][0], str(Path(__file__).with_name("launch_ab_budget_server.py")), *argv]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("CONVREPLAY_", "DEFERIX_", "SGLANG_"))}
    env.update(receipt["environment"])
    env.update(DENSE_COST_OUTPUT=str(folder.parent), AB_PLANNING_FILE=str(PLANNING), PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:" + env.get("PATH", "")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1", runner.PORT))
    with (folder/"server.log").open("x") as log:
        process = subprocess.Popen(argv, env=env, cwd=ROOT/"main_lib/sglang", stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    runner.save(folder/"launch.json", dict(argv=argv, pid=process.pid, environment={k:env[k] for k in receipt["environment"]},
                budget=budget, head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"main_lib/sglang",text=True).strip()))
    return process


async def run_budget(budget, report, jobs, trunks):
    out = OUT / f"budget{budget}"
    if (out/"status.json").exists() and json.loads((out/"status.json").read_text())["status"] == "completed":
        print(f"budget={budget} already completed; preserving results",flush=True)
        return
    runner.PORT = 30061 if budget == 16 else 30062
    runner.URL = f"http://127.0.0.1:{runner.PORT}"
    process = launch(out/"server", budget)
    runner.save(out/"status.json", dict(status="starting", pid=process.pid))
    try:
        await runner.ready(process, out/"server/server.log")
        print(f"budget={budget} server ready", flush=True)
        async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=600),
                                        connector=aiohttp.TCPConnector(limit=0, force_close=True)) as session:
            await runner.send(session, job(trunks[0],0,0,1024,"compiler_warmup"), "warmup_ab", 0, time.perf_counter(), warmup=True)
            for phase, lane in enumerate((f"state{budget}", f"ab{budget}", f"ab{budget}", f"state{budget}")):
                selected = allocation(report, lane)
                runner.save(out/"status.json", dict(status="preparing", phase=phase,lane=lane,pid=process.pid))
                async with session.get(runner.URL+"/flush_cache") as response:
                    response.raise_for_status()
                    await response.read()
                preparation = []
                for turn in range(3):
                    for group, trunk in enumerate(trunks):
                        row = await runner.send(session,job(trunk,group,group,1024,"producer"),
                            f"qc_prep_{phase}_{turn}_{group}",0,time.perf_counter(),
                            custom_params=dict(dense_lane=lane,dense_producer=True))
                        preparation.append(row)
                runner.save(out/f"phase{phase}_preparation.json", preparation)

                async def snapshot(tag):
                    name = f"phase{phase}_{tag}"
                    await runner.send(session,job(trunks[0][:32],0,0,0,"control"),f"control_{name}",0,time.perf_counter(),
                        custom_params=dict(dense_probe=True,dense_snapshot=name,convreplay_disable_online_observation=True))
                    return json.loads((out/f"{name}.json").read_text())

                before = await snapshot("before")
                expected_states = sorted((g,s) for g,r in selected.items() for s in r["states"])
                actual_states = sorted((r[0],r[1]) for r in before["fingerprint"]["states"])
                assert expected_states == actual_states, (lane,expected_states,actual_states)
                expected_pages = sum(f["pages"] for r in selected.values() for f in r["factors"])
                assert len(before["fingerprint"]["factor_pages"]) == expected_pages, (lane,before)
                assert len(actual_states)*8+expected_pages <= budget*8
                print(f"budget={budget} phase={phase} lane={lane} states={len(actual_states)} pages={expected_pages}",flush=True)
                custom = dict(dense_probe=True,convreplay_disable_online_observation=True)
                for endpoint in range(897,997):
                    cohort = [r for r in jobs if r["endpoint"] == endpoint]
                    await asyncio.gather(*(runner.send(session,r,f"warm_{phase}_{r['original_index']}",0,time.perf_counter(),custom_params=custom) for r in cohort))
                for r in (r for r in jobs if r["family"] == 0):
                    await runner.send(session,r,f"warm_single_{phase}_{r['original_index']}",0,time.perf_counter(),custom_params=custom)
                warm = await snapshot("warm")
                assert before["fingerprint"] == warm["fingerprint"]
                samples = []
                runner.save(out/"status.json",dict(status="measuring",phase=phase,lane=lane,pid=process.pid))
                with (out/f"phase{phase}_requests.jsonl").open("x") as journal:
                    for i,r in enumerate(jobs):
                        row = await runner.send(session,r,f"qc_measure_{phase}_{r['original_index']}",0,time.perf_counter(),custom_params=custom)
                        expected = expected_route(r,selected[f"dense-{r['family']}"])
                        assert row["cached_tokens"] == expected, (lane,r["original_index"],expected,row)
                        row.update(lane=lane,phase=phase)
                        journal.write(json.dumps(row)+"\n")
                        journal.flush()
                        samples.append(row)
                        if (i+1)%200 == 0:
                            print(f"budget={budget} phase={phase} requests={i+1}/800",flush=True)
                runner.save(out/f"phase{phase}_requests.json",samples)
                after = await snapshot("after")
                assert before["fingerprint"] == after["fingerprint"]
                runner.save(out/f"phase{phase}_complete.json",dict(lane=lane,requests=len(samples),inventory_unchanged=True,
                    route_assertions_passed=True,states=len(actual_states),pages=expected_pages))
    except BaseException as exc:
        runner.save(out/"status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await runner.stop(process)
    runner.save(out/"status.json",dict(status="completed"))


async def main():
    report = json.loads(PLANNING.read_text())
    jobs = [job(r["tokens"],r["family"],i,r["endpoint"],"consumer") for i,r in enumerate(json.loads(FIXTURE.read_text())["jobs"])]
    random.Random(602564).shuffle(jobs)
    trunks = [r["trunk_tokens"] for r in json.loads(TRUNKS.read_text())["families"]]
    runner.save(OUT/"contract.json",dict(model="Qwen3.5-35B-A3B",tp=4,gpus=[4,5,6,7],budgets=[16,10],
        scope="Mature fixed-plan HTTP streaming TTFT, frozen inventory, real producer installation; not cold online planner learning",
        requests_per_phase=800,order="ABBA per budget",arrival="closed-loop one outstanding",
        planning_cost_measured_separately=True,installation_and_warmup_excluded=True,
        latest_execution="Production paged restore plus incremental settlement; no shared-batch fusion in B=1",
        full_kv_retained_to=1024,fixture=str(FIXTURE)))
    for budget in (16,10):
        await run_budget(budget,report,jobs,trunks)


if __name__ == "__main__":
    asyncio.run(main())
