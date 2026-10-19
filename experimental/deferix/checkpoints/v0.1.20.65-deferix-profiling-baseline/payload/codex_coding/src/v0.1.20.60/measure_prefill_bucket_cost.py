"""Calibrate actual prefill bucket costs with fixed prefix States on TP4."""

import asyncio
import json
import os
from pathlib import Path
import random
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(os.environ.get("BUCKET_COST_OUTPUT",str(ROOT/"codex_coding/results/v0.1.20.60/prefill_bucket_cost_20260926")))
os.environ["DENSE_COST_OUTPUT"]=str(OUT)
import measure_dense_fork_cost as dense
import run_quality_comb_rates as runner
import aiohttp

BUCKETS=(16,32,64,128,256,512,1024,2048,4096)


async def main():
    OUT.mkdir(parents=True,exist_ok=True)
    trunks=[r["trunk_tokens"] for r in json.loads(dense.TRUNKS.read_text())["families"]]
    source=json.loads((ROOT/"codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json").read_text())
    streams=[]
    for group in range(8):
        pool=list(source["jobs"])
        random.Random(602570+group).shuffle(pool)
        tokens=[]
        for old in pool:
            suffix=old["tokens"][old["endpoint"]:]
            if not tokens and suffix[0]==trunks[group][896]:
                continue
            tokens.extend(suffix)
            if len(tokens)>=4096:
                break
        assert len(tokens)>=4096 and tokens[0]!=trunks[group][896]
        streams.append(tokens)
    cases=[]
    for batch in (1,2,4,8):
        for i,bucket in enumerate(BUCKETS):
            low=BUCKETS[i-1]+1 if i else batch
            for raw in sorted({max(batch,low),(max(batch,low)+bucket)//2,bucket}):
                lengths=[raw//batch+int(j<raw%batch) for j in range(batch)]
                cases.append(dict(batch=batch,raw=raw,bucket=bucket,lengths=lengths))
    random.Random(602578).shuffle(cases)
    schedule=[(i,r) for i in range(len(cases)) for r in range(-1,5)]
    if os.environ.get("BUCKET_INTERLEAVE")=="1":
        schedule=[(i,-1) for i in range(len(cases))]
        order_rng=random.Random(602579)
        for r in range(5):
            indices=list(range(len(cases)))
            order_rng.shuffle(indices)
            schedule.extend((i,r) for i in indices)
    dense.save("contract.json",dict(model="Qwen3.5-35B-A3B",tp=4,gpus=[4,5,6,7],
        prefix_tokens=896,buckets=BUCKETS,batch_sizes=[1,2,4,8],repetitions=5,
        warmed_once_per_case=True,cases=cases,interleaved=os.environ.get("BUCKET_INTERLEAVE")=="1",
        scope="GPU-event forward interval excluding State restore; not TTFT, balanced ragged lengths, fixed cached history",
        suffix_source="Concatenated existing ShareGPT suffix token sequences, same stream across shapes"))
    process=dense.launch()
    dense.save("status.json",dict(status="starting",pid=process.pid))
    try:
        await runner.ready(process,OUT/"server/server.log")
        print("Bucket calibration server ready",flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await runner.send(session,dense.job(trunks[0],0,0,1024,"warmup"),"warmup_bucket",0,time.perf_counter(),warmup=True)
            async with session.get(runner.URL+"/flush_cache") as response:
                response.raise_for_status()
                await response.read()
            for group,trunk in enumerate(trunks):
                await runner.send(session,dense.job(trunk,group,group,1024,"producer"),f"qc_prep_bucket_{group}",0,time.perf_counter(),
                    custom_params=dict(dense_lane="anchor",dense_producer=True))
            dense.save("status.json",dict(status="measuring",cases=len(cases),pid=process.pid))
            with (OUT/"requests.jsonl").open("x") as journal:
                for done,(index,repeat) in enumerate(schedule):
                    case=cases[index]
                    batch=case["batch"]
                    for repeat in (repeat,):
                        rids=[f"qc_profile_bucket_{index}_{repeat}_{j}" for j in range(batch)]
                        inputs=[trunks[j][:896]+streams[j][:n] for j,n in enumerate(case["lengths"])]
                        params=dict(temperature=0,max_new_tokens=1,ignore_eos=True,
                            custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True))
                        started=time.perf_counter()
                        async with session.post(runner.URL+"/generate",json=dict(rid=rids,input_ids=inputs,
                            sampling_params=params,stream=False)) as response:
                            response.raise_for_status()
                            value=await response.json()
                        assert isinstance(value,list) and len(value)==batch,value
                        assert all(r["meta_info"]["cached_tokens"]==896 for r in value),value
                        row=dict(case=index,repeat=repeat,**case,rids=rids,
                            wall_ms=(time.perf_counter()-started)*1000,
                            cached_tokens=[r["meta_info"]["cached_tokens"] for r in value])
                        journal.write(json.dumps(row)+"\n")
                        journal.flush()
                    if (done+1)%72==0:
                        print(f"bucket calibration {done+1}/{len(schedule)} forwards",flush=True)
            dense.save("status.json",dict(status="completed",cases=len(cases)))
    except BaseException as exc:
        dense.save("status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await runner.stop(process)


if __name__=="__main__":
    asyncio.run(main())
