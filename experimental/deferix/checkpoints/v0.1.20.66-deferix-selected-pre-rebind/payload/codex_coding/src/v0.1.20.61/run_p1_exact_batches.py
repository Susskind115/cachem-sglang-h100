"""Submit tokenized batch envelopes so scheduler receives all B rows together."""

import asyncio
import json
import os
import time
import aiohttp
import run_gdn_graph_serving as h

OUT=h.OUT.parent/"p1_exact_batches"


async def run(mode):
    folder=OUT/mode
    h.runner.PORT=30170 if mode=="gdn_tracking" else 30171
    h.runner.URL=f"http://127.0.0.1:{h.runner.PORT}"
    os.environ["GDN_PROBE_PREFILL_CAP"]="8"
    process=h.launch(folder/"server",16,mode)
    jobs=[h.previous.job(r["tokens"],r["family"],i,r["endpoint"],"consumer") for i,r in enumerate(json.loads(h.previous.FIXTURE.read_text())["jobs"])]
    trunks=[r["trunk_tokens"] for r in json.loads(h.previous.TRUNKS.read_text())["families"]]
    plan=json.loads(h.previous.PLANNING.read_text())
    h.runner.save(folder/"status.json",dict(status="starting"))
    try:
        await h.runner.ready(process,folder/"server/server.log")
        print(mode,"ready",flush=True)
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600)) as session:
            await h.runner.send(session,h.previous.job(trunks[0],0,0,1024,"warmup"),"warmup_exact",0,time.perf_counter(),warmup=True)
            results=[]
            for lane in ("state16","ab16"):
                async with session.get(h.runner.URL+"/flush_cache") as response:
                    response.raise_for_status()
                    await response.read()
                for turn in range(3):
                    for group,trunk in enumerate(trunks):
                        await h.runner.send(session,h.previous.job(trunk,group,group,1024,"producer"),f"qc_prep_{lane}_{turn}_{group}",0,time.perf_counter(),custom_params=dict(dense_lane=lane,dense_producer=True))
                for repeat in range(2):
                    for size in (1,2,4,8,4,2,1):
                        for endpoint in (912,944,976,996):
                            cohort=[r for r in jobs if r["endpoint"]==endpoint][:size]
                            ids=[f"qc_measure_exact_{lane}_{repeat}_{size}_{endpoint}_{i}" for i in range(size)]
                            payload=dict(input_ids=[r["tokens"] for r in cohort],rid=ids,stream=False,
                                sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True,
                                    custom_params=dict(dense_probe=True,convreplay_disable_online_observation=True)))
                            async with session.post(h.runner.URL+"/generate",json=payload) as response:
                                response.raise_for_status()
                                values=await response.json()
                            assert len(values)==size
                            for row,value in zip(cohort,values):
                                assert value["meta_info"]["cached_tokens"]==h.previous.expected_route(row,h.previous.allocation(plan,lane)[f"dense-{row['family']}"])
                            results.append(dict(lane=lane,repeat=repeat,batch=size,endpoint=endpoint,
                                indices=[r["original_index"] for r in cohort],outputs=[v["output_ids"] for v in values]))
                    print(mode,lane,repeat,flush=True)
            h.runner.save(folder/"results.json",results)
        h.runner.save(folder/"status.json",dict(status="completed"))
    except BaseException as exc:
        h.runner.save(folder/"status.json",dict(status="failed",error=repr(exc)))
        raise
    finally:
        await h.runner.stop(process)


async def main():
    for mode in ("gdn_tracking","full"):
        await run(mode)


if __name__=="__main__":
    asyncio.run(main())
