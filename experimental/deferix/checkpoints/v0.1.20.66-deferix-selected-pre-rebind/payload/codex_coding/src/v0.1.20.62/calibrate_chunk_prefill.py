"""Measure cold and continuing B1 prefill steps with chunk8192 on GPU4-7."""

import argparse
import asyncio
import json
from pathlib import Path
import random
import time

import aiohttp
import run_toolmind_branch_serving as serving


ROOT = serving.ROOT
OUT = ROOT / 'codex_coding/results/v0.1.20.62/chunk_prefill_cost'
GRAPH = [16,32,64,128,256,512,1024,2048,4096]
EAGER = [4097,6144,8192]
PREFIX = [0,8192,16384]


async def main():
    OUT.mkdir(exist_ok=False)
    jobs = serving.load_jobs()
    trunks = sorted((j for j in jobs if j['role'] == 'full_trunk'), key=lambda j:j['family'])
    stream = trunks[6]['tokens'] + trunks[0]['tokens'] + trunks[1]['tokens']
    cases = [dict(prefix=p, active=t, total=p+t, holdout=False) for p in PREFIX for t in GRAPH+EAGER]
    cases += [dict(prefix=0, active=n, total=n, holdout=True) for n in (4095,8191,8193,14957,16384)]
    schedule = []
    rng = random.Random(62063)
    for repeat in (-1,0,1,2):
        indices = list(range(len(cases)))
        rng.shuffle(indices)
        schedule.extend((i,repeat) for i in indices)
    serving.CHUNK_SIZE = 8192
    serving.ACTIVE_METHOD = 'spc_state_only'
    serving.SOURCE_HASHES = serving.sources()
    serving.check_free()
    serving.runner.h.runner.PORT = 32270
    serving.runner.h.runner.URL = 'http://127.0.0.1:32270'
    original = serving.template

    def template(method):
        receipt = original(method)
        receipt['argv'][1] = str(Path(__file__).with_name('launch_chunk_prefill_calibration.py'))
        return receipt

    serving.template = template
    serving.baseline.save_new(OUT / 'contract.json', dict(
        chunk_tokens=8192, graph_buckets=GRAPH, graph_token_points=GRAPH,
        eager_token_points=EAGER, prefix_lengths=PREFIX, max_context_tokens=16384,
        execution=dict(model='Qwen3.5-35B-A3B',tp=4,gpus=[4,5,6,7],batch_size=1,
                       chunk_tokens=8192,prefill_graph_max_tokens=4096,head_weight_cache=False,
                       fp32_lm_head=True,overlap=False),
        cases=cases, repetitions=3, warmup_per_case=1, seed=62063,
        sources=serving.SOURCE_HASHES, input_file=str(serving.INPUT),
        content='Family6 full trunk then family0 then family1 token streams; no reencoding.',
        measurement='Longest-forward TP rank CUDA-event span minus its restore span; includes host enqueue gaps and actual per-chunk logits work; not TTFT.',
        limitations=['B1 surrogate, not a general batch or queuing model.',
            'Prefix16384 calibration requests extend beyond16384 only to bracket prefix interpolation; evaluator supports total<=16384.',
            'Planner disabled; no Factor capture or restore cost included.']))
    process = serving.launch(OUT / 'server','state',False,argparse.Namespace(only='plain',requests=len(schedule)))
    status = dict(status='starting')
    try:
        await serving.runner.h.runner.ready(process,OUT/'server/server.log')
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=180),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            await serving.warm.prime(session,OUT/'execution_warmup.json')
            with (OUT/'requests.jsonl').open('x') as journal:
                for turn,(index,repeat) in enumerate(schedule):
                    case = cases[index]
                    async with session.get(serving.runner.h.runner.URL+'/flush_cache') as response:
                        response.raise_for_status()
                        await response.read()
                    job = dict(tokens=stream[:case['total']], family=0, family_ordinal=0,
                               original_index=index, endpoint=0,suffix_tokens=case['total'],role='calibration')
                    rid = f'calib_{index}_{repeat}'
                    row = await serving.runner.h.runner.send(session,job,rid,0,time.perf_counter())
                    row.update(case=index,repeat=repeat,**case)
                    journal.write(json.dumps(row)+'\n')
                    journal.flush()
                    if (turn+1)%12==0:
                        print(f'CALIBRATION {turn+1}/{len(schedule)}',flush=True)
            status = dict(status='completed',requests=len(schedule))
    except Exception as exc:
        status = dict(status='failed',error=repr(exc))
        raise
    finally:
        serving.baseline.save_new(OUT/'status.json',status)
        await serving.runner.h.runner.stop(process)


if __name__ == '__main__':
    asyncio.run(main())
