"""Reproduce prefix32 -> chunk8192 -> continuation1680 with normal Full planner."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import aiohttp
import run_toolmind_branch_serving as serving

ROOT=serving.ROOT
OUT=ROOT/'codex_coding/results/v0.1.20.62/restore_once_probe'


async def main(args):
    global OUT
    OUT=OUT.with_name(args.tag)
    OUT.mkdir(exist_ok=False)
    serving.CHUNK_SIZE=8192
    serving.PREFILL_COST=ROOT/'codex_coding/results/v0.1.20.62/chunk_prefill_cost/prefill_cost.json'
    serving.RESTORE_COST=ROOT/'codex_coding/results/v0.1.20.62/chunk_restore_cost/restore_cost.json'
    serving.ACTIVE_METHOD='full_factor'
    serving.SOURCE_HASHES=serving.sources()
    serving.check_free()
    serving.runner.h.runner.PORT=32278
    serving.runner.h.runner.URL='http://127.0.0.1:32278'
    original=serving.template

    def template(method):
        result=original(method)
        result['argv'][1]=str(Path(__file__).with_name('launch_restore_once_probe.py'))
        return result

    serving.template=template
    jobs=serving.load_jobs()
    selected=[jobs[0],jobs[3]]
    serving.baseline.save_new(OUT/'contract.json',dict(indices=[0,3],prompt_tokens=[len(j['tokens']) for j in selected],
        expected_hit=32,expected_chunks=[8192,1680],planner_enabled=True,
        scope='Sequential correctness smoke, not performance comparison'))
    process=serving.launch(OUT/'server','state',False,argparse.Namespace(only='plain',requests=2))
    status={'status':'starting'}
    try:
        await serving.runner.h.runner.ready(process,OUT/'server/server.log')
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=180),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            control=serving.baseline.control_job(jobs)
            await serving.runner.h.runner.send(session,control,'warmup_lifecycle',0,time.perf_counter(),warmup=True)
            await serving.warm.prime(session,OUT/'execution_warmup.json')
            async with session.get(serving.runner.h.runner.URL+'/flush_cache') as response:
                response.raise_for_status()
                await response.read()
            await serving.runner.h.runner.send(session,control,'control_start',0,time.perf_counter(),warmup=True,
                                              custom_params={'lifecycle_control':'start'})
            rows=[]
            for i,job in enumerate(selected):
                rows.append(await serving.runner.h.runner.send(session,job,f'life_once_{i}',0,time.perf_counter()))
                serving.baseline.save_new(OUT/f'request_{i}.json',rows[-1])
            await serving.runner.h.runner.send(session,control,'control_stop',0,time.perf_counter(),warmup=True,
                                              custom_params={'lifecycle_control':'stop'})
        assert rows[1]['cached_tokens']==32
        evidence=[]
        for rank in range(4):
            frames=[json.loads(line) for line in (OUT/f'restore_forward_rank{rank}.jsonl').read_text().splitlines()]
            frames=[r for r in frames if r['rids']==['life_once_1']]
            assert len(frames)==2,frames
            first,last=frames
            assert first['prefix']==[32] and first['active']==[8192] and first['endpoints']==[32],first
            assert first['lease_present']==[True]
            assert last['prefix']==[8224] and last['active']==[1680] and last['endpoints'] is None,last
            assert first['slots']==last['slots']
            stats=serving.baseline.read_json(OUT/f'factor_aware_rank{rank}.json')
            routes=[r for r in stats['routes'] if r['rid']=='life_once_1']
            assert len(routes)==1 and routes[0]['restore_tokens']==32,routes
            stop=serving.baseline.read_json(OUT/f'memory_rank{rank}_stop.json')['full_factor']
            assert stop['captured_tokens']==7101+9872 and stop['chunk_continuations']==0,stop
            evidence.append(dict(rank=rank,frames=frames,routes=routes,final_stats=stop))
        serving.baseline.save_new(OUT/'validation.json',dict(status='passed',evidence=evidence))
        status={'status':'completed','requests':2}
        print('RESTORE ONCE PASSED',flush=True)
    except Exception as exc:
        status=dict(status='failed',error=repr(exc))
        raise
    finally:
        serving.baseline.save_new(OUT/'status.json',status)
        await serving.runner.h.runner.stop(process)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='restore_once_probe')
    asyncio.run(main(parser.parse_args()))
