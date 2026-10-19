"""Verify normal async Full Factor planning accepts a cold14957-token prompt."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import aiohttp
import run_toolmind_branch_serving as serving


ROOT = serving.ROOT
OUT = ROOT / 'codex_coding/results/v0.1.20.62/chunk_prefill_cost/planner_smoke'
CURVE = OUT.parent / 'prefill_cost.json'


async def main(args):
    global OUT
    if args.restore_cost:
        OUT = ROOT / 'codex_coding/results/v0.1.20.62/chunk_restore_cost/planner_smoke'
    OUT.mkdir(exist_ok=False)
    serving.CHUNK_SIZE = 8192
    serving.ACTIVE_METHOD = 'full_factor'
    serving.SOURCE_HASHES = serving.sources()
    for name in ('chunk_prefill_cost.py','chunk_prefill_planner.py','launch_chunk_prefill_planner.py'):
        path = Path(__file__).with_name(name)
        serving.SOURCE_HASHES[str(path)] = serving.baseline.digest(path)
    serving.SOURCE_HASHES[str(CURVE)] = serving.baseline.digest(CURVE)
    if args.restore_cost:
        serving.SOURCE_HASHES[str(args.restore_cost)] = serving.baseline.digest(args.restore_cost)
    serving.check_free()
    serving.runner.h.runner.PORT = 32272
    serving.runner.h.runner.URL = 'http://127.0.0.1:32272'
    old_template = serving.template

    def template(method):
        result = old_template(method)
        result['argv'][1] = str(Path(__file__).with_name('launch_chunk_prefill_planner.py'))
        result['environment']['PREFILL_CHUNK_COST'] = str(CURVE)
        if args.restore_cost:
            result['environment']['FACTOR_CHAIN_COST'] = str(args.restore_cost.resolve())
        return result

    serving.template = template
    jobs = serving.load_jobs()
    job = next(j for j in jobs if j['family']==6 and j['role']=='full_trunk')
    branch = max((j for j in jobs if j['family']==6 and j['role']=='branch'), key=lambda j:j['endpoint'])
    serving.baseline.save_new(OUT/'contract.json',dict(
        input=str(serving.INPUT),request_index=job['original_index'],tokens=len(job['tokens']),
        planner_enabled=True,async_enabled=True,chunk_tokens=8192,curve=str(CURVE),
        restore_cost=str(args.restore_cost) if args.restore_cost else None,
        branch_index=branch['original_index'] if args.restore_cost else None,
        scope='One cold long input + planner acceptance; no performance or precision comparison.'))
    process = serving.launch(OUT/'server','state',False,argparse.Namespace(only='plain',requests=1))
    status = {'status':'starting'}
    try:
        await serving.runner.h.runner.ready(process,OUT/'server/server.log')
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=180),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            control = serving.baseline.control_job(jobs)
            await serving.runner.h.runner.send(session,control,'warmup_lifecycle',0,time.perf_counter(),warmup=True)
            await serving.warm.prime(session,OUT/'execution_warmup.json')
            async with session.get(serving.runner.h.runner.URL+'/flush_cache') as response:
                response.raise_for_status()
                await response.read()
            await serving.runner.h.runner.send(session,control,'control_start',0,time.perf_counter(),warmup=True,
                                              custom_params={'lifecycle_control':'start'})
            row = await serving.runner.h.runner.send(session,job,'life_long_0',0,time.perf_counter())
            serving.baseline.save_new(OUT/'request.json',row)
            if args.restore_cost:
                branch_row = await serving.runner.h.runner.send(session,branch,'life_long_1',0,time.perf_counter())
                serving.baseline.save_new(OUT/'branch_request.json',branch_row)
            applied = 0
            for trial in range(30):
                await asyncio.sleep(0.25)
                await serving.runner.h.runner.send(session,control,f'control_stop_{trial}',0,time.perf_counter(),warmup=True,
                                                  custom_params={'lifecycle_control':'stop'})
                events = [json.loads(line) for line in (OUT/'events_rank0.jsonl').read_text().splitlines()]
                snapshot = [e['snapshot'] for e in events if e['kind']=='stop'][-1]
                applied = snapshot['async_stats']['applied']
                if applied:
                    break
            assert applied>0, snapshot
            if args.restore_cost:
                routes = serving.baseline.read_json(OUT/'factor_aware_rank0.json')['routes']
                long_routes = [r for r in routes if r['rid']=='life_long_1' and r['restore_tokens']>8192]
                assert long_routes, routes
                assert branch_row['cached_tokens']==branch['endpoint']
                serving.baseline.save_new(OUT/'long_restore_validation.json',dict(status='passed',routes=long_routes,
                    branch=branch_row,final_stats=snapshot['full_factor']))
            serving.baseline.save_new(OUT/'validation.json',dict(
                status='passed',prompt_tokens=row['prompt_tokens'],output_token_ids=row['output_token_ids'],
                async_snapshot=snapshot,full_mode='normal planner enabled, no capture-only bypass'))
            status = {'status':'completed','requests':2 if args.restore_cost else 1,'async_plans_applied':applied}
            print(json.dumps(status),flush=True)
    except Exception as exc:
        status = dict(status='failed',error=repr(exc))
        raise
    finally:
        serving.baseline.save_new(OUT/'status.json',status)
        await serving.runner.h.runner.stop(process)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore-cost',type=Path)
    asyncio.run(main(parser.parse_args()))
