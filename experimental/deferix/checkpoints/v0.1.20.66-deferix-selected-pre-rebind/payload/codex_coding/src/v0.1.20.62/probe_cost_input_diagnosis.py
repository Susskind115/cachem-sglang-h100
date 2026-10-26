"""Replay only the first eight online inputs to capture the cost-domain failure."""

import argparse
import asyncio
from pathlib import Path

import run_toolmind_branch_serving as serving


async def main():
    base = serving.ROOT/'codex_coding/results/v0.1.20.62/chunk_restore_cost/planner_input_diagnosis'
    base.mkdir(exist_ok=False)
    serving.CHUNK_SIZE=8192
    serving.PREFILL_COST=serving.ROOT/'codex_coding/results/v0.1.20.62/chunk_prefill_cost/prefill_cost.json'
    serving.RESTORE_COST=serving.ROOT/'codex_coding/results/v0.1.20.62/chunk_restore_cost/restore_cost.json'
    serving.ACTIVE_METHOD='full_factor'
    serving.SOURCE_HASHES=serving.sources()
    serving.check_free()
    original=serving.template

    def template(method):
        receipt=original(method)
        receipt['argv'][1]=str(Path(__file__).with_name('launch_cost_input_diagnosis.py'))
        return receipt

    serving.template=template
    jobs=serving.load_jobs()[:8]
    old_send=serving.runner.h.runner.send

    async def send(session,job,rid,*pos,**kwargs):
        if rid in ('warmup_lifecycle','control_start','control_stop'):
            job=serving.baseline.control_job(jobs)
        result=await old_send(session,job,rid,*pos,**kwargs)
        if rid=='warmup_lifecycle':
            await serving.warm.prime(session,base/'execution_warmup.json')
        return result

    serving.runner.h.runner.send=send
    serving.runner.launch=serving.launch
    serving.runner.OUT=base
    await serving.runner.run('state',False,argparse.Namespace(only='plain',requests=8,rate=8,port_base=32275),
                             jobs,serving.baseline.offsets_for(8,8))


if __name__=='__main__':
    asyncio.run(main())
