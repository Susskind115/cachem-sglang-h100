"""Separate Factor restore benefit from online planning and placement changes."""

import asyncio
import json
import os
from pathlib import Path
import re
import statistics
import time

import aiohttp
import run_quality_comb_rates as runner

ROOT=runner.ROOT
OUT=ROOT/'codex_coding/results/v0.1.20.60/factor_effect_probe_batch'
BATCH_ONLY=True


async def run_batch_probes(session,factors):
    candidates=[f for f in factors if f['stop']<f['parent_stop']]
    assert candidates, 'Need an interior endpoint for shared restoration'
    factor=max(candidates,key=lambda f:f['stop']-f['source'])
    rows=[]
    for suffix in (16,64):
        for repeat in range(-1,6):
            lanes=('state','factor') if repeat%2==0 else ('factor','state')
            for lane in lanes:
                start=time.perf_counter()
                tasks=[]
                for index in range(8):
                    serial=20000+suffix*100+repeat*10+index
                    token_start=140000+suffix*200+(repeat+1)*512+index*64
                    job=dict(original_index=serial,family=0,family_ordinal=repeat,role='batch_probe',
                        endpoint=factor['stop'],suffix_tokens=suffix,
                        tokens=factor['prefix_tokens']+[token_start+i for i in range(suffix)])
                    tasks.append(runner.send(session,job,f'qc_batch_q{suffix}_r{repeat}_{lane}_{index}',0,start,
                        custom_params=dict(factor_effect_probe=True,factor_effect_route=lane,
                                           convreplay_disable_online_observation=True)))
                requests=await asyncio.gather(*tasks)
                rows.append(dict(suffix_tokens=suffix,repeat=repeat,lane=lane,
                    source=factor['source'],endpoint=factor['stop'],parent_stop=factor['parent_stop'],
                    wall_ms=(time.perf_counter()-start)*1000,requests=requests))
    return rows


async def main():
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['FACTOR_PROBE_OUTPUT']=str(OUT)
    runner.SERVER_ENTRYPOINT=Path(__file__).with_name('launch_factor_effect_server.py')
    runner.GLOBAL_ALLOCATOR='greedy'
    workload=json.loads(runner.WORKLOAD.read_text())
    runner.save(OUT/'workload.json',workload)
    process=runner.launch('deferix',OUT/'server')
    runner.save(OUT/'status.json',dict(status='starting',pid=process.pid))
    try:
        await runner.ready(process,OUT/'server/server.log')
        config=runner.load_prefill_graph_config(OUT/'server/server.log')
        async with aiohttp.ClientSession(trust_env=False,
                timeout=aiohttp.ClientTimeout(total=1800),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            for i,job in enumerate((min(workload['jobs'],key=lambda j:len(j['tokens'])),
                                    max(workload['jobs'],key=lambda j:len(j['tokens'])))):
                await runner.send(session,job,f'warmup_{i}',0,time.perf_counter(),warmup=True)
            async with session.get(runner.URL+'/flush_cache') as response:
                response.raise_for_status()
                await response.read()
            await asyncio.sleep(.2)
            start=(OUT/'server/server.log').stat().st_size
            runner.save(OUT/'status.json',dict(status='natural_preparation_freeze_after_first_ready'))
            with (OUT/'preparation_requests.jsonl').open('x') as journal:
                rows,wall=await runner.submit(session,workload['jobs'][:512],8,journal)
            await asyncio.sleep(.3)
            end=(OUT/'server/server.log').stat().st_size
            preparation=runner.analyze(OUT,workload['jobs'][:512],8,rows,wall,start,end,config)
            runner.save(OUT/'preparation_result.json',preparation)
            control={**workload['jobs'][0], 'tokens':workload['jobs'][0]['tokens'][:64],
                     'endpoint':0,'suffix_tokens':64,'role':'probe_control'}
            await runner.send(session,control,'qc_probe_control_before',0,time.perf_counter(),
                custom_params=dict(factor_effect_probe=True,factor_effect_snapshot='inventory_before',
                                   convreplay_disable_online_observation=True))
            before=json.loads((OUT/'inventory_before.json').read_text())
            assert before['factors'], 'Natural planner installed no reusable Factor for the probe'
            selected={}
            for factor in before['factors']:
                key=(factor['group'],factor['source'])
                if key not in selected or factor['stop']>selected[key]['stop']:
                    selected[key]=factor
            factors=[]
            for parent in selected.values():
                endpoints=sorted({parent['stop'],*(e for e in range(parent['source']+16,parent['stop'],16))})
                for endpoint in endpoints:
                    factors.append({**parent,'parent_stop':parent['stop'],'stop':endpoint,
                                    'prefix_tokens':parent['prefix_tokens'][:endpoint]})
            runner.save(OUT/'selected_factors.json',factors)
            runner.save(OUT/'status.json',dict(status='paired_route_ablation',factors=len(factors)))
            probe_rows=[]
            start=(OUT/'server/server.log').stat().st_size
            with (OUT/'probe_requests.jsonl').open('x') as journal:
                for case_index,factor in enumerate(() if BATCH_ONLY else factors):
                    for suffix in (16,64):
                        for repeat in range(-2,8):
                            serial=case_index*1000+suffix*12+repeat+2
                            tokens=factor['prefix_tokens']+[170000+serial*3+i for i in range(suffix)]
                            assert max(tokens)<248320
                            job=dict(original_index=serial,family=case_index,family_ordinal=repeat,
                                role='probe',endpoint=factor['stop'],suffix_tokens=suffix,tokens=tokens)
                            lanes=('state','factor') if repeat%2==0 else ('factor','state')
                            for lane in lanes:
                                rid=f'qc_probe_{case_index}_q{suffix}_r{repeat}_{lane}'
                                row=await runner.send(session,job,rid,0,time.perf_counter(),custom_params=dict(
                                    factor_effect_probe=True,factor_effect_route=lane,
                                    convreplay_disable_online_observation=True))
                                row.update(lane=lane,case_index=case_index,repeat=repeat,
                                           source=factor['source'],stop=factor['stop'],group=factor['group'])
                                journal.write(json.dumps(row)+'\n'); journal.flush()
                                probe_rows.append(row)
                        # Separate synchronized profiling from the latency sample.
                        for lane in ('state','factor'):
                            job['tokens']=factor['prefix_tokens']+[220000+case_index*500+i for i in range(suffix)]
                            row=await runner.send(session,job,f'qc_profile_{case_index}_q{suffix}_{lane}',0,time.perf_counter(),
                                custom_params=dict(factor_effect_probe=True,factor_effect_route=lane,
                                    convreplay_disable_online_observation=True,convreplay_profile_restore=True))
                            runner.save(OUT/f'profile_{case_index}_q{suffix}_{lane}.json',row)
            batch_rows=await run_batch_probes(session,factors)
            runner.save(OUT/'batch_requests.json',batch_rows)
            await asyncio.sleep(.3)
            end=(OUT/'server/server.log').stat().st_size
            await runner.send(session,control,'qc_probe_control_after',0,time.perf_counter(),
                custom_params=dict(factor_effect_probe=True,factor_effect_snapshot='inventory_after',
                                   convreplay_disable_online_observation=True))
            after=json.loads((OUT/'inventory_after.json').read_text())
            assert before['fingerprint']==after['fingerprint']
            log=(OUT/'server/server.log').read_bytes()[start:end].decode(errors='replace')
            matches={rid:(int(x),int(c)) for rid,lane,x,c in re.findall(
                r'TP0\] FACTOR_EFFECT_MATCH rid=(\S+) lane=(\S+) x=(\d+) c=(\d+)',log)}
            restore_records=re.findall(r'TP0\] FACTOR_EFFECT_RESTORE rid=(\S+).*cpu_enqueue_ms=([\d.]+)',log)
            restores={rid:float(ms) for rid,ms in restore_records}
            for row in probe_rows:
                row['x'],row['c']=matches[row['rid']]
                row['factor_restore_executed']=row['rid'] in restores
                row['restore_cpu_enqueue_ms']=restores.get(row['rid'],0)
                assert row['c']==row['cached_tokens']
                if row['lane']=='state':
                    assert not row['factor_restore_executed']
            results=[]
            for i,factor in enumerate(() if BATCH_ONLY else factors):
                for suffix in (16,64):
                    paired=[]
                    for repeat in range(8):
                        pair={r['lane']:r for r in probe_rows if r['case_index']==i and r['suffix_tokens']==suffix and r['repeat']==repeat}
                        a,b=pair['state'],pair['factor']
                        assert a['x']==b['x'] and b['c']>=a['c']
                        paired.append(dict(repeat=repeat,tokens_saved=b['c']-a['c'],
                            ttft_saving_ms=a['ttft_ms']-b['ttft_ms'],
                            output_equal=a['output_token_ids']==b['output_token_ids']))
                    lanes={lane:[r for r in probe_rows if r['case_index']==i and r['suffix_tokens']==suffix and r['repeat']>=0 and r['lane']==lane]
                           for lane in ('state','factor')}
                    results.append(dict(group=factor['group'],source=factor['source'],stop=factor['stop'],suffix_tokens=suffix,
                        paired=paired,median_tokens_saved=statistics.median(p['tokens_saved'] for p in paired),
                        median_paired_ttft_saving_ms=statistics.median(p['ttft_saving_ms'] for p in paired),
                        lanes={lane:dict(ttft_median_ms=statistics.median(r['ttft_ms'] for r in samples),
                            ttft_mean_ms=statistics.mean(r['ttft_ms'] for r in samples),
                            cached_tokens=sorted({r['cached_tokens'] for r in samples}),
                            restores=sum(r['factor_restore_executed'] for r in samples)) for lane,samples in lanes.items()}))
            batch_summaries=[]
            for cohort in batch_rows:
                for row in cohort['requests']:
                    row['x'],row['c']=matches[row['rid']]
                    assert row['c']==row['cached_tokens']
                    assert row['c']==(cohort['endpoint'] if cohort['lane']=='factor' else cohort['source'])
                cohort_rids={row['rid'] for row in cohort['requests']}
                cohort['factor_restore_calls']=sum(rid in cohort_rids for rid,_ in restore_records)
                if cohort['lane']=='factor':
                    assert cohort['factor_restore_calls']>0
            for suffix in (16,64):
                lanes={lane:[r for c in batch_rows if c['suffix_tokens']==suffix and c['repeat']>=0 and c['lane']==lane for r in c['requests']]
                       for lane in ('state','factor')}
                savings=[]
                mismatches=0
                for repeat in range(6):
                    pair={c['lane']:c for c in batch_rows if c['suffix_tokens']==suffix and c['repeat']==repeat}
                    for a,b in zip(pair['state']['requests'],pair['factor']['requests']):
                        assert a['x']==b['x']
                        savings.append(a['ttft_ms']-b['ttft_ms'])
                        mismatches+=a['output_token_ids']!=b['output_token_ids']
                batch_summaries.append(dict(suffix_tokens=suffix,requests_per_lane=len(lanes['state']),
                    median_paired_ttft_saving_ms=statistics.median(savings),output_mismatches=mismatches,
                    lanes={lane:dict(ttft_median_ms=statistics.median(r['ttft_ms'] for r in values),
                        ttft_mean_ms=statistics.mean(r['ttft_ms'] for r in values),
                        mean_active_tokens=statistics.mean(r['prompt_tokens']-r['cached_tokens'] for r in values),
                        restore_calls=sum(c['factor_restore_calls'] for c in batch_rows if c['suffix_tokens']==suffix and c['repeat']>=0 and c['lane']==lane))
                        for lane,values in lanes.items()}))
            runner.save(OUT/'batch_requests.json',batch_rows)
            runner.save(OUT/'result.json',dict(status='completed',scope='Frozen naturally installed inventory; eight simultaneous requests sharing an interior endpoint',
                model='Qwen3.5-35B-A3B',tp=4,gpus=[4,5,6,7],inventory_unchanged=True,
                planner_scoring_changes=False,observation_freeze='After the first naturally READY Factor',
                preparation_requests=512,results=results,rows=probe_rows,
                batch_probe_results=batch_summaries,
                profile_gpu_ms=re.findall(r'TP0\] ConvReplay restore profile .*gpu_ms=([\d.]+)',log),
                limitations=['Single resident snapshot, eight-request cohorts, unique synthetic suffixes; not an online speedup claim.',
                             'Capture and planning costs occur in preparation and are excluded from the paired route timings.',
                             'Synchronized GPU profiles are collected separately from latency samples.']))
            print(json.dumps(batch_summaries,indent=2),flush=True)
    except BaseException as exc:
        runner.save(OUT/'status.json',dict(status='failed',error=repr(exc)))
        raise
    finally:
        await runner.stop(process)
    runner.save(OUT/'status.json',dict(status='completed'))


if __name__=='__main__':
    asyncio.run(main())
