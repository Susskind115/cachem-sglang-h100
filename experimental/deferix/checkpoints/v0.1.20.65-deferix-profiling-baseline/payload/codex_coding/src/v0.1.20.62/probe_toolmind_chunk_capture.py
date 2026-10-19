"""Serial TP4 smoke: full14957 trunk then existing short branch, both systems."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import aiohttp
import run_toolmind_branch_serving as serving


ROOT = serving.ROOT
BASE = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_chunk_capture_probe'


async def main(args):
    global BASE
    BASE = BASE.with_name(args.tag)
    jobs = serving.load_jobs()
    selected = [next(j for j in jobs if j['family'] == 6 and j['role'] == 'full_trunk'),
                next(j for j in jobs if j['family'] == 6 and j['endpoint'] == 3474)]
    serving.CHUNK_SIZE = 8192
    serving.SOURCE_HASHES = serving.sources()
    original_template = serving.template
    original_send = serving.runner.h.runner.send
    all_rows = {}
    BASE.mkdir(exist_ok=False)
    serving.baseline.save_new(BASE / 'contract.json', dict(jobs=selected,
        source=str(serving.INPUT), gpus=[4,5,6,7], chunk=8192, max_prefill=8192,
        source_hashes=serving.SOURCE_HASHES, capture_only=args.capture_only,
        scope='diagnostic sequential smoke, not performance comparison'))
    for method in args.methods:
        serving.ACTIVE_METHOD = method
        serving.check_free()
        folder = BASE / method
        serving.runner.h.runner.PORT = args.port
        serving.runner.h.runner.URL = f'http://127.0.0.1:{args.port}'

        def template(name):
            receipt = original_template(name)
            if name == 'full_factor':
                receipt['argv'][1] = str(Path(__file__).with_name('launch_chunk_capture_probe.py'))
                if args.capture_only:
                    receipt['environment']['CHUNK_CAPTURE_ONLY'] = '1'
            elif args.kv_audit:
                receipt['argv'][1] = str(Path(__file__).with_name('launch_chunk_kv_probe.py'))
            return receipt

        serving.template = template
        process = serving.launch(folder / 'server', 'state', False,
                                  argparse.Namespace(only='plain', requests=2))
        status = {'status': 'starting'}
        try:
            await serving.runner.h.runner.ready(process, folder / 'server/server.log')
            async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=180),
                connector=aiohttp.TCPConnector(limit=0, force_close=True)) as session:
                control = serving.baseline.control_job(jobs)
                await original_send(session, control, 'warmup_lifecycle', 0, time.perf_counter(), warmup=True)
                await serving.warm.prime(session, folder / 'execution_warmup.json')
                async with session.get(serving.runner.h.runner.URL + '/flush_cache') as response:
                    response.raise_for_status()
                    await response.read()
                await original_send(session, control, 'control_start', 0, time.perf_counter(), warmup=True,
                                    custom_params={'lifecycle_control': 'start'})
                rows = []
                for i, job in enumerate(selected):
                    rows.append(await original_send(session, job, f'life_chunk_{i}', 0, time.perf_counter()))
                    serving.baseline.save_new(folder / f'request_{i}.json', rows[-1])
                    print(method, i, rows[-1]['output_token_ids'], flush=True)
                await original_send(session, control, 'control_stop', 0, time.perf_counter(), warmup=True,
                                    custom_params={'lifecycle_control': 'stop'})
            all_rows[method] = rows
            status = {'status': 'completed', 'requests': len(rows)}
        except Exception as exc:
            status = {'status': 'failed', 'error': repr(exc)}
            raise
        finally:
            serving.baseline.save_new(folder / 'status.json', status)
            await serving.runner.h.runner.stop(process)
            serving.template = original_template
    kv_evidence = []
    if args.kv_audit and 'spc_state_only' in all_rows:
        for rank in range(4):
            folder = BASE / 'spc_state_only'
            rows = [json.loads(line) for line in
                    (folder / f'chunk_kv_rank{rank}.jsonl').read_text().splitlines()]
            first = next(r for r in rows if r['rid'] == 'life_chunk_0'
                         and r['stage'] == 'cache_unfinished_req:after')
            before = next(r for r in rows if r['rid'] == 'life_chunk_0'
                          and r['stage'] == 'cache_unfinished_req:before')
            finished = next(r for r in rows if r['rid'] == 'life_chunk_0'
                            and r['stage'] == 'cache_finished_req:before')
            assert first['prefix_indices_len'] == first['cache_protected_len'] == 8192, first
            assert finished['cache_protected_len'] == 8192, finished
            assert before['mamba_slot'] is not None
            assert before['mamba_slot'] == first['mamba_slot'] == finished['mamba_slot']
            serving.baseline.read_json(folder / f'memory_rank{rank}_stop.json')
            kv_evidence.append(dict(rank=rank, first=first, finished=finished))
        serving.baseline.save_new(BASE / 'kv_validation.json', dict(status='passed', evidence=kv_evidence))
    if 'full_factor' not in all_rows:
        return
    evidence = []
    for rank in range(4):
        path = BASE / 'full_factor' / f'chunk_capture_rank{rank}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        trunk = [r for r in rows if r['rid'] == 'life_chunk_0']
        assert [r['endpoint'] for r in trunk] == [8192, 14957], rows
        assert all(r['valid'] and r['mapping_capacity'] == 8192
                   and r['refs_sum'] == r['record_slots_sum'] for r in rows)
        assert trunk[0]['group'] != trunk[1]['group']
        assert trunk[0]['prefix_slots'] == trunk[1]['prefix_slots']
        assert trunk[1]['skipped_unbacked_prefix'] == 0
        stop = serving.baseline.read_json(BASE / 'full_factor' / f'memory_rank{rank}_stop.json')
        assert stop['full_factor']['chunk_continuations'] == 0
        evidence.append(dict(rank=rank, chunks=trunk, final_stats=stop['full_factor']))
    matches = ([a['output_token_ids'] == b['output_token_ids'] for a, b in
                zip(all_rows['spc_state_only'], all_rows['full_factor'])]
               if len(all_rows) == 2 else None)
    serving.baseline.save_new(BASE / 'validation.json', dict(
        status='passed' if matches is None or all(matches) else 'output_mismatch', exact_output_matches=matches,
        evidence=evidence, limitations='Two prompts, one output token each; not a general numerical guarantee.'))
    assert matches is None or all(matches), matches
    print('CHUNK SMOKE PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='toolmind_chunk_capture_probe')
    parser.add_argument('--methods', nargs='+', choices=serving.METHODS, default=list(serving.METHODS))
    parser.add_argument('--kv-audit', action='store_true')
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--port', type=int, default=32260)
    asyncio.run(main(parser.parse_args()))
