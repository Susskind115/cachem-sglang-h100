"""Fresh-process SPC/full-Factor comparison on the immutable ToolMind v2 input."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess

import run_quality_full_baseline as baseline
import run_execution_warmup as warm


ROOT = baseline.ROOT
BASE = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_serving'
INPUT = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v2/workload.json'
METHODS = ('spc_state_only', 'full_factor')
TEMPLATES = {
    'spc_state_only': ROOT / 'codex_coding/results/v0.1.20.62/quality_spc_periodic_272/rate8/spc_state_only_r1/state_plain/server/launch.json',
    'full_factor': ROOT / 'codex_coding/results/v0.1.20.62/runtime_plan_reuse/serving/reuse_r1/state_plain/server/launch.json',
}
PORTS = {'spc_state_only': 32240, 'full_factor': 32250}
EXPECTED_HASH = '3da1df5897759a07016edb40706aed176850f70b151623042d19c407b1599e51'
runner = warm.runner
ACTIVE_METHOD = None
SOURCE_HASHES = {}
CHUNK_SIZE = None
PREFILL_COST = None
RESTORE_COST = None


def load_jobs():
    payload = baseline.read_json(INPUT)
    jobs = payload['jobs']
    digest = hashlib.sha256(json.dumps(jobs, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    assert digest == payload['contract']['tokens_sha256'] == EXPECTED_HASH
    assert len(jobs) == 1032
    assert all(j['original_index'] == i and 'producer_original_index' not in j
               for i, j in enumerate(jobs))
    return jobs


def sources():
    paths = {ROOT / p for p in baseline.SOURCE_FILES}
    paths.add(Path(__file__))
    paths.add(ROOT / 'main_lib/sglang/python/sglang/srt/managers/schedule_batch.py')
    names = ('launch_runtime_plan_reuse.py', 'runtime_plan_reuse.py',
             'launch_factor_coverage_reuse.py', 'factor_coverage_view.py',
             'launch_factor_aware_planner.py', 'factor_aware_coverage.py',
             'factor_aware_async.py', 'factor_aware_value.py',
             'launch_long_restore_serving.py', 'long_token_restore.py')
    paths.update(Path(__file__).with_name(name) for name in names)
    paths.update(ROOT / 'codex_coding/src/v0.1.20.61' / name for name in
                 ('token_restore_probe.py', 'launch_state_breakdown.py', 'factor_capture_capacity.py'))
    paths.update(TEMPLATES.values())
    paths.add(baseline.PLANNING)
    paths.add(ROOT / 'codex_coding/results/v0.1.20.62/factor_aware_planner/recovery_cost.json')
    if PREFILL_COST is not None:
        paths.add(PREFILL_COST)
        paths.update(Path(__file__).with_name(name) for name in (
            'chunk_prefill_cost.py', 'chunk_prefill_planner.py', 'launch_chunk_prefill_planner.py'))
    if RESTORE_COST is not None:
        paths.add(RESTORE_COST)
        paths.update(Path(__file__).with_name(name) for name in
                     ('chunk_restore_cost.py', 'factor_restore_segments.py'))
    paths.update(ROOT / 'main_lib/sglang' / line for line in subprocess.check_output(
        ['git', 'ls-files', '--others', '--exclude-standard'],
        cwd=ROOT / 'main_lib/sglang', text=True).splitlines() if line.endswith('.py'))
    return {str(p): baseline.digest(p) for p in sorted(paths)}


def template(method):
    receipt = baseline.read_json(TEMPLATES[method])
    argv, env = receipt['argv'], receipt['environment']
    def value(flag):
        return argv[argv.index(flag) + 1]
    assert env['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
    assert value('--model-path') == '/home/wuhang/models/Qwen3.5-35B-A3B'
    assert value('--tp-size') == '4' and value('--max-prefill-tokens') == '4096'
    assert value('--max-running-requests') == '8'
    assert value('--chunked-prefill-size') == '-1'
    assert value('--convreplay-online-refresh-interval') == '8'
    if method == 'spc_state_only':
        assert value('--convreplay-online-refresh-warmup-requests') == '1'
        assert value('--convreplay-materialized-state-capacity') == '272'
        assert value('--convreplay-online-global-allocator') == 'greedy'
        assert '--convreplay-online-async-planner' not in argv
    else:
        assert value('--convreplay-online-refresh-warmup-requests') == '8'
        assert value('--convreplay-materialized-state-capacity') == '16'
        assert value('--convreplay-online-global-allocator') == 'dp'
        assert '--convreplay-online-async-planner' in argv
        assert env['RUNTIME_PLAN_REUSE_MODE'] == 'reuse'
        assert env['FACTOR_COVERAGE_MODE'] == 'cached'
        assert env['FACTOR_AWARE_MODE'] == 'factor'
        assert env['FULL_FACTOR_CAPACITY'] == '32768'
        assert env['LONG_RESTORE_MODE'] == 'bucket8192'
    if CHUNK_SIZE is not None:
        argv[argv.index('--chunked-prefill-size') + 1] = str(CHUNK_SIZE)
        argv[argv.index('--max-prefill-tokens') + 1] = str(CHUNK_SIZE)
    if PREFILL_COST is not None and method == 'full_factor':
        argv[1] = str(Path(__file__).with_name('launch_chunk_prefill_planner.py'))
        env['PREFILL_CHUNK_COST'] = str(PREFILL_COST)
        if RESTORE_COST is not None:
            env['FACTOR_CHAIN_COST'] = str(RESTORE_COST)
    return receipt


def gpu_snapshot():
    result = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('index', 'memory_used_mib', 'memory_total_mib', 'utilization_pct'),
                     map(int, line.split(',')))) for line in result.splitlines()
            if int(line.split(',')[0]) in (4, 5, 6, 7)]


def check_free():
    rows = gpu_snapshot()
    if len(rows) != 4 or any(r['memory_used_mib'] > 512 or r['utilization_pct'] > 0 for r in rows):
        raise RuntimeError(f'GPUs 4-7 are not idle; refusing resource contention: {rows}')
    return rows


def launch(folder, lane, profile, args):
    assert lane == 'state' and not profile and args.only == 'plain'
    for path, digest in SOURCE_HASHES.items():
        if baseline.digest(Path(path)) != digest:
            raise RuntimeError(f'Execution source changed: {path}')
    frozen = template(ACTIVE_METHOD)
    argv = frozen['argv'][:]
    argv[argv.index('--port') + 1] = str(runner.h.runner.PORT)
    prefixes = baseline.ENV_PREFIXES + ('RUNTIME_PLAN_', 'LONG_RESTORE_', 'OVERLAP_')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(prefixes) and k not in baseline.ENV_EXACT}
    env.update(frozen['environment'])
    env.update(LIFECYCLE_OUTPUT=str(folder.parent), LIFECYCLE_REQUESTS=str(args.requests),
               PYTHONDONTWRITEBYTECODE='1', LIFECYCLE_INSTRUMENT='0', LIFECYCLE_NSYS='0')
    env['PATH'] = '/home/wuhang/miniconda3/envs/cachem/bin:' + env.get('PATH', '')
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', runner.h.runner.PORT))
    receipt = dict(template=str(TEMPLATES[ACTIVE_METHOD]), argv=argv,
                   environment={k: env[k] for k in set(frozen['environment']) |
                                {'LIFECYCLE_OUTPUT', 'LIFECYCLE_REQUESTS'}},
                   experiment_sources=SOURCE_HASHES)
    baseline.save_new(folder / 'launch.json', receipt)
    with (folder / 'server.log').open('x') as log:
        process = subprocess.Popen(argv, cwd=ROOT / 'main_lib/sglang', env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    baseline.save_new(folder / 'process.json', dict(pid=process.pid))
    return process


def validate_results(folder, jobs, offsets):
    lane = folder / 'state_plain'
    assert baseline.read_json(lane / 'status.json') == dict(status='completed', requests=len(jobs))
    rows = baseline.read_json(lane / 'requests.json')
    assert len(rows) == len(jobs)
    for i, (row, job) in enumerate(zip(rows, jobs)):
        for field in ('original_index', 'family', 'family_ordinal', 'role', 'endpoint', 'suffix_tokens'):
            assert row[field] == job[field], (i, field)
        assert row['prompt_tokens'] == len(job['tokens'])
        assert row['arrival_offset_s'] == offsets[i]
        assert len(row['output_token_ids']) == 1 and row['ttft_ms'] > 0
    assert len(baseline.read_json(folder / 'execution_warmup.json')['rows']) == 9
    for rank in range(4):
        for edge in ('start', 'stop'):
            snap = baseline.read_json(lane / f'memory_rank{rank}_{edge}.json')
            assert snap['method'] == ACTIVE_METHOD
            assert snap['state_capacity'] == (272 if ACTIVE_METHOD == 'spc_state_only' else 16)
            account = snap['budget_accounting']
            assert account['state_to_factor_tokens'] == 128
            assert account['dominant_capacity_bytes'] == 272 * account['state_temporal_bytes_per_slot']
    baseline.save_new(folder / 'validation.json', dict(status='passed', requests=len(rows),
        exact_input_metadata=True, exact_arrival_offsets=True, four_rank_budget_checks=True))


async def main(args):
    global ACTIVE_METHOD, SOURCE_HASHES, BASE, CHUNK_SIZE, PREFILL_COST, RESTORE_COST
    CHUNK_SIZE = args.chunk_size
    PREFILL_COST = args.prefill_cost.resolve() if args.prefill_cost else None
    RESTORE_COST = args.restore_cost.resolve() if args.restore_cost else None
    if RESTORE_COST is not None and PREFILL_COST is None:
        raise ValueError('Restore chain calibration requires --prefill-cost')
    if PREFILL_COST is not None and CHUNK_SIZE != 8192:
        raise ValueError('Chunk prefill calibration requires --chunk-size 8192')
    if CHUNK_SIZE is not None:
        BASE = BASE.with_name('toolmind_branch_chunk8192')
    if PREFILL_COST is not None:
        BASE = BASE.with_name('toolmind_branch_chunk8192_prefill_cost')
    if RESTORE_COST is not None:
        BASE = BASE.with_name('toolmind_branch_chunk8192_restore_once')
    jobs = load_jobs()
    if PREFILL_COST is not None:
        from chunk_prefill_cost import ChunkPrefillCost
        ChunkPrefillCost(PREFILL_COST).cost(max(len(j['tokens']) for j in jobs), 0)
    if RESTORE_COST is not None:
        from chunk_restore_cost import ChunkRestoreCost
        ChunkRestoreCost(RESTORE_COST).cost(max(len(j['tokens']) for j in jobs))
    offsets = baseline.offsets_for(8, len(jobs))
    SOURCE_HASHES = sources()
    for method in METHODS:
        template(method)
    config = dict(name='toolmind_branch_serving', development='v0.1.20.62',
        model='Qwen3.5-35B-A3B', tp=4, gpus=[4, 5, 6, 7], rate=8, rounds=1,
        requests=len(jobs), input=str(INPUT), input_sha256=baseline.digest(INPUT),
        tokens_sha256=EXPECTED_HASH, arrival_seed=baseline.SEED, arrival='Poisson',
        methods={m: baseline.method_options(m) for m in METHODS},
        refresh={'spc_state_only': '1,9,17,...', 'full_factor': '1..8,16,24,...'},
        full_factor_config='factor-aware async A/B + cached coverage + runtime plan reuse + restore bucket8192',
        state_to_factor_tokens=128, warmup_shapes=warm.SHAPES,
        templates={m: str(p) for m, p in TEMPLATES.items()},
        template_hashes={m: baseline.digest(p) for m, p in TEMPLATES.items()},
        sources=SOURCE_HASHES,
        engine_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT / 'main_lib/sglang', text=True).strip(),
        engine_tracked_diff_sha256=hashlib.sha256(subprocess.check_output(
            ['git', 'diff', '--binary', 'HEAD'], cwd=ROOT / 'main_lib/sglang')).hexdigest(),
        limitations=['One fresh run per system; exploratory, not a stability claim.',
            'Original nine synthetic execution warmups, followed by cache/observer flush.',
            'No input truncation, no extra shuffle, no producer dependency, all1032 requests measured.',
            'No same-workload historical Deferix baseline exists; mark unavailable.',
            'Prefill graphs still max4096; longer cold inputs can run eager; restore max8192 can segment.',
            'Current local State cap4 preserved, capacity use is left to each algorithm.'])
    # JSON round-trip normalizes tuple-shaped warmup entries for resume checks.
    config = json.loads(json.dumps(config))
    if CHUNK_SIZE is not None:
        config['name'] = 'toolmind_branch_chunk8192'
        config['chunked_prefill_size'] = CHUNK_SIZE
        config['prefill_graph_max_tokens'] = 4096
        for options in config['methods'].values():
            options['max_prefill_tokens'] = CHUNK_SIZE
        config['limitations'][4] = (
            'Chunked prefill8192, prefill graph max4096 (larger chunks use eager); '
            'direct Factor restore and calibrated costs still reject spans>8192.')
    if PREFILL_COST is not None:
        config['name'] = 'toolmind_branch_chunk8192_prefill_cost'
        config['prefill_cost'] = str(PREFILL_COST)
        config['prefill_cost_sha256'] = baseline.digest(PREFILL_COST)
    if RESTORE_COST is not None:
        config['name'] = 'toolmind_branch_chunk8192_restore_once'
        config['restore_task_policy'] = 'Prepared-batch snapshot, consumed once per admission; reset on retraction.'
        config['restore_cost'] = str(RESTORE_COST)
        config['restore_cost_sha256'] = baseline.digest(RESTORE_COST)
        config['limitations'][4] = 'Prefill chunk8192, graphmax4096; chained restore segments<=8192, calibrated through16384.'
    if PREFILL_COST is not None:
        config['full_factor_demand_policy'] = dict(prior_strength=0.0,
            empirical_joint_only=True, changed_on='2026-10-09',
            reason='Legacy early-stage prior is incompatible with the Full Factor route.')
        config['spc_demand_policy'] = 'Unchanged shared planner configuration, including its original prior.'
    config_path = BASE / 'configuration.json'
    if config_path.exists():
        baseline.verify_existing(config_path, config)
    else:
        baseline.save_new(config_path, config)
        baseline.save_new(BASE / 'rate8/arrival_contract.json',
                          dict(input=str(INPUT), rate=8, seed=baseline.SEED, offsets=offsets))
    if args.prepare_only:
        print(json.dumps(dict(status='prepared', output=str(BASE), requests=len(jobs)), indent=2))
        return
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    failures = []
    for method in args.methods:
        ACTIVE_METHOD = method
        folder = BASE / f'rate8/{method}_r1'
        if folder.exists():
            if (folder / 'validation.json').exists():
                print('SKIP validated', method, flush=True)
                continue
            raise FileExistsError(f'Inspect incomplete run without overwriting: {folder}')
        idle = check_free()
        folder.mkdir(parents=True)
        baseline.save_new(folder / 'gpu_before.json', idle)

        async def send(session, job, rid, *pos, **kwargs):
            if rid in ('warmup_lifecycle', 'control_start', 'control_stop'):
                job = baseline.control_job(jobs)
            result = await old_send(session, job, rid, *pos, **kwargs)
            if rid == 'warmup_lifecycle':
                await warm.prime(session, folder / 'execution_warmup.json')
            return result

        runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
        print('BEGIN', method, flush=True)
        try:
            await runner.run('state', False,
                argparse.Namespace(requests=len(jobs), rate=8, only='plain', port_base=PORTS[method]),
                jobs, offsets)
            validate_results(folder, jobs, offsets)
            print('DONE', method, flush=True)
        except Exception as exc:
            failures.append(dict(method=method, error=repr(exc)))
            print('FAILED', method, repr(exc), flush=True)
        finally:
            runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
            baseline.save_new(folder / 'gpu_after.json', gpu_snapshot())
    if failures:
        raise RuntimeError(failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--chunk-size', type=int, choices=[8192])
    parser.add_argument('--prefill-cost', type=Path)
    parser.add_argument('--restore-cost', type=Path)
    asyncio.run(main(parser.parse_args()))
