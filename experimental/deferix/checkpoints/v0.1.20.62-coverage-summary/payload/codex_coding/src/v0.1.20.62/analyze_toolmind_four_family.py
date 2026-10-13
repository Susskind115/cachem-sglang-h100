"""CPU-only analysis of the frozen four-family trial; failed runs have null metrics."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

sys.dont_write_bytecode = True
from analyze_prefill_admission import distribution
from analyze_toolmind_branch_serving import chunk_batches, metrics

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_four_family_factor65536_r1'
METHODS = ('spc_state_only', 'full_factor')
FIELDS = ('original_index', 'source_original_index', 'family', 'family_ordinal',
          'role', 'endpoint', 'suffix_tokens')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_row(row, job, offset):
    i = job['original_index']
    check(all(row[k] == job[k] for k in FIELDS), f'Input metadata mismatch: {i}')
    check(row['rid'] == f'life_state_{i}', f'RID mismatch: {i}')
    check(row['prompt_tokens'] == len(job['tokens']), f'Prompt length mismatch: {i}')
    check(row['arrival_offset_s'] == offset, f'Arrival mismatch: {i}')
    check(row['stream'] is True and len(row['output_token_ids']) == 1,
          f'Incomplete streaming result: {i}')
    sent, first, finished = (row[k] for k in ('client_sent_monotonic_s',
        'client_first_token_monotonic_s', 'client_finished_monotonic_s'))
    check(all(math.isfinite(v) for v in (sent, first, finished, row['ttft_ms'])),
          f'Nonfinite timing: {i}')
    check(sent < first <= finished, f'Invalid timing order: {i}')
    check(abs(row['ttft_ms'] - (first - sent) * 1000) < .001,
          f'TTFT is not first SSE token minus send: {i}')
    check(0 <= row['cached_tokens'] <= row['prompt_tokens'], f'Invalid cache count: {i}')


def routes_summary(routes):
    return dict(calls=len(routes), from_zero=sum(r['source'] == 0 for r in routes),
        from_state=sum(r['source'] > 0 for r in routes),
        restore_token_total=sum(r['restore_tokens'] for r in routes),
        restore_distance=distribution([r['restore_tokens'] for r in routes]),
        zero_restore_distance=distribution([r['restore_tokens'] for r in routes if r['source'] == 0]),
        state_restore_distance=distribution([r['restore_tokens'] for r in routes if r['source'] > 0]))


def cohort(rows, routes):
    rids = {r['rid'] for r in rows}
    return dict(**metrics(rows), factor_routes=routes_summary([r for r in routes if r['rid'] in rids]))


def analyze(method, config, jobs, offsets):
    folder = BASE / f'rate8/{method}_r1'
    lane = folder / 'state_plain'
    status = read(lane / 'status.json')
    check(status['status'] in ('completed', 'failed'), f'{method} is still running')
    journal = [json.loads(line) for line in (lane / 'requests.jsonl').read_text().splitlines()]
    indices = [r['original_index'] for r in journal]
    check(len(indices) == len(set(indices)), f'{method}: duplicate journal requests')
    for row in journal:
        i = row['original_index']
        check(isinstance(i, int) and 0 <= i < 132, f'{method}: invalid journal index')
        validate_row(row, jobs[i], offsets[i])
    result = dict(method=method, measurement='current', status=status['status'],
                  path=str(lane), completed_journal_requests=len(journal),
                  metrics=None, error=status.get('error'), memory={})
    log = (lane / 'server/server.log').read_text(errors='replace')
    result['server_errors'] = list(dict.fromkeys(line.strip() for line in log.splitlines()
        if re.search(r'(?:\w*(?:Error|Exception):|CUDA error:|Fatal Python error:|what\(\):)', line)
        and not line.lstrip().startswith(('File ', 'frame #'))))
    for edge in ('start', 'stop'):
        snapshots = []
        for rank in range(4):
            path = lane / f'memory_rank{rank}_{edge}.json'
            if not path.exists():
                check(status['status'] == 'failed' and edge == 'stop', f'Missing snapshot: {path}')
                continue
            snap = read(path)
            check(snap['rank'] == rank and snap['method'] == method, f'Wrong snapshot: {path}')
            check(snap['state_capacity'] == (528 if method == 'spc_state_only' else 16),
                  f'Wrong State capacity: {path}')
            check(snap['kv_token_capacity'] == 524288, f'Wrong KV capacity: {path}')
            account = snap['budget_accounting']
            check(account['state_to_factor_tokens'] == 128 and
                  account['dominant_capacity_bytes'] == 528 * account['state_temporal_bytes_per_slot'],
                  f'Wrong 528 accounting: {path}')
            check(account['dominant_capacity_bytes'] ==
                  snap['components']['persistent_state_arena_bytes'] + account['full_factor_raw_bytes'],
                  f'Wrong actual budget components: {path}')
            if method == 'full_factor':
                check(snap['full_factor']['capacity_tokens'] == 65536, f'Wrong Factor capacity: {path}')
            snapshots.append(snap)
        result['memory'][edge] = snapshots
    event_path = lane / 'events_rank0.jsonl'
    check(event_path.exists() or status['status'] == 'failed', f'{method}: missing lifecycle events')
    events = ([json.loads(line) for line in event_path.read_text().splitlines()]
              if event_path.exists() else [])
    result['lifecycle_boundaries'] = [r for r in events if r['kind'] in ('start', 'stop')]
    result['pressure_events'] = [r for r in events if r['kind'] == 'first_factor_pressure']
    starts = [r for r in events if r['kind'] == 'start']
    stops = [r for r in events if r['kind'] == 'stop']
    if status['status'] == 'failed':
        result['missing_metrics_reason'] = 'Run failed; partial completions are not a 132-request performance measurement.'
        result['missing_failure_artifacts'] = [name for name in
            ('events_rank0.jsonl', 'factor_aware_rank0.json', 'requests.json')
            if not (lane / name).exists()]
        return result, None
    check(len(starts) == 1, f'{method}: missing/duplicate lifecycle start')
    check(starts[0]['snapshot']['families'] == 0 and starts[0]['snapshot']['states'] == 0,
          f'{method}: cache was not cold after flush')
    check(read(folder / 'validation.json')['status'] == 'passed', f'{method}: runner validation failed')
    rows = read(lane / 'requests.json')
    check(len(rows) == len(journal) == 132 and sorted(indices) == list(range(132)),
          f'{method}: not exactly 132 completed requests')
    journal_by_index = {r['original_index']: r for r in journal}
    for i, row in enumerate(rows):
        validate_row(row, jobs[i], offsets[i])
        check(row == journal_by_index[i], f'{method}: JSON/JSONL disagreement at {i}')
    check(len(stops) == 1, f'{method}: missing/duplicate lifecycle stop')
    result['metrics'] = metrics(rows)
    batches = chunk_batches(log)
    total = round(batches['tokens']['mean'] * batches['count'])
    check(total == result['metrics']['active_token_total'], f'{method}: prefill/client token disagreement')
    result['prefill_batches'] = dict(**batches, token_total=total,
                                   tokens_per_request=total / 132,
                                   graph_fraction=batches['graph_batches'] / batches['count'])
    routes = []
    if method == 'full_factor':
        receipt = read(lane / 'factor_aware_rank0.json')
        routes = receipt['routes']
        by_rid = {r['rid']: r for r in rows}
        check(len({r['rid'] for r in routes}) == len(routes), 'Duplicate Factor routes')
        for r in routes:
            check(r['rid'] in by_rid and 0 <= r['source'] <= r['endpoint'] <= by_rid[r['rid']]['prompt_tokens']
                  and r['restore_tokens'] == r['endpoint'] - r['source'], 'Invalid Factor route')
        result['factor_planner'] = {k: v for k, v in receipt.items() if k not in ('routes', 'accepted')}
        result['factor_planner']['accepted_count'] = sum(r['accepted'] for r in receipt['accepted'])
        result['factor_routes'] = routes_summary(routes)
    else:
        result['factor_routes'] = None
    start, stop = starts[0]['snapshot'], stops[0]['snapshot']
    result['state_lifecycle_delta'] = {k: stop.get('state_lifecycle', {}).get(k, 0) -
        start.get('state_lifecycle', {}).get(k, 0)
        for k in set(start.get('state_lifecycle', {})) | set(stop.get('state_lifecycle', {}))}
    result['factor_stop_stats'] = stop.get('full_factor')
    result['windows32'] = [dict(first_index=i, last_index=min(i + 32, 132) - 1,
        **cohort(rows[i:i + 32], routes)) for i in range(0, 132, 32)]
    result['by_family_visit'] = {}
    for family in sorted({r['family'] for r in rows}):
        family_rows = [r for r in rows if r['family'] == family]
        check(len(family_rows) == 33, f'Unexpected family count: {family}')
        result['by_family_visit'][str(family)] = dict(
            first8_indices=[r['original_index'] for r in family_rows[:8]],
            first8=cohort(family_rows[:8], routes), remaining=cohort(family_rows[8:], routes))
    return result, rows


def contract():
    config = read(BASE / 'configuration.json')
    source = Path(config['input'])
    check(config['requests'] == 132 and config['rate'] == 8 and config['rounds'] == 1,
          'Wrong measurement contract')
    check(config['tp'] == 4 and config['gpus'] == [4, 5, 6, 7], 'Wrong execution resources')
    check(sha(source) == config['input_sha256'], 'Frozen input hash changed')
    payload = read(source)
    jobs = payload['jobs']
    digest = hashlib.sha256(json.dumps(jobs, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    check(digest == payload['contract']['tokens_sha256'], 'Frozen jobs digest disagreement')
    check(len(jobs) == 132 and [j['original_index'] for j in jobs] == list(range(132)), 'Wrong input indexes')
    check(Counter(j['family'] for j in jobs) == {0: 33, 3: 33, 5: 33, 6: 33}, 'Wrong family subset')
    check(Counter(j['role'] for j in jobs) == {'branch': 128, 'full_trunk': 4}, 'Wrong roles')
    original = Path(payload['contract']['source_file'])
    check(sha(original) == payload['contract']['source_file_sha256'], 'Source workload changed')
    originals = read(original)['jobs']
    source_indices = [j['source_original_index'] for j in jobs]
    check(source_indices == sorted(set(source_indices)), 'Source order or uniqueness changed')
    for job in jobs:
        source_job = originals[job['source_original_index']]
        check(all(job[k] == source_job[k] for k in ('tokens', *FIELDS[2:])), 'Subset changed source content')
    arrival = read(BASE / 'arrival_contract.json')
    offsets = arrival['offsets']
    check(arrival['rate'] == 8 and arrival['seed'] == config['arrival_seed'] == 25402, 'Wrong arrival contract')
    expected, elapsed = [], 0
    rng = random.Random(25402)
    for _ in jobs:
        elapsed += rng.expovariate(8)
        expected.append(elapsed)
    check(offsets == expected and Path(arrival['input']) == source, 'Arrival sequence differs from frozen seed')
    return config, jobs, offsets


def render(summary):
    config = summary['configuration']
    lines = ['# Four-family trial', '',
        f"{config['model']}; TP4, GPU4-7, rate8, 132 frozen requests, one cold run per method.", '',
        '| Method | Status/completed | Mean TTFT ms | P50 ms | P99 ms | <=500ms goodput req/s |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for run in summary['runs']:
        m = run['metrics']
        values = f"{m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p50']:.3f} | {m['ttft_ms']['p99']:.3f} | {m['slo_goodput_rps']:.3f}" if m else 'unavailable | unavailable | unavailable | unavailable'
        lines.append(f"| {run['method']} | {run['status']} {run['completed_journal_requests']}/132 | {values} |")
    previous_status = summary['previous_full']['status']
    lines += [f'| Previous Full (same subset/budget) | {previous_status} | unavailable | unavailable | unavailable | unavailable |', '',
        'Goodput denominator: first client send to last client finish. TTFT: first SSE output token minus send.',
        'P99 uses round(.99*(n-1)); 132 requests provide weak tail evidence. Subcohort goodputs use their own spans and are not additive.',
        'Capacity: SPC528 State versus Full16 State+65536 Factor tokens; dominant capacity matched, actual bytes including auxiliary storage/graphs are reported separately.', '',
        'Comparison versus SPC: ' + json.dumps(summary['improvement_vs_spc']),
        'Output ID differences: ' + json.dumps(summary['output_token_comparison']) + '; precision certification deferred.', '']
    for run in summary['runs']:
        lines += [f"## {run['method']}", '', f"Raw lane: {run['path']}", '']
        if run['metrics'] is None:
            lines += [f"Failed: {run['error']}", 'Server error lines: ' + json.dumps(run['server_errors']),
                      run['missing_metrics_reason'], 'Partial journal results are not included in performance cohorts.',
                      'Missing failure artifacts: ' + json.dumps(run['missing_failure_artifacts']) +
                      '; stop memory snapshots unavailable when absent.', '']
        else:
            m = run['metrics']
            lines += [f"SLO passed {m['slo_passed']}/132; span {m['completion_window_s']:.6f}s; active prefill {m['active_token_total']} tokens (prompt-cached), matched to all logged chunks.",
                'Factor restore routes: ' + json.dumps(run['factor_routes']),
                'State lifecycle delta: ' + json.dumps(run['state_lifecycle_delta']),
                'Factor stop counters (evictions/skips/reclaim/occupancy): ' + json.dumps(run['factor_stop_stats']), '',
                '| Cohort (arrival index / family visit order) | N | Mean TTFT ms | P50 ms | P99 ms | Active tokens mean |',
                '| --- | ---: | ---: | ---: | ---: | ---: |']
            cohorts = [(f"index {w['first_index']}-{w['last_index']}", w) for w in run['windows32']]
            cohorts += [(f'family {f} {phase}', data[phase]) for f, data in run['by_family_visit'].items()
                        for phase in ('first8', 'remaining')]
            for label, data in cohorts:
                t = data['ttft_ms']
                lines.append(f"| {label} | {data['requests']} | {t['mean']:.3f} | {t['p50']:.3f} | {t['p99']:.3f} | {data['active_tokens']['mean']:.3f} |")
            lines.append('')
        lines += ['| Edge/rank | State occupied/peak | Torch allocated bytes | Torch peak bytes | Device used bytes |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for edge, snapshots in run['memory'].items():
            for s in snapshots:
                lines.append(f"| {edge}/{s['rank']} | {s['occupied_state_slots']}/{s['peak_state_slots']} | {s['torch_allocated_bytes']} | {s['torch_peak_allocated_bytes']} | {s['device_used_bytes']} |")
        lines.append('')
    lines += ['Cold cohorts include ordinary full-trunk requests; first8 means visit order in the frozen input, not family_ordinal. Differences alone do not establish a cold-start cause.',
              'Missing restore routes do not mean source=0. Component memory and snapshots are in summary.json; device-used includes CUDA/non-Torch allocations.',
              'Input checks cover frozen token/source hashes and request metadata/lengths; raw HTTP token payloads are not independently logged.',
              'No previous same-subset measurement exists; eight-family results are not a paired baseline.', '',
              f"Configuration: {BASE / 'configuration.json'}; arrivals: {BASE / 'arrival_contract.json'}.",
              'Reproduce: `PYTHONDONTWRITEBYTECODE=1 python codex_coding/src/v0.1.20.62/analyze_toolmind_four_family.py`']
    return '\n'.join(lines) + '\n'


def main():
    global BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-imports', action='store_true')
    parser.add_argument('--base', type=Path, default=BASE)
    args = parser.parse_args()
    BASE = args.base
    if args.check_imports:
        check(not any(n == 'torch' or n.startswith('sglang') for n in sys.modules), 'GPU/server import detected')
        print('CPU-only imports passed')
        return 0
    output = BASE / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    try:
        config, jobs, offsets = contract()
        runs, rows = [], {}
        for method in METHODS:
            run, completed = analyze(method, config, jobs, offsets)
            runs.append(run)
            rows[method] = completed
        summary = dict(status='complete' if all(rows.values()) else 'incomplete_measurement',
            configuration={k: config[k] for k in ('model', 'tp', 'gpus', 'rate', 'requests',
                'rounds', 'input', 'input_sha256', 'arrival_seed', 'chunked_prefill_size',
                'prefill_graph_max_tokens', 'state_to_factor_tokens', 'state_equivalent_budget', 'methods')},
            configuration_path=str(BASE / 'configuration.json'),
            runs=runs, improvement_vs_spc=None, improvement_vs_previous=None,
            previous_full=config.get('previous_deferix', dict(
                status='missing', reason='No previous exact 132-subset/budget measurement.')),
            output_token_comparison=None, script_sha256=sha(Path(__file__)),
            helper_sha256={name: sha(Path(__file__).with_name(name)) for name in
                          ('analyze_toolmind_branch_serving.py', 'analyze_prefill_admission.py')})
        if all(rows.values()):
            a, b = [rows[m] for m in METHODS]
            check(all(all(x[k] == y[k] for k in (*FIELDS, 'arrival_offset_s', 'prompt_tokens', 'sampling_params'))
                      for x, y in zip(a, b)), 'Pairing disagreement')
            check(max(r['client_finished_monotonic_s'] for r in a) <
                  min(r['client_sent_monotonic_s'] for r in b), 'Measurements were not serial')
            left, right = [r['metrics'] for r in runs]
            summary['improvement_vs_spc'] = {f'ttft_{k}_reduction_pct':
                100 * (left['ttft_ms'][k] - right['ttft_ms'][k]) / left['ttft_ms'][k]
                for k in ('mean', 'p50', 'p99')}
            summary['improvement_vs_spc']['goodput_increase_pct'] = (
                100 * (right['slo_goodput_rps'] - left['slo_goodput_rps']) / left['slo_goodput_rps']
                if left['slo_goodput_rps'] else None)
            different = [x['original_index'] for x, y in zip(a, b) if x['output_token_ids'] != y['output_token_ids']]
            summary['output_token_comparison'] = dict(pairs=132, different=len(different), indices=different,
                                                     precision_certified=False)
            with (output / 'paired_requests.csv').open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['index', 'source_index', 'family', 'spc_ttft_ms', 'full_ttft_ms',
                    'saving_ms', 'spc_active_tokens', 'full_active_tokens', 'different_output_ids'])
                for x, y in zip(a, b):
                    writer.writerow([x['original_index'], x['source_original_index'], x['family'],
                        x['ttft_ms'], y['ttft_ms'], x['ttft_ms'] - y['ttft_ms'],
                        x['prompt_tokens'] - x['cached_tokens'], y['prompt_tokens'] - y['cached_tokens'],
                        x['output_token_ids'] != y['output_token_ids']])
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        (output / 'report.md').write_text(render(summary))
        print(json.dumps(dict(status=summary['status'], output=str(output),
            runs=[dict(method=r['method'], status=r['status'], completed=r['completed_journal_requests'],
                       metrics=r['metrics']) for r in runs]), indent=2))
        return 0
    except (ValueError, AssertionError, KeyError, OSError, TypeError) as exc:
        failure = dict(status='invalid_measurement', error=str(exc), metrics=None)
        (output / 'summary.json').write_text(json.dumps(failure, indent=2) + '\n')
        (output / 'report.md').write_text('Analysis stopped: original measurement/contract validation failed.\n\n' + str(exc) + '\n')
        print(json.dumps(failure), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
