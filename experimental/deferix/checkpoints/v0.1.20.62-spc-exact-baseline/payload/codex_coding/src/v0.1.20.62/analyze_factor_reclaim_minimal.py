"""Bounded CPU analysis of the frozen SPC/LRU/prefix 32768-token trial."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.dont_write_bytecode = True
from analyze_toolmind_branch_serving import chunk_batches, metrics
from analyze_toolmind_four_family import FIELDS, check, read, sha, validate_row


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_four_family_reclaim32768_r1'
FROZEN = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_four_family/workload.json'
ARMS = ('spc_state_only', 'full_factor_lru', 'full_factor_prefix')
JOB_SHA256 = '4df8c26956ef4bf424182a3b1868d12cfed5097f5a616e3d337c81630251993c'
LIMITS = [
    'One trial per arm; 132 requests provide weak tail evidence and no causal or stability certification.',
    'SPC272 versus Full16+32768 matches State temporal + Factor raw capacity only; auxiliary bytes/graphs are separate.',
    'The previous 65536-token trial has different capacity (SPC528); context only, never a performance baseline.',
    'Only the reclaim action subclass and capacity are authorized changes; model/kernel identity comes from recorded configuration/launch evidence.',
    'Input hashes and actual prompt lengths/metadata are checked; HTTP input token payloads are not independently logged.',
    'Output token differences are reported; numerical precision is not certified, even when IDs match.',
    'Missing routes do not imply source=0; shallow means logged restore endpoint <=33 tokens.',
    'Failed, incomplete, or invalid arms have null performance metrics; partial latencies are never summarized.',
    'No additional experiments are launched or proposed automatically.',
]


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def underlying(spec, arm):
    return spec.get('underlying_method', spec.get('factor_memory_method',
                    spec.get('method', 'spc_state_only' if arm == ARMS[0] else 'full_factor')))


def contract(base):
    config = read(base / 'configuration.json')
    check((config['requests'], config['rate'], config['rounds'], config['arrival_seed']) ==
          (132, 8, 1, 25402), 'Wrong fixed request/rate/round/seed contract')
    check(config['tp'] == 4, 'Expected four-rank memory evidence')
    check(config['state_equivalent_budget'] == 272, 'Wrong capacity accounting contract')
    check(set(config['methods']) == set(ARMS), 'Expected exactly SPC/LRU/prefix methods map')
    for arm in ARMS:
        spec = config['methods'][arm]
        check(spec['state_budget'] == (272 if arm == ARMS[0] else 16), f'{arm}: State budget')
        check(spec['factor_capacity'] == (0 if arm == ARMS[0] else 32768), f'{arm}: Factor budget')
        check(underlying(spec, arm) == ('spc_state_only' if arm == ARMS[0] else 'full_factor'),
              f'{arm}: underlying serving method')
    lru, prefix = [config['methods'][arm] for arm in ARMS[1:]]
    check(lru['reclaim_strategy'] == 'whole' and prefix['reclaim_strategy'] == 'prefix',
          'Wrong Full reclaim strategies')
    check({k: v for k, v in lru.items() if k != 'reclaim_strategy'} ==
          {k: v for k, v in prefix.items() if k != 'reclaim_strategy'},
          'Full serving policies differ beyond reclaim strategy')
    source = Path(config['input'])
    check(sha(source) == config['input_sha256'] == sha(FROZEN), 'Frozen input bytes changed')
    payload = read(source)
    jobs = payload['jobs']
    digest = hashlib.sha256(json.dumps(jobs, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    check(digest == payload['contract']['tokens_sha256'] == JOB_SHA256, 'Frozen job/token hash changed')
    check([j['original_index'] for j in jobs] == list(range(132)), 'Wrong input order/count')
    check(Counter(j['family'] for j in jobs) == {0: 33, 3: 33, 5: 33, 6: 33}, 'Wrong four families')
    check(Counter(j['role'] for j in jobs) == {'branch': 128, 'full_trunk': 4}, 'Wrong roles')
    original = Path(payload['contract']['source_file'])
    check(sha(original) == payload['contract']['source_file_sha256'], 'Original source hash changed')
    originals = read(original)['jobs']
    for job in jobs:
        old = originals[job['source_original_index']]
        check(all(job[k] == old[k] for k in ('tokens', *FIELDS[2:])), 'Actual source tokens changed')
    arrival = read(base / 'arrival_contract.json')
    check(arrival['rate'] == 8 and arrival['seed'] == 25402 and Path(arrival['input']) == source,
          'Wrong arrival contract')
    expected, elapsed = [], 0
    rng = random.Random(25402)
    for _ in jobs:
        elapsed += rng.expovariate(8)
        expected.append(elapsed)
    check(arrival['offsets'] == expected, 'Arrival offsets differ from seed25402 Poisson rate8')
    return config, jobs, expected


def exact_batches(log):
    """Reuse the existing chunk window, but sum integer tokens without mean rounding."""
    summary = chunk_batches(log)
    active, skip, rows = False, False, []
    for line in log.splitlines():
        if 'TP0] ReqTimeStats(rid=control_start,' in line:
            check(not active, 'Duplicate control_start')
            active, skip = True, True
        if 'TP0] ReqTimeStats(rid=control_stop,' in line:
            break
        match = re.search(r'TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+).*cuda graph: (True|False)', line)
        if active and match:
            count, tokens = int(match[1]), int(match[2])
            if skip:
                check((count, tokens) == (1, 32), 'Wrong control_start forward')
                skip = False
            else:
                rows.append((count, tokens, match[3] == 'True'))
    check(len(rows) == summary['count'] and sum(r[0] for r in rows) == summary['requests'] and
          sum(r[2] for r in rows) == summary['graph_batches'], 'Chunk helper window disagreement')
    return dict(**summary, token_total=sum(r[1] for r in rows),
                tokens_per_request=sum(r[1] for r in rows) / 132,
                eager_batches=len(rows) - summary['graph_batches'])


def routes_summary(routes):
    return dict(calls=len(routes), from_zero=sum(r['source'] == 0 for r in routes),
                from_state=sum(r['source'] > 0 for r in routes),
                restore_token_total=sum(r['restore_tokens'] for r in routes),
                restore_tokens_avg=(sum(r['restore_tokens'] for r in routes) / len(routes) if routes else None),
                restore_tokens_max=max((r['restore_tokens'] for r in routes), default=None))


def analyze(base, arm, spec, jobs, offsets):
    folder = base / f'rate8/{arm}_r1'
    lane = folder / 'state_plain'
    result = dict(arm=arm, method=underlying(spec, arm), strategy=spec.get('strategy',
        spec.get('reclaim_strategy', spec.get('factor_eviction'))), path=str(lane),
        status='missing', completed_journal_requests=0, metrics=None, issues=[], memory={},
        factor_routes=None, factor_counters_by_rank={}, prefix_counters_by_rank={},
        factor_stop_stats_by_rank={}, evidence_sha256={})
    rows = None
    try:
        status = read(lane / 'status.json')
        result['status'] = status['status']
        result['error'] = status.get('error')
        journal = jsonl(lane / 'requests.jsonl') if (lane / 'requests.jsonl').exists() else []
        result['completed_journal_requests'] = len(journal)
        for edge in ('start', 'stop'):
            snapshots = []
            for rank in range(4):
                path = lane / f'memory_rank{rank}_{edge}.json'
                if not path.exists() and status['status'] != 'completed':
                    continue
                snap = read(path)
                check(snap['rank'] == rank and snap['method'] in (arm, result['method']), f'Wrong snapshot: {path}')
                check(snap['state_capacity'] == spec['state_budget'], f'Wrong State capacity: {path}')
                check(snap['kv_token_capacity'] == 524288, f'Wrong KV capacity: {path}')
                account = snap['budget_accounting']
                check(account['state_to_factor_tokens'] == 128 and
                      account['dominant_capacity_bytes'] == 272 * account['state_temporal_bytes_per_slot'],
                      f'Wrong 272-unit accounting: {path}')
                check(account['dominant_capacity_bytes'] ==
                      snap['components']['persistent_state_arena_bytes'] + account['full_factor_raw_bytes'],
                      f'Budget components disagree: {path}')
                factor = snap.get('full_factor')
                if arm != ARMS[0]:
                    check(factor['capacity_tokens'] == 32768, f'Wrong Factor capacity: {path}')
                    check(0 <= factor['used_tokens'] <= factor['peak_tokens'] <= 32768, f'Wrong occupancy: {path}')
                    if edge == 'stop':
                        result['factor_stop_stats_by_rank'][str(rank)] = factor
                        result['factor_counters_by_rank'][str(rank)] = {k: factor.get(k) for k in
                            ('evicted', 'reclaim_calls', 'reclaim_freed_tokens', 'reclaim_zero_yield',
                             'reclaim_ms', 'skipped_capacity', 'skipped_unbacked_prefix', 'used_tokens', 'peak_tokens')}
                        result['prefix_counters_by_rank'][str(rank)] = {
                            k: v for k, v in factor.items() if k.startswith('prefix_trim_') and not isinstance(v, list)}
                        if 'prefix_trim_events' in factor:
                            check(len(factor['prefix_trim_events']) <= 256, f'Prefix trace exceeds bound: {path}')
                snapshots.append(snap)
            result['memory'][edge] = snapshots
        result['state_peak_slots_by_rank'] = {str(s['rank']): s['peak_state_slots']
            for s in result['memory']['stop']}
        events = jsonl(lane / 'events_rank0.jsonl') if (lane / 'events_rank0.jsonl').exists() else []
        result['lifecycle_boundaries'] = [e for e in events if e.get('kind') in ('start', 'stop')]
        result['pressure_events'] = [e for e in events if e.get('kind') == 'first_factor_pressure']
        log_path = lane / 'server/server.log'
        log = log_path.read_text(errors='replace') if log_path.exists() else ''
        result['server_errors'] = list(dict.fromkeys(line.strip() for line in log.splitlines()
            if re.search(r'(?:\w*(?:Error|Exception):|CUDA error:|Fatal Python error:|what\(\):)', line)
            and not line.lstrip().startswith(('File ', 'frame #'))))
        for path in [base / 'configuration.json', base / 'arrival_contract.json', folder / 'validation.json',
                     *lane.glob('*.json'), *lane.glob('*.jsonl'), log_path, lane / 'server/launch.json']:
            if path.is_file():
                result['evidence_sha256'][str(path.relative_to(base))] = sha(path)
        if status['status'] != 'completed':
            result['issues'].append(status.get('error') or 'Arm missing, failed, or still running')
            return result, None
        check(read(folder / 'validation.json')['status'] == 'passed', f'{arm}: validation did not pass')
        result['launch'] = read(lane / 'server/launch.json')
        rows = read(lane / 'requests.json')
        check(len(rows) == len(journal) == 132, f'{arm}: expected 132 completions')
        by_index = {r['original_index']: r for r in journal}
        check(len(by_index) == 132 and sorted(by_index) == list(range(132)), f'{arm}: journal indexes')
        for i, row in enumerate(rows):
            validate_row(row, jobs[i], offsets[i])
            check(row == by_index[i], f'{arm}: JSON/JSONL disagreement at {i}')
        starts = [e for e in events if e.get('kind') == 'start']
        stops = [e for e in events if e.get('kind') == 'stop']
        check(len(starts) == len(stops) == 1, f'{arm}: incomplete lifecycle boundaries')
        start, stop = starts[0], stops[0]
        check(start['snapshot']['families'] == start['snapshot']['states'] == 0, f'{arm}: cache not cold')
        sent = min(r['client_sent_monotonic_s'] for r in rows)
        finished = max(r['client_finished_monotonic_s'] for r in rows)
        check(start['time_ns'] / 1e9 <= sent < finished <= stop['time_ns'] / 1e9,
              f'{arm}: requests outside measurement boundaries')
        result['timing'] = dict(first_send_s=sent, last_finish_s=finished,
                                lifecycle_start_ns=start['time_ns'], lifecycle_stop_ns=stop['time_ns'])
        batches = exact_batches(log)
        measured = metrics(rows)
        check(batches['token_total'] == measured['active_token_total'], f'{arm}: prefill/client tokens disagree')
        check(batches['requests'] >= 132, f'{arm}: missing measured chunk forwards')
        result['prefill_batches'] = batches
        result['full_prefill_tokens_avg'] = batches['tokens_per_request']
        if arm != ARMS[0]:
            receipt = read(lane / 'factor_aware_rank0.json')
            routes = receipt['routes']
            by_rid = {r['rid']: r for r in rows}
            check(len({r['rid'] for r in routes}) == len(routes), f'{arm}: duplicate routes')
            for r in routes:
                check(r['rid'] in by_rid and 0 <= r['source'] <= r['endpoint'] <= by_rid[r['rid']]['prompt_tokens']
                      and r['restore_tokens'] == r['endpoint'] - r['source'], f'{arm}: invalid route')
            result['factor_routes'] = dict(all=routes_summary(routes),
                shallow_endpoint_le33=routes_summary([r for r in routes if r['endpoint'] <= 33]))
            result['factor_aware_stats'] = {k: v for k, v in receipt.items() if k != 'routes'}
            result['factor_stop_stats_rank0_event'] = stop['snapshot'].get('full_factor')
        result['metrics'] = measured
        return result, rows
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError, ZeroDivisionError) as error:
        result['status'] = 'invalid' if result['status'] == 'completed' else result['status']
        result['issues'].append(f'{type(error).__name__}: {error}')
        result['metrics'] = None
        return result, None


def improvement(baseline, candidate):
    result = {f'ttft_{key}_reduction_pct': 100 * (baseline['ttft_ms'][key] - candidate['ttft_ms'][key]) /
              baseline['ttft_ms'][key] if baseline['ttft_ms'][key] else None for key in ('mean', 'p50', 'p99')}
    result['goodput_increase_pct'] = (100 * (candidate['slo_goodput_rps'] - baseline['slo_goodput_rps']) /
        baseline['slo_goodput_rps'] if baseline['slo_goodput_rps'] else None)
    return result


def render(summary, base):
    config = summary.get('configuration', {})
    lines = ['# Fixed four-family reclaim trial', '',
        f"{config.get('model', 'unavailable')}; TP{config.get('tp', 'unavailable')}; GPUs {config.get('gpus')}; "
        '132 jobs; rate8; seed25402; SPC272 / Full16+32768; one current trial per arm.', '',
        '| Arm | Status/completed | Mean TTFT ms | P50 ms | P99 ms | <=500ms goodput req/s |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for run in summary['runs']:
        m = run['metrics']
        values = (f"{m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p50']:.3f} | {m['ttft_ms']['p99']:.3f} | "
                  f"{m['slo_goodput_rps']:.3f}" if m else 'unavailable | unavailable | unavailable | unavailable')
        lines.append(f"| {run['arm']} | {run['status']} {run['completed_journal_requests']}/132 | {values} |")
    lines += ['', 'Comparison validation: ' + summary['status'],
              'Contract/serial issues: ' + json.dumps(summary['issues']),
              'Prefix versus SPC: ' + json.dumps(summary['improvement_vs_spc']),
              'Prefix versus current LRU (previous Deferix control): ' + json.dumps(summary['improvement_vs_previous']),
              'LRU versus SPC: ' + json.dumps(summary['lru_vs_spc']),
              'Output token differences (not precision certification): ' + json.dumps(summary['output_token_comparison']), '',
              'TTFT = first SSE output token minus HTTP send; goodput = count(TTFT<=500ms) / (last finish - first send).',
              'P50 is median; P99 uses round(.99*(n-1)). Exact prefill totals include all middle chunks, exclude controls.', '']
    for run in summary['runs']:
        lines += [f"## {run['arm']}", '', 'Evidence: ' + run['path'], 'Issues: ' + json.dumps(run['issues'])]
        if run['metrics']:
            m = run['metrics']
            lines += [f"SLO passed {m['slo_passed']}/132; completion window {m['completion_window_s']:.6f}s.",
                'Average full prefill tokens/request (prompt-cached): ' + str(run['full_prefill_tokens_avg']),
                'Prefill chunks: ' + json.dumps(run['prefill_batches']),
                'Routes (all and endpoint<=33): ' + json.dumps(run['factor_routes'])]
        lines += ['State peak slots by rank: ' + json.dumps(run.get('state_peak_slots_by_rank')),
                  'Full reclaim counters by rank: ' + json.dumps(run['factor_counters_by_rank']),
                  'Prefix counters (original names) by rank: ' + json.dumps(run['prefix_counters_by_rank']),
                  'All additional prefix/Full stats retain their original field names in summary.json.', '']
    lines += ['Limits:', *['- ' + s for s in LIMITS], '',
              f'Configuration: {base / "configuration.json"}; arrivals: {base / "arrival_contract.json"}.',
              'Reproduce: `PYTHONDONTWRITEBYTECODE=1 python codex_coding/src/v0.1.20.62/'
              f'analyze_factor_reclaim_minimal.py --base "{base}"`']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--check-imports', action='store_true', help='Check CPU-only imports without reading/writing results')
    args = parser.parse_args()
    if args.check_imports:
        check(not any(n == 'torch' or n.startswith('sglang') for n in sys.modules), 'GPU/server import detected')
        print('CPU-only imports passed')
        return 0
    base = args.base.resolve()
    summary = dict(status='invalid_contract', runs=[], issues=[], configuration_path=str(base / 'configuration.json'),
        improvement_vs_spc=None, improvement_vs_previous=None, lru_vs_spc=None,
        output_token_comparison=None, limits=LIMITS, script_sha256=sha(Path(__file__)),
        previous_deferix='Current 32768 LRU arm; 65536 history is capacity context only.',
        helper_sha256={name: sha(Path(__file__).with_name(name)) for name in
            ('analyze_toolmind_branch_serving.py', 'analyze_toolmind_four_family.py', 'analyze_prefill_admission.py')})
    try:
        config, jobs, offsets = contract(base)
        summary['configuration'] = {k: v for k, v in config.items() if k != 'launch_templates'}
        summary['status'] = 'invalid_comparison'
        pairs = {}
        for arm in ARMS:
            run, rows = analyze(base, arm, config['methods'][arm], jobs, offsets)
            summary['runs'].append(run)
            pairs[arm] = rows
        valid = [r for r in summary['runs'] if r['metrics'] is not None]
        ordered = sorted(valid, key=lambda r: r['timing']['first_send_s'])
        for left, right in zip(ordered, ordered[1:]):
            check(left['timing']['last_finish_s'] < right['timing']['first_send_s'] and
                  left['timing']['lifecycle_stop_ns'] < right['timing']['lifecycle_start_ns'],
                  'Arm measurement/lifecycle windows overlap; serial comparison invalid')
        summary['serial_order'] = [r['arm'] for r in ordered]
        summary['serial_windows_verified'] = len(valid) == 3
        if pairs[ARMS[1]] is not None and pairs[ARMS[2]] is not None:
            left, right = [summary['runs'][i]['launch'] for i in (1, 2)]
            left_argv, right_argv = list(left['argv']), list(right['argv'])
            left_argv[left_argv.index('--port') + 1] = right_argv[right_argv.index('--port') + 1]
            check(left_argv == right_argv, 'Full launch argv differ beyond port')
            check({k: v for k, v in left['environment'].items() if k not in ('LIFECYCLE_OUTPUT', 'FULL_FACTOR_RECLAIM_MODE')} ==
                  {k: v for k, v in right['environment'].items() if k not in ('LIFECYCLE_OUTPUT', 'FULL_FACTOR_RECLAIM_MODE')},
                  'Full launch environment differs beyond output path/reclaim action')
            check(left['environment']['FULL_FACTOR_RECLAIM_MODE'] == 'whole' and
                  right['environment']['FULL_FACTOR_RECLAIM_MODE'] == 'prefix', 'Full launch reclaim action mismatch')
            check(left['experiment_sources'] == right['experiment_sources'] == config['source_hashes'],
                  'Full launch source fingerprints disagree')
        for left in ARMS:
            for right in ARMS[ARMS.index(left) + 1:]:
                if pairs[left] is not None and pairs[right] is not None:
                    check(all(all(a[k] == b[k] for k in (*FIELDS, 'arrival_offset_s', 'prompt_tokens', 'sampling_params'))
                              for a, b in zip(pairs[left], pairs[right])), f'Pairing mismatch: {left}/{right}')
        summary['status'] = 'complete' if len(valid) == 3 else 'incomplete_measurement'
        if len(valid) == 3:
            spc, lru, prefix = [r['metrics'] for r in summary['runs']]
            summary['improvement_vs_spc'] = improvement(spc, prefix)
            summary['improvement_vs_previous'] = improvement(lru, prefix)
            summary['lru_vs_spc'] = improvement(spc, lru)
            prefix_stats = summary['runs'][2]['factor_stop_stats_by_rank']
            trace = prefix_stats['0'].get('prefix_trim_events', [])
            check(all(stats.get('prefix_trim_events', []) == trace for stats in prefix_stats.values()),
                  'TP ranks disagree on prefix reclaim events')
            trims = [event for event in trace if event['outcome'] == 'prefix']
            next_whole = [dict(trim=event, following=trace[i + 1])
                for i, event in enumerate(trace[:-1])
                if event['outcome'] == 'prefix' and trace[i + 1]['group'] == event['group']
                and trace[i + 1]['outcome'] != 'prefix']
            summary['prefix_retention_audit'] = dict(
                tp_events_identical=True,
                trace_dropped=prefix_stats['0'].get('prefix_trim_events_dropped'),
                successful_trims=len(trims),
                trims_satisfying_shortage=[event for event in trims
                    if event['freed_tokens'] >= event['required_pages'] * 16],
                trims_followed_by_same_record_whole_eviction=len(next_whole),
                immediate_followup_examples=next_whole[:5],
                outcomes=dict(Counter(event['outcome'] for event in trace)),
                kv_tree_reclaim_calls_by_arm={r['arm']: {
                    str(s['rank']): s.get('kv_tree_reclaim_calls') for s in r['memory']['stop']}
                    for r in summary['runs']},
                limits='Ordered reclaim events plus the unchanged synchronous victim loop explain immediate reselection; host reclaim timers are not GPU or TTFT components.')
            summary['output_token_comparison'] = {}
            for left, right in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2])):
                different = [a['original_index'] for a, b in zip(pairs[left], pairs[right])
                             if a['output_token_ids'] != b['output_token_ids']]
                summary['output_token_comparison'][f'{left}_vs_{right}'] = dict(
                    pairs=132, different=len(different), indices=different, precision_certified=False)
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError) as error:
        summary['issues'].append(f'{type(error).__name__}: {error}')
    output = base / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    report = render(summary, base)
    (output / 'summary.md').write_text(report)
    print('\n'.join(report.splitlines()[:14]))
    return 0 if summary['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
