"""Summarize complete or failed ToolMind runs without imputing missing metrics."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

from analyze_prefill_admission import distribution, measured_batches


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_serving'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunk_batches(log):
    """Count every forward between the isolated control requests, including middle chunks."""
    active = False
    skip_start = False
    rows = []
    stopped = False
    for line in log.splitlines():
        if 'TP0] ReqTimeStats(rid=control_start,' in line:
            active, skip_start = True, True
        if 'TP0] ReqTimeStats(rid=control_stop,' in line:
            stopped = True
            break
        item = re.search(r'TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+).*cuda graph: (True|False)', line)
        if active and item:
            count,tokens = int(item[1]),int(item[2])
            if skip_start:
                assert (count,tokens)==(1,32)
                skip_start=False
            else:
                rows.append(dict(requests=count,tokens=tokens,graph=item[3]=='True'))
    assert stopped and rows and not skip_start
    return dict(count=len(rows),requests=sum(r['requests'] for r in rows),
                graph_batches=sum(r['graph'] for r in rows),
                tokens=distribution([r['tokens'] for r in rows]),first_batches=rows[:8])


def metrics(rows):
    elapsed = max(r['client_finished_monotonic_s'] for r in rows) - min(
        r['client_sent_monotonic_s'] for r in rows)
    passed = sum(r['ttft_ms'] <= 500 for r in rows)
    active = [r['prompt_tokens'] - r['cached_tokens'] for r in rows]
    return dict(requests=len(rows), ttft_ms=distribution([r['ttft_ms'] for r in rows]),
        completion_window_s=elapsed, completion_rps=len(rows) / elapsed,
        slo_ms=500, slo_passed=passed, slo_goodput_rps=passed / elapsed,
        active_tokens=distribution(active), active_token_total=sum(active),
        prompt_token_total=sum(r['prompt_tokens'] for r in rows),
        cached_token_total=sum(r['cached_tokens'] for r in rows),
        send_lag_ms=distribution([r['send_lag_ms'] for r in rows]))


def analyze(method, base, jobs, offsets):
    folder = base / f'rate8/{method}_r1'
    lane = folder / 'state_plain'
    status = read(lane / 'status.json')
    log = (lane / 'server/server.log').read_text(errors='replace')
    journal = [json.loads(line) for line in (lane / 'requests.jsonl').read_text().splitlines()]
    result = dict(method=method, run=str(folder), status=status['status'],
                  planned_requests=len(jobs), completed_journal_requests=len(journal),
                  metrics=None, issues=[], windows=[])
    launch = read(lane / 'server/launch.json')
    result['launch'] = dict(argv=launch['argv'], environment=launch['environment'])
    result['evidence_sha256'] = {str(p.relative_to(base)): sha(p) for p in
        (lane / 'requests.jsonl', lane / 'status.json', lane / 'server/server.log')}
    if status['status'] != 'completed':
        result['issues'].append(status.get('error', 'incomplete run'))
        result['issues'].extend(sorted({line for line in log.splitlines()
            if line.startswith(('ValueError: ', 'RuntimeError: ', 'KeyError: ')) and line != 'RuntimeError: Traceback (most recent call last):'}))
        if 'Full Factor graph metadata capacity exceeded' in log:
            result['issues'].append('Server RuntimeError: Full Factor graph metadata capacity exceeded')
        result['missing_metrics_reason'] = 'No complete comparable run; partial data cannot establish TTFT or goodput.'
    else:
        assert read(folder / 'validation.json')['status'] == 'passed'
        rows = read(lane / 'requests.json')
        assert len(rows) == len(jobs) == len(journal) == 1032
        assert sorted(r['original_index'] for r in journal) == list(range(1032))
        for i, (r, j) in enumerate(zip(rows, jobs)):
            assert all(r[k] == j[k] for k in
                       ('original_index', 'role', 'family', 'family_ordinal', 'endpoint', 'suffix_tokens'))
            assert r['prompt_tokens'] == len(j['tokens']) and r['arrival_offset_s'] == offsets[i]
            assert len(r['output_token_ids']) == 1 and r['stream'] is True
        result['metrics'] = metrics(rows)
        batches = chunk_batches(log)
        result['prefill_logged_token_total'] = round(batches['tokens']['mean'] * batches['count'])
        result['prefill_logged_tokens_per_request'] = result['prefill_logged_token_total'] / len(rows)
        result['prefill_log_matches_client_accounting'] = (
            result['prefill_logged_token_total'] == result['metrics']['active_token_total'])
        assert batches['requests'] >= len(rows), batches
        result['prefill_batches'] = batches
        result['prefill_graph_batch_fraction'] = batches['graph_batches'] / batches['count']
        result['windows'] = [dict(first_index=start, last_index=min(start + 128, len(rows)) - 1,
                                  **metrics(rows[start:start + 128]))
                             for start in range(0, len(rows), 128)]
        result['by_role'] = {role: metrics([r for r in rows if r['role'] == role])
                             for role in ('full_trunk', 'branch')}
        result['worst_requests'] = sorted(rows, key=lambda r: r['ttft_ms'], reverse=True)[:10]
    memory = {}
    for edge in ('start', 'stop'):
        snapshots = []
        for rank in range(4):
            path = lane / f'memory_rank{rank}_{edge}.json'
            if not path.exists():
                continue
            snap = read(path)
            assert snap['method'] == method
            assert snap['state_capacity'] == (272 if method == 'spc_state_only' else 16)
            account = snap['budget_accounting']
            assert account['state_to_factor_tokens'] == 128
            assert account['dominant_capacity_bytes'] == 272 * account['state_temporal_bytes_per_slot']
            snapshots.append({k: snap[k] for k in (
                'rank', 'state_capacity', 'occupied_state_slots', 'peak_state_slots',
                'runtime_families', 'local_state_cap', 'torch_allocated_bytes',
                'torch_peak_allocated_bytes', 'budget_accounting', 'full_factor')})
        if result['status'] == 'completed':
            assert len(snapshots) == 4
        memory[edge] = snapshots
    result['memory'] = memory
    events = lane / 'events_rank0.jsonl'
    if events.exists():
        result['lifecycle_boundaries'] = [r for line in events.read_text().splitlines()
            if (r := json.loads(line)).get('kind') in ('start', 'stop')]
    factor = lane / 'factor_aware_rank0.json'
    if factor.exists():
        stats = read(factor)
        result['factor_planner'] = {k: stats[k] for k in
            ('snapshot_count', 'snapshot_ms', 'coverage_stale_rejected', 'runtime_plan_reuse') if k in stats}
        accepted = stats.get('accepted', [])
        result['factor_planner']['accepted_count'] = sum(r['accepted'] for r in accepted)
        result['factor_planner']['reported_solve_ms'] = sum(r.get('solve_ms', 0) for r in accepted)
        routes = stats.get('routes', [])
        result['factor_routes'] = dict(calls=len(routes),
            from_zero=sum(r['source']==0 for r in routes),
            from_state=sum(r['source']>0 for r in routes),
            restore_tokens=sum(r['restore_tokens'] for r in routes),
            restore_length=distribution([r['restore_tokens'] for r in routes]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    args = parser.parse_args()
    config = read(args.base / 'configuration.json')
    source = Path(config['input'])
    assert sha(source) == config['input_sha256']
    jobs = read(source)['jobs']
    offsets = read(args.base / 'rate8/arrival_contract.json')['offsets']
    runs = [analyze(m, args.base, jobs, offsets) for m in ('spc_state_only', 'full_factor')]
    summary = dict(configuration=dict(model=config['model'], tp=4, gpus=[4, 5, 6, 7],
        rate=8, requests=1032, rounds=1), runs=runs,
        previous_deferix=dict(status='unavailable', reason='No same-workload historical measurement.'),
        improvement_vs_spc=None, improvement_vs_previous=None,
        definitions=dict(ttft='Client SSE first output token minus HTTP send start, milliseconds.',
            goodput='Requests with TTFT<=500ms / (last client finish - first client send).',
            active_tokens='prompt_tokens - cached_tokens; independently matched to measured prefill log totals.',
            by_role='Role subsets each use their own completion span; not additive goodputs.',
            windows='128 requests grouped by input index, not completion order; last window has8.',
            missing='Failed/incomplete runs have null performance metrics, not zero performance.'),
        source_sha256=sha(Path(__file__)))
    previous_label = '无完整历史测量'
    previous_name = {
        'toolmind_branch_chunk8192_empirical': 'toolmind_branch_chunk8192_chain_cost',
        'toolmind_branch_chunk8192_restore_once': 'toolmind_branch_chunk8192_empirical',
    }.get(config.get('name'))
    if previous_name:
        old = ROOT / 'codex_coding/results/v0.1.20.62' / previous_name
        old_config = read(old/'configuration.json')
        for key in ('model','tp','gpus','rate','requests','tokens_sha256','methods',
                    'prefill_cost_sha256','restore_cost_sha256'):
            assert config[key]==old_config[key], key
        lane = old/'rate8/full_factor_r1/state_plain'
        old_status = read(lane/'status.json')
        count = len((lane/'requests.jsonl').read_text().splitlines())
        assert old_status['status']=='failed'
        summary['previous_deferix'] = dict(status='failed',completed_requests=count,
            run=str(lane),reason=old_status.get('error'),
            metrics=None)
        previous_label = f'上一版，{count}/1032后失败'
    lines = ['# ToolMind v2 在线首轮对照', '',
        'Qwen3.5-35B-A3B，TP4，GPU4–7，8req/s，1032条，单次冷启动；真实客户端TTFT。', '',
        '| 系统 | 完成 | TTFT均值 ms | P50 ms | P99 ms | SLO goodput req/s |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for run in runs:
        m = run['metrics']
        if m is None:
            lines.append(f"| {run['method']} | {run['completed_journal_requests']}/1032，失败 | 不可用 | 不可用 | 不可用 | 不可用 |")
        else:
            t = m['ttft_ms']
            lines.append(f"| {run['method']} | 1032/1032 | {t['mean']:.3f} | {t['p50']:.3f} | {t['p99']:.3f} | {m['slo_goodput_rps']:.3f} |")
    lines += [f'| 上一版 Deferix（同负载、同执行配置） | {previous_label} | 不可用 | 不可用 | 不可用 | 不可用 |', '',
        'SLO为TTFT≤500ms；goodput分母为首个请求发送至最后请求完成。', '']
    if all(run['metrics'] is not None for run in runs):
        a, b = [run['metrics'] for run in runs]
        summary['improvement_vs_spc'] = {
            key: 100 * (a['ttft_ms'][key] - b['ttft_ms'][key]) / a['ttft_ms'][key]
            for key in ('mean', 'p50', 'p99')}
        lines.append('相对SPC的TTFT改善百分比：' + json.dumps(summary['improvement_vs_spc']))
    else:
        lines.append('存在失败运行，不能计算完整性能改善；失败原因：')
        lines.extend('- ' + issue for run in runs for issue in run['issues'])
    lines.append('')
    for run in runs:
        if run['metrics'] is None:
            continue
        m, b = run['metrics'], run['prefill_batches']
        lines += [f"## {run['method']} 运行特征", '',
            f"客户端prompt-cached均值{m['active_tokens']['mean']:.2f} token/请求；日志实算prefill合计{run['prefill_logged_token_total']} token，每请求{run['prefill_logged_tokens_per_request']:.2f}。",
            f"{b['count']}个prefill batch，其中{b['graph_batches']}个使用图；每batch平均{b['tokens']['mean']:.2f} active token。",
            f"SLO通过{m['slo_passed']}/1032；完成窗口{m['completion_window_s']:.3f}s。", '',
            '| 请求下标区间（0-based） | TTFT均值 ms | P50 ms | P99 ms | 平均active token |',
            '| --- | ---: | ---: | ---: | ---: |']
        for w in run['windows']:
            t = w['ttft_ms']
            lines.append(f"| {w['first_index']}–{w['last_index']} | {t['mean']:.3f} | {t['p50']:.3f} | {t['p99']:.3f} | {w['active_tokens']['mean']:.2f} |")
    lines += ['', '预算：SPC272 State槽；Full16 State槽+32768 Factor token，1State=128Factor token，仅匹配主体容量。',
        '原始结果保留；执行参数与源码指纹以configuration.json和各launch.json为准；未重复测量。']
    output = args.base / 'analysis'
    output.mkdir(exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:13]))


if __name__ == '__main__':
    main()
