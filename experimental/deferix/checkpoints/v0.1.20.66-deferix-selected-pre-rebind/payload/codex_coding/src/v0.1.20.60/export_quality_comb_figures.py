"""Export existing measurements to the historical plotting JSON schemas."""

from collections import Counter
import argparse
import json
from pathlib import Path

from run_quality_comb_rates import CDF_RATE, LABELS, OUT, RATES, SYSTEMS, save


def metric(value):
    return dict(median=value, mean=value, min=value, max=value, values=[value])


def main(systems, output=OUT, rates=RATES, workload_file='quality_comb_workload.json'):
    OUT = output
    RATES = rates
    workload = json.loads((OUT / workload_file).read_text())
    expected_hash = workload['contract']['tokens_sha256']
    results = {}
    missing = []
    for rate in RATES:
        for system in systems:
            path = OUT / 'runs' / f'rate{rate}' / system / 'result.json'
            if path.exists():
                result=json.loads(path.read_text())
                assert result['status']=='completed' and result['summary']['requests']==1024
                assert result['contract']['workload_sha256'] == expected_hash
                results[rate,system]=(path,result)
            else:
                missing.append(str(path.relative_to(OUT)))
    if not results:
        raise RuntimeError('No completed formal measurements')
    model_configs={(r['contract']['model'],r['contract']['tp'],tuple(r['contract']['gpus']))
                   for _,r in results.values()}
    assert len(model_configs)==1, 'Do not mix models or TP configurations'
    model_name,tp_size,gpus=next(iter(model_configs))
    if workload['contract'].get('serving_model'):
        assert model_name==workload['contract']['serving_model']
    for rate in RATES:
        schedules=[[(r['original_index'],r['arrival_offset_s']) for r in result['rows']]
                   for (rr,_),(_,result) in results.items() if rr==rate]
        assert all(s==schedules[0] for s in schedules)
    workload_name=workload['contract']['name']
    common=dict(stage='v0.1.20.60',workload=workload_name,model=model_name,
                tp=tp_size,gpus=list(gpus),
                workload_variant=workload['contract'].get('variant'),workload_sha256=expected_hash,
                metric='client streaming first-output-token latency',sla_ms=500,
                methods=list(systems),repeats=1,
                planned_rates=list(RATES),representative_rate=CDF_RATE,
                deferred_methods=[s for s in SYSTEMS if s not in systems],
                provenance='Measured runs only; missing cells are not interpolated',
                limitations=[
                    'Single cold run per system/rate; no repeat confidence intervals.',
                    'SGLang has 18 shared slots; other systems have 18 persistent State equivalents and separate active slots.',
                    'Known numerical discrepancies remain deferred; output differences are reported.',
                    'Fixed-seed Poisson arrivals; this is not a uniform-arrival replay.',
                    'Goodput uses successful SLO requests / actual completion window.',
                ])
    points=[]
    for rate in RATES:
        methods={}
        for system in systems:
            if (rate,system) not in results:
                continue
            path,result=results[rate,system]
            summary=result['summary']
            methods[system]=dict(label=LABELS[system],repeats=1,source=str(path),
                metrics={key:metric(summary[key]) for key in (
                    'ttft_mean_ms','ttft_p50_ms','ttft_p95_ms','ttft_p99_ms',
                    'goodput_requests_per_s','goodput_by_nominal_window_requests_per_s',
                    'active_tokens_total')},
                full_slo_cohorts=int(summary['sla_miss_count']==0),
                prefill_tokens=result['prefill_tokens'],
                planner_cpu_ms_per_request=result['planner_cpu_ms_per_request'],
                state_actions=result['state_actions'],factor_actions=result['factor_actions'],
                logical_routes=result['logical_routes'])
        if methods:
            points.append(dict(nominal_offered_requests_per_s=rate,methods=methods))
    fig9_name='fig9_quality_comb_plot_data.json' if workload_name=='quality-comb' else 'fig9_toolbench_plot_data.json'
    save(OUT/fig9_name,dict(**common,
        status='completed_scope' if not missing else 'partial',points=points,
        scope=f'{model_name} / {workload_name} only; no ReplaySSM or other model/workload results',
        missing_runs=missing))
    cdf_rows=[]
    cdf_summary={}
    offered=[]
    offered_rows=[]
    for (rate,system),(path,result) in results.items():
        s=result['summary']
        offered.append(dict(method=system,lane=f'poisson_{rate}rps',
            offered_requests_per_s=rate,median_goodput_requests_per_s=s['goodput_requests_per_s'],
            median_p99_ttft_ms=s['ttft_p99_ms'],repeats=1,source=str(path)))
        offered_rows.append(dict(method=system,lane=f'poisson_{rate}rps',
            offered_requests_per_s=rate,repeat=0,source=str(path),
            goodput_requests_per_s=s['goodput_requests_per_s'],
            p50_ttft_ms=s['ttft_p50_ms'],p95_ttft_ms=s['ttft_p95_ms'],
            p99_ttft_ms=s['ttft_p99_ms']))
        if rate==CDF_RATE:
            cdf_rows.extend(dict(method=system,source=str(path),repeat=0,
                request_id=r['rid'],ttft_ms=r['ttft_ms'],n=None) for r in result['rows'])
            cdf_summary[system]=dict(requests=len(result['rows']),p50_ms=s['ttft_p50_ms'],
                p95_ms=s['ttft_p95_ms'],p99_ms=s['ttft_p99_ms'])
    save(OUT/'fig10_plot_data.json',dict(**common,status='partial_panel_c_not_run',
        panel_a=dict(rows=cdf_rows,summary=cdf_summary,offered_requests_per_s=CDF_RATE,
                     n_semantics=f'Not applicable: Poisson rate{CDF_RATE}, not consumers per endpoint'),
        panel_b=dict(rows=offered_rows,summary=offered,sla_ms=500),
        panel_c=dict(rows=[],summary=[],status='not_run',x_axis='Client concurrent requests'),
        missing_runs=missing))
    residuals,scatter,tokens,counts,diagnostics={},{},{},{},{}
    for system in systems:
        if (CDF_RATE,system) not in results:
            continue
        _,result=results[CDF_RATE,system]
        rows=result['rows']
        histogram=Counter(r['stranded_U'] for r in rows)
        cumulative=0
        residuals[system]=[]
        for value,count in sorted(histogram.items()):
            cumulative+=count
            residuals[system].append(dict(u_tokens=value,count=count,cdf=cumulative/len(rows)))
        pairs=Counter((r['endpoint_X'],r['ready_recurrent_C']) for r in rows)
        scatter[system]=[dict(x=x,c=c,count=count) for (x,c),count in sorted(pairs.items())]
        graph=result['prefill_graph']
        tokens[system]=dict(
            raw_active_tokens_per_representative_cohort=graph['raw_tokens_total'],
            graph_executed_tokens_per_representative_cohort=graph['graph_executed_tokens_total'],
            graph_padding_tokens=graph['graph_padding_tokens_total'],
            graph_bucket_histogram=graph['graph_bucket_histogram'])
        counts[system]=len(rows)
        diagnostics[system]=dict(cold_kv_misses=sum(r['endpoint_X']==0 for r in rows),
            matched_prefix_tokens_total=sum(r['endpoint_X'] for r in rows),
            recovered_tokens_total=sum(r['ready_recurrent_C'] for r in rows),
            mean_prefill_tokens=result['prefill_tokens']['active_tokens_per_request_mean'])
    save(OUT/'fig11_plot_data.json',dict(**common,
        status='completed_scope' if len(counts)==len(systems) else 'partial',
        panel_a_u_cdf=dict(points=residuals,x_axis='U = X - C (tokens)'),
        panel_b_x_c_scatter=dict(points=scatter,reference_line='y=x'),
        panel_c_tokens=dict(summary=tokens),request_counts=counts,
        diagnostics=diagnostics,
        scope=f'The same 1024 requests as Fig10(a), cold Poisson rate{CDF_RATE}; no representative-subset selection',
        structural_contract='X is the live Full-KV match before first prefill; C is its actual recurrent restore boundary. E is a synthetic fork for synthetic data, or null for native ToolBench.'))
    differences={}
    for rate in RATES:
        if (rate,'sglang') not in results:
            continue
        base={r['original_index']:r['output_token_ids'] for r in results[rate,'sglang'][1]['rows']}
        differences[str(rate)]={system:sum(r['output_token_ids']!=base[r['original_index']]
            for r in results[rate,system][1]['rows']) for system in systems if system != 'sglang'
            if (rate,system) in results}
    save(OUT/'comparison_validation.json',dict(completed_runs=len(results),missing_runs=missing,
        requested_methods=list(systems),deferred_methods=[s for s in SYSTEMS if s not in systems],
        paired_arrival_schedules=True,output_token_differences_vs_sglang=differences))
    print(json.dumps(dict(completed_runs=len(results),missing=len(missing),
                          output_token_differences=differences),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--systems',nargs='+',choices=SYSTEMS,default=list(SYSTEMS))
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--rates',type=int,nargs='+',default=list(RATES))
    parser.add_argument('--workload-file',default='quality_comb_workload.json')
    args=parser.parse_args()
    main(args.systems,args.output,args.rates,args.workload_file)
