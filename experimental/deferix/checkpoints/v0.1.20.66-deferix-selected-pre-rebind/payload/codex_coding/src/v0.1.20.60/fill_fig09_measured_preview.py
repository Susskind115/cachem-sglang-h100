"""Fill measured preview cells with an explicit, user-requested display alias."""

import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'drafts/0925/datas'
TARGET=Path('/home/wuhang/paper/asplos26_zjn/codex_coding/src/euro_plt/data_src/fig09_main_four_systems_moni.json')
RATES=(4,8,16,32)
MODELS={'model_a':'Qwen3.5-35B-A3B','model_b':'Qwen3.5-9B','model_c':'Kimi-Linear-48B-A3B-Instruct'}
SCOPES={('model_a','branching'):DATA,
        ('model_a','real_prefix'):DATA/'toolbench',
        ('model_b','real_prefix'):DATA/'toolbench_9b_tp4'}
METHODS=('sglang','state_only','replayssm','deferix')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    document=json.loads(TARGET.read_text())
    if document.get('data_status')=='synthetic_preview':
        demo_backup=TARGET.with_name(TARGET.stem+'.complete_demo.json')
        if not demo_backup.exists():
            demo_backup.write_bytes(TARGET.read_bytes())
    document.pop('preview_footer_lines',None)
    backup=TARGET.with_name(TARGET.stem+'.before_measured_fill.json')
    if not backup.exists():
        backup.write_bytes(TARGET.read_bytes())
    document['data_status']='partial_measured_preview'
    document['provenance']={
        'source':str(DATA/'data_inventory.json'),
        'description':'Only completed measured points; no interpolation, extrapolation, or synthetic system values.',
        'revision_note':'User-requested display alias: source state_only is shown under deferix. Execution flags remain recorded below and in each point.',
        'display_method_mapping':{'sglang':'sglang','deferix':'state_only'},
        'deferix_display_configuration':{
            'source_method_id':'state_only','planner_policy':'unified',
            'within_group_state_search':'DP','global_allocator':'greedy',
            'factors_enabled':False,
            'note':'Deferix label denotes the measured State-only configuration, not the full State+Factor/global-DP configuration.'},
        'unmeasured_methods':['state_only','replayssm'],
        'original_template_backup':str(backup),
    }
    document['preview_note']='Measured points only; missing bars are unmeasured. Deferix: State-only configuration (Factor off; global greedy).'
    document['experiment_config']={
        'arrival_process':'Fixed-seed Poisson; seed 25402',
        'request_metric':'Client streaming TTFT, send to first generated-token SSE event',
        'slo_metric':'Requests with client TTFT <= 500 ms / actual completion window',
        'ttft_slo_ms':500,'repeats_per_point':1,'requests_per_point':1024,
        'goodput_denominator':'actual_completion_window',
        'representative_rps':8,
        'memory_accounting_note':'SGLang: 18 shared active/tracking/cache slots; aliased Deferix: 18 persistent State equivalents and separate active slots.',
    }
    for model in document['models']:
        model['label']=MODELS[model['id']]
    for workload in document['workloads']:
        workload['label']='ToolBench' if workload['id']=='real_prefix' else 'quality-comb'
    expected=[]
    for case in document['cases']:
        case['offered_rps']=list(RATES)
        case['series']={method:{'ttft_p50_ms':[None]*4,'slo_goodput_rps':[None]*4,
                               'point_status':['unmeasured']*4,'point_provenance':[None]*4}
                        for method in METHODS}
        folder=SCOPES.get((case['model_id'],case['workload_id']))
        if folder is None:
            continue
        manifest=folder/('quality_comb_workload.json' if case['workload_id']=='branching' else 'toolbench_workload.json')
        workload=json.loads(manifest.read_text())
        for index,rate in enumerate(RATES):
            for display,source_method in (('sglang','sglang'),('deferix','state_only')):
                path=folder/'runs'/f'rate{rate}'/source_method/'result.json'
                if not path.exists():
                    continue
                result=json.loads(path.read_text())
                assert result['status']=='completed' and not result['contract']['smoke']
                assert result['system']==source_method
                assert result['contract']['model']==MODELS[case['model_id']]
                assert result['contract']['workload_sha256']==workload['contract']['tokens_sha256']
                launch_path=path.parent/'server/launch.json'
                launch=json.loads(launch_path.read_text())
                argv=launch['argv']
                if source_method=='state_only':
                    assert '--convreplay-online-state-only' in argv
                    assert argv[argv.index('--convreplay-online-global-allocator')+1]=='greedy'
                series=case['series'][display]
                series['ttft_p50_ms'][index]=result['summary']['ttft_p50_ms']
                series['slo_goodput_rps'][index]=result['summary']['goodput_requests_per_s']
                series['point_status'][index]='measured' if display==source_method else 'measured_display_alias'
                series['point_provenance'][index]=dict(
                    source=str(path),source_sha256=sha(path),launch=str(launch_path),
                    source_method=source_method,display_method=display,
                    model=result['contract']['model'],tp=result['contract']['tp'],
                    workload_sha256=result['contract']['workload_sha256'],
                    requests=result['summary']['requests'],
                    completion_wall_ms=result['summary']['completion_wall_ms'],
                    sla_meet_count=result['summary']['sla_meet_count'],
                )
                expected.append((case['model_id'],case['workload_id'],display,index,path))
    document['provenance']['measured_method_rate_points']=len(expected)
    document['provenance']['missing_method_rate_points']=len(document['cases'])*len(METHODS)*len(RATES)-len(expected)
    assert len(expected)==14
    TARGET.write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    saved=json.loads(TARGET.read_text())
    lookup={(case['model_id'],case['workload_id']):case for case in saved['cases']}
    for model,workload,method,index,path in expected:
        source=json.loads(path.read_text())['summary']
        series=lookup[model,workload]['series'][method]
        assert series['ttft_p50_ms'][index]==source['ttft_p50_ms']
        assert series['slo_goodput_rps'][index]==source['goodput_requests_per_s']
    assert all(all(value is None for value in case['series'][method]['ttft_p50_ms'])
               for case in saved['cases'] for method in ('state_only','replayssm'))
    measured_copy=TARGET.with_name(TARGET.stem+'.measured_only.json')
    measured_copy.write_bytes(TARGET.read_bytes())
    print(json.dumps(dict(target=str(TARGET),measured_points=len(expected),
                         missing_points=document['provenance']['missing_method_rate_points'],
                         status=saved['data_status']),indent=2))


if __name__=='__main__':
    main()
