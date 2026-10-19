"""Measure Factor eligibility and selection without changing planner valuations."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
OUT=ROOT/'codex_coding/results/v0.1.20.60/factor_selection_diagnosis'
BASELINE=ROOT/'drafts/0925/datas/runs/rate8/state_only'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)


def command_without_allocator(argv):
    argv=list(argv)
    if '--convreplay-online-state-only' in argv:
        argv.remove('--convreplay-online-state-only')
    index=argv.index('--convreplay-online-global-allocator')+1
    argv[index]='ALLOCATOR'
    return argv


def audit(allocator):
    folder=OUT/allocator/'runs/rate8/deferix'
    launch=json.loads((folder/'server/launch.json').read_text())
    base_launch=json.loads((BASELINE/'server/launch.json').read_text())
    assert command_without_allocator(launch['argv'])==command_without_allocator(base_launch['argv'])
    argv=launch['argv']
    assert '--convreplay-online-state-only' not in argv
    assert argv[argv.index('--convreplay-online-global-allocator')+1]==allocator
    result=json.loads((folder/'result.json').read_text())
    baseline=json.loads((BASELINE/'result.json').read_text())
    assert result['contract']['workload_sha256']==baseline['contract']['workload_sha256']
    assert [(r['original_index'],r['arrival_offset_s']) for r in result['rows']]==[
        (r['original_index'],r['arrival_offset_s']) for r in baseline['rows']]
    window=result['log_window']
    text=(folder/'server/server.log').read_bytes()[window['start']:window['end']].decode(errors='replace')
    audits=[]
    for group,arrivals,options in re.findall(r'TP0\] ConvReplay value audit group=(\S+) arrivals=(\d+) options=(.*)',text):
        rows=[]
        for units,score,active,restore,action,states,factors in ast.literal_eval(options):
            rows.append(dict(state_equivalents=units,score_ms=score,expected_active_tokens=active,
                expected_restore_ms=restore,action_cost_ms=action,states=list(states),
                factors=[dict(source=s,stop=t) for s,t in factors]))
        audits.append(dict(group=group,arrivals=int(arrivals),options=rows))
    plans=[]
    for generation,groups,factor_groups,families,cpu in re.findall(
        r'TP0\] ConvReplay online plan generation=(\d+) groups=(\d+) factor_groups=(\d+) families=(\d+).*?planner_cpu_ms=([\d.]+)',text):
        plans.append(dict(generation=int(generation),groups=int(groups),factor_groups=int(factor_groups),
                          families=int(families),cpu_ms=float(cpu)))
    comparisons=[]
    for audit_row in audits:
        opts=audit_row['options']
        for factor in [o for o in opts if o['factors']]:
            states=[o for o in opts if o['states'] and not o['factors'] and o['state_equivalents']<=factor['state_equivalents']]
            if not states:
                continue
            state=min(states,key=lambda o:o['score_ms'])
            comparisons.append(dict(group=audit_row['group'],arrivals=audit_row['arrivals'],
                factor=factor,state=state,score_advantage=state['score_ms']-factor['score_ms']))
    report=dict(
        allocator=allocator,factors_enabled=True,
        changed_flags_from_historical_baseline=['--convreplay-online-state-only removed']+
            ([] if allocator=='greedy' else ['--convreplay-online-global-allocator greedy -> dp']),
        baseline_is_historical=True,summary=result['summary'],
        planner_cpu_ms_per_request=result['planner_cpu_ms_per_request'],
        factor_actions=result['factor_actions'],logical_routes=result['logical_routes'],
        plan_refreshes=len(plans),refreshes_with_selected_factor=sum(p['factor_groups']>0 for p in plans),
        maximum_discovered_families=max(p['families'] for p in plans),
        audits=len(audits),audits_with_factor_candidates=sum(any(o['factors'] for o in a['options']) for a in audits),
        factor_candidate_rows=sum(bool(o['factors']) for a in audits for o in a['options']),
        factor_comparisons_to_no_more_expensive_state_options=len(comparisons),
        factor_wins_against_those_options=sum(c['score_advantage']>0 for c in comparisons),
        phases={name:dict(audits=len(selected),with_factor_candidates=sum(any(o['factors'] for o in a['options']) for a in selected))
                for name,selected in (
                    ('early_2_to_8',[a for a in audits if a['arrivals']<=8]),
                    ('developing_16_to_32',[a for a in audits if 8<a['arrivals']<=32]),
                    ('later_64_plus',[a for a in audits if a['arrivals']>=64]))},
        best_factor_comparisons=sorted(comparisons,key=lambda c:-c['score_advantage'])[:8],
        latest_audits=audits[-4:],
    )
    save(OUT/allocator/'candidate_audits.json',audits)
    save(OUT/allocator/'selection_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('best_factor_comparisons','latest_audits')},indent=2),flush=True)
    return report


def main(args):
    OUT.mkdir(parents=True,exist_ok=True)
    base=json.loads((BASELINE/'server/launch.json').read_text())
    config=dict(factor_candidates_enabled='--convreplay-online-state-only' not in base['argv'],
        allocator=base['argv'][base['argv'].index('--convreplay-online-global-allocator')+1],
        source=str(BASELINE/'server/launch.json'),
        displayed_as='Deferix by user-requested alias; this does not alter execution flags')
    save(OUT/'baseline_configuration.json',config)
    if args.check_baseline:
        print(json.dumps(config,indent=2))
        if args.expect_enabled and not config['factor_candidates_enabled']:
            raise SystemExit(1)
        return
    for allocator in ('greedy','dp'):
        save(OUT/'status.json',dict(status='running',allocator=allocator))
        if not args.analyze_only:
            argv=[sys.executable,str(SRC/'run_quality_comb_rates.py'),'--systems','deferix',
                  '--rates','8','--global-allocator',allocator,'--output',str(OUT/allocator)]
            completed=subprocess.run(argv,cwd=ROOT)
            if completed.returncode:
                save(OUT/'status.json',dict(status='failed',allocator=allocator,returncode=completed.returncode))
                raise SystemExit(completed.returncode)
        audit(allocator)
    save(OUT/'status.json',dict(status='completed',allocators=['greedy','dp']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--analyze-only',action='store_true')
    parser.add_argument('--check-baseline',action='store_true')
    parser.add_argument('--expect-enabled',action='store_true')
    main(parser.parse_args())
