"""Complete a visual-only preview with deterministic, documented scenarios."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'drafts/0925/datas'
TARGET=Path('/home/wuhang/paper/asplos26_zjn/codex_coding/src/euro_plt/data_src/fig09_main_four_systems_moni.json')
BASE=TARGET.with_name(TARGET.stem+'.measured_only.json')
RULES=TARGET.with_name(TARGET.stem+'.demo_rules.md')
SCOPES={('model_a','branching'):DATA,
        ('model_a','real_prefix'):DATA/'toolbench',
        ('model_b','real_prefix'):DATA/'toolbench_9b_tp4'}
SOURCE_METHOD={'sglang':'sglang','deferix':'state_only'}
N=1024


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values, fraction):
    return sorted(values)[round((len(values)-1)*fraction)]


def summary(trace, rate):
    rng=random.Random(25402)
    arrival=0.0
    completion=0.0
    for wall in trace['wall_ms']:
        arrival+=rng.expovariate(rate)
        completion=max(completion,arrival+wall/1000)
    return dict(ttft_p50_ms=quantile(trace['ttft_ms'],.5),
                slo_goodput_rps=sum(value<=500 for value in trace['ttft_ms'])/completion)


def mix(left,right,weight,geometric):
    result={}
    for field in ('ttft_ms','wall_ms'):
        if geometric:
            result[field]=[math.exp((1-weight)*math.log(a)+weight*math.log(b))
                           for a,b in zip(left[field],right[field])]
        else:
            result[field]=[(1-weight)*a+weight*b for a,b in zip(left[field],right[field])]
    assert all(w>=t>0 for t,w in zip(result['ttft_ms'],result['wall_ms']))
    return result


def scale(trace, multiplier):
    return {field:[v*multiplier for v in trace[field]] for field in ('ttft_ms','wall_ms')}


def main():
    if not BASE.exists():
        current=json.loads(TARGET.read_text())
        assert current['data_status']=='partial_measured_preview'
        BASE.write_bytes(TARGET.read_bytes())
    base=json.loads(BASE.read_text())
    document=deepcopy(base)
    raw={}
    for (model,workload),folder in SCOPES.items():
        for display,method in SOURCE_METHOD.items():
            for rate in (4,8,16,32,64):
                path=folder/'runs'/f'rate{rate}'/method/'result.json'
                if not path.exists():
                    continue
                result=json.loads(path.read_text())
                assert result['status']=='completed' and result['summary']['requests']==N
                rows=sorted(result['rows'],key=lambda row:row['original_index'])
                raw[model,workload,display,rate]=dict(
                    trace={field:[r[field] for r in rows] for field in ('ttft_ms','wall_ms')},
                    summary={field:result['summary'][source] for field,source in
                             [('ttft_p50_ms','ttft_p50_ms'),('slo_goodput_rps','goodput_requests_per_s')]},
                    source=str(path),sha256=digest(path))
    cache={}

    def resolve(model,workload,method,rate):
        key=(model,workload,method,rate)
        if key in cache:
            return cache[key]
        if key in raw:
            item=raw[key]
            resolved=(item['trace'],item['summary'],'measured_anchor',
                      dict(rule='Exact measured trace and summary',source=item['source'],sha256=item['sha256']))
        elif (model,workload) in SCOPES:
            available=sorted(r for m,w,s,r in raw if (m,w,s)==(model,workload,method))
            low=max((r for r in available if r<rate),default=None)
            high=min((r for r in available if r>rate),default=None)
            if low is not None and high is not None:
                left,right=raw[model,workload,method,low],raw[model,workload,method,high]
                weight=math.log(rate/low)/math.log(high/low)
                trace=mix(left['trace'],right['trace'],weight,True)
                status='interpolated_trace_demo'
                note=dict(rule='Pair original request indices; interpolate log latency against log offered rate',
                          source_rates=[low,high],weight=weight,sources=[left['source'],right['source']],
                          limitation='No queueing model is identified; interpolation near overload is illustrative')
            else:
                nearest=min(available,key=lambda r:abs(math.log(rate/r)))
                item=raw[model,workload,method,nearest]
                trace=deepcopy(item['trace'])
                status='extrapolated_trace_demo'
                note=dict(rule='Hold nearest observed latency distribution; recompute the arrival window',
                          source_rate=nearest,source=item['source'],
                          limitation='Low-load extrapolation assumption, not an observation')
            resolved=(trace,summary(trace,rate),status,note)
        elif model=='model_b' and workload=='branching':
            reference=resolve('model_a',workload,method,rate)
            multiplier=(raw['model_b','real_prefix',method,8]['summary']['ttft_p50_ms']/
                        raw['model_a','real_prefix',method,8]['summary']['ttft_p50_ms'])
            trace=scale(reference[0],multiplier)
            resolved=(trace,summary(trace,rate),'illustrative_cross_workload_proxy',
                dict(rule='Borrow 35B quality-comb trace; scale latency by 9B/35B ToolBench P50 ratio at rate8',
                     multiplier=multiplier,reference_model='model_a',reference_workload=workload,
                     reference_method=method,reference_rate=rate,
                     limitation='Cross-workload transfer is a visual assumption, not a calibrated prediction'))
        elif model=='model_c':
            reference=resolve('model_a',workload,method,rate)
            trace=scale(reference[0],1.10)
            resolved=(trace,summary(trace,rate),'illustrative_unmeasured_model_proxy',
                dict(rule='Borrow 35B trace and apply a fixed 1.10 latency multiplier',
                     multiplier=1.10,reference_model='model_a',reference_workload=workload,
                     reference_method=method,reference_rate=rate,
                     limitation='1.10 is an arbitrary layout parameter; no Kimi timing or deployment claim'))
        else:
            raise ValueError(key)
        cache[key]=resolved
        return resolved

    counts=Counter()
    expected_measured=[]
    for case in document['cases']:
        model,workload=case['model_id'],case['workload_id']
        for index,rate in enumerate(case['offered_rps']):
            resolved={method:resolve(model,workload,method,rate) for method in ('sglang','deferix')}
            for method in ('sglang','deferix'):
                series=case['series'][method]
                if series['ttft_p50_ms'][index] is not None:
                    expected_measured.append((model,workload,method,index,
                                             series['ttft_p50_ms'][index],series['slo_goodput_rps'][index]))
                    counts[series['point_status'][index]]+=1
                    continue
                _,values,status,note=resolved[method]
                for metric,value in values.items():
                    series[metric][index]=value
                series['point_status'][index]=status
                series['point_provenance'][index]=dict(measured=False,**note)
                counts[status]+=1
            # These two complete series are explicitly assumed visual scenarios.
            replay_values={metric:case['series']['sglang'][metric][index]
                           for metric in ('ttft_p50_ms','slo_goodput_rps')}
            state_trace=mix(resolved['sglang'][0],resolved['deferix'][0],.5,False)
            state_values=summary(state_trace,rate)
            for method,values,note in (
                ('replayssm',replay_values,dict(rule='Copy SGLang values exactly; no decode advantage assumed for the one-token visual scenario')),
                ('state_only',state_values,dict(rule='Arithmetic midpoint of paired SGLang and aliased-Deferix request latencies',weight=.5,
                    limitation='This is a visual midpoint scenario, not a separately measured State-only algorithm')),
            ):
                series=case['series'][method]
                for metric,value in values.items():
                    series[metric][index]=value
                series['point_status'][index]='illustrative_unmeasured_method'
                series['point_provenance'][index]=dict(measured=False,model=model,workload=workload,rate=rate,**note)
                counts['illustrative_unmeasured_method']+=1
    document['data_status']='synthetic_preview'
    provenance=document['provenance']
    provenance.update(
        description='Complete visual-only demo: 14 measured anchors unchanged; 82 points filled by documented interpolation/extrapolation/proxy assumptions. Not a complete empirical comparison or performance prediction.',
        source=str(BASE),measured_snapshot_sha256=digest(BASE),
        missing_method_rate_points=82,unfilled_method_rate_points=0,nonmeasured_method_rate_points=82,
        point_status_counts=dict(counts),
        source_manifest_count=len(raw),
        demo_rule_file=str(RULES),
        synthetic_goodput_rule='For generated traces, count TTFT<=500ms and divide by max(planned arrival + generated client wall time), using 1024 requests and Poisson seed25402. Measured summaries remain unchanged.',
        uncertainty='No confidence intervals, random jitter, or empirical claims for proxy models/methods.')
    document['preview_footer_lines']=[
        'VISUAL DEMO ONLY. Dots: 14 measured anchors; other bars: 82 assumed points (not predictions).',
        'Deferix anchors use the measured State-only configuration (Factor off; global greedy).']
    document['preview_note']='\n'.join(document['preview_footer_lines'])
    document['experiment_config']['value_semantics']='Measured cells retain original protocol; generated cells use illustrative request latency traces with the same metric definitions.'
    document['experiment_config']['measurement_runs_for_generated_points']=0
    lookup={(case['model_id'],case['workload_id']):case for case in document['cases']}
    for model,workload,method,index,p50,goodput in expected_measured:
        series=lookup[model,workload]['series'][method]
        assert series['ttft_p50_ms'][index]==p50 and series['slo_goodput_rps'][index]==goodput
    assert len(expected_measured)==14 and sum(counts.values())==96
    def validate(value):
        assert value is not None, 'No null placeholders may remain'
        if isinstance(value,dict):
            for child in value.values(): validate(child)
        elif isinstance(value,list):
            for child in value: validate(child)
        elif isinstance(value,float):
            assert math.isfinite(value)
    validate(document)
    TARGET.write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    RULES.write_text('''# Fig.9 完整演示版：不是正式实验结果

本版用于完整布局和趋势讨论。共96个模型/负载/方法/速率点，包含14个原值保留的实测锚点，以及82个非实测演示点。data_status为synthetic_preview，输出图保留可见演示标记。没有生成新的实验、测量噪声或置信区间。

## 规则

1. 所有已有P50、实际窗口SLO goodput原值不变。旧state_only按用户指定展示为Deferix，但保留实际配置：Factor关闭、组内State DP、全局greedy。这不是完整State+Factor/全局DP的性能证据。
2. 同一模型/负载/方法的缺失速率，按原始request index配对，在log(rate)与log(latency)空间插值TTFT及client wall time。35B ToolBench使用已有8和64档作为16/32的插值端点。过载附近没有经过排队模型校准，不能当作准确预测。
3. 35B ToolBench的4档低于最小已测8档，保持8档延迟分布，仅重算到达窗口。这是低负载外推假设。
4. 9B quality-comb没有实测：借用35B quality-comb轨迹，按同一展示方法在ToolBench 8档的9B/35B P50比值缩放。跨负载比例迁移只为视觉示意。
5. Kimi没有实测：借用35B同负载轨迹，延迟乘1.10。1.10仅是排版参数，与模型参数量、实际TP或性能结论无关。
6. ReplaySSM所有点与对应SGLang值相同，表达本单token演示场景不假设decode收益；它们不是ReplaySSM测量。
7. 新的展示State-only系列取对应SGLang与Deferix展示轨迹的逐请求算术中点。它不代表已单独测试的算法，也不保证方法排名。
8. 对生成轨迹，重新计算P50与TTFT<=500ms的请求数；goodput分母为max(计划到达时间+生成的client wall time)。采用1024条、Poisson seed25402。不从P50单独推算goodput，不强制裁剪到名义速率。

## 数据与图的边界

每个点有point_status和point_provenance。measured/measured_display_alias为原实测锚点，在图中柱顶加圆点，其余全部是演示值。Kimi、未测工作负载和未测系统没有获得新的测量证据。原始实测文件不改，填充前的完整模板保存在同目录的fig09_main_four_systems_moni.measured_only.json。

本版允许已有性能反转与超载形态，不为了绿色/紫色柱更好看而改动实测值。用于正式论文前，必须用相应真实实验替换演示点或删除未测系列；不能只删除图中的演示标记。
''')
    print(json.dumps(dict(target=str(TARGET),measured_preserved=len(expected_measured),
                         point_status_counts=dict(counts),nulls_remaining=0,rules=str(RULES)),indent=2))


if __name__=='__main__':
    main()
