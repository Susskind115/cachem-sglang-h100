"""Refresh plotting exports and a cross-workload inventory without inventing points."""

from datetime import datetime, timezone
import json
from pathlib import Path

from export_quality_comb_figures import main as export
from run_quality_comb_rates import save

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'drafts/0925/datas'
RATES=(4,8,16,32)
SYSTEMS=('sglang','state_only')
SCOPES=(
    ('Qwen3.5-35B-A3B','quality-comb','.', 'quality_comb_workload.json'),
    ('Qwen3.5-35B-A3B','toolbench-native','toolbench','toolbench_workload.json'),
    ('Qwen3.5-9B','toolbench-native','toolbench_9b_tp4','toolbench_workload.json'),
)


def main():
    scopes=[]
    for model,workload,directory,filename in SCOPES:
        folder=OUT/directory
        export(SYSTEMS,folder,RATES,filename)
        rows=[]
        missing=[]
        for rate in RATES:
            for system in SYSTEMS:
                source=folder/'runs'/f'rate{rate}'/system/'result.json'
                if not source.exists():
                    missing.append(dict(system=system,rate=rate))
                    continue
                result=json.loads(source.read_text())
                assert result['status']=='completed' and result['contract']['model']==model
                summary=result['summary']
                rows.append(dict(system=system,rate=rate,source=str(source.relative_to(OUT)),
                    requests=summary['requests'],ttft_mean_ms=summary['ttft_mean_ms'],
                    ttft_p50_ms=summary['ttft_p50_ms'],ttft_p99_ms=summary['ttft_p99_ms'],
                    goodput_requests_per_s=summary['goodput_requests_per_s'],
                    mean_active_tokens=result['prefill_tokens']['active_tokens_per_request_mean']))
        historical=[str((folder/'runs'/'rate64'/s/'result.json').relative_to(OUT))
                    for s in SYSTEMS if (folder/'runs'/'rate64'/s/'result.json').exists()]
        scopes.append(dict(model=model,workload=workload,tp=4,gpus=[4,5,6,7],
            directory=directory,points=rows,missing_points=missing,
            excluded_rate64_results=historical))
    inventory=dict(updated_utc=datetime.now(timezone.utc).isoformat(),
        planned_rates=list(RATES),representative_rate=8,systems=list(SYSTEMS),scopes=scopes,
        unmeasured_scopes=[dict(model='Qwen3.5-9B',workload='quality-comb')],
        policy='Only completed measured points; 64 req/s retained as historical overload evidence, not current plotted rates')
    save(OUT/'data_inventory.json',inventory)
    lines=['# 0925 当前绘图数据索引','',
        '最新口径：速率 **4、8、16、32 req/s**，CDF与Fig11代表点 **8 req/s**。',
        '当前只比较SGLang和SPC-style State-only；每点1024条、一遍。各目录README中的历史8/64表格保留作历史证据，本索引决定当前绘图范围。',
        '', '| 模型 | 负载 | 两系统均已完成的速率 | 仍缺的速率 |',
        '| --- | --- | --- | --- |']
    for scope in scopes:
        complete=[rate for rate in RATES if sum(r['rate']==rate for r in scope['points'])==2]
        missing=[rate for rate in RATES if rate not in complete]
        lines.append(f"| {scope['model']} TP4 | {scope['workload']} | {', '.join(map(str,complete)) or '无'} | {', '.join(map(str,missing)) or '无'} |")
    lines+=['','Qwen3.5-9B的quality-comb未测。122B与Kimi在加载阶段已停止，无可用于论文的正式性能数据。',
        '','## 已测数值','',
        '| 模型/负载 | 系统 | req/s | TTFT P50 ms | TTFT P99 ms | SLO goodput req/s | 平均active token |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for scope in scopes:
        for row in scope['points']:
            lines.append(f"| {scope['model']}/{scope['workload']} | {row['system']} | {row['rate']} | {row['ttft_p50_ms']:.2f} | {row['ttft_p99_ms']:.2f} | {row['goodput_requests_per_s']:.4f} | {row['mean_active_tokens']:.2f} |")
    lines+=['','## 使用方式','',
        '- 精确值、原始结果路径、缺失点见 `data_inventory.json`。',
        '- 各范围的fig9/fig10/fig11 JSON仍沿用原字段；planned_rates和representative_rate给出当前选点。',
        '- 64 req/s原始结果保留在各目录runs/rate64；不删除、不混入当前图。',
        '- 16 req/s没有实测数据，不能插值填造；缺失点以missing_points/missing_runs标明。',
        '- TTFT是客户端流式实测，goodput使用实际完成时间分母，SLO为500ms。',
        '- 两引擎的持久预算/active槽口径不同，且静态估值曲线未按9B重新校准，详见各README。',
        '- 单次测量不是稳定容量或精度认证；逐模型输出差异见comparison_validation.json。','']
    (OUT/'DATA_INDEX.md').write_text('\n'.join(lines))
    print(json.dumps({s['model']+'/'+s['workload']:len(s['points']) for s in scopes}))


if __name__=='__main__':
    main()
