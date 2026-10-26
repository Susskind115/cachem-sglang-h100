"""Historical SPC/Deferix context and contemporaneous coverage-reuse control."""

import csv
import json
from pathlib import Path

import analyze_quality_full_baseline as metrics

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"


def build(current):
    spc_path = RESULTS / "quality_spc_periodic_272/comparison.json"
    previous_path = RESULTS / "factor_aware_planner/serving/analysis.json"
    spc = json.loads(spc_path.read_text())
    previous = json.loads(previous_path.read_text())
    spc_config = json.loads(spc_path.with_name("configuration.json").read_text())
    assert spc_config["receipt"]["workload_sha256"] == current["baseline_receipt"]["workload_sha256"]
    groups = [
        ("spc_historical", "SPC State-only（历史）", [r for r in spc["runs"]
            if r["rate"] == 32 and r["method"] == "spc_state_only"], "spc_state_only", 272, 0),
        ("previous_historical", "上一轮 Deferix（历史）", [r for r in previous["runs"]
            if r["mode"] == "factor"], "full_factor", 16, 32768),
        ("indexed_current_control", "旧查询版（本轮重测）", [r for r in current["runs"]
            if r["mode"] == "indexed"], "full_factor", 16, 32768),
        ("cached_current", "覆盖复用版（当前）", [r for r in current["runs"]
            if r["mode"] == "cached"], "full_factor", 16, 32768),
    ]
    signature, rows = None, []
    for key, label, runs, method, slots, factor_tokens in groups:
        assert len(runs) == (3 if method == "spc_state_only" else 2)
        requests, duration, passed, sources = [], 0.0, 0, []
        for run in runs:
            source = Path(run["source"])
            assert metrics.load(source / "status.json")["status"] == "completed"
            sample = metrics.load(source / "requests.json")
            metrics.validate_requests(sample, 32, None)
            launch = metrics.load(source / "server/launch.json")
            metrics.validate_launch(launch, method)
            actual = metrics.workload_signature(sample)
            if signature is None:
                signature = actual
            assert actual == signature
            good = metrics.goodput(sample)
            duration += good["completion_window_s"]
            passed += good["pass_count"]
            requests.extend(sample)
            sources.append(str(source))
        d = metrics.distribution_ms([r["ttft_ms"] for r in requests])
        rows.append(dict(key=key, system=label, repeats=len(runs), requests=len(requests),
            state_slots=slots, factor_tokens=factor_tokens,
            ttft_mean_ms=d["mean"], ttft_p50_ms=d["p50"], ttft_p99_ms=d["p99"],
            goodput_rps=passed/duration, sources=sources))
    latest = rows[-1]
    changes = [dict(reference=r["key"], reference_system=r["system"],
        **{f"{metric}_reduction_percent": 100*(r[metric]-latest[metric])/r[metric]
           for metric in ("ttft_mean_ms", "ttft_p50_ms", "ttft_p99_ms")},
        goodput_delta_rps=latest["goodput_rps"]-r["goodput_rps"]) for r in rows[:-1]]
    return dict(rows=rows, current_vs_references=changes,
        contract="Qwen3.5-35B-A3B, TP4 GPUs4-7, quality-comb suffix64,1024 requests/run,32req/s,Poisson seed25402,real SSE TTFT,SLO500ms",
        limits=["Historical SPC and previous Deferix are contextual comparisons across measurement sessions, not paired causal estimates.",
                "State272 equals State16+32768 Factor raw tokens at1 State=128 Factor tokens; g/beta/windows/graph buffers are separate, actual GPU bytes are not matched.",
                "SPC is periodic1,9,17 planning with State DP/global greedy; Deferix keeps its own asynchronous A/B/global DP policy.",
                "SPC has no Factor recovery graphs. Deferix uses bucket8192; strategy-specific settings are intentionally different.",
                "P50/P99 are recomputed from pooled per-request samples, not averages of per-run percentiles."])


def markdown(report):
    lines = ["## SPC 与上一版参照", "", report["contract"], "",
        "| 系统 | 重复次数 | 平均 TTFT ms | P50 ms | P99 ms | SLO goodput req/s |",
        "|---|---:|---:|---:|---:|---:|"]
    for r in report["rows"]:
        lines.append(f"| {r['system']} | {r['repeats']} | {r['ttft_mean_ms']:.2f} | "
            f"{r['ttft_p50_ms']:.2f} | {r['ttft_p99_ms']:.2f} | {r['goodput_rps']:.3f} |")
    lines += ["", "当前版的改善：", ""]
    for r in report["current_vs_references"]:
        lines.append(f"- 相对{r['reference_system']}：平均 TTFT 降低 "
            f"{r['ttft_mean_ms_reduction_percent']:.2f}%，P99 降低 {r['ttft_p99_ms_reduction_percent']:.2f}%。")
    lines += ["", *[f"- {limit}" for limit in report["limits"]], ""]
    return "\n".join(lines)


def write(report, output):
    (output / "baseline_comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    (output / "baseline_comparison.md").write_text(markdown(report))
    rows = [{k:v for k,v in r.items() if k != "sources"} for r in report["rows"]]
    with (output / "baseline_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    folder = RESULTS / "factor_coverage_reuse/serving"
    result = build(json.loads((folder / "analysis.json").read_text()))
    write(result, folder)
    print(markdown(result))
