"""Compare disjoint host stages and matched batch stream spans in diagnostic runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from analyze_focused_tail import sha, union_ms


def mean(values):
    return statistics.mean(values) if values else None


def read(path):
    return json.loads(path.read_text())


def describe(base):
    path = base / "analysis/summary.json"
    data = read(path)
    spans = data["host_spans"]
    runs = sorted((s for s in spans if s["name"] == "scheduler_run"), key=lambda s: s["start_ns"])
    results = sorted((s for s in spans if s["name"] == "result_process"), key=lambda s: s["start_ns"])
    assert len(runs) == len(results)
    execution = []
    for run, result in zip(runs, results):
        assert run["rids"] == result["rids"] and run["end_ns"] <= result["start_ns"]
        execution.append((run["start_ns"], result["end_ns"]))
    prepare = [(s["start_ns"], s["end_ns"]) for s in spans if s["name"] == "factor_capture_prepare"]
    publish = [(s["start_ns"], s["end_ns"]) for s in spans if s["name"] == "factor_publish"]
    clip = lambda intervals, lo, hi: union_ms([(max(a, lo), min(b, hi)) for a, b in intervals])
    rows = []
    for request in data["rows"]:
        c = request["clocks_ns"]
        lo, hi = c["forward_entry"], c["completion"]
        publication = clip(publish, lo, hi)
        management = clip(prepare + publish, lo, hi)
        classified = clip(prepare + publish + execution, lo, hi)
        row = dict(rid=request["rid"], prequeue_ms=request["prequeue_ms"], queue_ms=request["queue_ms"],
                   prepare_ms=management-publication, publication_ms=publication,
                   execute_wait_ms=classified-management, other_forward_ms=request["forward_ms"]-classified,
                   postcomplete_ms=request["postcomplete_ms"], ttft_ms=request["ttft_ms"])
        assert min(v for k, v in row.items() if k.endswith("_ms")) >= -.001
        assert abs(sum(v for k, v in row.items() if k.endswith("_ms") and k != "ttft_ms")-row["ttft_ms"]) < .001
        rows.append(row)
    operations = {}
    for name in sorted({s["name"] for s in spans}):
        selected = [s for s in spans if s["name"] == name]
        operations[name] = dict(calls=len(selected), wall_ms=sum(s["wall_ms"] for s in selected),
            cpu_ms=sum(s["cpu_ms"] for s in selected), self_wall_ms=sum(s["self_wall_ms"] for s in selected))
    gpu = {s["id"]: s for s in data["gpu_spans"]}
    batches = []
    for span in spans:
        if span["name"] != "model_forward":
            continue
        restore = next((s for s in spans if s["parent"] == span["id"] and s["name"] == "restore"), None)
        batches.append(dict(rids=span["rids"], raw_tokens=span["raw_tokens"], bucket=span.get("bucket"),
            graph=span.get("graph"), wall_ms=span["wall_ms"], cpu_ms=span["cpu_ms"],
            cuda_ms=gpu.get(span["id"], {}).get("elapsed_ms"),
            restore_cuda_ms=gpu.get(restore["id"], {}).get("elapsed_ms") if restore else None,
            routes=[next((r["route"] for r in data["rows"] if r["rid"] == rid), None) for rid in span["rids"]]))
    return dict(source=str(path), sha256=sha(path), stages={k:mean([r[k] for r in rows]) for k in rows[0] if k.endswith("_ms")},
                operations=operations, rows=rows, batches=batches, metrics=data["diagnostic_metrics"])


def signature(batch):
    routes = tuple((r["rid"], r["source"], r["endpoint"], tuple(r.get("source_route") or ()),
                    r.get("promotions")) if r else None for r in batch["routes"])
    return tuple(batch["rids"]), batch["raw_tokens"], batch["bucket"], batch["graph"], routes


def main(args):
    baseline, candidate = describe(args.baseline), describe(args.candidate)
    mapped = defaultdict(list)
    for batch in baseline["batches"]:
        mapped[signature(batch)].append(batch)
    paired = []
    for batch in candidate["batches"]:
        other = mapped.get(signature(batch))
        if not other:
            continue
        previous = other.pop(0)
        paired.append(dict(rids=batch["rids"], baseline=previous, candidate=batch,
            deltas={key: batch[key]-previous[key] if batch[key] is not None and previous[key] is not None else None
                    for key in ("wall_ms", "cpu_ms", "cuda_ms", "restore_cuda_ms")}))
    result = dict(baseline=baseline, candidate=candidate, matched_batches=paired,
        matched_delta_means={k:mean([r["deltas"][k] for r in paired if r["deltas"][k] is not None])
                             for k in ("wall_ms", "cpu_ms", "cuda_ms", "restore_cuda_ms")},
        limits=["One diagnostic run per arm; instrumentation can change scheduling.",
                "Host stage means partition request-experienced TTFT, not exclusive resource cost.",
                "Operation totals nest. CUDA spans include submission gaps and collective waits, not kernel-only cost.",
                "Matching shapes and route metadata does not prove identical State/KV contents or rank arrival timing."])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
    lines = ["# Record fact cache diagnostic comparison", "", "| Request-experienced stage | Baseline ms | Candidate ms | Delta ms |",
             "|---|---:|---:|---:|"]
    for key, a in baseline["stages"].items():
        b = candidate["stages"][key]
        lines.append(f"| {key} | {a:.3f} | {b:.3f} | {b-a:+.3f} |")
    lines += ["", f"Matched batches: {len(paired)} / {len(baseline['batches'])}, {len(candidate['batches'])}.",
              "", json.dumps(result["matched_delta_means"]), "", *result["limits"]]
    (args.output / "summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
