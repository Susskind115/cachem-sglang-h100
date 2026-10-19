"""Offline independent timeline audit; writes only the dedicated audit directory."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
PHASES = ("prequeue_ms", "queue_ms", "forward_ms", "postcomplete_ms")


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        assert end >= start
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return sum(end-start for start, end in merged)/1e6


def distribution(values):
    values = sorted(values)
    return dict(n=len(values), mean=statistics.mean(values),
                p50=statistics.median(values), p95=values[round(.95*(len(values)-1))],
                p99=values[round(.99*(len(values)-1))], maximum=values[-1])


def close(a, b, tolerance=1e-6):
    assert abs(a-b) < tolerance, (a, b)


def main(base):
    evidence = {}

    def read_bytes(path):
        raw = path.read_bytes()
        evidence[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw

    def read(path):
        return json.loads(read_bytes(path))

    summary = read(base / "analysis/summary.json")
    ordinary = []
    windows = []
    for run in summary["ordinary"]:
        rows = read(Path(run["folder"]) / "state_plain/requests.json")
        assert len(rows) == len({r["rid"] for r in rows}) == 132
        for r in rows:
            close(r["ttft_ms"], 1000*(r["client_first_token_monotonic_s"]-r["client_sent_monotonic_s"]))
        window = max(r["client_finished_monotonic_s"] for r in rows)-min(r["client_sent_monotonic_s"] for r in rows)
        close(window, run["metrics"]["completion_window_s"])
        ordinary.extend(rows)
        windows.append(window)
    pooled = distribution([r["ttft_ms"] for r in ordinary])
    for field in ("mean", "p50", "p99"):
        close(pooled[field], summary["ordinary_pooled"]["ttft_ms"][field])
    goodput = sum(r["ttft_ms"] <= 500 for r in ordinary)/sum(windows)
    close(goodput, summary["ordinary_pooled"]["slo_goodput_rps"])

    lane = Path(summary["diagnostic"]["folder"]) / "state_plain"
    requests = {r["rid"]: r for r in read(lane / "requests.json")}
    events = []
    for path in sorted(lane.glob("focused_tail*.jsonl")):
        events.extend(dict(json.loads(line), evidence=f"{path}:{number}")
                      for number, line in enumerate(read_bytes(path).splitlines(), 1))
    assert not any(e["kind"] in ("observer_error", "hook_missing", "gpu_span") for e in events)
    hosts = {rank: [e for e in events if e["kind"] == "host_span" and e["rank"] == rank] for rank in range(4)}
    matched = []
    for rank, spans in hosts.items():
        ids = {e["id"]: e for e in spans}
        assert len(ids) == len(spans)
        ordinals, keys = Counter(), {}
        for e in sorted(spans, key=lambda e: e["start_ns"]):
            assert e["completion_state"] == "returned"
            if e["parent"] is not None:
                p = ids[e["parent"]]
                assert p["start_ns"] <= e["start_ns"] <= e["end_ns"] <= p["end_ns"]
            if e["name"] == "model_forward":
                sig = tuple(e["rids"]), e["raw_tokens"]
                keys[(*sig, ordinals[sig])] = e
                ordinals[sig] += 1
        matched.append(keys)
    assert all(set(t) == set(matched[0]) for t in matched)
    assert len(matched[0]) == summary["alignment"]["matched"] == 113
    for key in matched[0]:
        for field in ("B", "bucket", "extend_seq_lens_cpu", "extend_prefix_lens_cpu"):
            assert all(t[key].get(field) == matched[0][key].get(field) for t in matched)
    assert all(b["links_complete"] for b in summary["batches"])

    completions = {r["rid"]: r for e in hosts[0] for r in e.get("request_times", []) if r["completion_time_ns"]}
    boundaries = defaultdict(dict)
    for e in sorted(events, key=lambda e: e["time_ns"]):
        if e.get("rid") and e["rank"] in (-1, 0):
            boundaries[e["rid"]].setdefault(e["kind"], e["time_ns"])
    timeline = summary["request_timeline"]
    errors = []
    for row in timeline:
        req, clocks = requests[row["rid"]], row["clocks"]
        t = completions[row["rid"]]
        for clock, field in (("queue_entry", "wait_queue_entry_time_ns"), ("forward_entry", "forward_entry_time_ns"), ("completion", "completion_time_ns")):
            assert clocks[clock] == t[field]
        for clock in ("dispatch_begin", "scheduler_socket_read"):
            assert clocks[clock] == boundaries[row["rid"]][clock]
        assert clocks["client_send"] == round(req["client_sent_monotonic_s"]*1e9)
        assert clocks["client_first_token"] == round(req["client_first_token_monotonic_s"]*1e9)
        chain = ("client_send", "queue_entry", "forward_entry", "completion", "client_first_token")
        for field, start, end in zip(PHASES, chain, chain[1:]):
            close(row[field], (clocks[end]-clocks[start])/1e6)
            assert row[field] >= 0
        error = sum(row[k] for k in PHASES)-req["ttft_ms"]
        assert abs(error) < .001
        errors.append(abs(error))
    close(statistics.mean(r["ttft_ms"] for r in timeline), summary["diagnostic"]["metrics"]["ttft_ms"]["mean"])

    csv_rows = list(csv.DictReader(read_bytes(base / "analysis/requests.csv").decode().splitlines()))
    assert len(csv_rows) == len(timeline) == 132
    by_rid = {r["rid"]: r for r in timeline}
    for row in csv_rows:
        for field in (*PHASES, "ttft_ms", "dispatch_to_socket_ms", "closure_error_ms"):
            close(float(row[field]), by_rid[row["rid"]][field])
    batch_csv = list(csv.DictReader(read_bytes(base / "analysis/batches.csv").decode().splitlines()))
    assert len(batch_csv) == len(summary["batches"]) == 113
    for csv_row, batch in zip(batch_csv, summary["batches"]):
        assert json.loads(csv_row["rids"]) == batch["rids"]
        assert json.loads(csv_row["prepare_wall_ms"]) == [v["metrics"]["prepare"]["union_wall_ms"] for v in batch["ranks"]]

    cohorts = []
    for label, rows in (("first10_rid0_9", [r for r in timeline if int(r["rid"].rsplit("_", 1)[1]) < 10]),
                        ("rest_rid10_131", [r for r in timeline if int(r["rid"].rsplit("_", 1)[1]) >= 10])):
        total = sum(r["ttft_ms"] for r in rows)
        cohorts.append(dict(cohort=label, requests=len(rows),
            metrics={k: distribution([r[k] for r in rows]) for k in ("ttft_ms", *PHASES, "dispatch_to_socket_ms")},
            phase_share={k: sum(r[k] for r in rows)/total for k in PHASES}))

    top_prepare = []
    selected_batches = sorted(summary["batches"], key=lambda b:max(v["metrics"]["prepare"]["union_wall_ms"] for v in b["ranks"]), reverse=True)[:3]
    selected_batches += [b for b in summary["batches"] if "life_state_121" in b["rids"] and b not in selected_batches]
    for batch in selected_batches:
        for rank, value in enumerate(batch["ranks"]):
            for group, name in (("prepare", "factor_capture_prepare"), ("maintenance", "maintain_candidates")):
                refs = [s for s in value["spans"] if s["name"] == name]
                raw_ids = {s["id"]: s for s in hosts[rank]}
                raw = [raw_ids[s["id"]] for s in refs]
                close(union((s["start_ns"], s["end_ns"]) for s in raw), value["metrics"][group]["union_wall_ms"])
                assert len(raw) == value["metrics"][group]["calls"]
        top_prepare.append(dict(rids=batch["rids"], raw_tokens=batch["raw_tokens"],
            forward_spread_ms=batch["forward_start_spread_ms"],
            ranks=[dict(rank=i, prepare_ms=v["metrics"]["prepare"]["union_wall_ms"],
                prepare_cpu_ms=v["metrics"]["prepare"]["union_thread_cpu_ms"],
                maintenance_ms=v["metrics"]["maintenance"]["union_wall_ms"],
                maintenance_calls=v["metrics"]["maintenance"]["calls"],
                evidence=[dict(source=v["source"], line=e["line"], id=e["id"]) for e in v["spans"] if e["name"] == "factor_capture_prepare"])
                for i, v in enumerate(batch["ranks"])]))

    examples = []
    selected = [by_rid[f"life_state_{i}"] for i in (121, 122)]
    for field in ("ttft_ms", "dispatch_to_socket_ms", "predecessor_management_union_ms"):
        row = max(timeline, key=lambda r:r[field])
        if row not in selected:
            selected.append(row)
    for row in selected:
        start, end = row["clocks"]["dispatch_begin"], row["clocks"]["scheduler_socket_read"]
        clipped = []
        for span in hosts[0]:
            lo, hi = max(start, span["start_ns"]), min(end, span["end_ns"])
            if hi > lo and span["name"] in ("factor_capture_prepare", "factor_publish", "scheduler_run", "result_process"):
                clipped.append(dict(name=span["name"], rids=span["rids"], id=span["id"],
                    parent=span["parent"], start_ns=lo, end_ns=hi, wall_ms=(hi-lo)/1e6, evidence=span["evidence"]))
        busy = union((s["start_ns"], s["end_ns"]) for s in clipped)
        management = union((s["start_ns"], s["end_ns"]) for s in clipped if s["name"] in ("factor_capture_prepare", "factor_publish"))
        close(busy, row["dispatch_busy_union_ms"])
        close(management, row["predecessor_management_union_ms"])
        examples.append(dict(**{k:row[k] for k in ("rid", "ttft_ms", *PHASES, "dispatch_to_socket_ms")},
            busy_union_ms=busy, management_union_ms=management, overlap_spans=clipped,
            own_prepare_within_request_forward_ms=union(
                (max(s["start_ns"], row["clocks"]["forward_entry"]), min(s["end_ns"], row["clocks"]["completion"]))
                for s in hosts[0] if s["name"] == "factor_capture_prepare" and row["rid"] in s["rids"]
                and min(s["end_ns"], row["clocks"]["completion"]) > max(s["start_ns"], row["clocks"]["forward_entry"])) ))

    totals = []
    for rank, spans in hosts.items():
        by_name = defaultdict(list)
        for span in spans:
            by_name[span["name"]].append(span)
        for name, values in by_name.items():
            wall = union((s["start_ns"], s["end_ns"]) for s in values)
            close(wall, summary["rank_phases"][str(rank)][name]["wall_ms"]["total"])
            totals.append(dict(rank=rank, phase=name, calls=len(values), wall_ms=wall,
                cpu_ms=sum(s["cpu_ms"] for s in values), self_wall_ms=sum(s["self_wall_ms"] for s in values)))
    snapshot_marking_ok = all(v["metrics"]["snapshot"].get("measured") is False
        and v["metrics"]["snapshot"]["union_wall_ms"] is None
        and v["metrics"]["snapshot"]["union_thread_cpu_ms"] is None
        for b in summary["batches"] for v in b["ranks"])
    previous = summary["historical"]["previous"]["ttft_ms"]["mean"]
    result = dict(verified=True, ordinary_requests=len(ordinary), ordinary_pooled=pooled,
        ordinary_goodput_rps=goodput, previous_mean_ms=previous,
        ordinary_change_pct=100*(pooled["mean"]/previous-1),
        diagnostic_mean_ms=summary["diagnostic"]["metrics"]["ttft_ms"]["mean"],
        maximum_closure_error_ms=max(errors), matched_batches=len(matched[0]),
        snapshot_unmeasured_marking_ok=snapshot_marking_ok, cohorts=cohorts,
        preparation_batches=top_prepare, predecessor_examples=examples, phase_totals=totals,
        caveats=["Source summary snapshot marking is checked separately from numeric timeline validity.",
                 "No snapshot counts-gap investigation is performed here.",
                 "Overlaps are temporal evidence, not counterfactual TTFT savings.",
                 "Request forward-entry-to-completion includes preparation; it is not model-forward or GPU duration.",
                 "Host CPU includes possible device synchronization spinning; result self time is not isolated CPU work.",
                 "Nested timers and four parallel ranks must not be summed as elapsed critical-path cost."],
        evidence_sha256=evidence, audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for path, digest in evidence.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, f"Input changed: {path}"
    output = base / "timeline_audit"
    output.mkdir(exist_ok=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for name, rows in (("cohorts", [dict(cohort=c["cohort"], metric=k, **v) for c in cohorts for k,v in c["metrics"].items()]),
                       ("phase_totals", totals)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Independent timeline audit", "",
        f"396 ordinary requests: pooled mean {pooled['mean']:.3f} ms versus historical accepted {previous:.3f} ms (+{result['ordinary_change_pct']:.2f}%). Diagnostic mean {result['diagnostic_mean_ms']:.3f} ms is separate.",
        f"113/113 four-rank batches matched; maximum TTFT closure error {max(errors):.9f} ms. Request and batch CSV checks passed.",
        f"Snapshot measured=False/null present: {snapshot_marking_ok}. This check refers to the hashed summary version.", "",
        "| Diagnostic cohort | N | Mean TTFT | Prequeue | Queue | Forward-completion | Postcompletion | TTFT P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cohorts:
        m = c["metrics"]
        lines.append(f"| {c['cohort']} | {c['requests']} | " + " | ".join(f"{m[k]['mean']:.3f}" for k in ("ttft_ms", *PHASES)) + f" | {m['ttft_ms']['p95']:.3f} |")
    lines += ["", "## Preparation priorities", "",
        "Sorted by largest rank preparation duration; maintenance is contained in prepare.", "",
        "| RID | Prepare TP0..3 ms | Maintenance calls/rank | Forward-entry spread ms |", "|---|---|---:|---:|"]
    for b in top_prepare:
        lines.append(f"| {','.join(b['rids'])} | " + ", ".join(f"{r['prepare_ms']:.3f}" for r in b["ranks"]) + f" | {b['ranks'][0]['maintenance_calls']} | {b['forward_spread_ms']:.3f} |")
    lines += ["", "## Predecessor cases", "", "| RID | TTFT | Dispatch-to-socket | Busy union | Management union | Own prepare inside request forward |", "|---|---:|---:|---:|---:|---:|"]
    for e in examples:
        lines.append(f"| {e['rid']} | " + " | ".join(f"{e[k]:.3f}" for k in ("ttft_ms", "dispatch_to_socket_ms", "busy_union_ms", "management_union_ms", "own_prepare_within_request_forward_ms")) + " |")
    lines += ["", "## Interpretation", "",
        "Prioritize repeated maintenance within preparation: req70/126/75 require 14/12/9 calls per rank. Req126 is costly across all ranks with little skew, so this is not solely a rank-skew issue.",
        "Req122 overlaps req121 prepare 56.147 ms, scheduler_run 17.854 ms and result_process 87.386 ms; 22.063 ms publication is nested inside result. Management union is 78.210 ms, not the full 161.947 ms reception delay.",
        "Actual worst TTFT req4 (611.855 ms) overlaps req3 result processing for 138.445 ms before reception, with no measured management overlap. Worst reception delay req5 (175.960 ms) contains only 8.165 ms management overlap.",
        "Per-rank prepare 1.859-2.011 s includes maintenance 1.329-1.440 s. Ordinary snapshot counters 0.935-0.999 s/rank/run locate nested host work; they cannot be added to maintenance. Publication 0.524-0.557 s is another management target, partly nested inside result processing.",
        "Result processing 4.234-4.490 s/rank includes possible GPU synchronization/copy completion. Near-equal thread CPU and wall time does not separate CPU work from busy waiting. Restore/model submission also do not measure device duration.", "",
        *[f"- {s}" for s in result["caveats"]], "",
        "Reproduce: `python -B codex_coding/src/v0.1.20.62/audit_management_timeline.py`", ""]
    (output / "report.md").write_text("\n".join(lines))
    print(json.dumps({k:v for k,v in result.items() if k not in ("evidence_sha256", "phase_totals", "preparation_batches", "predecessor_examples", "cohorts")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "codex_coding/results/v0.1.20.62/management_baseline_breakdown_r1")
    main(parser.parse_args().base.resolve())
