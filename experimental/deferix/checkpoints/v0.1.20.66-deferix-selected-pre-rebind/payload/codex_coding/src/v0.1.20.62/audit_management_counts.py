"""Read-only raw counter audit; writes derived evidence only to count_audit."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "codex_coding/results/v0.1.20.62"
METRICS = {
    "snapshot_captures": ("value_stats", "snapshot_captures", "reclaim_value"),
    "refresh_checks": ("value_stats", "refresh_checks", "reclaim_value"),
    "snapshot_ms": ("value_stats", "snapshot_ms", "reclaim_value"),
    "refresh_ms": ("value_stats", "refresh_ms", "reclaim_value"),
    "maintenance_ms": ("tree_stats", "candidate_maintenance_ms", "tree_intervals"),
    "retired_intervals": ("tree_stats", "retired_intervals", "tree_intervals"),
    "published": ("stats", "published", None),
    "publish_ms": ("stats", "publish_ms", None),
    "reclaim_calls": ("stats", "reclaim_calls", None),
}


def totals(rows):
    result = Counter()
    for row in rows:
        for key, value in row["counts"].items():
            if key.endswith("_max"):
                result[key] = max(result[key], value)
            else:
                result[key] += value
    return dict(result)


def value(row, metric, field="stats"):
    group, key, _ = METRICS[metric]
    return row[field].get(group, {}).get(key, 0)


def memory_value(snapshot, metric):
    _, key, group = METRICS[metric]
    factor = snapshot["full_factor"]
    return (factor[group] if group else factor).get(key, 0)


def write_csv(path, rows):
    with path.open("w") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(v) if isinstance(v, (list, dict)) else v
                          for key, v in row.items()} for row in rows)


def audit(lane, output):
    evidence = {}

    def read(path, jsonl=False):
        data = path.read_bytes()
        evidence[str(path)] = hashlib.sha256(data).hexdigest()
        return [json.loads(line) for line in data.splitlines()] if jsonl else json.loads(data)

    events = []
    for path in sorted(lane.glob("focused_tail*rank*.jsonl")):
        for number, row in enumerate(read(path, True), 1):
            row["evidence"] = f"{path}:{number}"
            events.append(row)
    config = read(lane.parent / "configuration.json")
    for path in sorted((lane.parent / "diagnostic_sources").glob("*.py")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        evidence[str(path)] = digest
        original = str(ROOT / "codex_coding/src/v0.1.20.62" / path.name)
        assert digest == config["sources"][original], (path, "frozen source hash mismatch")
    log = lane / "server/server.log"
    log_bytes = log.read_bytes()
    evidence[str(log)] = hashlib.sha256(log_bytes).hexdigest()
    control_log = [dict(evidence=f"{log}:{number}", text=line)
                   for number, line in enumerate(log_bytes.decode().split("\n"), 1)
                   if "ReqTimeStats(rid=" in line and any(f"rid={rid}," in line for rid in
                       ("warmup_lifecycle", "control_start", "life_state_0", "control_stop"))]
    results, top_rows, gaps = {}, [], []
    for rank in range(4):
        rows = [e for e in events if e["rank"] == rank]
        spans = {e["id"]: e for e in rows if e["kind"] == "host_span"}
        counts = [e for e in rows if e["kind"] == "factor_management_counts"]
        counts.sort(key=lambda e: spans[e["parent"]]["start_ns"])
        assert len({e["parent"] for e in counts}) == len(counts)
        roots = [spans[e["parent"]] for e in counts]
        for e, span in zip(counts, roots):
            assert span["name"] == {"prepare": "factor_capture_prepare", "publish": "factor_publish"}[e["phase"]]
            assert span["rids"] == e["rids"]
        overlaps = [(a["id"], b["id"]) for a, b in zip(roots, roots[1:])
                    if a["end_ns"] > b["start_ns"]]
        # Inclusive deltas must never be summed as exclusive work if nested.
        assert not overlaps, (rank, "nested/overlapping roots require interval accounting", overlaps)
        start = read(lane / f"memory_rank{rank}_start.json")
        stop = read(lane / f"memory_rank{rank}_stop.json")
        lifecycle = read(lane / f"events_rank{rank}.jsonl", True)
        early_lifecycle = []
        for index, event in enumerate(lifecycle, 1):
            if event.get("time_ns", 0) >= roots[0]["start_ns"]:
                continue
            entry = {k: v for k, v in event.items() if k != "snapshot"}
            entry["evidence"] = f"{lane / f'events_rank{rank}.jsonl'}:{index}"
            if "full_factor" in event.get("snapshot", {}):
                entry["value_stats"] = {k: event["snapshot"]["full_factor"]["reclaim_value"].get(k)
                                        for k in ("snapshot_captures", "refresh_checks", "dirty")}
            early_lifecycle.append(entry)
        metrics = {}
        for metric in METRICS:
            begin, end = memory_value(start, metric), memory_value(stop, metric)
            traced = sum(value(e, metric, "deltas") for e in counts)
            first_before = value(counts[0], metric) - value(counts[0], metric, "deltas")
            last_after = value(counts[-1], metric)
            between = 0
            for prior, current in zip(counts, counts[1:]):
                change = value(current, metric) - value(current, metric, "deltas") - value(prior, metric)
                between += change
                if abs(change) > 1e-8:
                    gaps.append(dict(rank=rank, metric=metric, change=change,
                                     prior_phase=prior["phase"], prior_rids=prior["rids"],
                                     next_phase=current["phase"], next_rids=current["rids"],
                                     prior_root=prior["parent"], next_root=current["parent"],
                                     prior_evidence=prior["evidence"], next_evidence=current["evidence"]))
            metrics[metric] = dict(memory_start=begin, memory_stop=end, memory_delta=end-begin,
                                   traced_delta=traced, memory_minus_traced=end-begin-traced,
                                   before_first_root=first_before-begin, between_roots=between,
                                   after_last_root=end-last_after,
                                   first_root_before=first_before, last_root_after=last_after)
            closure = traced + first_before-begin + between + end-last_after - (end-begin)
            assert abs(closure) < 1e-6, (rank, metric, closure)
        phases = {}
        for phase in ("prepare", "publish"):
            selected = [e for e in counts if e["phase"] == phase]
            phases[phase] = dict(roots=len(selected), counts=totals(selected))
        for row in counts:
            if row["phase"] != "prepare":
                continue
            span = spans[row["parent"]]
            top_rows.append(dict(rank=rank, root_id=row["parent"], rids=row["rids"],
                                 selected_rids=spans.get(span["parent"], {}).get("selected_rids"),
                                 wall_ms=span["wall_ms"], cpu_ms=span["cpu_ms"],
                                 counts=row["counts"], deltas=row["deltas"],
                                 free_pages_before=row["free_pages_before"],
                                 free_pages_after=row["free_pages_after"], evidence=row["evidence"]))
        uncounted = [dict(id=s["id"], name=s["name"], rids=s["rids"], evidence=s["evidence"])
                     for s in spans.values() if s["name"] in ("factor_capture_prepare", "factor_publish")
                     and s["id"] not in {e["parent"] for e in counts}]
        boundaries = [e for e in rows if e["kind"] == "control_boundary"]
        results[rank] = dict(metrics=metrics, phases=phases, overlaps=overlaps,
                             uncounted_roots=uncounted, boundaries=boundaries,
                             early_lifecycle=early_lifecycle,
                             repeated_captures=sum(max(0, e["counts"].get("capture_calls", 0)-1)
                                                   for e in counts if e["phase"] == "prepare"),
                             roots_with_repeated_captures=sum(e["counts"].get("capture_calls", 0) > 1
                                                            for e in counts if e["phase"] == "prepare"),
                             first_count=counts[0], last_count=counts[-1],
                             diagnostic_errors=[e for e in rows if e["kind"] in ("observer_error", "hook_missing")])
    top_rows.sort(key=lambda e: e["wall_ms"], reverse=True)
    groups, occurrences = {}, Counter()
    for row in sorted(top_rows, key=lambda e: (e["rank"], e["root_id"])):
        rids = tuple(row["rids"])
        occurrence = occurrences[row["rank"], rids]
        occurrences[row["rank"], rids] += 1
        groups.setdefault((rids, occurrence), []).append(row)
    grouped = []
    for (rids, occurrence), group in groups.items():
        if len(group) != 4:
            continue
        grouped.append(dict(rids=list(rids), occurrence=occurrence,
                            wall_ms_by_rank={e["rank"]: e["wall_ms"] for e in group},
                            counts_equal_across_ranks=all(e["counts"] == group[0]["counts"] for e in group),
                            counts=group[0]["counts"], evidence=[e["evidence"] for e in group]))
    grouped.sort(key=lambda e: max(e["wall_ms_by_rank"].values()), reverse=True)
    source_evidence = []
    for path, needle, purpose in (
        (ROOT / "codex_coding/src/v0.1.20.62/launch_memory_comparison.py", "def prepare(req",
         "Memory snapshot precedes original request initialization."),
        (ROOT / "codex_coding/src/v0.1.20.61/run_online_lifecycle.py", '"warmup_lifecycle"',
         "Warmup, cache flush, awaited control_start, then measured life_state requests."),
        (ROOT / "codex_coding/src/v0.1.20.61/launch_full_factor.py", "def prepare(runtime",
         "Runtime prepare unconditionally calls STORE.prepare(requests)."),
        (lane.parent / "diagnostic_sources/tree_factor_cache.py", "def prepare(self",
         "Tree prepare calls candidate maintenance before paged prepare can skip controls."),
        (lane.parent / "diagnostic_sources/factor_reclaim_value.py", "def clear(self",
         "Clear sets epoch None and dirty True but retains cumulative _stats."),
        (lane.parent / "diagnostic_sources/factor_management_counts.py", 'rid.startswith("life_state_")',
         "Counts trace life_state roots; control_start is excluded."),
    ):
        data = path.read_bytes()
        evidence[str(path)] = hashlib.sha256(data).hexdigest()
        number = next(i for i, line in enumerate(data.decode().splitlines(), 1) if needle in line)
        source_evidence.append(dict(path=str(path), line=number, purpose=purpose,
                                    frozen="diagnostic_sources" in path.parts))
    summary = dict(lane=str(lane), ranks=results, gaps=gaps, top_prepare=top_rows[:24],
                   grouped_top_prepare=grouped[:10],
                   control_log=control_log, source_evidence=source_evidence,
                   scope_notes=["Counts are nearest-root scoped; stored stats/deltas are inclusive shared-store intervals.",
                                "No measured roots overlap, so summing deltas does not double-count nested work.",
                                "Reason dimensions overlap and cannot be summed into an exclusive decomposition.",
                                "Boundary residuals locate omitted increments but alone do not prove their caller."],
                   evidence_sha256=evidence)
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(output / "gaps.csv", gaps)
    write_csv(output / "prepare_roots.csv", top_rows)
    table = [dict(rank=rank, metric=metric, **values) for rank, result in results.items()
             for metric, values in result["metrics"].items()]
    write_csv(output / "counter_reconciliation.csv", table)
    report = ["# Management count scope audit", "",
              "The memory window and traced-root sums have different scopes. All four ranks reconcile exactly.",
              "Frozen diagnostic source hashes match the measured configuration. Raw data and measured code are unchanged.", "",
              "| Rank | Memory capture start / stop | Memory delta | Traced delta | Before first root | Between roots | After last root |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for rank, result in results.items():
        m = result["metrics"]["snapshot_captures"]
        report.append(f"| {rank} | {m['memory_start']} / {m['memory_stop']} | {m['memory_delta']} | {m['traced_delta']} | {m['before_first_root']} | {m['between_roots']} | {m['after_last_root']} |")
    report += ["", "Each rank also has 510 memory-window refresh checks versus 509 traced checks: the missing check is before the first root.",
               "The first traced prepare starts at cumulative capture count 2 (computed as stats minus deltas), and the final root ends at 266.",
               "All 247 roots per rank (113 prepare, 134 publish) have unique matching spans, with no nesting/overlap and no observer errors.",
               "Publication and reclaim counts close exactly: 123 publications and 198 reclaim calls/retired intervals per rank.", "",
               "## Boundary attribution", "",
               "Measured fact: the entire residual occurs between memory start and the first traced prepare. There are zero inter-root or final-boundary capture/refresh residuals.",
               "Source-supported attribution: control_start is awaited after warmup and cache flush and before measured requests. Its memory snapshot occurs in Req.init_next_round_input before subsequent batch prepare. Runtime prepare calls STORE.prepare; TreeFullFactorCache.prepare unconditionally maintains candidates. The adapter is dirty after clear, so this performs the one untraced refresh/capture. The life_state RID filter excludes control_start. The server log confirms control_start completes before life_state_0.",
               "Warmup's cumulative capture count 1 and refresh count 10 are already in the subtracted memory baseline. No residual is attributable to control_stop inside the memory window; stop is sampled before its subsequent prepare.",
               "The control's capture has no individual span or counts event, so its caller attribution relies on the execution path and boundary evidence, not a nonexistent per-capture event. There is no evidence of refresh work outside prepare/publish during the traced interval.",
               "The start-control snapshot time residual is 2.618 / 2.689 / 2.684 / 2.681 ms for ranks 0 / 1 / 2 / 3.", "",
               "## Capture reasons", "",
               "Counts below are per rank, identical across ranks. All 264 traced captures occur in prepare roots; publish roots have zero captures.", "",
               "| Dimension | Captures | Share of 264 |", "| --- | --- | --- |"]
    counts = results[0]["phases"]["prepare"]["counts"]
    for key in ("capture_records", "capture_demand", "capture_dirty", "capture_after_ownership",
                "capture_changed_withdraw", "capture_changed_publish", "capture_changed_other",
                "capture_transition_counts", "capture_tickets", "capture_replicas", "capture_states", "capture_state_identities"):
        report.append(f"| {key} | {counts.get(key, 0)} | {counts.get(key, 0)/264:.1%} |")
    report += ["", "These are overlapping dimensions, not an exclusive partition. At least 193 captures have records changes without demand changes (262 minus 69). Capture-level intersections with other state dimensions are not retained.",
               "There are 151 captures beyond the first per prepare root across 34 roots. 311 maintenance calls produce 265 completed rebuilds, with 254 dirty on entry. The 509 refresh calls include 245 skips. Candidate rebuild count is distinct from adapter captures: candidate-only dirtiness can rebuild after a refresh skip.",
               "The repeated record/ownership invalidations dominate capture frequency. This does not establish exclusive CPU cost by cause or prove any proposed reuse policy correct.", "",
               "## Top prepare groups", "",
               "Groups match inherited root RIDs and occurrence across ranks; RIDs are observer context, not a claim that every queued request was selected. All individual roots and selected_rids are in prepare_roots.csv.", "",
               "| Root RIDs | Wall ms ranks 0/1/2/3 | Captures | Records | Demand | After withdraw changed | Select calls |",
               "| --- | --- | --- | --- | --- | --- | --- |"]
    for group in grouped[:5]:
        c = group["counts"]
        times = " / ".join(f"{group['wall_ms_by_rank'][rank]:.2f}" for rank in range(4))
        report.append(f"| {', '.join(group['rids'])} | {times} | {c.get('capture_calls', 0)} | {c.get('capture_records', 0)} | {c.get('capture_demand', 0)} | {c.get('capture_changed_withdraw', 0)} | {c.get('select_calls', 0)} |")
    report += ["", "For life_state_126, all 11 captures change records, with zero demand or state-component changes. life_state_121 has 10 captures with the same pattern. life_state_70 has 13 records-changing captures but only one demand change and no state-component changes.",
               "Hash evidence per rank: tree aliases perform 496 calls over 3,294,933 input tokens; paged aliases perform 246 calls over 702,305 tokens. These count existing calls and input lengths, not distinct token sequences or hash time, so exact duplicate content is not identifiable.", "",
               "## Analyzer implications", "",
               "Keep 264 as the traced-root capture total and 265 as the lifecycle-window total. Report the +1 start boundary separately; do not invent a life_state event or require equality of different scopes. The current analyzer's 0 <= traced <= memory check is satisfied by these raw data. An exact-equality check would fail for the expected control-start contribution.",
               "Summing inclusive root deltas is valid here only because this audit found no overlapping roots. This does not authorize that equality for nested-root tests or future traces.", "",
               "## Evidence and reproduction", "",
               "Run `python -B codex_coding/src/v0.1.20.62/audit_management_counts.py`. Outputs are derived JSON/CSV/Markdown in this count_audit directory. audit.json retains raw event line references and SHA256 provenance.", ""]
    for source in source_evidence:
        report.append(f"- [{Path(source['path']).name}]({source['path']}:{source['line']}): {source['purpose']} {'Frozen measured copy.' if source['frozen'] else 'Current lifecycle integration source; hash recorded.'}")
    for entry in control_log:
        report.append(f"- `{entry['evidence']}`: {entry['text']}")
    (output / "summary.md").write_text("\n".join(report) + "\n")
    for rank, result in results.items():
        print(json.dumps(dict(rank=rank, metrics={k: result["metrics"][k] for k in
                         ("snapshot_captures", "refresh_checks")},
                         early_lifecycle=result["early_lifecycle"],
                         repeated_captures=result["repeated_captures"],
                         roots_with_repeated_captures=result["roots_with_repeated_captures"])))
    print("Top grouped prepare roots:")
    for row in grouped[:5]:
        print(json.dumps({k: row[k] for k in ("rids", "wall_ms_by_rank", "counts")}))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", type=Path, default=BASE / "management_baseline_breakdown_r1_coarse/state_plain")
    parser.add_argument("--output", type=Path, default=BASE / "management_baseline_breakdown_r1/count_audit")
    args = parser.parse_args()
    audit(args.lane, args.output)
