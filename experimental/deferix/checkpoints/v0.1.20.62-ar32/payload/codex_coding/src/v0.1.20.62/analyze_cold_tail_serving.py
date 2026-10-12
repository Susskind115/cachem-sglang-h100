"""CPU-only analysis and strict freeze guards for one cold-tail off/on pair."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import analyze_demand_posterior_serving as previous

tree = previous.tree
ROOT, HERE, ENGINE = previous.ROOT, previous.HERE, previous.ENGINE
check, read, sha = previous.check, previous.read, previous.sha
ERRORS, numeric = previous.ERRORS, previous.numeric
HISTORICAL = previous.BASE
SPC = previous.SPC
BASE = HISTORICAL.with_name("cold_tail_r1")
PREVIOUS_ARM = "full_factor_frequency"
ARMS = ("full_factor_cold_off", "full_factor_cold_on")
PORTS = dict(zip(ARMS, (33020, 33030)))
MODES = dict(zip(ARMS, ("off", "on")))
LAUNCHER = HERE / "launch_cold_tail_factor.py"
DEFAULT_SOURCE = str(previous.ENGINE_NEW)
EXCEPTIONS = (str(HERE / "factor_reclaim_value.py"), DEFAULT_SOURCE)
REQUIRED = tuple(str(HERE / name) for name in (
    "cold_tail_value.py", "launch_cold_tail_factor.py", "run_cold_tail_serving.py",
    "analyze_cold_tail_serving.py", "test_cold_tail_serving.py"))
LANE_TIMEOUT_SECONDS = previous.LANE_TIMEOUT_SECONDS
LIMITS = [
    "SPC272, tree_r2 and previous frequency are historical single trials; cold off then on are one fresh serial trial each. No grid, retry, stability or precision certification.",
    *previous.LIMITS[1:3],
    "Both planner workers and reclaimers explicitly use frequency demand. Only the cold-tail term is toggled, at strength1; demand prior knobs remain frozen at 4/16/4.",
    *previous.LIMITS[4:7],
    "All previous pair source hashes and snapshots are preserved. Only factor_reclaim_value.py and the exactly proven two-line posterior-to-frequency default switch may differ among existing files.",
    "Cold-off's first selected interval is the anchor. Stable prefix_identity matches its endpoint across lanes; node/group IDs may differ. Unseen retirement in a bounded trace does not establish retained coverage, especially after splits.",
]


def baseline_contract():
    prior, jobs, offsets = previous.baseline_contract()
    old = previous.contract(HISTORICAL, prior, jobs, offsets, live=False)
    check(old["name"] == HISTORICAL.name and old["arrival_seed"] == 25402,
          "Expected frozen demand_posterior_r1/seed25402")
    return old, jobs, offsets


def default_switch_proof(old, sources, payload=None):
    before_hash, after_hash = old["source_hashes"][DEFAULT_SOURCE], sources[DEFAULT_SOURCE]
    snapshot = HISTORICAL / previous.snapshot_manifest(old["source_hashes"])[DEFAULT_SOURCE]["snapshot"]
    before = snapshot.read_bytes()
    check(hashlib.sha256(before).hexdigest() == before_hash, "Historical default source snapshot changed")
    if before_hash == after_hash:
        return None
    replacements = ((b'    mode: str = "posterior"\n', b'    mode: str = "frequency"\n'),
                    (b'mode=os.environ.get("DEFERIX_DEMAND_MODE", "posterior"),',
                     b'mode=os.environ.get("DEFERIX_DEMAND_MODE", "frequency"),'))
    expected = before
    for left, right in replacements:
        check(expected.count(left) == 1, "Default switch requires exactly two proven original lines")
        expected = expected.replace(left, right, 1)
    check(hashlib.sha256(expected).hexdigest() == after_hash and
          (payload is None or payload == expected), "Default source changed beyond approved two-line switch")
    return dict(path=DEFAULT_SOURCE, historical_sha256=before_hash, current_sha256=after_hash,
                historical_snapshot=str(snapshot), changed_lines=2,
                scope="default-only; both launch demand modes explicitly frequency")


def source_changes(old, sources):
    changes = {p: dict(historical=h, current=sources[p]) for p, h in old["source_hashes"].items()
               if h != sources[p]}
    check(set(changes) <= set(EXCEPTIONS), "Previous pair source guard blockers outside approved scope: " +
          str(sorted(set(changes) - set(EXCEPTIONS))))
    return changes, default_switch_proof(old, sources)


def source_manifest(old):
    paths = set(old["source_hashes"]) | set(REQUIRED)
    missing = sorted(p for p in paths if not Path(p).is_file())
    check(not missing, "Required source guard blockers (finish helpers before freeze): " + str(missing))
    sources = {p: sha(Path(p)) for p in sorted(paths)}
    changes, proof = source_changes(old, sources)
    default_switch_proof(old, sources, Path(DEFAULT_SOURCE).read_bytes())
    return sources, changes, proof


def engine_guard(old, engine):
    check(engine["engine_head"] == old["engine_head"], "Engine HEAD differs from previous pair")
    check(hashlib.sha256(engine["engine_tracked_diff"].encode()).hexdigest() ==
          engine["engine_tracked_diff_sha256"], "Engine diff/hash disagreement")
    before = previous.diff_sections(old["engine_tracked_diff"])
    after = previous.diff_sections(engine["engine_tracked_diff"])
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    # The default module was untracked in the previous run and is guarded by its snapshot.
    check(not changed, "Engine tracked diff changed outside frozen previous pair: " + str(changed))
    return changed


def methods(old):
    return {a: dict(old["methods"][PREVIOUS_ARM], cold_tail_mode=MODES[a], cold_tail_strength=1.0)
            for a in ARMS}


def expected_template(old, sources, arm):
    receipt = deepcopy(old["launch_templates"][PREVIOUS_ARM])
    receipt["argv"][1] = str(LAUNCHER)
    receipt["argv"][receipt["argv"].index("--port") + 1] = str(PORTS[arm])
    receipt["environment"].update(DEFERIX_DEMAND_MODE="frequency",
        DEFERIX_COLD_TAIL_MODE=MODES[arm], DEFERIX_COLD_TAIL_STRENGTH="1", LIFECYCLE_REQUESTS="132")
    receipt["experiment_sources"] = sources
    return receipt


snapshot_manifest = previous.snapshot_manifest
launch_identity = previous.launch_identity
save_new = previous.save_new


def source_integrity(base, config, live=False):
    proof = previous.source_integrity(base, config, live)
    dependency = str(Path(previous.__file__).resolve())
    check(sha(Path(dependency)) == config["source_hashes"][dependency], "Inherited analyzer changed: " + dependency)
    analyzer = str(Path(__file__).resolve())
    return dict(proof, captured_sha=config["source_hashes"][analyzer], current_sha=sha(Path(analyzer)),
                inherited_analyzer_sha256=sha(Path(dependency)))


def candidate_contract():
    return dict(reclaim_strategy="tree_intervals", lane="state_plain", demand_mode="frequency",
                cold_tail_strength=1.0, max_selected_reclaim_rows=256,
                change="cold-tail off/on only", anchor_source="cold-off first selected interval",
                retirement_evidence="stable prefix_identity and endpoint in bounded selected trace")


def contract(base, old, jobs, offsets, live=False):
    config = read(base / "configuration.json")
    check(all(config[k] == old[k] for k in tree.MATCHED_KEYS), "Model/workload/calibration/budget/HEAD changed")
    check(config["name"] == base.name and config["ports"] == PORTS, "Tag/ports differ")
    check((base / "arrival_contract.json").read_bytes() == (HISTORICAL / "arrival_contract.json").read_bytes(),
          "Frozen arrival bytes differ")
    check(config["historical_reference"] == str(HISTORICAL) and
          config["historical_contract_sha256"] == sha(HISTORICAL / "configuration.json") and
          config["historical_arrival_sha256"] == sha(HISTORICAL / "arrival_contract.json"), "Previous pair contract changed")
    check(config["selected_arms"] == config["serial_order"] == list(ARMS), "Only fixed serial off/on pair supported")
    check(config["methods"] == methods(old), "Policy changed beyond cold-tail mode")
    check(config["lane_timeout_seconds"] == LANE_TIMEOUT_SECONDS and
          config["source_exceptions"] == list(EXCEPTIONS) and config["required_sources"] == list(REQUIRED),
          "Execution bound/source exception scope changed")
    check(config["candidate_contract"] == candidate_contract(), "Candidate contract changed")
    sources = config["source_hashes"]
    check(set(sources) == set(old["source_hashes"]) | set(REQUIRED), "Incomplete/out-of-scope source manifest")
    changes, proof = source_changes(old, sources)
    check(config["historical_sources_changed"] == changes and config["default_switch_proof"] == proof,
          "Source change/default proof inventory differs")
    check(config["engine_files_changed"] == engine_guard(old, config), "Engine change inventory differs")
    check(config["launch_templates"] == {a: expected_template(old, sources, a) for a in ARMS}, "Frozen launch differs")
    check(len(jobs) == len(offsets) == 132, "Request count differs")
    source_integrity(base, config, live)
    if live:
        check(tree.engine_record() == {k: config[k] for k in tree.engine_record_keys()}, "Engine changed after preparation")
    return config


def cold_audit(factor, mode, stopped=False):
    demand = previous.demand_audit(factor, "frequency", stopped)
    value, trace = factor["cold_tail_values"], factor["cold_tail_reclaims"]
    check(type(value["enabled"]) is bool and value["enabled"] == (mode == "on"), "Cold-tail enabled differs")
    check(numeric(value["strength"], "cold.strength") == 1, "Cold-tail strength differs")
    check(isinstance(value["stats"], dict), "Missing cold-tail stats")
    tree.cost.finite_nonnegative(value["stats"], "cold.stats")
    events, dropped = trace["rows"], numeric(trace["dropped"], "cold.dropped", True)
    check(isinstance(events, list) and len(events) <= 256, "Cold selected trace exceeds 256 rows")
    check(not dropped or len(events) == 256, "Cold rows dropped before trace bound")
    check(len(events) + dropped <= factor["reclaim_calls"] and
          len(events) + dropped <= factor["tree_intervals"]["retired_intervals"], "Cold trace exceeds reclaim counters")
    check(len(events) == len(demand["demand_reclaims"]) and dropped == demand["dropped"],
          "Cold/inherited selected trace counts differ")
    for event, inherited in zip(events, demand["demand_reclaims"]):
        check(isinstance(event["prefix_identity"], str) and event["prefix_identity"], "Missing stable selected prefix identity")
        check(isinstance(event["witnesses"], list) and all(isinstance(w, dict) for w in event["witnesses"]),
              "Missing cold witness list")
        tree.cost.finite_nonnegative(event["witnesses"], "cold.witnesses")
        for key in ("group", "start", "stop", "required_pages", "freed_pages", "loss_ms"):
            check(event[key] == inherited[key], "Cold/inherited selected trace differs: " + key)
        for key in ("empirical_ms", "cold_ms", "loss_ms"):
            if event[key] is not None:
                numeric(event[key], "cold." + key)
        if all(event[k] is not None for k in ("empirical_ms", "cold_ms", "loss_ms")):
            check(abs(event["loss_ms"] - event["empirical_ms"] - event["cold_ms"]) <=
                  1e-7 * max(1, event["loss_ms"]), "Cold loss decomposition differs")
        if mode == "off":
            check(event["cold_ms"] in (None, 0), "Cold-off has nonzero cold loss")
    return dict(demand, cold_tail_mode=mode, cold_tail_values=value, cold_tail_reclaims=trace)


def anchor_comparison(off, on, previous_frequency):
    left = off["mode_provenance"]["rank0_stop"]["cold_tail_reclaims"]
    right = on["mode_provenance"]["rank0_stop"]["cold_tail_reclaims"]
    anchor = left["rows"][0] if left["rows"] else None
    first_on = right["rows"][0] if right["rows"] else None
    prior_trace = (previous_frequency.get("mode_provenance") or {}).get("rank0_stop", {}).get("demand_reclaims", [])
    historical_anchor = prior_trace[0] if prior_trace else None
    result = dict(anchor_source="current/full_factor_cold_off first selected interval", anchor=anchor,
                  first_on=first_on, first_choice_changed=None,
                  historical_frequency_first_selected=historical_anchor,
                  historical_frequency_first_is_33_to_5981=(historical_anchor["start"] == 33 and
                      historical_anchor["stop"] == 5981) if historical_anchor else None,
                  target_endpoint_retirement={},
                  limitation="Retirement seen/not seen in selected trace only; absent exact stop inventory after splits does not prove retained full coverage.")
    if anchor is None:
        result["status"] = "no_baseline_selection"
        return result
    result["status"] = "observed"
    identity = lambda r: (r["prefix_identity"], r["start"], r["stop"])
    result["first_choice_changed"] = identity(first_on) != identity(anchor) if first_on else None
    for arm, trace in zip(ARMS, (left, right)):
        matched = [r for r in trace["rows"] if r["prefix_identity"] == anchor["prefix_identity"] and r["stop"] == anchor["stop"]]
        result["target_endpoint_retirement"][arm] = dict(
            status="seen" if matched else "not_seen", first_matching_row=matched[0] if matched else None,
            trace_dropped=trace["dropped"], trace_complete=trace["dropped"] == 0,
            evidence="matching stable prefix_identity and stop endpoint; interval start may change after splits")
    return result


def analyze_current(base, config, arm, jobs, offsets):
    run, rows = tree.previous.analyze(base, arm, config["methods"][arm], jobs, offsets)
    run.update(measurement="current_single_trial", comparison_key="current/" + arm,
               demand_mode="frequency", cold_tail_mode=MODES[arm], mode_provenance=None)
    tree.audit_server_log(run)
    if rows is None:
        return run, None
    try:
        check(launch_identity(run["launch"]) == launch_identity(config["launch_templates"][arm]),
              "Actual mode/port/environment/source launch differs")
        check(run["launch"]["environment"]["LIFECYCLE_OUTPUT"] == run["path"], "Live artifact path differs")
        check(not run["server_errors"], "Server errors in completed lane")
        check(read(Path(run["path"]) / "status.json") == dict(status="completed", requests=132), "Incomplete lane")
        path = previous.warmup_audit(Path(run["path"]).parent, config)
        run["evidence_sha256"][str(path)] = sha(path)
        run["mode_provenance"], run["borrowed_refs"] = {}, {}
        traces = []
        for edge, snapshots in run["memory"].items():
            check(len(snapshots) == 4, "Incomplete TP memory evidence")
            for snap in snapshots:
                factor = tree.storage_audit(snap)
                audit = cold_audit(factor, MODES[arm], stopped=edge == "stop")
                key = f"rank{snap['rank']}_{edge}"
                run["mode_provenance"][key] = audit
                run["borrowed_refs"][key] = snap["shared_storage"]["ownership"]["reader_refs"]
                if edge == "stop":
                    traces.append(audit["cold_tail_reclaims"])
        check(all(t == traces[0] for t in traces), "TP selected cold reclaim traces disagree")
        run["selected_trace_basis"] = traces[0]["rows"][:4]
        run["cpu_management"] = previous.management(run)
        run["cpu_management"]["cold_tail_by_rank"] = {str(rank):
            run["mode_provenance"][f"rank{rank}_stop"]["cold_tail_values"]["stats"] for rank in range(4)}
        check(len(run["cpu_management"]["returned_solver_by_rank"]) == 4, "Missing four-rank solver receipts")
        for entry in run["cpu_management"]["host_elapsed_ms_by_rank"].values():
            for key in ("reclaim_ms", "prepare_ms", "candidate_maintenance_ms", "demand_refresh_ms", "demand_snapshot_ms"):
                numeric(entry[key], "host." + key)
        check(run["cpu_management"]["tp0_logged_solver"]["results"] > 0 and
              all(s["returned_decisions"] > 0 for s in run["cpu_management"]["returned_solver_by_rank"].values()),
              "Missing measured async solver timing evidence")
        run["accepted_plans_by_rank"] = {}
        for rank in range(4):
            receipt = read(Path(run["path"]) / f"factor_aware_rank{rank}.json")
            entries = receipt["accepted"]
            check(all(type(r["accepted"]) is bool for r in entries), "Missing solver acceptance provenance")
            run["accepted_plans_by_rank"][str(rank)] = sum(r["accepted"] for r in entries)
        run["restore_tokens"] = run["factor_routes"]["all"]["restore_token_total"]
    except ERRORS as error:
        return previous.invalidate(run, error)
    return run, rows


def analyze_history(old, jobs, offsets):
    prior, _, _ = previous.baseline_contract()
    pairs = previous.analyze_history(prior, jobs, offsets)
    frequency, rows = previous.analyze_current(HISTORICAL, old, PREVIOUS_ARM, jobs, offsets)
    frequency.update(measurement="historical_single_trial", comparison_key="historical/full_factor_frequency")
    pairs.append((frequency, rows))
    return pairs


def historical_evidence(pairs):
    return {str(Path(run["path"]).parents[2] / p) if not Path(p).is_absolute() else p: h
            for run, _ in pairs for p, h in run["evidence_sha256"].items()}


def summarize(base, live=False):
    old, jobs, offsets = baseline_contract()
    config = contract(base, old, jobs, offsets, live)
    pairs = analyze_history(old, jobs, offsets)
    check(historical_evidence(pairs) == config["historical_evidence_sha256"], "Historical raw evidence changed after preparation")
    pairs += [analyze_current(base, config, arm, jobs, offsets) for arm in ARMS]
    summary = dict(status="incomplete_measurement", configuration=config, runs=[r for r, _ in pairs],
        comparisons={}, output_token_mismatches={}, off_comparisons={}, issues=[], limits=LIMITS,
        improvement_vs_spc=None, improvement_vs_previous=None, improvement_vs_cold_off=None,
        source_manifest=snapshot_manifest(config["source_hashes"]), analysis_provenance=source_integrity(base, config, live))
    off, on = pairs[-2:]
    if off[1] is not None and on[1] is not None:
        try:
            left, right = off[0]["timing"], on[0]["timing"]
            check(left["last_finish_s"] < right["first_send_s"] and
                  left["lifecycle_stop_ns"] < right["lifecycle_start_ns"], "Cold off/on overlap or wrong serial order")
            for control, rows in pairs[:-1]:
                key = control["comparison_key"]
                change, mismatch = previous.paired_comparison(control, on[0], rows, on[1])
                summary["comparisons"][key], summary["output_token_mismatches"][key] = change, mismatch
            summary["off_comparisons"] = {r["comparison_key"]:
                previous.paired_comparison(r, off[0], rows, off[1])[0] for r, rows in pairs[:-2]}
            summary["anchor_comparison"] = anchor_comparison(off[0], on[0], pairs[2][0])
            summary.update(status="complete" if all(rows is not None for _, rows in pairs) else "current_pair_complete_missing_history",
                improvement_vs_spc=summary["comparisons"].get("historical/spc_state_only"),
                improvement_vs_previous=summary["comparisons"].get("historical/full_factor_frequency"),
                improvement_vs_cold_off=summary["comparisons"].get("current/full_factor_cold_off"))
        except ERRORS as error:
            summary["status"] = "invalid_comparison"
            summary["issues"].append(str(error))
            summary["comparisons"], summary["output_token_mismatches"], summary["off_comparisons"] = {}, {}, {}
    elif live and all(run["status"] == "missing" for run, _ in pairs[-2:]) and not (base / "run_started.json").exists():
        check(all(rows is not None for _, rows in pairs[:-2]), "Historical evidence invalid")
        summary["status"] = "structure_passed_pair_unmeasured"
    return summary


def render(summary):
    lines = ["# Cold-tail paired serving", "",
        "Qwen3.5-35B-A3B; TP4; GPUs4-7; ToolMind132/random four families; rate8; seed25402; "
        "SPC272 / State16+Factor32768; KV524288; chunk8192; nine warmups then flush; frequency demand; cold strength1.", "",
        "Status: " + summary["status"], "",
        "| Measurement | Arm | Status | Mean TTFT ms | P50 ms | P99 ms | <=500ms goodput req/s | Active prefill tokens | Restore tokens |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in summary["runs"]:
        m = run["metrics"]
        values = (f"{m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p50']:.3f} | {m['ttft_ms']['p99']:.3f} | "
                  f"{m['slo_goodput_rps']:.6f} | {m['active_token_total']} | {run.get('restore_tokens')}" if m else
                  "unavailable | unavailable | unavailable | unavailable | unavailable | unavailable")
        lines.append(f"| {run['measurement']} | {run['arm']} | {run['status']} | {values} |")
    lines += ["", "Cold-on improvements by control: " + json.dumps(summary["comparisons"]),
        "Cold-off improvements by historical control: " + json.dumps(summary.get("off_comparisons")),
        "Baseline first-choice/endpoint evidence: " + json.dumps(summary.get("anchor_comparison")),
        "Output token differences (no precision certification): " + json.dumps(summary["output_token_mismatches"]), ""]
    for run in summary["runs"]:
        lines += [run["comparison_key"] + ": " + run["path"], "",
            "Demand mode: " + run["demand_mode"] + "; cold mode: " + str(run.get("cold_tail_mode", "historical_unrecorded")),
            "CPU management and solver: " + json.dumps(run.get("cpu_management")),
            "Accepted plans: " + json.dumps(run.get("accepted_plans_by_rank")),
            "Borrowed refs: " + json.dumps(run.get("borrowed_refs")),
            "First selected trace basis: " + json.dumps(run.get("selected_trace_basis")),
            "Issues: " + json.dumps(run["issues"]), ""]
    lines += ["Source snapshots, raw evidence hashes, full bounded per-rank traces and provenance are in comparison.json.",
              "", *["- " + s for s in LIMITS], "", "Issues: " + json.dumps(summary["issues"])]
    return "\n".join(lines) + "\n"


def write_comparison(base, summary, output=None):
    output = output or base / "analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    save_new(output / "comparison.json", summary)
    save_new(output / "source_manifest.json", dict(captured=summary.get("source_manifest"),
        analyzer=dict(path=str(Path(__file__).resolve()), sha256=sha(Path(__file__))),
        analysis_provenance=summary.get("analysis_provenance")))
    with (output / "comparison.md").open("x") as stream:
        stream.write(render(summary))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--check-structure", action="store_true", help="CPU read-only check including live sources")
    parser.add_argument("--stdout", action="store_true", help="JSON to stdout; no writes")
    parser.add_argument("--output", type=Path, help="Fresh analysis directory; refuse overwrite")
    args = parser.parse_args()
    if args.check_imports:
        check(not any(n == "torch" or n.startswith("sglang") for n in sys.modules), "GPU/server import")
        print("CPU-only imports passed")
        return 0
    try:
        summary = summarize(args.base.resolve(), args.check_structure)
    except ERRORS as error:
        summary = dict(status="invalid_contract", runs=[], comparisons={}, output_token_mismatches={},
                       issues=[f"{type(error).__name__}: {error}"], limits=LIMITS)
    if args.stdout:
        print(json.dumps(summary, indent=2, allow_nan=False))
    elif args.check_structure:
        print(json.dumps(dict(status=summary["status"], issues=summary["issues"],
            runs=[dict(arm=r["arm"], status=r["status"], issues=r["issues"]) for r in summary["runs"]])))
    else:
        check(args.base.resolve().is_dir(), "Prepared result directory does not exist")
        print(f"{summary['status']}: {write_comparison(args.base.resolve(), summary, args.output)}")
    return 0 if summary["status"] in ("complete", "structure_passed_pair_unmeasured") else 1


if __name__ == "__main__":
    sys.exit(main())
