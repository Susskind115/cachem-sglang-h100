"""Frozen CPU analysis: historical SPC/sequential and one whole/tail serial pair."""

import argparse
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import analyze_sequential_reclaim_serving as seq

cold, tree, previous = seq.cold, seq.tree, seq.previous
HERE, ROOT = seq.HERE, seq.ROOT
check, read, sha, numeric = seq.check, seq.read, seq.sha, seq.numeric
ERRORS, save_new, snapshot_manifest = seq.ERRORS, seq.save_new, seq.snapshot_manifest
HISTORICAL, BASE = seq.BASE, seq.BASE.with_name("tail_reclaim_r1")
ARMS = ("full_factor_whole", "full_factor_tail")
ENABLED = dict(zip(ARMS, (False, True)))
MODES = dict.fromkeys(ARMS, "sequential")
PORTS = dict(zip(ARMS, (33060, 33070)))
LAUNCHER = HERE / "launch_tail_reclaim_serving.py"
ENGINE_FILES = tuple(str(tree.ENGINE / "python/sglang/srt/mem_cache" / name) for name in (
    "unified_cache/unified_tree_core.py", "unified_radix_cache.py",
    "unified_cache/components/mamba_component.py"))
EXCEPTIONS = tuple(str(HERE / name) for name in (
    "tree_factor_cache.py", "test_sequential_tree_reclaim.py"))
REQUIRED = tuple(str(HERE / name) for name in (
    "launch_tail_reclaim_serving.py", "run_tail_reclaim_serving.py",
    "analyze_tail_reclaim_serving.py", "test_tail_reclaim_serving.py",
    "test_tail_value_integration.py")) + ENGINE_FILES
LIMITS = [
    "Historical SPC and previous sequential, then fresh whole and tail: one trial each; no precision/stability certification.",
    "Only tail false/true differs; sequential, frequency, cold-on strength1 and all workload/budget/warmup controls stay frozen.",
    "Cold trace start/stop are original spans, not evidence of whole retirement. Use absolute keep_tokens and actual freed_pages in tail_reclaim_trace.",
    "First shortage uses adjacency inference, not allocation IDs. Truncation before resolution, zero-yield or ambiguous chains leave episode totals unavailable.",
    "Tail report stats retain producer names. Missing fields invalidate the lane; no synthetic zero counters.",
]


def frozen_sources(base, config):
    manifest = snapshot_manifest(config["source_hashes"])
    check(read(base / "source_manifest.json") == manifest, "Frozen source manifest differs")
    for path, entry in manifest.items():
        check(sha(base / entry["snapshot"]) == entry["sha256"], "Source snapshot changed: " + path)
    return manifest


def baseline_contract():
    prior, jobs, offsets = seq.baseline_contract()
    old = read(HISTORICAL / "configuration.json")
    frozen_sources(HISTORICAL, old)
    check(all(old[k] == prior[k] for k in tree.MATCHED_KEYS), "Historical measurement controls changed")
    check(old["name"] == HISTORICAL.name and old["ports"] == seq.PORTS and
          old["selected_arms"] == old["serial_order"] == list(seq.ARMS), "Historical sequential pair changed")
    check(old["methods"] == seq.methods(prior), "Historical methods changed")
    check(old["source_exceptions"] == list(seq.EXCEPTIONS) and old["required_sources"] == list(seq.REQUIRED),
          "Historical source scope changed")
    check(set(old["source_hashes"]) == set(prior["source_hashes"]) | set(seq.REQUIRED), "Historical source inventory changed")
    check(old["historical_sources_changed"] == seq.source_changes(prior, old["source_hashes"]), "Historical source changes differ")
    cold.engine_guard(prior, old)
    check(old["launch_templates"] == {a: seq.expected_template(prior, old["source_hashes"], a) for a in seq.ARMS},
          "Historical launch changed")
    check(old["historical_reference"] == str(seq.HISTORICAL) and
          old["historical_contract_sha256"] == sha(seq.HISTORICAL / "configuration.json"), "Historical reference changed")
    check(old["lane_timeout_seconds"] == cold.LANE_TIMEOUT_SECONDS and
          old["selection_report_field"] == "reclaim_selection", "Historical interface changed")
    check((HISTORICAL / "arrival_contract.json").read_bytes() == (seq.HISTORICAL / "arrival_contract.json").read_bytes(),
          "Historical arrivals changed")
    check(old["historical_evidence_sha256"] == seq.historical_evidence(prior, seq.analyze_history(prior, jobs, offsets)),
          "Historical evidence hashes differ")
    receipt_path = HISTORICAL / "rate8/full_factor_sequential_r1/sequential_reclaim_validation.json"
    receipt = read(receipt_path)
    check(receipt["status"] == "passed" and receipt["requests"] == 132 and receipt["reclaim_selection"] == "sequential",
          "Historical sequential validation receipt differs")
    for p, digest in receipt["evidence_sha256"].items():
        path = Path(p) if Path(p).is_absolute() else HISTORICAL / p
        check(sha(path) == digest, "Historical raw/config hash changed: " + str(path))
    # No old live-test hash or old env interface: the archived bytes above are authoritative.
    return old, jobs, offsets


def source_changes(old, sources):
    changes = {p: dict(historical=h, current=sources[p]) for p, h in old["source_hashes"].items() if sources[p] != h}
    check(set(changes) <= set(EXCEPTIONS + ENGINE_FILES), "Sources changed outside approved scope: " +
          str(sorted(set(changes) - set(EXCEPTIONS + ENGINE_FILES))))
    return changes


def engine_guard(old, engine):
    check(engine["engine_head"] == old["engine_head"], "Engine HEAD differs")
    check(hashlib.sha256(engine["engine_tracked_diff"].encode()).hexdigest() == engine["engine_tracked_diff_sha256"],
          "Engine diff/hash disagreement")
    before, after = (previous.diff_sections(c["engine_tracked_diff"]) for c in (old, engine))
    allowed = {str(Path(p).relative_to(tree.ENGINE)) for p in ENGINE_FILES}
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    check(changed <= allowed, "Engine diff changed outside approved files: " + str(sorted(changed - allowed)))
    for p in changed:
        # Preserve every previous dirty addition/deletion, including inside approved files.
        def edits(section):
            return Counter(line for line in (section or "").splitlines()
                           if line[:1] in ("+", "-") and not line.startswith(("+++", "---")))
        check(not (edits(before.get(p)) - edits(after.get(p))), "Existing engine dirty edits removed: " + p)
    return sorted(changed)


def runtime_interface():
    module = ast.parse((HERE / "tree_factor_cache.py").read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TreeFullFactorCache")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = dict(zip([a.arg for a in init.args.kwonlyargs], init.args.kw_defaults))
    defaults.update(zip([a.arg for a in init.args.args][-len(init.args.defaults):], init.args.defaults))
    check("tail_reclaim" in defaults, "Waiting for TreeFullFactorCache tail_reclaim constructor")
    check(isinstance(defaults.get("reclaim_selection"), ast.Constant) and
          defaults["reclaim_selection"].value == "sequential", "Tree default must be sequential")
    strings = {n.value for n in ast.walk(module) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    check("DEFERIX_FACTOR_RECLAIM_SELECTION" not in strings, "Obsolete runtime selection env remains")
    fields = strings | {n.arg for n in ast.walk(module) if isinstance(n, ast.keyword)}
    check({"tail_reclaim_enabled", "tail_reclaim_stats", "tail_reclaim_reason", "tail_reclaim_last_trim"} <= fields,
          "Waiting for agreed tail report fields")


def methods(old):
    return {a: dict(old["methods"][seq.ARMS[1]], tail_reclaim_enabled=ENABLED[a]) for a in ARMS}


def expected_template(old, sources, arm):
    receipt = deepcopy(old["launch_templates"][seq.ARMS[1]])
    receipt["argv"][1] = str(LAUNCHER)
    receipt["argv"][receipt["argv"].index("--port") + 1] = str(PORTS[arm])
    receipt["argv"] += ["--factor-tail-reclaim", "on" if ENABLED[arm] else "off"]
    receipt["environment"].pop("DEFERIX_FACTOR_RECLAIM_SELECTION")
    receipt["experiment_sources"] = sources
    return receipt


def analyze_history(old, jobs, offsets):
    spc, rows = tree.analyze_historical(cold.SPC, read(cold.SPC / "configuration.json"), "spc_state_only", jobs, offsets)
    spc.update(measurement="historical_single_trial", comparison_key="historical/spc_state_only")
    sequential, seq_rows = seq.analyze_current(HISTORICAL, old, seq.ARMS[1], jobs, offsets)
    sequential.update(measurement="previous_round_fresh_single_trial", comparison_key="historical/sequential")
    return [(spc, rows), (sequential, seq_rows)]


def historical_evidence(old, pairs):
    result = dict(old["historical_evidence_sha256"])
    for run, rows in pairs:
        check(rows is not None, "Historical raw lane invalid: " + str(run["issues"]))
        for p, digest in run["evidence_sha256"].items():
            path = Path(p) if Path(p).is_absolute() else Path(run["path"]).parents[2] / p
            result[str(path)] = digest
    for name in ("configuration.json", "arrival_contract.json", "source_manifest.json"):
        result[str(HISTORICAL / name)] = sha(HISTORICAL / name)
    receipt = HISTORICAL / "rate8/full_factor_sequential_r1/sequential_reclaim_validation.json"
    result[str(receipt)] = sha(receipt)
    for p, digest in result.items():
        check(sha(Path(p)) == digest, "Historical evidence changed: " + p)
    return result


def source_integrity(base, config, live=False):
    manifest = frozen_sources(base, config)
    for p, entry in manifest.items():
        if live or p not in EXCEPTIONS + ENGINE_FILES:
            check(sha(Path(p)) == entry["sha256"], "Source changed after preparation: " + p)
    return dict(immutable_snapshots_checked=len(manifest), live_sources_checked=live)


def contract(base, old, jobs, offsets, live=False):
    config = read(base / "configuration.json")
    check(all(config[k] == old[k] for k in tree.MATCHED_KEYS), "Measurement controls changed")
    check(config["name"] == base.name and config["ports"] == PORTS, "Tag/ports differ")
    check(config["selected_arms"] == config["serial_order"] == list(ARMS), "Fixed serial pair differs")
    check(config["methods"] == methods(old), "Policy changed beyond tail toggle")
    check(config["required_sources"] == list(REQUIRED) and config["source_exceptions"] == list(EXCEPTIONS) and
          config["engine_exceptions"] == list(ENGINE_FILES), "Source guard scope changed")
    sources = config["source_hashes"]
    check(set(sources) == set(old["source_hashes"]) | set(REQUIRED), "Incomplete/out-of-scope sources")
    check(config["historical_sources_changed"] == source_changes(old, sources), "Source change inventory differs")
    engine_guard(old, config)
    check(config["launch_templates"] == {a: expected_template(old, sources, a) for a in ARMS}, "Launch differs")
    check(config["lane_timeout_seconds"] == cold.LANE_TIMEOUT_SECONDS, "Lane timeout differs")
    check(config["historical_reference"] == str(HISTORICAL) and
          config["historical_contract_sha256"] == sha(HISTORICAL / "configuration.json"), "Historical contract differs")
    check((base / "arrival_contract.json").read_bytes() == (HISTORICAL / "arrival_contract.json").read_bytes(), "Arrivals differ")
    check(len(jobs) == len(offsets) == 132, "Request count differs")
    check(config["historical_evidence_sha256"] == historical_evidence(old, analyze_history(old, jobs, offsets)),
          "Historical evidence inventory differs")
    source_integrity(base, config, live)
    if live:
        check(tree.engine_record() == {k: config[k] for k in tree.engine_record_keys()}, "Engine changed after preparation")
        runtime_interface()
    return config


def tail_audit(factor, enabled, stopped=False):
    check(factor["reclaim_selection"] == "sequential", "Actual selection differs")
    check(type(factor["tail_reclaim_enabled"]) is bool and factor["tail_reclaim_enabled"] == enabled, "Actual tail switch differs")
    reason, last_trim = factor["tail_reclaim_reason"], factor["tail_reclaim_last_trim"]
    check(reason is None or isinstance(reason, str), "Tail reason interface differs")
    check(last_trim is None or isinstance(last_trim, dict), "Last trim interface differs")
    check(isinstance(factor["tail_reclaim_stats"], dict), "Missing tail stats")
    for key, value in factor["tail_reclaim_stats"].items():
        numeric(value, "tail." + key)
    tree.cost.finite_nonnegative(factor["candidate_table"], "candidate_table")
    check(factor["candidate_table"]["satisfying_selections"] == 0, "Sequential entered satisfying branch")
    # Old cold/demand audits assume every reclaim retires an interval; trims break that invariant.
    posterior = factor["reclaim_value"]["demand_posterior"]
    check(factor["reclaim_value"]["demand_mode"] == "frequency", "Reclaimer demand mode differs")
    check(posterior["config"] == dict(mode="frequency", strength=4.0, position_bins=16, length_bins=4), "Demand config differs")
    value = factor["cold_tail_values"]
    check(value["enabled"] is True and numeric(value["strength"], "cold.strength") == 1, "Cold policy differs")
    tree.cost.finite_nonnegative(value["stats"], "cold.stats")
    for report in posterior["groups"].values():
        check(report["mode"] == "frequency" and report["prior_strength"] == 4 and
              report["position_bins"] == 16 and report["length_bins"] == 4, "Reclaimer group demand differs")
        tree.cost.finite_nonnegative(report, "demand.group")
    if stopped:
        worker = factor["demand_worker_report"]
        check(worker["groups"] and type(worker["accepted"]) is bool, "Missing worker report")
        numeric(worker["revision"], "worker.revision", True)
        for report in worker["groups"].values():
            check(report["mode"] == "frequency" and report["prior_strength"] == 4 and
                  report["position_bins"] == 16 and report["length_bins"] == 4, "Worker demand differs")
            tree.cost.finite_nonnegative(report, "worker.group")
    trace, cold_trace = factor["tail_reclaim_trace"], factor["cold_tail_reclaims"]
    rows, dropped = trace["rows"], numeric(trace["dropped"], "tail.dropped", True)
    check(len(rows) <= 256 and (not dropped or len(rows) == 256), "Tail trace bound differs")
    check(len(rows) == len(cold_trace["rows"]) == len(factor["demand_reclaims"]) and
          dropped == cold_trace["dropped"] == factor["demand_reclaims_dropped"] and
          len(rows) + dropped <= factor["reclaim_calls"], "Selected trace counts differ")
    for row, old_row, demand in zip(rows, cold_trace["rows"], factor["demand_reclaims"]):
        for key in ("required_pages", "freed_pages", "loss_ms", "expected_pages", "group"):
            check(row[key] == old_row[key] == demand[key], "Reclaim traces disagree: " + key)
        check(row["before_start"] == old_row["start"] and row["before_stop"] == old_row["stop"], "Original span differs")
        check(row["prefix_identity"] == old_row["prefix_identity"] and demand["mode"] == "frequency", "Trace identity/mode differs")
        start, stop, keep = (numeric(row[k], k, True) for k in ("before_start", "before_stop", "keep_tokens"))
        check(start < stop and (keep == 0 or enabled and start < keep < stop), "Invalid absolute trim endpoint")
        check(row["action"] == ("trim" if keep else "whole"), "Action/keep disagree")
        check(numeric(row["required_pages"], "required_pages", True) > 0, "Invalid pressure")
        numeric(row["freed_pages"], "freed_pages", True)
        for key in ("loss_ms", "expected_pages"):
            if row[key] is not None:
                numeric(row[key], "tail." + key, key == "expected_pages")
        for key in ("empirical_ms", "cold_ms", "loss_ms"):
            if old_row[key] is not None:
                numeric(old_row[key], "cold." + key)
        if all(old_row[k] is not None for k in ("empirical_ms", "cold_ms", "loss_ms")):
            check(abs(old_row["loss_ms"] - old_row["empirical_ms"] - old_row["cold_ms"]) <=
                  1e-7 * max(1, old_row["loss_ms"]), "Cold loss decomposition differs")
        check(row["trim_start"] == (keep or start) and row["trim_stop"] == stop, "Trim span differs")
        if keep:
            receipt = row["trim_receipt"]
            check(isinstance(receipt, dict), "Selected trim missing producer receipt")
            check(receipt["start"] == start and receipt["stop"] == stop and receipt["keep_tokens"] == keep and
                  receipt["trim_start"] == keep and receipt["trim_stop"] == stop and
                  all(receipt[k] == row[k] for k in ("freed_pages", "expected_pages", "loss_ms")),
                  "Selected trim receipt/trace disagree")
            check(row["freed_pages"] == row["expected_pages"] and keep % 16 == 0 and
                  row["freed_pages"] >= row["required_pages"], "Trim yield/alignment differs")
    if any(row["action"] == "trim" for row in rows):
        check(isinstance(last_trim, dict) and bool(last_trim), "Trim missing producer receipt")
        check({"start", "stop", "keep_tokens", "trim_start", "trim_stop", "expected_pages", "freed_pages",
               "loss_ms", "whole_expected_pages", "whole_loss_ms", "retained_group", "retained_generation"} <= last_trim.keys(),
              "Incomplete last trim receipt")
        if not dropped:
            check(last_trim == [r for r in rows if r["action"] == "trim"][-1]["trim_receipt"], "Last trim differs from final observed trim")
    return trace


def reclaim_evidence(factor):
    trace = factor["tail_reclaim_trace"]
    rows = trace["rows"]
    episode = dict(status="not_seen", rows=[], total_freed_pages=None, excess_pages=None)
    if rows:
        required = shortage = rows[0]["required_pages"]
        chain = []
        for row in rows:
            if row["required_pages"] != shortage:
                break
            chain.append(row)
            shortage -= row["freed_pages"]
            if shortage <= 0:
                break
        complete = shortage <= 0 and all(r["freed_pages"] > 0 for r in chain)
        episode.update(status="inferred_chain" if complete else "uncertain", required_pages=required,
                       rows=chain, total_freed_pages=required-shortage if complete else None,
                       excess_pages=-shortage if complete else None, boundary_identity_recorded=False)
    return dict(first_shortage=episode, trace_rows=len(rows), trace_dropped=trace["dropped"],
                trim_rows=sum(r["action"] == "trim" for r in rows), whole_rows=sum(r["action"] == "whole" for r in rows),
                tail_reclaim_enabled=factor["tail_reclaim_enabled"], tail_reclaim_stats=factor["tail_reclaim_stats"],
                tail_reclaim_reason=factor["tail_reclaim_reason"], tail_reclaim_last_trim=factor["tail_reclaim_last_trim"],
                limitation=LIMITS[2:4])


def analyze_current(base, config, arm, jobs, offsets):
    run, rows = tree.previous.analyze(base, arm, config["methods"][arm], jobs, offsets)
    run.update(measurement="fresh_single_trial", comparison_key="fresh/" + ("tail" if ENABLED[arm] else "whole"))
    tree.audit_server_log(run)
    if rows is None:
        return run, None
    try:
        check(cold.launch_identity(run["launch"]) == cold.launch_identity(config["launch_templates"][arm]), "Actual launch differs")
        check(run["launch"]["environment"]["LIFECYCLE_OUTPUT"] == run["path"], "Live artifact path differs")
        check(not run["server_errors"], "Server errors in completed lane")
        path = previous.warmup_audit(Path(run["path"]).parent, config)
        run["evidence_sha256"][str(path)] = sha(path)
        traces = []
        for edge, snapshots in run["memory"].items():
            check(len(snapshots) == 4, "Missing four-rank memory evidence")
            for snap in snapshots:
                trace = tail_audit(tree.storage_audit(snap), ENABLED[arm], stopped=edge == "stop")
                if edge == "stop":
                    traces.append(trace)
        check(len(traces) == 4 and all(t == traces[0] for t in traces), "TP tail traces disagree")
        run["cpu_management"] = previous.management(run)
        management = run["cpu_management"]
        check(len(management["returned_solver_by_rank"]) == 4 and management["tp0_logged_solver"]["results"] > 0 and
              all(s["returned_decisions"] > 0 for s in management["returned_solver_by_rank"].values()), "Missing solver receipts")
        for entry in management["host_elapsed_ms_by_rank"].values():
            for key, value in entry.items():
                numeric(value, "host." + key)
        run["reclaim_evidence"] = reclaim_evidence(run["memory"]["stop"][0]["full_factor"])
    except ERRORS as error:
        return previous.invalidate(run, error)
    return run, rows


def summarize(base, live=False):
    old, jobs, offsets = baseline_contract()
    config = contract(base, old, jobs, offsets, live)
    pairs = analyze_history(old, jobs, offsets) + [analyze_current(base, config, a, jobs, offsets) for a in ARMS]
    summary = dict(status="incomplete_measurement", configuration=config, runs=[], comparisons={},
                   output_token_mismatches={}, issues=[], limits=LIMITS)
    for run, _ in pairs:
        summary["runs"].append({k: run.get(k) for k in ("comparison_key", "arm", "measurement", "path", "status",
            "metrics", "issues", "timing", "cpu_management", "reclaim_evidence", "evidence_sha256")})
    if all(rows is not None for _, rows in pairs):
        try:
            left, right = [r["timing"] for r, _ in pairs[-2:]]
            check(left["last_finish_s"] < right["first_send_s"] and left["lifecycle_stop_ns"] < right["lifecycle_start_ns"],
                  "Fresh lanes overlap/wrong order")
            for i in (2, 3):
                for j in range(i):
                    change, mismatch = previous.paired_comparison(pairs[j][0], pairs[i][0], pairs[j][1], pairs[i][1])
                    key = pairs[i][0]["comparison_key"] + " vs " + pairs[j][0]["comparison_key"]
                    summary["comparisons"][key], summary["output_token_mismatches"][key] = change, mismatch
            summary["status"] = "complete"
        except ERRORS as error:
            summary.update(status="invalid_comparison", comparisons={}, output_token_mismatches={})
            summary["issues"].append(str(error))
    elif live and all(r["status"] == "missing" for r, _ in pairs[-2:]) and not (base / "run_started.json").exists():
        summary["status"] = "structure_passed_pair_unmeasured"
    return summary


def render(summary):
    text = seq.render(summary)
    return text.replace("# Sequential reclamation", "# Tail reclamation").replace("\n" + "\n".join(seq.LIMITS), "\n" + "\n".join(LIMITS))


def write_comparison(base, summary):
    # Reuse exclusive, timestamped output creation without changing the historical module.
    from datetime import datetime, timezone
    output = base / "analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    save_new(output / "comparison.json", summary)
    with (output / "comparison.md").open("x") as stream:
        stream.write(render(summary))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--check-structure", action="store_true")
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    try:
        summary = summarize(args.base.resolve(), live=args.check_structure)
        if args.stdout:
            print(json.dumps(summary, indent=2, allow_nan=False))
        elif args.check_structure:
            print(json.dumps(dict(status=summary["status"], issues=summary["issues"])))
        else:
            print(summary["status"], write_comparison(args.base.resolve(), summary))
        sys.exit(0 if summary["status"] in ("complete", "structure_passed_pair_unmeasured") else 1)
    except ERRORS as error:
        print(json.dumps(dict(status="blocked", error=str(error))), file=sys.stderr)
        sys.exit(1)
