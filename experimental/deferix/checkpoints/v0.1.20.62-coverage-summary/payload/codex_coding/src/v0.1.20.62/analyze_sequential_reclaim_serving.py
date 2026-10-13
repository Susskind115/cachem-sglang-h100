"""CPU-only frozen satisfying/sequential comparison; historical helpers are read-only."""

import argparse
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import analyze_cold_tail_serving as cold

tree, previous = cold.tree, cold.previous
HERE, ROOT = cold.HERE, cold.ROOT
check, read, sha, numeric = cold.check, cold.read, cold.sha, cold.numeric
ERRORS, save_new, snapshot_manifest = cold.ERRORS, cold.save_new, cold.snapshot_manifest
HISTORICAL, BASE = cold.BASE, cold.BASE.with_name("sequential_reclaim_r1")
ARMS = ("full_factor_satisfying", "full_factor_sequential")
MODES = dict(zip(ARMS, ("satisfying", "sequential")))
PORTS = dict(zip(ARMS, (33040, 33050)))
LAUNCHER = cold.LAUNCHER
EXCEPTIONS = tuple(str(HERE / n) for n in ("factor_reclaim_candidates.py", "tree_factor_cache.py"))
REQUIRED = tuple(str(HERE / n) for n in (
    "run_sequential_reclaim_serving.py", "analyze_sequential_reclaim_serving.py",
    "test_sequential_reclaim_serving.py", "test_sequential_tree_reclaim.py"))
LIMITS = [
    "One historical SPC272 trial, one historical cold-on trial, and one fresh trial per mode; no stability or precision certification.",
    *previous.LIMITS[1:3], *previous.LIMITS[4:7],
    "Only two runtime files may differ from cold_tail_r1; all sources and new helpers are frozen at prepare.",
    "Episode boundaries are inferred from shortage-minus-freed adjacency, not allocation IDs. Ambiguous chains or bounded trace truncation leave totals unavailable.",
]


def baseline_contract():
    prior, jobs, offsets = cold.baseline_contract()
    old = cold.contract(HISTORICAL, prior, jobs, offsets, live=False)
    check(old["name"] == "cold_tail_r1", "Expected frozen cold_tail_r1")
    return old, jobs, offsets


def source_changes(old, sources):
    changed = {p: dict(historical=h, current=sources[p]) for p, h in old["source_hashes"].items()
               if sources[p] != h}
    check(set(changed) <= set(EXCEPTIONS), "Sources changed outside two runtime files: " +
          str(sorted(set(changed) - set(EXCEPTIONS))))
    return changed


def runtime_interface():
    # Inspect syntax only; never import the cache, torch, or a launcher on CPU.
    module = ast.parse(Path(EXCEPTIONS[0]).read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "CandidateTable")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = dict(zip([a.arg for a in init.args.kwonlyargs], init.args.kw_defaults))
    defaults.update(zip([a.arg for a in init.args.args][-len(init.args.defaults):], init.args.defaults))
    check(isinstance(defaults.get("selection_mode"), ast.Constant) and
          defaults["selection_mode"].value == "satisfying", "CandidateTable default must be satisfying")
    nodes = list(ast.walk(ast.parse(Path(EXCEPTIONS[1]).read_text())))
    strings = {n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    keywords = {n.arg for n in nodes if isinstance(n, ast.keyword)}
    check("DEFERIX_FACTOR_RECLAIM_SELECTION" in strings and "selection_mode" in keywords and
          ("reclaim_selection" in strings or "reclaim_selection" in keywords),
          "Missing selection environment/report wiring")


def methods(old):
    return {a: dict(old["methods"][cold.ARMS[1]], reclaim_selection=MODES[a]) for a in ARMS}


def expected_template(old, sources, arm):
    receipt = deepcopy(old["launch_templates"][cold.ARMS[1]])
    receipt["argv"][receipt["argv"].index("--port") + 1] = str(PORTS[arm])
    receipt["environment"]["DEFERIX_FACTOR_RECLAIM_SELECTION"] = MODES[arm]
    receipt["experiment_sources"] = sources
    return receipt


def analyze_history(old, jobs, offsets):
    spc, rows = tree.analyze_historical(cold.SPC, read(cold.SPC / "configuration.json"),
                                      "spc_state_only", jobs, offsets)
    spc.update(measurement="historical_single_trial", comparison_key="historical/spc_state_only")
    on, on_rows = cold.analyze_current(HISTORICAL, old, cold.ARMS[1], jobs, offsets)
    on.update(measurement="historical_single_trial", comparison_key="historical/cold_on")
    return [(spc, rows), (on, on_rows)]


def historical_evidence(old, pairs):
    result = dict(old["historical_evidence_sha256"])
    result.update(cold.historical_evidence(pairs))
    for name in ("configuration.json", "arrival_contract.json", "source_manifest.json"):
        result[str(HISTORICAL / name)] = sha(HISTORICAL / name)
    for p, digest in result.items():
        check(sha(Path(p)) == digest, "Historical evidence changed: " + p)
    return result


def source_integrity(base, config, live=False):
    manifest = snapshot_manifest(config["source_hashes"])
    check(read(base / "source_manifest.json") == manifest, "Source manifest differs")
    for p, entry in manifest.items():
        check(sha(base / entry["snapshot"]) == entry["sha256"], "Source snapshot changed: " + p)
        # Helpers must stay frozen even for offline analysis.
        if live or p not in EXCEPTIONS:
            check(sha(Path(p)) == entry["sha256"], "Source changed after preparation: " + p)
    return dict(immutable_snapshots_checked=len(manifest), live_sources_checked=live)


def contract(base, old, jobs, offsets, live=False):
    config = read(base / "configuration.json")
    check(all(config[k] == old[k] for k in tree.MATCHED_KEYS), "Model/workload/budget/warmup changed")
    check(config["name"] == base.name and config["ports"] == PORTS, "Tag/ports differ")
    check(config["selected_arms"] == config["serial_order"] == list(ARMS), "Fixed serial pair differs")
    check(config["methods"] == methods(old), "Policy changed beyond selection")
    check(config["required_sources"] == list(REQUIRED) and config["source_exceptions"] == list(EXCEPTIONS),
          "Source guard scope changed")
    sources = config["source_hashes"]
    check(set(sources) == set(old["source_hashes"]) | set(REQUIRED), "Incomplete/out-of-scope source manifest")
    check(config["historical_sources_changed"] == source_changes(old, sources), "Source change inventory differs")
    cold.engine_guard(old, config)
    check(config["launch_templates"] == {a: expected_template(old, sources, a) for a in ARMS}, "Frozen launch differs")
    check(config["lane_timeout_seconds"] == cold.LANE_TIMEOUT_SECONDS and
          config["selection_report_field"] == "reclaim_selection", "Timeout/report interface differs")
    check(config["historical_reference"] == str(HISTORICAL) and
          config["historical_contract_sha256"] == sha(HISTORICAL / "configuration.json"), "Historical contract differs")
    check((base / "arrival_contract.json").read_bytes() == (HISTORICAL / "arrival_contract.json").read_bytes(),
          "Arrival bytes differ")
    check(len(jobs) == len(offsets) == 132, "Request count differs")
    check(config["historical_evidence_sha256"] == historical_evidence(old, analyze_history(old, jobs, offsets)),
          "Historical evidence inventory differs")
    source_integrity(base, config, live)
    if live:
        check(tree.engine_record() == {k: config[k] for k in tree.engine_record_keys()}, "Engine changed after preparation")
        runtime_interface()
    return config


def selection_audit(factor, mode, stopped=False):
    check(factor.get("reclaim_selection") == mode, "Actual reclaim_selection differs")
    tree.cost.finite_nonnegative(factor["candidate_table"], "candidate_table")
    if mode == "sequential":
        check(factor["candidate_table"]["satisfying_selections"] == 0,
              "Sequential entered satisfying branch")
    return dict(cold.cold_audit(factor, "on", stopped), reclaim_selection=mode)


def analyze_current(base, config, arm, jobs, offsets):
    run, rows = tree.previous.analyze(base, arm, config["methods"][arm], jobs, offsets)
    run.update(measurement="fresh_single_trial", comparison_key="fresh/" + MODES[arm])
    tree.audit_server_log(run)
    if rows is None:
        return run, None
    try:
        check(cold.launch_identity(run["launch"]) == cold.launch_identity(config["launch_templates"][arm]),
              "Actual launch differs")
        check(run["launch"]["environment"]["LIFECYCLE_OUTPUT"] == run["path"], "Live artifact path differs")
        check(not run["server_errors"], "Server errors in completed lane")
        check(read(Path(run["path"]) / "status.json") == dict(status="completed", requests=132),
              "Incomplete lane status")
        path = previous.warmup_audit(Path(run["path"]).parent, config)
        run["evidence_sha256"][str(path)] = sha(path)
        traces = []
        for edge, snapshots in run["memory"].items():
            check(len(snapshots) == 4, "Missing four-rank memory evidence")
            for snap in snapshots:
                factor = tree.storage_audit(snap)
                selection_audit(factor, MODES[arm], stopped=edge == "stop")
                if edge == "stop":
                    traces.append(factor["cold_tail_reclaims"])
        check(len(traces) == 4 and all(t == traces[0] for t in traces), "TP reclaim traces disagree")
        run["cpu_management"] = previous.management(run)
        management = run["cpu_management"]
        check(len(management["returned_solver_by_rank"]) == 4 and
              management["tp0_logged_solver"]["results"] > 0 and
              all(s["returned_decisions"] > 0 for s in management["returned_solver_by_rank"].values()),
              "Missing measured solver receipts")
        for entry in management["host_elapsed_ms_by_rank"].values():
            for key, value in entry.items():
                numeric(value, "host." + key)
        run["reclaim_evidence"] = reclaim_evidence(run["memory"]["stop"][0]["full_factor"])
    except ERRORS as error:
        return previous.invalidate(run, error)
    return run, rows


def reclaim_evidence(factor):
    trace = factor["cold_tail_reclaims"]
    rows = trace["rows"]
    indices = [i for i, r in enumerate(rows) if r["required_pages"] == 249]
    episode = dict(status="not_seen", rows=[], total_freed_pages=None, excess_pages=None)
    if indices:
        start = indices[0]
        shortage, chain = 249, []
        for row in rows[start:]:
            if row["required_pages"] != shortage:
                break
            chain.append({k: row.get(k) for k in ("prefix_identity", "start", "stop", "required_pages",
                         "freed_pages", "expected_pages", "loss_ms")})
            shortage -= row["freed_pages"]
            if shortage <= 0:
                break
        # A zero-yield selection has no boundary ID, so its continuation is ambiguous.
        complete = shortage <= 0 and all(r["freed_pages"] > 0 for r in chain)
        episode.update(status="inferred_chain" if complete else "uncertain", rows=chain,
                       first_trace_index=start, boundary_identity_recorded=False,
                       total_freed_pages=249 - shortage if complete else None,
                       excess_pages=-shortage if complete else None)
    return dict(first_249_episode=episode, trace_rows=len(rows), trace_dropped=trace["dropped"],
                observed_freed_pages=sum(r["freed_pages"] for r in rows),
                total_selected_freed_pages=sum(r["freed_pages"] for r in rows) if not trace["dropped"] else None,
                global_reclaim_freed_tokens=factor.get("reclaim_freed_tokens"),
                owned_pages_freed=factor["tree_intervals"].get("owned_pages_freed"),
                total_excess_pages=None,
                limitation="Adjacency inference only; episode IDs absent. Global excess is unavailable.")


def summarize(base, live=False):
    old, jobs, offsets = baseline_contract()
    config = contract(base, old, jobs, offsets, live)
    pairs = analyze_history(old, jobs, offsets)
    pairs += [analyze_current(base, config, a, jobs, offsets) for a in ARMS]
    summary = dict(status="incomplete_measurement", configuration=config, runs=[], comparisons={},
                   output_token_mismatches={}, issues=[], limits=LIMITS)
    for run, _ in pairs:
        summary["runs"].append({k: run.get(k) for k in ("comparison_key", "arm", "measurement", "path",
            "status", "metrics", "issues", "timing", "cpu_management", "reclaim_evidence", "evidence_sha256")})
    if all(rows is not None for _, rows in pairs):
        try:
            left, right = [r["timing"] for r, _ in pairs[-2:]]
            check(left["last_finish_s"] < right["first_send_s"] and
                  left["lifecycle_stop_ns"] < right["lifecycle_start_ns"], "Fresh lanes overlap/wrong serial order")
            for candidate, right_rows in pairs[-2:]:
                controls = pairs[:2] + ([pairs[-2]] if candidate is pairs[-1][0] else [])
                for control, left_rows in controls:
                    key = candidate["comparison_key"] + " vs " + control["comparison_key"]
                    change, mismatch = previous.paired_comparison(control, candidate, left_rows, right_rows)
                    summary["comparisons"][key] = change
                    summary["output_token_mismatches"][key] = mismatch
            summary["status"] = "complete"
        except ERRORS as error:
            summary.update(status="invalid_comparison", comparisons={}, output_token_mismatches={})
            summary["issues"].append(str(error))
    elif live and all(r["status"] == "missing" for r, _ in pairs[-2:]) and not (base / "run_started.json").exists():
        check(all(rows is not None for _, rows in pairs[:2]), "Historical evidence invalid")
        summary["status"] = "structure_passed_pair_unmeasured"
    return summary


def render(summary):
    lines = ["# Sequential reclamation", "", "Status: " + summary["status"], "",
        "Qwen3.5-35B-A3B TP4 GPUs4567; 132 random requests seed25402 rate8; SPC272 / State16+Factor32768; "
        "KV524288 chunk8192; nine warmups then flush; frequency; cold-on strength1.", "",
        "| Measurement | Mean TTFT ms | P50 ms | P99 ms | <=500ms goodput req/s |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for run in summary["runs"]:
        m = run["metrics"]
        values = (f"{m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p50']:.3f} | {m['ttft_ms']['p99']:.3f} | "
                  f"{m['slo_goodput_rps']:.6f}" if m else "unavailable | unavailable | unavailable | unavailable")
        lines.append(f"| {run['comparison_key']} | {values} |")
    lines += ["", "Improvements: " + json.dumps(summary["comparisons"]),
              "Output token differences, no precision certification: " + json.dumps(summary["output_token_mismatches"])]
    for run in summary["runs"][-2:]:
        lines += ["", run["comparison_key"] + ": " + run["path"],
                  "Reclamation: " + json.dumps(run.get("reclaim_evidence")),
                  "Management/solver: " + json.dumps(run.get("cpu_management"))]
    return "\n".join(lines + ["", *LIMITS, "", "Issues: " + json.dumps(summary["issues"])]) + "\n"


def write_comparison(base, summary):
    output = base / "analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    save_new(output / "comparison.json", summary)
    with (output / "comparison.md").open("x") as stream:
        stream.write(render(summary))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--check-structure", action="store_true", help="Read-only CPU check of frozen sources")
    parser.add_argument("--stdout", action="store_true", help="No writes")
    args = parser.parse_args()
    try:
        summary = summarize(args.base.resolve(), live=args.check_structure)
        if args.stdout:
            print(json.dumps(summary, indent=2, allow_nan=False))
        elif args.check_structure:
            print(json.dumps(dict(status=summary["status"], issues=summary["issues"],
                runs=[dict(arm=r["arm"], status=r["status"], issues=r["issues"]) for r in summary["runs"]])))
        else:
            print(summary["status"], write_comparison(args.base.resolve(), summary))
        sys.exit(0 if summary["status"] in ("complete", "structure_passed_pair_unmeasured") else 1)
    except ERRORS as error:
        print(json.dumps(dict(status="blocked", error=str(error))), file=sys.stderr)
        sys.exit(1)
