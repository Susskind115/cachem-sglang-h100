"""CPU-only validation of the bounded frequency/posterior serving pair."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import sys

sys.dont_write_bytecode = True
import analyze_tree_factor_serving as tree
from analyze_toolmind_four_family import FIELDS, check, read, sha

ROOT, HERE, ENGINE = tree.ROOT, tree.HERE, tree.ENGINE
HISTORICAL = ROOT / "codex_coding/results/v0.1.20.62/tree_factor32768_r2"
SPC = tree.cost.HISTORICAL
BASE = HISTORICAL.with_name("demand_posterior_r1")
ARMS = ("full_factor_frequency", "full_factor_posterior")
PORTS = dict(zip(ARMS, (33000, 33010)))
MODES = dict(zip(ARMS, ("frequency", "posterior")))
LAUNCHER = HERE / "launch_posterior_factor.py"
ENGINE_NEW = ENGINE / "python/sglang/srt/mem_cache/convreplay_demand_posterior.py"
EXCEPTIONS = tuple(str(p) for p in (
    ENGINE / "python/sglang/srt/mem_cache/convreplay_demand_profile.py",
    ENGINE / "python/sglang/srt/mem_cache/convreplay_ab_planner.py",
    HERE / "chunk_prefill_planner.py", HERE / "factor_reclaim_value.py",
    HERE / "factor_aware_async.py"))
REQUIRED = tuple(str(p) for p in (
    ENGINE_NEW, LAUNCHER, HERE / "run_demand_posterior_serving.py",
    HERE / "analyze_demand_posterior_serving.py", Path(EXCEPTIONS[0])))
TEST_SOURCE = str(HERE / "test_demand_posterior_serving.py")
ANALYSIS_ONLY_PATH = str(HERE / "analyze_tree_factor_serving.py")
ANALYSIS_CAPTURED_SHA = "b1c179aec66d3df4c63edfae3487501232d46bdc31723b9793776c4cc4d8fbaa"
ANALYSIS_ACCEPTED_SHA = "b6302843f2b1e64d2df74874aa59dddafd16d9d90fce99c2d7efa43d73eba799"
ANALYSIS_PROOF = HISTORICAL / "analysis/20261010T133130008485Z/summary.json"
LANE_TIMEOUT_SECONDS = 1800
ERRORS = (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError, ZeroDivisionError)
LIMITS = [
    "Historical SPC272 and previous Deferix tree_r2 are separate historical single trials; frequency and posterior are current single trials in that fixed serial order. No grid tuning or stability claim.",
    "Real TTFT is first SSE token minus HTTP send. P50 is median; P99 uses round(.99*(n-1)). Goodput=count(TTFT<=500ms)/(last finish-first send). 132 requests give weak tail evidence.",
    "State16+Factor32768 equals SPC272 only for State temporal plus Factor raw quotas; auxiliary allocations and graphs are separate. KV524288, chunk8192, and nine execution warmups then flush are fixed.",
    "Empirical demand rows are exact; the uniform prior uses bounded cost quadrature over 16 positions and up to four actually observed total-length representatives. These are approximate cost weights, not exact per-token prior weights.",
    "Management reclaim/prepare/maintenance timers are elapsed host milliseconds, can overlap, and must not be summed as CPU time. Solver CPU is reported separately for returned decisions and TP0 logged results, including rejects.",
    "Selected reclaim traces are capped at 256 rows, with dropped rows reported. No full zero-route diagnostics or new policy controls.",
    "Output token differences are observations, never numerical precision certification. Missing or invalid lanes have null performance metrics.",
    "All prior r2 manifest hashes are preserved except the five approved existing files, including worker diagnostic propagation in factor_aware_async.py. The historical r2 manifest has no demand_profile hash; the current file and its engine diff are frozen explicitly.",
    "One exact posthoc analysis-only exception preserves r2's captured b1c179... and accepted b630284... analyzer hashes and the historical report provenance. This does not expand the five-file runtime scope.",
]


def baseline_contract():
    prior, jobs, offsets = tree.baseline_contract()
    old = tree.contract(HISTORICAL, prior, jobs, offsets)
    check(old["name"] == HISTORICAL.name, "Expected frozen tree_factor32768_r2")
    check((old["model"], old["tp"], old["gpus"], old["requests"], old["rate"], old["rounds"]) ==
          ("Qwen3.5-35B-A3B", 4, [4, 5, 6, 7], 132, 8, 1), "Frozen serving shape differs")
    return old, jobs, offsets


def diff_sections(diff):
    sections, name, lines = {}, None, []
    for line in diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if name is not None:
                sections[name] = "".join(lines)
            words = shlex.split(line)
            check(len(words) == 4 and words[3].startswith("b/"), "Unrecognized engine diff header")
            name, lines = words[3][2:], []
        check(name is not None, "Engine diff has no file header")
        lines.append(line)
    if name is not None:
        sections[name] = "".join(lines)
    return sections


def engine_guard(old, engine):
    check(engine["engine_head"] == old["engine_head"], "Engine HEAD differs from r2")
    check(hashlib.sha256(engine["engine_tracked_diff"].encode()).hexdigest() ==
          engine["engine_tracked_diff_sha256"], "Engine diff/hash disagreement")
    before, after = diff_sections(old["engine_tracked_diff"]), diff_sections(engine["engine_tracked_diff"])
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    allowed = {str(Path(p).relative_to(ENGINE)) for p in EXCEPTIONS if Path(p).is_relative_to(ENGINE)}
    allowed.add(str(ENGINE_NEW.relative_to(ENGINE)))
    check(changed <= allowed, "Engine integration guard blockers outside approved scope: " +
          str(sorted(changed - allowed)))
    return sorted(changed)


def source_manifest(old):
    paths = set(old["source_hashes"]) | set(REQUIRED)
    if Path(TEST_SOURCE).is_file():
        paths.add(TEST_SOURCE)
    missing = sorted(p for p in paths if not Path(p).is_file())
    check(not missing, "Required source guard blockers (freeze only after helper completion): " + str(missing))
    sources = {p: sha(Path(p)) for p in sorted(paths)}
    changes = {p: dict(historical=h, current=sources[p]) for p, h in old["source_hashes"].items()
               if h != sources[p]}
    exception = analysis_only_exception(old, sources)
    allowed = set(EXCEPTIONS) | ({ANALYSIS_ONLY_PATH} if exception else set())
    check(set(changes) <= allowed, "r2 source guard blockers outside approved scope: " +
          str(sorted(set(changes) - allowed)))
    return sources, changes


def analysis_only_exception(old, sources):
    captured, current = old["source_hashes"][ANALYSIS_ONLY_PATH], sources[ANALYSIS_ONLY_PATH]
    if captured == current:
        return None
    check(captured == ANALYSIS_CAPTURED_SHA and current == ANALYSIS_ACCEPTED_SHA,
          "Analysis-only exception requires exact proven r2 captured/accepted hashes")
    proof = read(ANALYSIS_PROOF)["analysis_provenance"]
    check(proof["analysis_current_sha"] == current and proof["captured_sha"] == captured and
          proof["analyzer_changed"] is True and proof["allowed_analysis_exception"] == ANALYSIS_ONLY_PATH and
          proof["other_source_hashes_verified"] == 75, "Historical analysis-only provenance differs")
    return dict(path=ANALYSIS_ONLY_PATH, captured_sha=captured, accepted_current_sha=current,
                provenance_path=str(ANALYSIS_PROOF), provenance_sha256=sha(ANALYSIS_PROOF), provenance=proof,
                scope="analysis_only; exact shutdown-parser repair, no runtime allowlist expansion")


def methods(old):
    return {a: dict(old["methods"][tree.ARM], demand_mode=MODES[a]) for a in ARMS}


def expected_template(old, sources, arm):
    receipt = deepcopy(old["launch_templates"][tree.ARM])
    receipt["argv"][1] = str(LAUNCHER)
    receipt["argv"][receipt["argv"].index("--port") + 1] = str(PORTS[arm])
    receipt["environment"].update(DEFERIX_DEMAND_MODE=MODES[arm],
        DEFERIX_DEMAND_PRIOR_STRENGTH="4", DEFERIX_DEMAND_POSITION_BINS="16",
        DEFERIX_DEMAND_LENGTH_BINS="4", LIFECYCLE_REQUESTS="132")
    receipt["experiment_sources"] = sources
    return receipt


def launch_identity(receipt):
    env = {k: v for k, v in receipt["environment"].items() if k != "LIFECYCLE_OUTPUT"}
    return receipt["argv"], env, receipt["experiment_sources"]


def snapshot_manifest(sources):
    return {p: dict(sha256=h, snapshot="source_snapshots/" + h) for p, h in sources.items()}


def source_integrity(base, config, live=False):
    expected = snapshot_manifest(config["source_hashes"])
    check(read(base / "source_manifest.json") == expected, "Frozen source manifest differs")
    for p, entry in expected.items():
        check(sha(base / entry["snapshot"]) == entry["sha256"], "Source snapshot changed: " + p)
        if live:
            check(sha(Path(p)) == entry["sha256"], "Source changed after preparation: " + p)
    # Offline raw validation may use a revised analyzer, but shared analysis helpers must match.
    helpers = ("analyze_tree_factor_serving", "analyze_factor_cost_reclaim", "analyze_factor_reclaim_minimal",
               "analyze_toolmind_four_family", "analyze_toolmind_branch_serving", "analyze_prefill_admission")
    for name in helpers:
        path = Path(sys.modules[name].__file__).resolve()
        check(sha(path) == config["source_hashes"][str(path)], "Analysis dependency changed: " + str(path))
    analyzer = str(Path(__file__).resolve())
    return dict(captured_sha=config["source_hashes"][analyzer], current_sha=sha(Path(analyzer)),
                live_sources_checked=live, immutable_snapshots_checked=len(expected))


def contract(base, old, jobs, offsets, live=False):
    config = read(base / "configuration.json")
    check(all(config[k] == old[k] for k in tree.MATCHED_KEYS), "Model/workload/calibration/budget/HEAD changed")
    check(config["name"] == base.name and config["ports"] == PORTS, "Tag/ports differ")
    check((base / "arrival_contract.json").read_bytes() == (HISTORICAL / "arrival_contract.json").read_bytes(),
          "Frozen arrival bytes differ")
    check(config["historical_reference"] == str(HISTORICAL) and
          config["historical_contract_sha256"] == sha(HISTORICAL / "configuration.json") and
          config["historical_arrival_sha256"] == sha(HISTORICAL / "arrival_contract.json"), "r2 contract changed")
    check(config["selected_arms"] == config["serial_order"] == list(ARMS), "Only the fixed serial pair is supported")
    check(config["methods"] == methods(old), "Policy changed beyond demand mode")
    check(config["lane_timeout_seconds"] == LANE_TIMEOUT_SECONDS and
          config["source_exceptions"] == list(EXCEPTIONS) and config["required_sources"] == list(REQUIRED),
          "Execution bound or source exception scope changed")
    sources = config["source_hashes"]
    check(set(old["source_hashes"]) | set(REQUIRED) <= set(sources) <=
          set(old["source_hashes"]) | set(REQUIRED) | {TEST_SOURCE}, "Incomplete/out-of-scope source manifest")
    changes = {p: dict(historical=h, current=sources[p]) for p, h in old["source_hashes"].items() if h != sources[p]}
    exception = analysis_only_exception(old, sources)
    allowed = set(EXCEPTIONS) | ({ANALYSIS_ONLY_PATH} if exception else set())
    check(config["analysis_only_exception"] == exception, "Analysis-only provenance receipt differs")
    check(set(changes) <= allowed and config["historical_sources_changed"] == changes,
          "r2 source hash exception scope exceeded")
    check(config["engine_files_changed"] == engine_guard(old, config), "Engine diff change inventory differs")
    check(config["launch_templates"] == {a: expected_template(old, sources, a) for a in ARMS}, "Frozen launch differs")
    check(len(jobs) == len(offsets) == 132, "Request count differs")
    source_integrity(base, config, live)
    if live:
        check(tree.engine_record() == {k: config[k] for k in tree.engine_record_keys()}, "Engine changed after preparation")
    return config


def numeric(value, label, integer=False):
    check(type(value) in ((int,) if integer else (int, float)) and math.isfinite(value) and value >= 0,
          "Nonfinite/negative/missing counter: " + label)
    return value


def demand_audit(factor, mode, stopped=False):
    value = factor["reclaim_value"]
    check(value["demand_mode"] == mode, "Reclaim adapter report demand_mode differs")
    if "demand_mode" in factor:
        check(factor["demand_mode"] == mode, "Cache report demand_mode differs")
    posterior = value["demand_posterior"]
    check(posterior["config"] == dict(mode=mode, strength=4.0, position_bins=16, length_bins=4),
          "Reported posterior config differs")
    check(isinstance(posterior["groups"], dict), "Missing posterior group reports")
    for report in posterior["groups"].values():
        check(report["mode"] == mode and report["prior_strength"] == 4 and
              report["position_bins"] == 16 and report["length_bins"] == 4, "Group posterior provenance differs")
        tree.cost.finite_nonnegative(report, "demand_posterior.group")
    events = factor["demand_reclaims"]
    dropped = numeric(factor["demand_reclaims_dropped"], "demand_reclaims_dropped", True)
    check(isinstance(events, list) and len(events) <= 256, "Selected reclaim trace exceeds 256 rows")
    for event in events:
        check(event["mode"] == mode, "Selected reclaim trace mode differs")
        start, stop = (numeric(event[k], k, True) for k in ("start", "stop"))
        check(start < stop, "Invalid selected tree interval")
        check(numeric(event["required_pages"], "required_pages", True) > 0, "Invalid required pages")
        numeric(event["freed_pages"], "freed_pages", True)
        if event["loss_ms"] is not None:
            numeric(event["loss_ms"], "loss_ms")
        if event.get("expected_pages") is not None:
            numeric(event["expected_pages"], "expected_pages", True)
    check(dropped == 0 or len(events) == 256, "Dropped rows before selected trace reached its bound")
    check(len(events) + dropped <= factor["tree_intervals"]["retired_intervals"] and
          len(events) + dropped <= factor["reclaim_calls"], "Selected trace exceeds reclamation counters")
    worker = factor.get("demand_worker_report")
    if stopped:
        check(isinstance(worker, dict) and isinstance(worker.get("groups"), dict) and worker["groups"],
              "Missing nonempty last worker demand report")
        numeric(worker["revision"], "worker.revision", True)
        check(type(worker["accepted"]) is bool, "Missing worker result acceptance provenance")
        for report in worker["groups"].values():
            check(report["mode"] == mode and report["prior_strength"] == 4 and
                  report["position_bins"] == 16 and report["length_bins"] == 4,
                  "Worker/reclaimer demand mode or prior config differs")
            tree.cost.finite_nonnegative(report, "demand_worker_report.group")
    return dict(demand_mode=mode, demand_posterior=posterior, demand_worker_report=worker, demand_reclaims=events,
                dropped=dropped, trace_complete=dropped == 0)


def warmup_audit(folder, config):
    path = folder / "execution_warmup.json"
    warmup = read(path)
    check(warmup["shapes"] == config["warmup_shapes"] and len(warmup["rows"]) == 9 and
          warmup["synthetic_input"] is True and warmup["observation_disabled"] is True and
          warmup["cache_flush_follows"] is True, "Nine warmups/flush contract differs")
    for row, (batch, length) in zip(warmup["rows"], config["warmup_shapes"]):
        check(row["batch"] == batch and row["tokens_per_request"] == length and
              len(row["response_metadata"]) == batch and all(m["completion_tokens"] == 1 and
              m["prompt_tokens"] == length for m in row["response_metadata"]), "Warmup response differs")
    return path


def management(run):
    per_rank = {}
    for snap in run["memory"].get("stop", []):
        factor = snap.get("full_factor")
        if not factor:
            continue
        ti, value = factor.get("tree_intervals", {}), factor.get("reclaim_value", {})
        per_rank[str(snap["rank"])] = dict(
            reclaim_ms=factor.get("reclaim_ms"), prepare_ms=factor.get("prepare_ms"),
            candidate_maintenance_ms=ti.get("candidate_maintenance_ms"),
            demand_refresh_ms=value.get("refresh_ms"), demand_snapshot_ms=value.get("snapshot_ms"))
    receipts = {}
    for rank in range(4):
        path = Path(run["path"]) / f"factor_aware_rank{rank}.json"
        if not path.is_file():
            continue
        receipt = read(path)
        entries = receipt["accepted"]
        receipts[str(rank)] = dict(returned_decisions=len(entries),
            solver_cpu_ms=sum(numeric(r["cpu_ms"], "solver.cpu_ms") for r in entries),
            solver_wall_ms=sum(numeric(r["solve_ms"], "solver.solve_ms") for r in entries))
        run["evidence_sha256"][str(path)] = sha(path)
    log = Path(run["path"]) / "server/server.log"
    results = re.findall(r"TP0\] ConvReplay async result revision=\d+ accepted=(?:True|False) "
                         r"age_requests=(\d+) solve_ms=([\d.]+) cpu_ms=([\d.]+)",
                         log.read_text(errors="replace") if log.is_file() else "")
    return dict(host_elapsed_ms_by_rank=per_rank, returned_solver_by_rank=receipts,
        tp0_logged_solver=dict(results=len(results), cpu_ms=sum(float(r[2]) for r in results) if results else None),
        timer_scope="Measured post-flush lifecycle; host timers overlap, no additive CPU total; solver samples differ.")


def invalidate(run, error):
    run.update(status="invalid", metrics=None)
    run["issues"].append(f"{type(error).__name__}: {error}")
    return run, None


def analyze_current(base, config, arm, jobs, offsets):
    run, rows = tree.previous.analyze(base, arm, config["methods"][arm], jobs, offsets)
    run.update(measurement="current_single_trial", comparison_key="current/" + arm,
               demand_mode=MODES[arm], mode_provenance=None)
    tree.audit_server_log(run)
    if rows is None:
        return run, None
    try:
        check(launch_identity(run["launch"]) == launch_identity(config["launch_templates"][arm]),
              "Actual mode/port/environment/source launch differs")
        check(run["launch"]["environment"]["LIFECYCLE_OUTPUT"] == run["path"], "Live artifact path differs")
        check(not run["server_errors"], "Server errors in completed lane")
        check(read(Path(run["path"]) / "status.json") == dict(status="completed", requests=132), "Incomplete lane")
        path = warmup_audit(Path(run["path"]).parent, config)
        run["evidence_sha256"][str(path)] = sha(path)
        run["mode_provenance"] = {}
        traces = []
        for edge, snapshots in run["memory"].items():
            check(len(snapshots) == 4, "Incomplete TP memory evidence")
            for snap in snapshots:
                factor = tree.storage_audit(snap)
                audit = demand_audit(factor, MODES[arm], stopped=edge == "stop")
                run["mode_provenance"][f"rank{snap['rank']}_{edge}"] = audit
                if edge == "stop":
                    traces.append(audit["demand_reclaims"])
        check(all(t == traces[0] for t in traces), "TP selected reclaim traces disagree")
        run["cpu_management"] = management(run)
        check(len(run["cpu_management"]["returned_solver_by_rank"]) == 4, "Missing four-rank solver receipts")
        for entry in run["cpu_management"]["host_elapsed_ms_by_rank"].values():
            for key in ("reclaim_ms", "prepare_ms", "candidate_maintenance_ms"):
                numeric(entry[key], "host." + key)
        check(run["cpu_management"]["tp0_logged_solver"]["results"] > 0 and
              all(s["returned_decisions"] > 0 for s in run["cpu_management"]["returned_solver_by_rank"].values()),
              "Missing measured async solver timing evidence")
        run["restore_tokens"] = run["factor_routes"]["all"]["restore_token_total"]
    except ERRORS as error:
        return invalidate(run, error)
    return run, rows


def analyze_history(old, jobs, offsets):
    spc, spc_rows = tree.analyze_historical(SPC, read(SPC / "configuration.json"),
                                            "spc_state_only", jobs, offsets)
    prior, prior_rows = tree.analyze_candidate(HISTORICAL, old, jobs, offsets)
    for run, key in ((spc, "historical/spc_state_only"), (prior, "historical/full_factor_tree")):
        run.update(measurement="historical_single_trial", comparison_key=key,
                   demand_mode="unrecorded_historical", mode_provenance=None)
        if run["metrics"]:
            try:
                run["cpu_management"] = management(run)
                run["restore_tokens"] = run["factor_routes"]["all"]["restore_token_total"] if run["factor_routes"] else None
            except ERRORS as error:
                invalidate(run, error)
                if run is spc:
                    spc_rows = None
                else:
                    prior_rows = None
    return [(spc, spc_rows), (prior, prior_rows)]


def paired_comparison(control, candidate, left, right):
    if left is None or right is None:
        return None, None
    check(len(left) == len(right) == 132 and all(all(a[k] == b[k] for k in
          (*FIELDS, "arrival_offset_s", "prompt_tokens", "sampling_params")) for a, b in zip(left, right)),
          "Input/order/sampling pairing differs: " + control["comparison_key"])
    change = tree.previous.improvement(control["metrics"], candidate["metrics"])
    active = control["metrics"]["active_token_total"]
    change["active_prefill_tokens_reduction_pct"] = 100 * (active - candidate["metrics"]["active_token_total"]) / active if active else None
    indices = [a["original_index"] for a, b in zip(left, right) if a["output_token_ids"] != b["output_token_ids"]]
    return change, dict(pairs=132, count=len(indices), indices=indices, precision_certified=False)


def summarize(base, live=False):
    old, jobs, offsets = baseline_contract()
    config = contract(base, old, jobs, offsets, live)
    summary = dict(status="incomplete_measurement", configuration=config, runs=[], comparisons={},
        output_token_mismatches={}, issues=[], limits=LIMITS, improvement_vs_spc=None,
        improvement_vs_previous=None, improvement_vs_frequency=None, source_manifest=snapshot_manifest(config["source_hashes"]),
        analysis_provenance=source_integrity(base, config, live))
    pairs = analyze_history(old, jobs, offsets)
    historical_evidence = {str(Path(run["path"]).parents[2] / p) if not Path(p).is_absolute() else p: h
                           for run, _ in pairs for p, h in run["evidence_sha256"].items()}
    check(historical_evidence == config["historical_evidence_sha256"], "Historical raw evidence changed after preparation")
    pairs += [analyze_current(base, config, a, jobs, offsets) for a in ARMS]
    summary["runs"] = [r for r, _ in pairs]
    frequency, posterior = pairs[-2], pairs[-1]
    if all(rows is not None for _, rows in (frequency, posterior)):
        try:
            l, r = frequency[0]["timing"], posterior[0]["timing"]
            check(l["last_finish_s"] < r["first_send_s"] and l["lifecycle_stop_ns"] < r["lifecycle_start_ns"],
                  "Frequency/posterior lifecycle overlap or wrong serial order")
            for control, rows in pairs[:-1]:
                key = control["comparison_key"]
                change, mismatch = paired_comparison(control, posterior[0], rows, posterior[1])
                summary["comparisons"][key], summary["output_token_mismatches"][key] = change, mismatch
            summary["frequency_comparisons"] = {control["comparison_key"]:
                paired_comparison(control, frequency[0], rows, frequency[1])[0] for control, rows in pairs[:2]}
            summary.update(status="complete" if all(rows is not None for _, rows in pairs) else "current_pair_complete_missing_history",
                improvement_vs_spc=summary["comparisons"].get("historical/spc_state_only"),
                improvement_vs_previous=summary["comparisons"].get("historical/full_factor_tree"),
                improvement_vs_frequency=summary["comparisons"].get("current/full_factor_frequency"))
        except ERRORS as error:
            summary["status"] = "invalid_comparison"
            summary["issues"].append(str(error))
            summary["comparisons"], summary["output_token_mismatches"] = {}, {}
    elif live and all(run["status"] == "missing" for run, _ in pairs[-2:]) and not (base / "run_started.json").exists():
        summary["status"] = "structure_passed_pair_unmeasured"
    return summary


def render(summary):
    lines = ["# Demand posterior paired serving", "",
        "Qwen3.5-35B-A3B; TP4; GPUs4-7; ToolMind132/random four families; rate8; "
        "SPC272 / State16+Factor32768; KV524288; chunk8192; nine warmups then flush.", "",
        "Status: " + summary["status"], "",
        "| Measurement | Arm | Status | Mean TTFT ms | P50 ms | P99 ms | <=500ms goodput req/s | Active prefill tokens | Restore tokens |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in summary["runs"]:
        m = run["metrics"]
        values = (f"{m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p50']:.3f} | {m['ttft_ms']['p99']:.3f} | "
                  f"{m['slo_goodput_rps']:.6f} | {m['active_token_total']} | {run.get('restore_tokens')}" if m else
                  "unavailable | unavailable | unavailable | unavailable | unavailable | unavailable")
        lines.append(f"| {run['measurement']} | {run['arm']} | {run['status']} | {values} |")
    lines += ["", "Posterior improvements by control: " + json.dumps(summary["comparisons"]),
        "Frequency improvements by historical control: " + json.dumps(summary.get("frequency_comparisons")),
        "Output token differences (no precision certification): " + json.dumps(summary["output_token_mismatches"]), ""]
    for run in summary["runs"]:
        lines += [run["comparison_key"] + ": " + run["path"], "",
            "Mode provenance: " + run["demand_mode"] + "; exact per-rank reports/traces in comparison.json.",
            "CPU management and solver: " + json.dumps(run.get("cpu_management")),
            "Issues: " + json.dumps(run["issues"]), ""]
    lines += ["Source manifests, snapshot hashes, raw evidence hashes, storage accounting and report fields are retained in comparison.json.",
              "", *["- " + s for s in LIMITS], "", "Issues: " + json.dumps(summary["issues"])]
    return "\n".join(lines) + "\n"


def save_new(path, payload):
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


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
