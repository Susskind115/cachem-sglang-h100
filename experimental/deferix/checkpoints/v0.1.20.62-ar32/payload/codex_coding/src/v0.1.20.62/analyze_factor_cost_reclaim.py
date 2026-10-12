"""CPU-only cost reclaim analysis against explicitly historical matched r2 controls."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import analyze_factor_reclaim_minimal as previous
from analyze_toolmind_four_family import check, read, sha

ROOT = previous.ROOT
HERE = Path(__file__).resolve().parent
HISTORICAL = ROOT / "codex_coding/results/v0.1.20.62/toolmind_four_family_reclaim32768_r2"
BASE = HISTORICAL.with_name("cost32768_r1")
ARMS = ("spc_state_only", "full_factor_lru", "full_factor_cost")
MUTABLE_SOURCES = tuple(str(p) for p in (
    HERE.parent / "v0.1.20.61/full_factor_cache.py",
    HERE / "full_factor_paged_cache.py", HERE / "full_factor_prefix_reclaim.py",
    HERE / "launch_toolmind_paged_full.py"))
REQUIRED_SOURCES = MUTABLE_SOURCES + tuple(str(HERE / name) for name in (
    "factor_reclaim_candidates.py", "factor_reclaim_value.py", "full_factor_cost_reclaim.py",
    "run_factor_cost_reclaim.py", "analyze_factor_cost_reclaim.py",
    "analyze_factor_reclaim_minimal.py", "analyze_toolmind_four_family.py",
    "analyze_toolmind_branch_serving.py", "analyze_prefill_admission.py"))
MATCHED_KEYS = ("model", "tp", "gpus", "requests", "rate", "rounds", "arrival_seed",
    "input", "input_sha256", "workload_contract", "warmup_shapes", "chunked_prefill_size",
    "prefill_graph_max_tokens", "state_to_factor_tokens", "state_equivalent_budget",
    "factor_token_capacity", "prefill_cost", "restore_cost", "engine_head", "engine_tracked_diff_sha256")


def historical_contract(base):
    check(base.resolve() == HISTORICAL, "Only matched reclaim32768_r2 history is supported")
    config, jobs, offsets = previous.contract(base)
    check(config["model"] == "Qwen3.5-35B-A3B" and config["gpus"] == [4, 5, 6, 7], "Wrong model/GPUs")
    return config, jobs, offsets


def normalized(receipt, actual=False):
    argv, env = list(receipt["argv"]), dict(receipt["environment"])
    argv[argv.index("--port") + 1] = "PORT"
    for key in ("LIFECYCLE_OUTPUT", "LIFECYCLE_REQUESTS", "FULL_FACTOR_RECLAIM_MODE"):
        env.pop(key, None)
    return argv, env


def contract(base, old, jobs, offsets, verify_live=False):
    config = read(base / "configuration.json")
    check(all(config[k] == old[k] for k in MATCHED_KEYS), "Frozen configuration/model/arrival/capacity/engine changed")
    check(read(base / "arrival_contract.json") == read(HISTORICAL / "arrival_contract.json"), "Arrival bytes/offsets changed")
    check(Path(config["historical_reference"]).resolve() == HISTORICAL, "Wrong historical reference")
    check(config["historical_contract_sha256"] == sha(HISTORICAL / "configuration.json") and
          config["historical_arrival_sha256"] == sha(HISTORICAL / "arrival_contract.json"), "Historical contract changed")
    check(set(config["methods"]) == set(config["launch_templates"]) == set(ARMS), "Wrong available arms")
    selected = config["selected_arms"]
    check(selected and len(set(selected)) == len(selected) and set(selected) <= set(ARMS) and
          config["serial_order"] == selected, "Invalid selected/serial arms")
    sources = config["source_hashes"]
    check(set(REQUIRED_SOURCES) <= set(sources) and set(old["source_hashes"]) <= set(sources), "Incomplete source manifest")
    check(all(sources[p] == digest for p, digest in old["source_hashes"].items() if p not in MUTABLE_SOURCES),
          "Sources changed outside reclaim scope")
    for arm in ARMS:
        origin = ARMS[0] if arm == ARMS[0] else "full_factor_lru"
        mode = "cost" if arm == "full_factor_cost" else "whole"
        spec = config["methods"][arm]
        expected = dict(old["methods"][origin], reclaim_strategy=mode)
        check(spec == expected, f"{arm}: policy/capacity changed")
        receipt = config["launch_templates"][arm]
        check(normalized(receipt) == normalized(old["launch_templates"][origin]), f"{arm}: frozen launch changed")
        check(receipt["environment"]["FULL_FACTOR_RECLAIM_MODE"] == mode and
              receipt["experiment_sources"] == sources, f"{arm}: reclaim mode/source manifest")
    if verify_live:
        for p, digest in sources.items():
            check(sha(Path(p)) == digest, f"Source changed after preparation: {p}; use a fresh tag")
    check(len(jobs) == len(offsets) == 132, "Wrong workload count")
    return config


def finite_nonnegative(value, label):
    if isinstance(value, dict):
        for k, v in value.items():
            finite_nonnegative(v, f"{label}.{k}")
    elif isinstance(value, list):
        for v in value:
            finite_nonnegative(v, label)
    elif type(value) in (int, float):
        check(math.isfinite(value) and value >= 0, f"{label}: nonfinite/negative statistic")


def cost_audit(factor):
    stats = factor["cost_reclaim"]
    check(factor["reclaim_strategy"] == "maintained_marginal_cost", "Wrong live cost cache")
    for key in ("maintenance_ms", "selection_ms", "actions_executed", "ownership_fallbacks",
                "selection_calls", "maintenance_calls", "actual_freed_pages", "action_failures"):
        check(key in stats, f"Missing cost_reclaim.{key}")
    table, value, events = (factor[k] for k in ("reclaim_candidate_table", "reclaim_value", "cost_reclaim_events"))
    finite_nonnegative(dict(cost_reclaim=stats, reclaim_candidate_table=table, reclaim_value=value), "stats")
    check(len(events) <= 256, "Cost trace exceeds inherited bound")
    for event in events:
        finite_nonnegative(event, "cost_reclaim_events")
        check(event["required_pages"] > 0 and event["keep_tokens"] % 16 == 0, "Invalid reclaim action")
        if event["succeeded"]:
            check(event["actual_pages"] > 0 or event["ownership_fallback"] or event.get("deferred"), "Successful action made no progress")
        if not event["ownership_fallback"] and event["succeeded"] and not event.get("deferred"):
            check(event["actual_pages"] == event["expected_pages"], "Actual/expected page yield differs")
    total = stats["actions_executed"] + stats["action_failures"]
    check(total >= len(events) and stats["actions_executed"] <= stats["selection_calls"], "Progress counters disagree")
    complete = total == len(events)
    if complete:
        check(sum(e["succeeded"] for e in events) == stats["actions_executed"] and
              sum(e["actual_pages"] for e in events if e["succeeded"]) == stats["actual_freed_pages"], "Trace totals disagree")
    return dict(cost_reclaim=stats, reclaim_candidate_table=table, reclaim_value=value,
        reclaim_deferred_candidate_table=factor.get("reclaim_deferred_candidate_table"),
        cost_reclaim_events=events, finite_progress=dict(completed_requests=132, finite_counters=True,
            trace_complete=complete, unlogged_actions=total-len(events),
            physical_progress_events=sum(e["actual_pages"] > 0 for e in events),
            ownership_only_progress_events=sum(e["succeeded"] and e["actual_pages"] == 0 for e in events),
            limitation="Observed completion and bounded trace; no proof over all possible workloads."))


def analyze(base, config, arm, jobs, offsets, measurement):
    run, rows = previous.analyze(base, arm, config["methods"][arm], jobs, offsets)
    run["measurement"] = measurement
    if rows is None:
        return run, rows
    try:
        launch = run["launch"]
        check(launch["experiment_sources"] == config["source_hashes"], f"{arm}: recorded sources differ")
        check(normalized(launch) == normalized(config["launch_templates"][arm]), f"{arm}: actual launch differs")
        check(launch["environment"]["FULL_FACTOR_RECLAIM_MODE"] == config["methods"][arm]["reclaim_strategy"], "Live mode differs")
        check(launch["environment"]["LIFECYCLE_REQUESTS"] == "132", "Wrong live request count")
        warmup = read(base / "rate8" / f"{arm}_r1/execution_warmup.json")
        check(warmup["shapes"] == config["warmup_shapes"], "Warmup shapes differ")
        run["allocator_no_readers"] = {}
        run["cost_stats_by_rank"] = {}
        for edge, snapshots in run["memory"].items():
            for snap in snapshots:
                if arm != ARMS[0]:
                    shared = snap["shared_storage"]
                    check(shared["same_raw_and_state_storage"] and shared["protected_state_slots"] == 16 and
                          shared["factor_page_capacity"] == 2048 and shared["page_tokens"] == 16, "Shared arena changed")
                    check(shared["ownership"]["reader_refs"] == 0, "Outstanding allocator readers")
                    check(snap["full_factor"]["chunk_continuations"] == 0, "Unfinished Factor continuation")
                    run["allocator_no_readers"][f"rank{snap['rank']}_{edge}"] = shared["ownership"]
                    if edge == "stop" and arm == "full_factor_cost":
                        run["cost_stats_by_rank"][str(snap["rank"])] = cost_audit(snap["full_factor"])
        if arm == "full_factor_cost":
            traces = [s["cost_reclaim_events"] for s in run["cost_stats_by_rank"].values()]
            check(all(trace == traces[0] for trace in traces), "TP cost action traces disagree")
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError) as error:
        run.update(status="invalid", metrics=None)
        run["issues"].append(f"{type(error).__name__}: {error}")
        rows = None
    return run, rows


def summarize(base, check_structure=False):
    old, jobs, offsets = historical_contract(HISTORICAL)
    config = None if base == HISTORICAL else contract(base, old, jobs, offsets, verify_live=check_structure)
    summary = dict(status="incomplete_measurement", configuration=config,
        historical_reference=str(HISTORICAL), runs=[], comparisons={}, output_token_mismatches={}, issues=[])
    pairs = {}
    for arm in previous.ARMS:
        key = f"historical/{arm}"
        run, pairs[key] = analyze(HISTORICAL, old, arm, jobs, offsets, "historical")
        summary["runs"].append(dict(run, comparison_key=key))
    if config:
        for arm in config["selected_arms"]:
            key = f"current/{arm}"
            run, pairs[key] = analyze(base, config, arm, jobs, offsets, "current")
            summary["runs"].append(dict(run, comparison_key=key))
    current = [r for r in summary["runs"] if r["measurement"] == "current"]
    valid = [r for r in current if r["metrics"]]
    for left, right in zip(valid, valid[1:]):
        check(left["timing"]["lifecycle_stop_ns"] < right["timing"]["lifecycle_start_ns"] and
              left["timing"]["last_finish_s"] < right["timing"]["first_send_s"], "Current serial windows overlap")
    candidate = next((r for r in valid if r["arm"] == "full_factor_cost"), None)
    if candidate:
        for control in summary["runs"]:
            if control is candidate or not control["metrics"]:
                continue
            key = control["comparison_key"]
            summary["comparisons"][key] = previous.improvement(control["metrics"], candidate["metrics"])
            different = [a["original_index"] for a, b in zip(pairs[key], pairs["current/full_factor_cost"])
                         if a["output_token_ids"] != b["output_token_ids"]]
            summary["output_token_mismatches"][key] = dict(pairs=132, count=len(different), indices=different,
                                                         precision_certified=False)
    historical_valid = all(r["metrics"] for r in summary["runs"] if r["measurement"] == "historical")
    if check_structure:
        check(historical_valid, "Historical raw structure validation failed: " + str(
            {r["arm"]: r["issues"] for r in summary["runs"] if r["measurement"] == "historical"}))
        summary["status"] = "structure_passed_candidate_unmeasured" if not candidate else "structure_passed"
    elif candidate and len(valid) == len(current) and historical_valid:
        summary["status"] = "complete"
    summary["limits"] = ["Historical controls are r2 measurements; current controls are separate if requested.",
        "Single 132-request trial; weak tail evidence and no stability certification.",
        "Actual goodput = count(real SSE TTFT <=500ms)/(last finish-first send).",
        "State temporal + Factor raw quotas matched; auxiliary memory/graphs separate.",
        "selection_ms includes maintenance; host timers are not additive TTFT components.",
        "Missing/failed/invalid candidates have null metrics; output mismatches are not precision certification."]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--check-structure", action="store_true", help="Read-only CPU smoke on historical raw data and prepared contract")
    parser.add_argument("--stdout", action="store_true", help="Print JSON without writing analysis artifacts")
    parser.add_argument("--output", type=Path, help="New analysis directory; existing directories are refused")
    args = parser.parse_args()
    if args.check_imports:
        check(not any(n == "torch" or n.startswith("sglang") for n in sys.modules), "GPU/server import")
        print("CPU-only imports passed")
        return 0
    try:
        summary = summarize(args.base.resolve(), args.check_structure)
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError) as error:
        summary = dict(status="invalid_contract", runs=[], issues=[f"{type(error).__name__}: {error}"])
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.stdout:
        print(payload, end="")
    elif args.check_structure:
        print(json.dumps(dict(status=summary["status"], issues=summary.get("issues", []),
            runs=[dict(arm=r["arm"], measurement=r["measurement"], status=r["status"], issues=r["issues"])
                  for r in summary["runs"]])))
    else:
        output = args.output or args.base / "analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir(parents=True, exist_ok=False)
        with (output / "summary.json").open("x") as stream:
            stream.write(payload)
        print(f"{summary['status']}: {output / 'summary.json'}")
        for r in summary["runs"]:
            m = r["metrics"]
            print(r["measurement"], r["arm"], r["status"],
                  json.dumps(dict(ttft_ms=m["ttft_ms"], goodput_actual500ms_rps=m["slo_goodput_rps"]) if m else None))
    return 0 if summary["status"] in ("complete", "structure_passed", "structure_passed_candidate_unmeasured") else 1


if __name__ == "__main__":
    sys.exit(main())
