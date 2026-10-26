"""CPU-only receipt and request analysis of one frozen-best plain replay.

No serving modules are imported. Historical runs are read-only. Missing optional
counter endpoints remain null; missing required inputs or main timers are errors.
"""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys


PROJECT = Path(os.path.abspath(__file__)).parents[3]
BASE = PROJECT / "codex_coding/results/v0.1.20.65"
HISTORY = BASE / "snapshot_assembly_profile_20261023_r1"
REFERENCES = {
    "historical_frozen_93.339": (HISTORY, "plain"),
    "historical_ready_94.256": (BASE / "ready_prefix_inheritance_e2e_20261023_r1", "candidate"),
    "previous_baseline_100.404": (BASE / "group_rows_key_rebind_e2e_20261023_r1", "baseline"),
    "previous_candidate_108.952": (BASE / "group_rows_key_rebind_e2e_20261023_r1", "candidate"),
}
MODULES = ("factor_reclaim_value", "reclaim_group_reuse", "reclaim_tree_facts")
INPUT_FIELDS = ("source_original_index", "original_index", "rid", "family", "family_ordinal",
                "role", "endpoint", "suffix_tokens", "prompt_tokens", "sampling_params",
                "stream", "arrival_offset_s")
TIMERS = ("prepare_ms", "restore_ms", "publish_ms", "reclaim_ms",
          "tree_intervals.candidate_maintenance_ms", "reclaim_value.refresh_ms",
          "reclaim_value.snapshot_ms", "reclaim_value.records_capture_ms")
COUNTS = ("captured_tokens", "restored_requests", "replay_tokens", "published", "evicted",
          "reclaim_calls", "reclaim_scopes", "reclaim_freed_tokens", "native_integer_hash_calls",
          "native_integer_hash_tokens", "native_integer_hash_boundary_calls",
          "native_integer_hash_restore_calls", "native_integer_hash_ready_calls",
          "tree_intervals.candidate_updates", "reclaim_tree_facts.reclaim_tree_full_builds",
          "reclaim_tree_facts.reclaim_tree_local_static_captures",
          "reclaim_tree_facts.reclaim_tree_lightweight_withdraw_reuses",
          "reclaim_value.identity_hashes", "reclaim_value.snapshot_captures",
          "reclaim_value.records_full_scans", "reclaim_value.records_capture_visits",
          "reclaim_value.reclaim_reuse_group_hits", "reclaim_value.reclaim_reuse_group_misses",
          "reclaim_value.reclaim_reuse_groups_rebuilt",
          "reclaim_value.lightweight_withdraw_group_rows_reuses")
SECTIONS = ("tree_intervals", "reclaim_tree_facts", "reclaim_value", "candidate_table",
            "reclaim_static_facts")
PROBE_PATTERNS = ("source_mapped*", "assembly_rank*", "group_carry_regression_rank*",
                  "*probe*", "native_sequence_phase*", "identity_residual_phase*", "topology_owner*")
LIMITS = [
    "One plain replay; all reference runs are historical, not contemporary causal controls.",
    "SPC State-only with the same configuration and contemporary measurement is missing; no other budget substitutes.",
    "Rank-local nested timers are inclusive and non-additive; neither ranks nor nested stages are summed.",
    "Missing counter endpoints are null, never inferred zero. Stop values remain available for sparse counters.",
    "Discrete rank checks cover both available deltas and stop endpoints, and report all disagreements.",
    "Input equality does not imply equal asynchronous cache trajectories. Output/cache differences are retained, not precision certification.",
    "Frozen source hashes authenticate archived bytes, not a fresh audit of Python loader execution; runtime receipts provide the recorded load identity.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    require(path.name != "summary.json", f"Refuse run summary: {path}")
    with path.open() as stream:
        return json.load(stream)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get(obj, dotted):
    for key in dotted.split("."):
        require(isinstance(obj, dict) and key in obj, f"Missing required field: {dotted}")
        obj = obj[key]
    return obj


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"Invalid numeric field: {label}")
    return value


def finite_json(value):
    if isinstance(value, dict):
        for child in value.values():
            finite_json(child)
    elif isinstance(value, list):
        for child in value:
            finite_json(child)
    elif type(value) is float:
        require(math.isfinite(value), "Nonfinite JSON number")


def manifest(arm, config):
    hashes = get(config, "source_hashes")
    require(isinstance(hashes, dict) and hashes, f"Empty source manifest: {arm}")
    for filename, expected in hashes.items():
        source = Path(filename)
        require(source.is_absolute(), f"Nonabsolute manifest source: {source}")
        frozen = arm / "sources" / source.relative_to(PROJECT)
        require(sha(frozen) == expected, f"Frozen source hash mismatch: {frozen}")
    return dict(entries=len(hashes), all_frozen_copies_verified=True,
                configuration_sha256=sha(arm / "configuration.json"))


def receipts(arm, config):
    contract = read(arm / "profile_contract.json")
    files = {"configuration": "configuration.json", "arrival": "arrival_contract.json",
             "parent": "parent_configuration.json", "model": "model_location_receipt.json"}
    result = {}
    for key, filename in files.items():
        actual = sha(arm / filename)
        require(actual == get(contract, key), f"Receipt hash mismatch: {arm / filename}")
        result[filename] = actual
    require(sha(arm / "engine.patch") == get(config, "engine_tracked_diff_sha256"),
            f"Engine patch receipt mismatch: {arm}")
    result["engine.patch"] = sha(arm / "engine.patch")
    result["source_manifest"] = manifest(arm, config)
    return result


def load_arm(root, arm_name, single=False):
    arm = root / arm_name
    status = read(root / "status.json")
    require(get(status, "status") == "complete", f"Incomplete run: {root}")
    completed = get(status, "completed")
    require(isinstance(completed, list), f"Invalid completed list: {root}")
    selected = [row for row in completed if get(row, "arm") == arm_name]
    require(len(selected) == 1, f"Missing/duplicate completed arm: {arm}")
    if single:
        require(len(completed) == 1 and arm_name == "plain", "Replay must have only one plain arm")
    metrics = get(selected[0], "metrics")
    local = read(arm / "status.json")
    require(get(local, "status") == "complete" and get(local, "receipts_verified") is True,
            f"Arm did not finish receipt validation: {arm}")
    require(get(local, "metrics") == metrics, f"Arm/root metrics differ: {arm}")
    lane = arm / "rate8/full_factor_r1/state_plain"
    validation = read(lane.parent / "validation.json")
    require(get(validation, "status") == "passed" and get(validation, "metrics") == metrics,
            f"Validation metrics differ: {arm}")
    config = read(arm / "configuration.json")
    require(get(config, "source_mapped_diagnostic") is False, f"Diagnostic arm: {arm}")
    require(get(config, "requests") == get(metrics, "requests") == get(metrics, "ttft_ms.n") == 132,
            f"Expected 132 requests: {arm}")
    require(get(config, "tp") == 4 and get(config, "gpus") == [4, 5, 6, 7]
            and get(config, "rate") == 8 and get(config, "arrival_seed") == 25402,
            f"Wrong resources or arrivals: {arm}")
    for key in ("mean", "p50", "p99", "max"):
        number(get(metrics, "ttft_ms." + key), key)
    require(metrics["ttft_ms"]["mean"] > 0, f"Nonpositive TTFT mean: {arm}")
    receipt = receipts(arm, config)
    arrival = read(arm / "arrival_contract.json")
    require(get(arrival, "input") == get(config, "input") and get(arrival, "rate") == 8
            and get(arrival, "seed") == 25402 and len(get(arrival, "offsets")) == 132,
            f"Arrival/config mismatch: {arm}")
    # Verify prompt bytes using the authenticated workload, not only prompt lengths.
    workload_source = Path(config["input"])
    workload_path = arm / "sources" / workload_source.relative_to(PROJECT)
    require(sha(workload_path) == get(config, "input_sha256"), f"Workload hash mismatch: {arm}")
    workload = read(workload_path)
    jobs = {get(job, "source_original_index"): job for job in get(workload, "jobs")}
    require(len(jobs) == len(workload["jobs"]) == 132, f"Invalid workload indexing: {arm}")
    requests = {}
    with (lane / "requests.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            finite_json(row)
            for key in INPUT_FIELDS + ("ttft_ms", "cached_tokens", "output_token_ids"):
                get(row, key)
            index = row["source_original_index"]
            require(type(index) is int and index in jobs and index not in requests,
                    f"Unknown/duplicate source_original_index: {arm}: {index}")
            job = jobs[index]
            for key in ("original_index", "family", "family_ordinal", "role", "endpoint", "suffix_tokens"):
                require(row[key] == get(job, key), f"Workload mismatch: {arm}: {index}/{key}")
            tokens = get(job, "tokens")
            require(isinstance(tokens, list) and all(type(t) is int for t in tokens), "Invalid prompt tokens")
            require(row["prompt_tokens"] == len(tokens), f"Prompt length mismatch: {index}")
            ordinal = row["original_index"]
            require(type(ordinal) is int and 0 <= ordinal < 132, "Invalid original_index")
            require(row["rid"] == f"life_state_{ordinal}" and row["stream"] is True
                    and row["sampling_params"] == {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}
                    and row["arrival_offset_s"] == arrival["offsets"][ordinal], f"Request contract mismatch: {index}")
            require(number(row["ttft_ms"], "ttft_ms") >= 0 and type(row["cached_tokens"]) is int
                    and 0 <= row["cached_tokens"] <= row["prompt_tokens"], f"Invalid result: {index}")
            require(isinstance(row["output_token_ids"], list)
                    and all(type(t) is int for t in row["output_token_ids"]), f"Invalid output: {index}")
            row["prompt_sha256"] = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
            requests[index] = row
    require(len(requests) == 132 and {r["original_index"] for r in requests.values()} == set(range(132)),
            f"Incomplete request set: {arm}")
    require(abs(statistics.mean(row["ttft_ms"] for row in requests.values()) - metrics["ttft_ms"]["mean"]) < 1e-6,
            f"TTFT mean mismatch: {arm}")
    for field, aggregate in (("cached_tokens", "cached_token_total"), ("prompt_tokens", "prompt_token_total")):
        require(sum(row[field] for row in requests.values()) == get(metrics, aggregate), f"Total mismatch: {aggregate}")
    probes = [str(path.relative_to(lane)) for pattern in PROBE_PATTERNS for path in lane.rglob(pattern)]
    require(not probes, f"Unexpected probe files: {probes}")
    receipt["no_probe_files"] = True
    receipt["workload_sha256"] = sha(workload_path)
    return dict(root=str(root), arm=str(arm), lane=lane, config=config, metrics=metrics,
                requests=requests, receipts=receipt, arrival=arrival)


def validate_frozen(current, historical, smoke):
    old, new = historical["config"], current["config"]
    a, b = deepcopy(old), deepcopy(new)
    old_hashes, new_hashes = a.pop("source_hashes"), b.pop("source_hashes")
    frozen = b.pop("frozen_best_replay", None)
    old_argv, new_argv = a["launch_templates"]["full_factor"]["argv"], b["launch_templates"]["full_factor"]["argv"]
    require(len(old_argv) >= 2 and len(new_argv) == len(old_argv), "Invalid launcher argv")
    launchers = dict(historical=old_argv[1], current=new_argv[1])
    new_argv[1] = old_argv[1]
    require(a == b, "Configuration differs beyond frozen_best_replay/source manifest/argv[1]")
    if smoke:
        require(new == old, "Historical smoke input changed")
        return dict(historical_self_comparison=True, launch_templates_equal_except_argv1=True,
                    replay_metadata_validation="not exercised by historical smoke", launchers=launchers)
    require(launchers["current"] == str(PROJECT / "codex_coding/src/v0.1.20.65/launch_frozen_best_replay.py"),
            "Unexpected frozen replay launcher")
    require(isinstance(frozen, dict) and get(frozen, "parent") == historical["arm"]
            and get(frozen, "diagnostic") is False, "Wrong frozen replay metadata")
    modules = get(frozen, "modules")
    require(set(modules) == set(MODULES), "Wrong frozen module selection")
    selected = {str(PROJECT / "codex_coding/src/v0.1.20.62" / (name + ".py")) for name in MODULES}
    require(set(old_hashes) <= set(new_hashes), "Historical manifest entries removed")
    changed = {path for path in old_hashes if old_hashes[path] != new_hashes[path]}
    require(changed <= selected, f"Unapproved source manifest drift: {changed - selected}")
    for name, info in modules.items():
        source = str(PROJECT / "codex_coding/src/v0.1.20.62" / (name + ".py"))
        path = Path(historical["arm"]) / "sources" / Path(source).relative_to(PROJECT)
        require(get(info, "path") == str(path) and get(info, "sha256") == old_hashes[source]
                and sha(path) == info["sha256"] and new_hashes[str(path)] == info["sha256"],
                f"Frozen module mismatch: {name}")
    additions = {str(PROJECT / "codex_coding/src/v0.1.20.65" / filename) for filename in
                 ("launch_frozen_best_replay.py", "run_frozen_best_replay.py", "test_frozen_best_replay.py")}
    additions.update(info["path"] for info in modules.values())
    require(set(new_hashes) - set(old_hashes) == additions, "Unexpected manifest additions")
    drift = get(frozen, "current_workspace_sources")
    require(len(drift) == 3 and {get(row, "source") for row in drift} == selected, "Incomplete source drift receipts")
    for row in drift:
        info = modules[Path(row["source"]).stem]
        require(get(row, "current_sha256") == new_hashes[row["source"]]
                and get(row, "effective_source") == info["path"]
                and get(row, "effective_sha256") == info["sha256"], "Source drift receipt mismatch")
    for filename in ("arrival_contract.json", "engine.patch", "model_location_receipt.json"):
        require(current["receipts"][filename] == historical["receipts"][filename], f"Historical receipt changed: {filename}")
    require(current["receipts"]["parent_configuration.json"] == historical["receipts"]["configuration.json"],
            "Replay parent receipt mismatch")
    return dict(launch_templates_equal_except_argv1=True, launchers=launchers, metadata=frozen,
                changed_workspace_manifest_entries=sorted(changed), added_manifest_entries=sorted(additions),
                effective_modules_match_historical=True)


def numeric_fields(snapshot):
    result = {key: value for key, value in snapshot.items() if type(value) in (int, float)}
    for section in SECTIONS:
        for key, value in get(snapshot, section).items():
            if type(value) in (int, float):
                result[section + "." + key] = value
    return result


def rank_data(arm, require_replay):
    values = {}
    for rank in range(4):
        phases = []
        for phase in ("start", "stop"):
            snapshot = read(arm["lane"] / f"memory_rank{rank}_{phase}.json")
            require(get(snapshot, "rank") == rank and get(snapshot, "method") == "full_factor", "Wrong rank/method")
            require("source_mapped_profile" not in snapshot and not snapshot.get("topology_owner_profile", {}).get("enabled", False),
                    "Unexpected runtime profiling")
            for flag in ("ready_prefix_inheritance", "native_sequence_identity", "lightweight_split_publish",
                         "lightweight_withdraw_delta", "native_information_reuse"):
                require(get(snapshot, flag + ".enabled") is True, f"Historical control disabled: {flag}")
            for flag in ("withdraw_fact_count_fix", "cross_transaction_group_rows", "group_rows_key_rebind"):
                require(not snapshot.get(flag, {}).get("enabled", False), f"Later feature enabled: {flag}")
            if require_replay:
                for key in ("parent", "diagnostic", "modules"):
                    require(get(snapshot, "frozen_best_replay." + key) == arm["config"]["frozen_best_replay"][key],
                            f"Runtime receipt mismatch: rank{rank}/{phase}/{key}")
            full = get(snapshot, "full_factor")
            for name in TIMERS:
                require(number(get(full, name), name) >= 0, f"Negative timer: {name}")
            if phase == "stop":
                for name in COUNTS:
                    require(type(get(full, name)) is int, f"Invalid required count: {name}")
            phases.append(numeric_fields(full))
        start, stop = phases
        values[str(rank)] = {}
        for key in sorted(start.keys() | stop.keys()):
            first, last = start.get(key), stop.get(key)
            for value in (first, last):
                if value is not None:
                    number(value, key)
            is_time = key.endswith("_ms")
            values[str(rank)][key] = dict(start=first, stop=last,
                delta=last - first if first is not None and last is not None else None,
                kind="gauge_ms" if key == "reclaim_value.last_snapshot_ms" else "time_ms" if is_time
                else "discrete" if all(type(v) is int for v in (first, last) if v is not None) else "numeric",
                availability="both" if first is not None and last is not None else "missing_start" if first is None else "missing_stop")
        for key in TIMERS:
            require(values[str(rank)][key]["delta"] >= 0, f"Timer decreased: rank{rank}/{key}")
    checks = {}
    names = set().union(*(fields.keys() for fields in values.values()))
    for name in sorted(names):
        rows = [values[str(rank)].get(name) for rank in range(4)]
        if not all(row and row["kind"] == "discrete" for row in rows):
            continue
        check = {}
        for endpoint in ("start", "stop", "delta"):
            observed = [row[endpoint] for row in rows]
            complete = all(value is not None for value in observed)
            check[endpoint] = dict(values=observed, available=complete,
                                   consistent=len(set(observed)) == 1 if complete else None)
        checks[name] = check
    mismatches = {key: check for key, check in checks.items()
                  if any(part["consistent"] is False for part in check.values())}
    return dict(ranks=values, discrete_rank_checks=checks, rank_disagreements=mismatches,
                all_available_discrete_counts_consistent=not mismatches)


def join_requests(current, historical, label):
    require(current["requests"].keys() == historical["requests"].keys(), f"Request keys differ: {label}")
    require(current["arrival"] == historical["arrival"], f"Arrival contract differs: {label}")
    rows = []
    for index in sorted(current["requests"]):
        old, new = historical["requests"][index], current["requests"][index]
        for key in INPUT_FIELDS + ("prompt_sha256",):
            require(old[key] == new[key], f"Input differs: {label}/{index}/{key}")
        rows.append(dict(reference=label, source_original_index=index, rid=new["rid"],
            original_index=new["original_index"], prompt_sha256=new["prompt_sha256"],
            reference_ttft_ms=old["ttft_ms"], current_ttft_ms=new["ttft_ms"],
            delta_ms=new["ttft_ms"] - old["ttft_ms"], reference_cached_tokens=old["cached_tokens"],
            current_cached_tokens=new["cached_tokens"], cached_delta=new["cached_tokens"] - old["cached_tokens"],
            reference_output=old["output_token_ids"], current_output=new["output_token_ids"],
            output_equal=old["output_token_ids"] == new["output_token_ids"]))
    return dict(input_equal=True, requests=rows, count=len(rows), faster=sum(row["delta_ms"] < 0 for row in rows),
                slower=sum(row["delta_ms"] > 0 for row in rows),
                unchanged=sum(row["delta_ms"] == 0 for row in rows),
                mean_delta_ms=statistics.mean(row["delta_ms"] for row in rows),
                output_differences=[row for row in rows if not row["output_equal"]],
                cache_differences=[row for row in rows if row["cached_delta"]],
                top10_absolute_delta=sorted(rows, key=lambda row: (-abs(row["delta_ms"]), row["source_original_index"]))[:10])


def fmt(value):
    return "missing" if value is None else f"{value:.3f}" if type(value) is float else str(value)


def report(summary):
    lines = ["# Frozen best plain replay", "", f"Run: `{summary['run_dir']}`", "",
        f"Historical self-comparison CPU smoke: {summary['historical_smoke_only']}.", "",
        "Qwen3.5-35B-A3B; ToolMind132; 8 req/s; seed25402; TP4/GPU4-7; one round; "
        "shared State/Factor272 equivalents, Factor34816 token handle capacity, local4; max-running8; async linear_hull/leftsnap.", "",
        "SPC State-only, same configuration and contemporary measurement: **missing**. No other budget is substituted.", "",
        "All improvements below are numeric historical comparisons, not same-round causal improvements.", "",
        "| Measurement | Mean TTFT ms | p50 | p99 | max | Historical improvement % |",
        "|---|---:|---:|---:|---:|---:|"]
    current = summary["metrics"]["ttft_ms"]
    lines.append(f"| Current plain | {current['mean']:.3f} | {current['p50']:.3f} | {current['p99']:.3f} | {current['max']:.3f} | - |")
    for label, context in summary["historical_timing_context"].items():
        metric = context["metrics"]["ttft_ms"]
        lines.append(f"| {label} (historical) | {metric['mean']:.3f} | {metric['p50']:.3f} | {metric['p99']:.3f} | {metric['max']:.3f} | {context['numeric_improvement_percent']:.3f} |")
    lines += ["", "## Historical frozen plain versus current plain only", "",
        "Each entry is rank-local stop minus start. Nested times and ranks must not be added.", "",
        "| Timer | Historical ranks 0/1/2/3 ms | Current ranks 0/1/2/3 ms |", "|---|---|---|"]
    ranks = summary["rank_comparison"]
    names = sorted(set().union(*(data["ranks"]["0"].keys() for data in ranks.values())))
    for name in names:
        if not name.endswith("_ms") or name == "reclaim_value.last_snapshot_ms":
            continue
        cells = [" / ".join(fmt(data["ranks"][str(rank)].get(name, {}).get("delta")) for rank in range(4)) for data in ranks.values()]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines += ["", "Missing optional timer endpoints remain missing; the eight required main timers are checked strictly.", "",
        "| Discrete counter/gauge | Historical rank0 start -> stop (delta) | Current rank0 start -> stop (delta) | Historical/current four-rank stop consistency |",
        "|---|---|---|---|"]
    for name in names:
        entries = [data["ranks"]["0"].get(name) for data in ranks.values()]
        if not all(entry and entry["kind"] == "discrete" for entry in entries):
            continue
        cells = [f"{fmt(row['start'])} -> {fmt(row['stop'])} ({fmt(row['delta'])})" for row in entries]
        equality = [str(data["discrete_rank_checks"].get(name, {}).get("stop", {}).get("consistent", "missing")) for data in ranks.values()]
        lines.append(f"| {name} | {' | '.join(cells)} | {' / '.join(equality)} |")
    for label, data in ranks.items():
        lines += ["", f"{label}: available discrete counts consistent across four ranks: "
                  f"{data['all_available_discrete_counts_consistent']}; disagreements: {len(data['rank_disagreements'])}."]
        for name, mismatch in data["rank_disagreements"].items():
            lines.append(f"- {name}: {json.dumps(mismatch, sort_keys=True)}")
    lines += ["", "## Request differences", "", "Delta = current minus historical TTFT; all 132 requests per reference remain in JSON/CSV."]
    for label, joined in summary["request_comparisons"].items():
        lines += ["", f"### {label} (historical, not same-round)", "",
            f"Inputs equal: {joined['input_equal']}; requests {joined['count']}; faster/slower/unchanged "
            f"{joined['faster']}/{joined['slower']}/{joined['unchanged']}; cache differences {len(joined['cache_differences'])}; "
            f"output differences {len(joined['output_differences'])}.", "",
            "| Top10 absolute delta: rid | Source index | Historical TTFT | Current TTFT | Delta ms | Cache delta | Output equal |",
            "|---|---:|---:|---:|---:|---:|---|"]
        for row in joined["top10_absolute_delta"]:
            lines.append(f"| {row['rid']} | {row['source_original_index']} | {row['reference_ttft_ms']:.3f} | {row['current_ttft_ms']:.3f} | {row['delta_ms']:+.3f} | {row['cached_delta']} | {row['output_equal']} |")
    lines += ["", "## Receipts", "", "Configuration/arrival/parent/model/engine patch hashes and every frozen source-manifest copy verified.", "",
        f"Frozen contract: `{json.dumps(summary['frozen_contract'], sort_keys=True)}`", "",
        "source_mapped_diagnostic=false; no probe files in any analyzed plain/request lane.", "",
        "## Limits", "", *["- " + note for note in summary["limits"]], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Override output for read-only historical CPU smoke")
    args = parser.parse_args()
    # Preserve lexical project paths used in authenticated receipts (archives may be symlinked).
    root = Path(os.path.abspath(args.run_dir))
    output = Path(os.path.abspath(args.output_dir)) if args.output_dir else root / "analysis"
    smoke = root.resolve() == HISTORY.resolve()
    if smoke:
        require(args.output_dir is not None, "Historical CPU smoke requires --output-dir")
    for historical_root, _ in REFERENCES.values():
        require(not output.resolve().is_relative_to(historical_root.resolve()), "Refuse writes into historical data")
    historical = {label: load_arm(path, arm) for label, (path, arm) in REFERENCES.items()}
    frozen = historical["historical_frozen_93.339"]
    current = frozen if smoke else load_arm(root, "plain", single=True)
    contract = validate_frozen(current, frozen, smoke)
    rank_comparison = {"historical_frozen_plain": rank_data(frozen, False),
                       "current_plain": rank_data(current, not smoke)}
    joined = {label: join_requests(current, arm, label) for label, arm in historical.items()}
    timing = {label: dict(root=arm["root"], arm=arm["arm"], metrics=arm["metrics"], historical=True,
        same_round_causal_comparison=False,
        numeric_improvement_percent=100 * (arm["metrics"]["ttft_ms"]["mean"] - current["metrics"]["ttft_ms"]["mean"])
        / arm["metrics"]["ttft_ms"]["mean"]) for label, arm in historical.items()}
    summary = dict(run_dir=str(root), historical_smoke_only=smoke, metrics=current["metrics"],
        frozen_contract=contract, historical_timing_context=timing, rank_comparison=rank_comparison,
        request_comparisons=joined, receipts={"current": current["receipts"],
            **{label: arm["receipts"] for label, arm in historical.items()}},
        spc_state_only=dict(status="missing", same_configuration_contemporary=False, substituted=False), limits=LIMITS)
    finite_json(summary)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    rows = [row for comparison in joined.values() for row in comparison["requests"]]
    with (output / "request_deltas.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, list) else value
                             for key, value in row.items()})
    (output / "report.md").write_text(report(summary))
    print(json.dumps(dict(output_dir=str(output), historical_smoke_only=smoke, joined_rows=len(rows),
                          current_mean_ttft_ms=current["metrics"]["ttft_ms"]["mean"])))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"Analysis refused: {error}", file=sys.stderr)
        sys.exit(1)
