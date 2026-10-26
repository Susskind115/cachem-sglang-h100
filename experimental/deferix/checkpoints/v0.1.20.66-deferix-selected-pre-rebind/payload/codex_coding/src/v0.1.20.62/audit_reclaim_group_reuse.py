"""Read existing receipts only; no serving imports, tests, or measurements."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[3] / "codex_coding/results/v0.1.20.62/reclaim_group_reuse_r1"
OUT = BASE / "review"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(value, launch=False):
    result = deepcopy(value)
    target = result if launch else result["template"]
    argv = target["argv"]
    argv[argv.index("--factor-reclaim-group-reuse") + 1] = "<mode>"
    if launch:
        target["environment"]["LIFECYCLE_OUTPUT"] = "<run-output>"
    else:
        result["reclaim_group_reuse"] = "<mode>"
    return result


def numeric_deltas(start, stop, prefix=""):
    result = {}
    for key in start.keys() | stop.keys():
        a, b = start.get(key, 0), stop.get(key, 0)
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(a, dict) and isinstance(b, dict):
            result.update(numeric_deltas(a, b, path))
        elif type(a) in (int, float) and type(b) in (int, float):
            result[path] = b - a
    return result


summary = read(BASE / "analysis/summary.json")
contract = read(BASE / "contract.json")
report = {"scope": "First-stage group cost rows only; READY/tree/records/candidates fresh per capture/rebuild",
          "checks": {}, "runs": {}, "paired_output_diffs": [], "paired_counter_diffs": {}}
configs, launches, arrivals, request_contracts = [], [], [], []
source_failures, summary_failures = [], []
selected = {"snapshot_ms": "reclaim_value.snapshot_ms",
            "snapshot_captures": "reclaim_value.snapshot_captures",
            "maintenance_ms": "tree_intervals.candidate_maintenance_ms",
            "publish_ms": "publish_ms", "restored_tokens": "replay_tokens",
            "restored_requests": "restored_requests"}
input_fields = ("rid", "original_index", "source_original_index", "family", "family_ordinal",
                "role", "endpoint", "suffix_tokens", "prompt_tokens", "sampling_params",
                "stream", "arrival_offset_s")
outputs = {}
for mode in ("off", "on"):
    for index in (1, 2, 3):
        label = f"{mode}{index}"
        folder = BASE.parent / f"{BASE.name}_{label}"
        config = read(folder / "configuration.json")
        launch = read(folder / "state_plain/server/launch.json")
        configs.append(normalize(config))
        launches.append(normalize({k: launch[k] for k in ("argv", "environment", "experiment_sources")}, True))
        arrivals.append(sha(folder / "arrival_contract.json"))
        copied = 0
        for name, expected in config["sources"].items():
            current = Path(name)
            if not current.exists() or sha(current) != expected:
                source_failures.append([label, "current", name])
            snapshot = folder / "diagnostic_sources" / current.name
            if snapshot.exists():
                copied += 1
                if sha(snapshot) != expected:
                    source_failures.append([label, "snapshot", name])
        rows = read(folder / "state_plain/requests.json")
        outputs[label] = {r["rid"]: r["output_token_ids"] for r in rows}
        request_contracts.append([{k: row[k] for k in input_fields} for row in rows])
        item = {"source_count": len(config["sources"]), "copied_sources_verified": copied,
                "validation": read(folder / "validation.json")["status"],
                "warmup_rows": len(read(folder / "execution_warmup.json")["rows"]),
                "request_count": len(rows), "unique_rids": len(outputs[label]),
                "active_tokens": sum(r["prompt_tokens"] - r["cached_tokens"] for r in rows),
                "gpu_before": read(folder / "gpu_before.json"), "ranks": {}}
        recorded = summary["runs"][mode][index - 1]
        for rank in range(4):
            start, stop = [read(folder / f"state_plain/memory_rank{rank}_{edge}.json") for edge in ("start", "stop")]
            delta = numeric_deltas(start["full_factor"], stop["full_factor"])
            counters = {key: delta[path] for key, path in selected.items()}
            hits = delta.get("reclaim_value.reclaim_reuse_group_hits", 0)
            item["ranks"][rank] = {"hits": hits, "counters": counters, "numeric_snapshot_deltas": delta}
            if counters != recorded["counters"][str(rank)]:
                summary_failures.append([label, rank, "counters"])
            for key, value in recorded["other_work"][str(rank)].items():
                if delta[key] != value:
                    summary_failures.append([label, rank, key])
            for key, value in recorded["reuse"][str(rank)].items():
                if delta["reclaim_value." + key] != value:
                    summary_failures.append([label, rank, key])
            assert (hits > 0) if mode == "on" else (hits == 0)
            assert start["rank"] == stop["rank"] == rank
        for path, expected in recorded["evidence"].items():
            if sha(folder / path) != expected:
                summary_failures.append([label, path, "evidence_hash"])
        report["runs"][label] = item

for index in (1, 2, 3):
    off, on = f"off{index}", f"on{index}"
    assert outputs[off].keys() == outputs[on].keys()
    for rid, value in outputs[off].items():
        if value != outputs[on][rid]:
            report["paired_output_diffs"].append({"round": index, "rid": rid, "off": value, "on": outputs[on][rid]})
    report["paired_counter_diffs"][index] = {}
    for rank in range(4):
        a, b = [report["runs"][label]["ranks"][rank]["numeric_snapshot_deltas"] for label in (off, on)]
        report["paired_counter_diffs"][index][rank] = {k: {"off": a.get(k, 0), "on": b.get(k, 0)}
            for k in a.keys() | b.keys() if a.get(k, 0) != b.get(k, 0) and not k.endswith("_ms")}
for mode in ("off", "on"):
    for rank in range(4):
        for key in selected:
            actual = mean(report["runs"][f"{mode}{i}"]["ranks"][rank]["counters"][key] for i in (1, 2, 3))
            if actual != summary["rank_means"][mode][str(rank)][key]:
                summary_failures.append([mode, rank, key, "mean"])
report["checks"] = {"full_config_equal_except_mode": all(x == configs[0] for x in configs),
    "launch_equal_except_mode_output_directory": all(x == launches[0] for x in launches),
    "arrival_receipts_equal": len(set(arrivals)) == 1,
    "request_contracts_equal": all(x == request_contracts[0] for x in request_contracts),
    "source_failures": source_failures, "summary_failures": summary_failures,
    "output_diff_matches_summary": report["paired_output_diffs"] == summary["output_mismatches"],
    "contract_source_failures": [p for p, h in contract["sources"].items() if sha(Path(p)) != h]}
report["cpu_validation_receipt"] = read(BASE / "cpu_validation.json")
report["limits"] = ["No experiments or tests run by this audit.",
    "Snapshot milliseconds use perf_counter wall time, not thread CPU time; nested totals are not additive.",
    "Hits count demand-group lookups, including empty groups; misses/rebuilt exclude uncached fallback groups.",
    "coverage_summary counters retain logical baseline accounting on memo hits.",
    "Full recorded configuration/source equality does not establish identical dynamic execution work.",
    "GPU receipts cover 4-7 only; user reports earlier other jobs on 0-2, so host was not exclusive.",
    "Three output mismatches remain unattributed; prior RID patterns do not establish their cause."]
(OUT / "review.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report["checks"], indent=2))
print("Saved", OUT / "review.json")
