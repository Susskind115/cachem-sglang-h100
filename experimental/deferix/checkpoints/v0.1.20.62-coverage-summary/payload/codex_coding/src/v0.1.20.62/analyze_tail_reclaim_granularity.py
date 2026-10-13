"""Read-only CPU analysis of frozen whole/tail reclamation traces.

Creates a new output directory exclusively; never overwrites prior results.
Episode boundaries are arithmetic inferences, never allocation identities.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "codex_coding/results/v0.1.20.62/tail_reclaim_r1"


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "histogram": {}}
    return {
        "n": len(values), "sum": sum(values), "min": values[0],
        "median": statistics.median(values), "mean": statistics.mean(values),
        "p90_nearest_rank": values[max(0, (9 * len(values) + 9) // 10 - 1)],
        "max": values[-1], "histogram": dict(sorted(Counter(values).items())),
        "exact_1_2_4_8": {str(k): values.count(k) for k in (1, 2, 4, 8)},
        "positive_le8": sum(0 < x <= 8 for x in values),
        "positive_le8_share": sum(0 < x <= 8 for x in values) / len(values),
    }


def infer_episodes(rows):
    episodes = []
    current = None
    for i, row in enumerate(rows):
        required, freed = row["required_pages"], row["freed_pages"]
        if current is not None and required != current["remaining_pages"]:
            current["status"] = "uncertain"
            current["reasons"].append("required_minus_freed_chain_mismatch")
            episodes.append(current)
            current = None
        if current is None:
            current = {"episode": len(episodes), "indices": [],
                       "initial_required_pages": required, "remaining_pages": required,
                       "status": "inferred", "reasons": [],
                       "boundary_identity_recorded": False}
            if episodes and episodes[-1]["status"] == "uncertain":
                current["reasons"].append("starts_after_uncertain_boundary")
        current["indices"].append(i)
        current["remaining_pages"] -= freed
        if freed <= 0:
            current["reasons"].append("zero_or_negative_yield")
        if row["expected_pages"] is not None and freed != row["expected_pages"]:
            current["reasons"].append("expected_actual_yield_mismatch")
        if required <= 0 or freed < 0:
            current["reasons"].append("invalid_pressure_or_yield")
        if current["remaining_pages"] <= 0:
            current["status"] = "uncertain" if current["reasons"] else "inferred_complete"
            episodes.append(current)
            current = None
    if current:
        current["status"] = "uncertain"
        current["reasons"].append("trace_ends_before_resolution")
        episodes.append(current)
    for episode in episodes:
        episode["actions"] = len(episode["indices"])
        episode["actual_freed_pages"] = sum(rows[i]["freed_pages"] for i in episode["indices"])
        episode["excess_pages"] = (-episode["remaining_pages"]
                                   if episode["status"] == "inferred_complete" else None)
    return episodes


def repeats(rows):
    trim_indices = [i for i, r in enumerate(rows) if r["action"] == "trim"]
    adjacent = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        if a["action"] != "trim" or b["action"] != "trim":
            continue
        same_node = a["node_id"] == b["node_id"]
        same_endpoint = (a["prefix_identity"], a["before_stop"]) == (b["prefix_identity"], b["before_stop"])
        lineage = a["trim_receipt"].get("retained_group") == b["group"]
        if same_node or (same_endpoint and a["keep_tokens"] != b["keep_tokens"]) or lineage:
            adjacent.append({"left": i - 1, "right": i, "same_node": same_node,
                             "same_endpoint_different_keep": same_endpoint and a["keep_tokens"] != b["keep_tokens"],
                             "retained_group_lineage": lineage})
    chains = defaultdict(list)
    origins = {}
    for i in trim_indices:
        row = rows[i]
        origin = origins.get(row["group"], i)
        chains[origin].append(i)
        retained = row["trim_receipt"].get("retained_group")
        if retained:
            origins[retained] = origin
    long_chains = []
    for origin, indices in chains.items():
        first = rows[origin]
        small = [i for i in indices if 0 < rows[i]["freed_pages"] <= 8]
        if len(indices) > 1:
            long_chains.append({"origin_index": origin, "node_id": first["node_id"],
                               "group": first["group"], "prefix_identity": first["prefix_identity"],
                               "original_start": first["before_start"], "original_stop": first["before_stop"],
                               "original_tokens": first["before_stop"] - first["before_start"],
                               "indices": indices, "trims": len(indices), "small_trims_le8": len(small),
                               "freed_pages": sum(rows[i]["freed_pages"] for i in indices),
                               "keeps": [rows[i]["keep_tokens"] for i in indices]})
    long_chains.sort(key=lambda x: (-x["small_trims_le8"], -x["trims"]))
    by_endpoint = defaultdict(list)
    by_node = defaultdict(list)
    for i in trim_indices:
        r = rows[i]
        by_endpoint[(r["prefix_identity"], r["before_stop"])].append(i)
        by_node[r["node_id"]].append(i)
    endpoint_repeats = [v for v in by_endpoint.values()
                        if len({rows[i]["keep_tokens"] for i in v}) > 1]
    return {"adjacent_pairs": adjacent, "same_node_repeated_indices": [v for v in by_node.values() if len(v) > 1],
            "same_endpoint_different_keep_indices": endpoint_repeats,
            "lineage_chains": long_chains,
            "repeated_lineage_trim_share": sum(x["trims"] for x in long_chains) / max(1, len(trim_indices)),
            "repeated_lineage_small_trim_count": sum(x["small_trims_le8"] for x in long_chains),
            "definition": "Endpoint = prefix_identity + before_stop; lineage = retained_group to later group. Node IDs alone may change at a split."}


def load(path, evidence):
    raw = path.read_bytes()
    evidence[str(path)] = hashlib.sha256(raw).hexdigest()
    return raw


def analyze(arm, evidence):
    path = BASE / "rate8" / ("full_factor_" + arm + "_r1") / "state_plain"
    memory = json.loads(load(path / "memory_rank0_stop.json", evidence))
    factor = memory["full_factor"]
    rows = factor["tail_reclaim_trace"]["rows"]
    dropped = factor["tail_reclaim_trace"]["dropped"]
    assert len(rows) <= 256
    requests = [json.loads(line) for line in load(path / "requests.jsonl", evidence).splitlines() if line]
    events = [json.loads(line) for line in load(path / "events_rank0.jsonl", evidence).splitlines() if line]
    page_bytes = memory["arena"]["frame_bytes"]
    assert page_bytes == memory["budget_accounting"]["factor_raw_bytes_per_token"] * memory["shared_storage"]["page_tokens"]
    episodes = infer_episodes(rows)
    by_index = {i: e for e in episodes for i in e["indices"]}
    details = []
    for i, row in enumerate(rows):
        e = by_index[i]
        details.append(dict(index=i, **row, freed_unique_raw_bytes=row["freed_pages"] * page_bytes,
                            inferred_episode=e["episode"], episode_status=e["status"],
                            episode_initial_required=e["initial_required_pages"],
                            inferred_episode_start=i == e["indices"][0]))
    context = []
    for event in events:
        snap = event.get("snapshot", {}).get("full_factor")
        if not snap:
            continue
        trace = snap.get("tail_reclaim_trace", {}).get("rows", [])
        context.append({"kind": event["kind"], "completed": event.get("completed"),
                        "time_ns": event.get("time_ns"), "reclaim_calls": snap.get("reclaim_calls"),
                        "trace_rows": len(trace), "trace_is_final_prefix": trace == rows[:len(trace)],
                        "counter_trace_inconsistent": len(trace) > snap.get("reclaim_calls", 0)})
    complete = [e for e in episodes if e["status"] == "inferred_complete"]
    small = [r for r in details if 0 < r["freed_pages"] <= 8]
    summary = {
        "arm": arm, "path": str(path), "trace_rows": len(rows), "trace_dropped": dropped,
        "trace_complete_against_reclaim_calls": not dropped and len(rows) == factor["reclaim_calls"],
        "actions": {action: {"freed_pages": distribution([r["freed_pages"] for r in rows if r["action"] == action]),
                             "required_pages": distribution([r["required_pages"] for r in rows if r["action"] == action]),
                             "freed_unique_raw_bytes": sum(r["freed_pages"] for r in rows if r["action"] == action) * page_bytes}
                    for action in ("whole", "trim")},
        "freed_pages": distribution([r["freed_pages"] for r in rows]),
        "required_pages": distribution([r["required_pages"] for r in rows]),
        "page_bytes_per_rank": page_bytes, "trace_freed_unique_raw_bytes_per_rank": sum(r["freed_pages"] for r in rows) * page_bytes,
        "producer": {k: factor[k] for k in ("reclaim_calls", "reclaim_ms", "reclaim_zero_yield", "reclaim_freed_tokens", "reclaim_selection", "tail_reclaim_stats", "tree_intervals")},
        "episode_summary": {
            "inferred_complete": len(complete), "uncertain": len(episodes) - len(complete),
            "initial_required_pages": distribution([e["initial_required_pages"] for e in complete]),
            "actions_per_episode": distribution([e["actions"] for e in complete]),
            "small_initial_gap_le8": sum(0 < e["initial_required_pages"] <= 8 for e in complete),
            "multi_action_episodes": sum(e["actions"] > 1 for e in complete),
            "small_release_actions": len(small),
            "small_release_actions_in_small_initial_gap": sum(r["episode_status"] == "inferred_complete" and r["episode_initial_required"] <= 8 for r in small),
            "small_release_actions_in_large_initial_gap": sum(r["episode_status"] == "inferred_complete" and r["episode_initial_required"] > 8 for r in small),
            "small_release_actions_in_uncertain": sum(r["episode_status"] != "inferred_complete" for r in small),
            "trim_under_required": sum(r["action"] == "trim" and r["freed_pages"] < r["required_pages"] for r in rows),
        },
        "repeats": repeats(rows), "lifecycle_context": context,
        "requests_context": {"count": len(requests), "families": dict(Counter(r["family"] for r in requests)),
                             "endpoint_tokens": distribution([r["endpoint"] for r in requests]),
                             "suffix_tokens": distribution([r["suffix_tokens"] for r in requests])},
        "cross_checks": {"trim_trace_pages_equals_trim_counter": sum(r["freed_pages"] for r in rows if r["action"] == "trim") == factor["tail_reclaim_stats"]["freed_pages"],
                         "trace_tokens_equals_reclaim_counter": sum(r["freed_pages"] for r in rows) * memory["shared_storage"]["page_tokens"] == factor["reclaim_freed_tokens"],
                         "tree_owned_pages_minus_trace_pages": factor["tree_intervals"]["owned_pages_freed"] - sum(r["freed_pages"] for r in rows)},
    }
    return summary, details, episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=BASE / "analysis/granularity_r1")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing existing output directory: " + str(args.output))
    evidence = {}
    config = json.loads(load(BASE / "configuration.json", evidence))
    results = [analyze(arm, evidence) for arm in ("whole", "tail")]
    limits = [
        "All episodes are inferred from ordered required-minus-freed chains: no allocation/episode ID or per-action timestamp exists.",
        "Zero-yield, expected/actual mismatch, arithmetic chain breaks and unresolved ends remain uncertain.",
        "Unique raw bytes means actual newly freed pages within each action, summed cumulatively; no page addresses exist to deduplicate physical reuse across the run. Not GPU memory returned to driver, not total Factor auxiliary payload.",
        "Per-rank byte accounting from rank0 only; no fresh measurement or cross-rank verification.",
        "Node IDs and endpoints can change during splitting; retained_group lineage is tracked where producer receipts support it. No workload-wide causal identity assumed.",
        "Lifecycle inventory snapshots are coarse. A start snapshot containing later trace rows is flagged and cannot timestamp those actions.",
        "One historical serial pair only. Granularity cannot attribute elapsed cost to candidate selection versus splitting/reference maintenance.",
        "SPC and previous Deferix are outside requested data scope; no end-to-end performance claim or matched baseline improvement computed.",
    ]
    report = {"configuration": {k: config[k] for k in ("model", "tp", "rate", "requests", "arrival_seed", "workload_contract")},
              "arms": [r[0] for r in results], "evidence_sha256": evidence, "limitations": limits,
              "reproduce": "python3 -B codex_coding/src/v0.1.20.62/analyze_tail_reclaim_granularity.py --output <new-directory>"}
    args.output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        with (args.output / name).open("x") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=True)
            stream.write("\n")
    save("summary.json", report)
    text = ["# Reclamation granularity (rank0, historical r1)", "",
            "| arm/action | n | total pages | mean | median | p90 | 1/2/4/8 pages | <=8 share | freed raw GiB |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for summary, rows, episodes in results:
        arm = summary["arm"]
        save(arm + "_episodes.json", episodes)
        save(arm + "_repeated_segments.json", summary["repeats"])
        with (args.output / (arm + "_actions.csv")).open("x", newline="") as stream:
            fields = [k for k in rows[0] if k != "trim_receipt"]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        for action, stats in summary["actions"].items():
            d = stats["freed_pages"]
            if not d["n"]:
                continue
            small = "/".join(str(d["exact_1_2_4_8"][str(k)]) for k in (1, 2, 4, 8))
            text.append(f"| {arm}/{action} | {d['n']} | {d['sum']} | {d['mean']:.2f} | {d['median']} | {d['p90_nearest_rank']} | {small} | {d['positive_le8_share']:.1%} | {stats['freed_unique_raw_bytes']/2**30:.3f} |")
        text.extend(["", arm + " episodes: " + json.dumps(summary["episode_summary"]),
                     arm + " cross-checks: " + json.dumps(summary["cross_checks"]),
                     arm + " repeated segments: " + json.dumps(summary["repeats"]["lineage_chains"]), ""])
    text.extend(["Limitations:", *["- " + item for item in limits], "", report["reproduce"]])
    with (args.output / "report.md").open("x") as stream:
        stream.write("\n".join(text) + "\n")
    print("\n".join(text[:12]))
    print("Evidence:", args.output / "summary.json")


if __name__ == "__main__":
    main()
