"""Read saved CPU metadata only; never import serving code or execute GPU work.

Run: python -B codex_coding/src/v0.1.20.62/audit_record_cache_provenance.py
Batch membership is reconstructed from TP0 ReqTimeStats preceding each Prefill
summary. Only exact count/token-sum matches are treated as verified membership.
"""

import argparse
from collections import Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
NAMES = [f"record_facts_cache_plain_r1_{arm}{i}"
         for arm in ("baseline", "candidate") for i in range(1, 4)]
REQ = re.compile(r"ReqTimeStats\(rid=(\w+), input_len=(\d+), cached_input_len=(\d+)")
BATCH = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
STATE = re.compile(r"State lifecycle action=(\w+) group=(\S+) endpoint=(\d+) "
                   r"owner=(\S+) slot=(\d+) generation=(\d+) entries=(\d+)")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_log(path):
    if not path.exists():
        return [], []
    batches, states, pending = [], [], []
    # Progress bars contain carriage returns; retain physical file line numbers.
    with path.open(newline="") as handle:
        log_text = handle.read()
    for line_no, line in enumerate(log_text.split("\n"), 1):
        if "TP0]" not in line:
            continue
        match = REQ.search(line)
        if match:
            rid, total, cached = match.groups()
            pending.append(dict(rid=rid, total=int(total), cached=int(cached), line=line_no))
        match = STATE.search(line)
        if match:
            action, group, endpoint, owner, slot, generation, entries = match.groups()
            states.append(dict(action=action, group=group, endpoint=int(endpoint), owner=owner,
                               slot=int(slot), generation=int(generation), entries=int(entries),
                               line=line_no, raw=line))
        match = BATCH.search(line)
        if match:
            size, raw, cached = map(int, match.groups())
            verified = (len(pending) == size and sum(p["cached"] for p in pending) == cached
                        and sum(p["total"] - p["cached"] for p in pending) == raw)
            batches.append(dict(line=line_no, B=size, raw_tokens=raw, cached_tokens=cached,
                                rids=[p["rid"] for p in pending], membership_verified=verified,
                                request_stats=pending, raw=line))
            pending = []
    return batches, states


def load_run(folder):
    lane = folder / "state_plain"
    requests = jsonl(lane / "requests.jsonl")
    config = read(folder / "configuration.json")
    receipt = read(lane / "server/launch.json")
    batches, states = parse_log(lane / "server/server.log")
    routes = {}
    ranks = {}
    for rank in range(4):
        path = lane / f"factor_aware_rank{rank}.json"
        if not path.exists():
            continue
        rows = read(path)["routes"]
        ranks[str(rank)] = rows
        if rank == 0:
            routes = {row["rid"]: row for row in rows}
    events = jsonl(lane / "events_rank0.jsonl")
    stop = next((e["snapshot"] for e in reversed(events) if e.get("kind") == "stop"), {})
    full = stop.get("full_factor", {})
    snapshots = {}
    for name in ("tree_factor_facts.py", "tree_factor_cache.py", "factor_reclaim_value.py"):
        path = folder / "diagnostic_sources" / name
        key = str(ROOT / "codex_coding/src/v0.1.20.62" / name)
        snapshots[name] = dict(recorded=receipt.get("experiment_sources", {}).get(key),
                               saved=digest(path) if path.exists() else None,
                               current=digest(Path(key)))
    return dict(name=folder.name, folder=str(folder), config=config, receipt=receipt,
                requests={row["rid"]: row for row in requests}, batches=batches, states=states,
                routes=routes, rank_routes_equal=all(rows == ranks.get("0") for rows in ranks.values()),
                full_factor=full, sources=snapshots,
                event_kinds=dict(Counter(e.get("kind") for e in events)))


def batch_for(run, rid):
    return [batch for batch in run["batches"] if rid in batch["rids"]]


def lineage(run, rid, seen=None):
    seen = set() if seen is None else seen
    if rid in seen:
        return dict(rid=rid, limit="cycle")
    seen.add(rid)
    route = run["routes"].get(rid)
    result = dict(rid=rid, route=route, batches=batch_for(run, rid),
                  request=run["requests"].get(rid))
    if not route or not route.get("source_route"):
        return result
    group, endpoint = route["source_route"]
    # Restore precedes the logged completion. The newest READY before completion
    # is an inferred predecessor, not a tensor-level proof of the consumed ref.
    completions = [p["line"] for b in result["batches"] for p in b["request_stats"] if p["rid"] == rid]
    limit = max(completions, default=0)
    history = [s for s in run["states"] if s["group"] == group and s["endpoint"] == endpoint]
    ready = [s for s in history if s["action"] == "ready" and s["line"] < limit]
    result["source_history"] = history
    if ready:
        result["producer_inference"] = ready[-1]
        result["producer"] = lineage(run, ready[-1]["owner"], seen)
    else:
        result["limit"] = "No preceding READY producer in TP0 log"
    return result


def output_differences(left, right):
    common = left["requests"].keys() & right["requests"].keys()
    return [dict(rid=rid, left=left["requests"][rid]["output_token_ids"],
                 right=right["requests"][rid]["output_token_ids"])
            for rid in sorted(common, key=lambda r: int(r.rsplit("_", 1)[-1]))
            if left["requests"][rid]["output_token_ids"] != right["requests"][rid]["output_token_ids"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    base = args.root / "codex_coding/results/v0.1.20.62"
    out = base / "record_cache_provenance"
    runs = [load_run(base / name) for name in NAMES]
    reference = runs[0]["config"]
    historical = []
    # Scan only completed metadata with the identical workload hash, model, rate,
    # seeds, TP, and request count. Missing cache mode remains explicitly unknown.
    fields = ("input_sha256", "model", "tp", "rate", "requests", "arrival_seed", "server_seed")
    for path in sorted(base.glob("*/configuration.json")):
        folder = path.parent
        if folder.name in NAMES or not (folder / "state_plain/requests.json").exists():
            continue
        config = read(path)
        if any(config.get(key) != reference.get(key) for key in fields):
            continue
        rows = read(folder / "state_plain/requests.json")
        request = next((r for r in rows if r.get("rid") == "life_state_81"), None)
        if request is None:
            continue
        facts_path = folder / "diagnostic_sources/tree_factor_facts.py"
        source_has_cache = ("use_record_fact_cache" in facts_path.read_text()
                            if facts_path.exists() else None)
        historical.append(dict(name=folder.name, mode=config.get("record_facts_cache"),
                               saved_source_has_cache=source_has_cache,
                               req81_output=request["output_token_ids"],
                               cached_tokens=request["cached_tokens"],
                               request_count=len(rows), evidence=str(folder / "state_plain/requests.json")))
    pairs = [dict(left=a["name"], right=b["name"], differences=output_differences(a, b))
             for a, b in combinations(runs, 2)]
    contract_fields = ("family", "endpoint", "suffix_tokens", "prompt_tokens", "sampling_params",
                       "arrival_offset_s", "source_original_index", "family_ordinal", "role")
    contract_mismatches = []
    for run in runs[1:]:
        for rid, ref in runs[0]["requests"].items():
            row = run["requests"].get(rid, {})
            changed = [key for key in contract_fields if row.get(key) != ref.get(key)]
            if changed:
                contract_mismatches.append(dict(run=run["name"], rid=rid, fields=changed))
    summary = dict(
        runs=[dict(name=r["name"], mode=r["config"].get("record_facts_cache"),
                   req81_output=r["requests"]["life_state_81"]["output_token_ids"],
                   request_count=len(r["requests"]), rank_routes_equal=r["rank_routes_equal"],
                   event_kinds=r["event_kinds"], sources=r["sources"],
                   lineage=lineage(r, "life_state_81"),
                   static_stats={k: v for k, v in r["full_factor"].get("reclaim_value", {}).items()
                                 if "static_cache" in k},
                   req81_group_reclaims=[t for t in r["full_factor"].get("tail_reclaim_trace", {}).get("rows", [])
                                        if t.get("group") == "fullfactor-node-270-667"])
              for r in runs],
        pairwise_output_differences=pairs, input_contract_mismatches=contract_mismatches,
        historical=historical,
        limits=["No logits, tensor payloads, capture checksums, or physical Factor page history.",
                "State@6400 is promoted inside req39 restore, before suffix forward; its later prefill batch shape is a lead, not a causal proof.",
                "Original traces do not bind Factor interval fullfactor-node-270-667 to a publication request or original payload producer.",
                "ReqTimeStats/Prefill gives host summary, not graph buckets or GPU kernel shapes.",
                "Matching source/endpoint/group does not establish equal bytes or execution history.",
                "No numerical cause is inferred from token variation."])
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["Record cache provenance audit", ""]
    for run in summary["runs"]:
        lines.append(f"{run['name']}: mode={run['mode']} req81={run['req81_output']} "
                     f"rank_routes_equal={run['rank_routes_equal']}")
    lines.append(f"Input contract mismatches: {len(contract_mismatches)}")
    for pair in pairs:
        lines.append(f"{pair['left']} / {pair['right']}: {pair['differences']}")
    for row in historical:
        lines.append(f"Historical {row['name']}: mode={row['mode']} "
                     f"saved_source_has_cache={row['saved_source_has_cache']} req81={row['req81_output']}")
    lines.extend(["", *summary["limits"]])
    report = "\n".join(lines) + "\n"
    (out / "audit.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
