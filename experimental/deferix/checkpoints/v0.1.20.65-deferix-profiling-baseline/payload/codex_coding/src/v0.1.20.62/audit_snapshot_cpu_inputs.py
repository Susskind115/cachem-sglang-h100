"""Audit exact CPU capsule values and cache alias relations across TP ranks."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle


def canonical(value):
    if type(value) is dict:
        rows = [(canonical(k),canonical(v)) for k,v in value.items()]
        return ["dict",sorted(rows,key=lambda r:json.dumps(r[0],sort_keys=True))]
    if type(value) in (tuple,list):
        return [type(value).__name__,[canonical(v) for v in value]]
    if value is None or type(value) in (str,int,float,bool):
        return value
    raise TypeError(type(value))


def digest(value):
    return hashlib.sha256(json.dumps(canonical(value),allow_nan=False,separators=(",",":")).encode()).hexdigest()


def demand_token(value):
    if value is None:
        return None
    values = list(value)
    values[4] = tuple((group,"profile-object-id",batch) for group,object_id,batch in values[4])
    return tuple(values)


def input_components(c):
    relevant = {k:v for k,v in c.items() if k not in (
        "epoch","index","context","expected","capture_overhead_ms","online_wall_ms","online_cpu_ms")}
    cache = dict(relevant["adapter_cache"])
    cache["_demand_token"] = demand_token(cache["_demand_token"])
    relevant["adapter_cache"] = cache
    relevant["demand_epoch"] = demand_token(c["epoch"][0])
    # Profile ids are process-local, but their equality controls whether demand
    # is refreshed. Preserve this relation before normalizing their values.
    relevant["refresh_demand_branch"] = (c["adapter_cache"]["_demand"] is None
        or c["adapter_cache"]["_demand_token"] != c["epoch"][0])
    tokens = {r["group"]:r["tokens"] for r in c["records"]}
    prefixes = {g:p for g,p,d in c["adapter_cache"]["_demand"] or ()}
    relevant["cache_aliases"] = dict(
        validated={g:value is tokens.get(g) for g,value in c["adapter_cache"]["_validated_paths"].items()},
        geometry={key:(row[0] is prefixes.get(key[0]),row[1] is tokens.get(key[1]))
                  for key,row in c["adapter_cache"]["_geometry"].items()},
        hashes={key:row[0] is prefixes.get(key[0]) for key,row in c["adapter_cache"]["_hashes"].items()})
    return relevant


def load(directory):
    results = []
    for rank in range(4):
        path = directory / f"cpu_inputs_rank{rank}.pkl"
        raw = path.read_bytes()
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert hashlib.sha256(raw).hexdigest() == receipt["sha256"]
        value = pickle.loads(raw)
        assert value["rank"] == rank and not value["errors"]
        assert value["snapshots"] and value["hashes"], "Empty capture cannot certify equality"
        results.append(value)
    return results


def main(args):
    payloads = load(args.capture_dir)
    snapshots,hashes = [],[]
    count = max(len(p["snapshots"]) for p in payloads)
    for index in range(count):
        rows = []
        for p in payloads:
            if index >= len(p["snapshots"]):
                rows.append(dict(rank=p["rank"],missing=True))
                continue
            c = p["snapshots"][index]
            components = input_components(c)
            rows.append(dict(rank=p["rank"],input_sha=digest(components),
                components={k:digest(v) for k,v in components.items()},
                output_sha=digest(c["expected"]),records=len(c["records"]),
                record_token_references=sum(len(r["tokens"]) for r in c["records"]),
                tree_nodes=len(c["nodes"]),edge_tokens=sum(len(n["tokens"]) for n in c["nodes"]),
                families=len(c["families"]),ready_states=sum(len(e) for g,e,ids in c["ready"]),
                weighted_rows=sum(len(v) for v in c["adapter_cache"]["_weighted_demand"].values()),
                output_rows=c["expected"]["demand_rows"],
                demand_refreshed=components["refresh_demand_branch"],
                online_wall_ms=c["online_wall_ms"],online_cpu_ms=c["online_cpu_ms"],capture_overhead_ms=c["capture_overhead_ms"]))
        complete = not any(r.get("missing") for r in rows)
        keys = set.intersection(*(set(r.get("components",{})) for r in rows))
        differing = [k for k in sorted(keys) if len({r["components"][k] for r in rows}) != 1]
        snapshots.append(dict(index=index,rows=rows,complete=complete,differing_components=differing,
            input_equal=complete and len({r["input_sha"] for r in rows}) == 1,
            output_equal=complete and len({r["output_sha"] for r in rows}) == 1))
    count = max(len(p["hashes"]) for p in payloads)
    for index in range(count):
        rows = [p["hashes"][index] if index<len(p["hashes"]) else None for p in payloads]
        digests = [digest((r["function"],r["tokens"],r["context"])) if r else None for r in rows]
        hashes.append(dict(index=index,inputs_equal=all(r is not None for r in rows) and len(set(digests))==1,
            output_equal=all(r is not None for r in rows) and len({r["output"] for r in rows})==1,
            lengths=[len(r["tokens"]) if r else None for r in rows],
            phases=[r["context"]["phases"] if r else None for r in rows],
            function=rows[0]["function"] if rows[0] else None,input_sha=digests,
            cpu_ms=[r["cpu_ms"] if r else None for r in rows]))
    result = dict(capture_dir=str(args.capture_dir),snapshots=snapshots,hashes=hashes,
        all_snapshot_inputs_equal=all(r["input_equal"] for r in snapshots),
        all_snapshot_outputs_equal=all(r["output_equal"] for r in snapshots),
        all_hash_inputs_equal=all(r["inputs_equal"] for r in hashes),
        all_hash_outputs_equal=all(r["output_equal"] for r in hashes),
        normalizations=["Only demand profile process ids replaced by a marker; cache object alias relations checked separately.",
                        "The original demand-refresh branch equality is part of the input digest; replacing a profile cannot disappear under id normalization.",
                        "Epoch tail is registration metadata not consumed by _capture except as opaque output token; excluded from input and output value equivalence.",
                        "Tree/record order, actual token content, READY identities, cache state and costs retained."],
        limits=["One targeted request's CPU inputs; no GPU State/Factor/KV content validation.",
                "READY inventory results are frozen; replay excludes the runtime inventory producer itself.",
                "Input capture perturbs live CPU timing; online timings are diagnostic, not TTFT acceptance."])
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    lines = ["# Exact CPU inputs across TP ranks", "", f"Capture: {args.capture_dir}", "",
             f"Snapshots: {len(snapshots)}; hashes: {len(hashes)}.",
             f"Snapshot inputs/outputs equal: {result['all_snapshot_inputs_equal']}/{result['all_snapshot_outputs_equal']}; hash inputs/outputs equal: {result['all_hash_inputs_equal']}/{result['all_hash_outputs_equal']}.", "",
             "| Capture | Input equal | Output equal | Records TP0 | Weighted rows TP0 | READY TP0 | Differing components |",
             "|---|---|---|---:|---:|---:|---|"]
    for s in snapshots:
        first = s["rows"][0]
        lines.append(f"| {s['index']} | {s['input_equal']} | {s['output_equal']} | {first.get('records')} | {first.get('weighted_rows')} | {first.get('ready_states')} | {s['differing_components']} |")
    lines += ["",*result["normalizations"],"",*result["limits"]]
    (args.output/"summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args())
