"""Offline, identity-aware comparison. No serving imports or GPU work."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


BASE = Path(__file__).resolve().parents[2] / "results/v0.1.20.62"


def read(path, hashes):
    raw = path.read_bytes()
    hashes[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def identity(row):
    route = row.get("route", row)
    return route["endpoint"], row["identity"]


def physical(row):
    route = row.get("route", row)
    return (route["group"], *identity(row), row["owner"],
            row.get("physical_ref_generation", row.get("generation")))


def first(rows):
    return min(rows, key=lambda r: r["time_ns"]) if rows else None


def eligible(states, tokens, jobs):
    result = []
    for state in states:
        ep = state["endpoint"]
        owner = state["owner"]
        assert owner in jobs, owner
        source = jobs[owner]
        if 0 < ep <= min(len(source), len(tokens)) and source[:ep] == tokens[:ep]:
            result.append({k: state[k] for k in
                           ("group", "endpoint", "identity", "owner")})
    return sorted(result, key=lambda r: r["endpoint"], reverse=True)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def analyze(spc_path, deferix_path, output):
    if output.exists():
        raise FileExistsError(output)
    hashes = {}
    spc = read(spc_path, hashes)
    assert spc["status"] == "passed" and not spc["errors"]
    raw = read(deferix_path, hashes)
    requests = read(deferix_path.parent / "requests.json", hashes)
    config = read(Path(spc["run_root"]) / "configuration.json", hashes)
    workload = read(Path(config["input"]), hashes)
    jobs = {f"life_state_{j['original_index']}": j["tokens"] for j in workload["jobs"]}
    ds = {}
    for index, event in enumerate(raw["state_events"]):
        key = physical(event)
        state = ds.setdefault(key, dict(event["route"], identity=event["identity"],
                                        owner=event["owner"], generation=event["generation"]))
        assert event["action"] not in state, (key, event["action"])
        state[event["action"]] = dict(time_ns=event["time_ns"], array="state_events", index=index)
    ds = list(ds.values())
    for state in ds:
        assert state["reserved"]["time_ns"] <= state["captured"]["time_ns"] <= state["ready"]["time_ns"]
        routes = []
        for index, route in enumerate(raw["routes"]):
            if route.get("source_route") != [state["group"], state["endpoint"]]:
                continue
            matches = [s for s in route["state_inventory"]["ready"] if physical(s) == physical(state)]
            if matches:
                assert state["ready"]["time_ns"] <= route["time_ns"]
                routes.append(dict(rid=route["rid"], time_ns=route["time_ns"],
                                   array="routes", index=index))
        state["first_observed_factor_source"] = first(routes)
        # Nominal grid target is not a second physical State or an identity match.
        nominal = ((state["endpoint"] + 63) // 64) * 64
        accepts = []
        for index, event in enumerate(raw["planner_events"]):
            if event["kind"] != "accept" or not event.get("accepted"):
                continue
            if nominal in event.get("allocation", {}).get(state["group"], {}).get("states", []):
                if event["time_ns"] <= state["reserved"]["time_ns"]:
                    accepts.append(dict(time_ns=event["time_ns"], epoch=event["epoch"],
                                        revision=event["revision"], observed=event["observed"],
                                        array="planner_events", index=index))
        state["nominal_grid_endpoint"] = nominal
        state["first_worker_accept_nominal"] = first(accepts)
    ss = [s.copy() for s in spc["states"] if s["rank"] == 0]
    for state in ss:
        accepts = [t for t in spc["timeline"] if t["rank"] == 0 and
                   t["kind"] == "transition_desired_written_observed_after_update" and
                   any(identity(d) == identity(state) and d["group"] == state["group"]
                       for d in t["desired"])]
        accept = first(accepts)
        state["first_transition_accept"] = accept
        state["first_proposal"] = first([t for t in spc["timeline"] if t["rank"] == 0 and
                                         t["kind"] == "observe_plan_produced" and accept and
                                         t["plan_generation"] == accept["plan_generation"]])
    pairs = []
    for s in ss:
        exact = [d for d in ds if identity(d) == identity(s)]
        for d in exact or [None]:
            pairs.append(dict(match="exact_content" if d else "spc_only_content",
                              endpoint=s["endpoint"], identity=s["identity"],
                              spc_group=s["group"], deferix_group=d["group"] if d else None,
                              spc_ready_owner=s["owner"], deferix_ready_owner=d["owner"] if d else None,
                              spc_proposal_rids=(s["first_proposal"] or {}).get("rids"),
                              spc_accept_to_ready_ms=(s["ready"]["time_ns"] - s["first_transition_accept"]["time_ns"])/1e6
                              if s["first_transition_accept"] else None,
                              spc_first_restore_intent=(s["first_observed_restore_intent"] or {}).get("rid"),
                              deferix_first_factor_source=(d["first_observed_factor_source"] or {}).get("rid") if d else None))
    near = []
    for s in ss:
        for d in ds:
            if d["group"] == s["group"] and 0 < s["endpoint"] - d["endpoint"] < 64:
                end = d["endpoint"]
                if jobs[s["owner"]][:end] == jobs[d["owner"]][:end]:
                    near.append(dict(spc_endpoint=s["endpoint"], deferix_endpoint=end,
                                     group=s["group"], spc_owner=s["owner"], deferix_owner=d["owner"],
                                     shared_token_prefix_verified=end, match="near_grid_not_same_state"))
    req_rows, evidence = [], []
    sreq = {r["rid"]: r for r in spc["requests"]}
    assert len(sreq) == len(requests) == len(jobs) == 132
    for dreq in sorted(requests, key=lambda r: r["original_index"]):
        rid = dreq["rid"]
        sr = sreq[rid]
        assert sr["prompt_tokens"] == dreq["prompt_tokens"] == len(jobs[rid])
        prepare = first([r for r in raw["request_events"] if r["rid"] == rid and r["phase"] == "prepare_hook"])
        assert prepare
        se = eligible(sr["inventory_at_first_prepare"]["ready"], jobs[rid], jobs)
        de = eligible(prepare["state_inventory"]["ready"], jobs[rid], jobs)
        routes = [r for r in raw["routes"] if r["rid"] == rid]
        finish = first([r for r in raw["request_events"] if r["rid"] == rid and r["phase"] == "finish"])
        assert finish
        row = dict(rid=rid, spc_diagnostic_ttft_ms=sr["ttft_ms"],
                   deferix_historical_r1_ttft_ms=dreq["ttft_ms"],
                   prompt_tokens=len(jobs[rid]),
                   spc_queue_ms=sr["queue_duration_ms"], spc_forward_ms=sr["forward_duration_ms"],
                   deferix_queue_ms=finish["queue_duration_ms"], deferix_forward_ms=finish["forward_duration_ms"],
                   spc_cached=sr["cached_tokens"], deferix_cached=dreq["cached_tokens"],
                   spc_matching_ready_at_prepare_max=se[0]["endpoint"] if se else 0,
                   deferix_matching_ready_at_prepare_max=de[0]["endpoint"] if de else 0,
                   spc_restore_intents=[r["endpoint"] for r in sr["restore_intents"]],
                   deferix_factor_routes=[dict(source=r["source"], endpoint=r["endpoint"],
                                              restore_tokens=r["restore_tokens"], promotions=r["promotions"])
                                          for r in routes])
        req_rows.append(row)
        evidence.append(dict(rid=rid, spc_matching_ready=se, deferix_matching_ready=de,
                             spc_prepare=sr["first_prepare"], deferix_prepare_time_ns=prepare["time_ns"]))
    rankings_path = BASE / "shared_state_budget_20261017_followup/requests/paired_rankings.csv"
    rankings_raw = rankings_path.read_bytes()
    hashes[str(rankings_path.resolve())] = hashlib.sha256(rankings_raw).hexdigest()
    rankings = list(csv.DictReader(rankings_raw.decode().splitlines()))
    historical = [{k: r[k] for k in ("rid", "spc_ttft_ms_mean", "shared16_ttft_ms_mean",
                                    "shared272_ttft_ms_mean", "vs_spc_delta_ms_mean",
                                    "vs_shared16_delta_ms_mean")}
                  for r in rankings]
    result = dict(status="passed", input_sha256=hashes, spc_states=ss, deferix_states=ds,
                  exact_pairs=pairs, near_grid_pairs=near, requests=req_rows,
                  matching_ready_evidence=evidence, historical_three_round_requests=historical,
                  limitations=["SPC diagnostic single run vs historical Deferix r1; not a controlled performance delta.",
                               "SPC transition accept differs from Deferix worker accept; do not equate boundaries.",
                               "Deferix first Factor source excludes direct State hits; absence is not absence of use.",
                               "READY/captured are runtime host markers; restore intent is not GPU completion.",
                               "Matching READY at prepare checks actual input token prefixes, not just group membership.",
                               "No cross-run absolute clock subtraction. Near-grid alternatives are not identity matches."])
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    output.mkdir(parents=True)
    (output / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    write_csv(output / "states.csv", pairs)
    write_csv(output / "requests.csv", req_rows)
    write_csv(output / "historical_three_round_requests.csv", historical)
    print(json.dumps(dict(status="passed", spc_states=len(ss), deferix_states=len(ds),
                          exact_pairs=sum(r["match"] == "exact_content" for r in pairs),
                          near_grid_pairs=len(near), requests=len(req_rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spc-summary", type=Path, default=BASE / "spc_state_timing_measure_20261019_analysis_main/summary.json")
    parser.add_argument("--deferix", type=Path, default=BASE / "shared_state_budget_20261017_shared272_r1/rate8/full_factor_r1/state_plain/factor_aware_rank0.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.spc_summary, args.deferix, args.output_dir)
