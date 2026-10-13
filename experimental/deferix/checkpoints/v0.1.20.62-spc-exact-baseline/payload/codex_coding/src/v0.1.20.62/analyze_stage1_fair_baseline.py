"""CPU-only analysis of the six serial stage-1 fair execution baseline trials."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

# This is the same function re-exported by run_custom_ar32_serving_acceptance.
from analyze_toolmind_branch_serving import metrics
from analyze_toolmind_four_family import validate_row
from analyze_custom_ar32_ttft import match_metrics, pooled

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "codex_coding/results/v0.1.20.62"
QUANTILES = ("mean", "p50", "p95", "p99")
MEMORY_KEYS = ("torch_allocated_bytes", "torch_reserved_bytes",
               "torch_peak_allocated_bytes", "torch_peak_reserved_bytes", "device_used_bytes")
EXPECTED_POLICY = dict(refresh_interval=8, refresh_warmup_requests=1,
    global_allocator="greedy", asynchronous=False, local_state_cap=4, enable_factors=False,
    ab_cost_path=None, ab_planner_enabled=False, async_worker_enabled=False,
    cache_budget_state_equivalents=272)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, evidence):
    path = Path(path).resolve()
    raw = path.read_bytes()
    evidence[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def measure(rows):
    check(bool(rows), "Empty request set")
    result = metrics(rows)
    values = sorted(r["ttft_ms"] for r in rows)
    result["ttft_ms"]["p95"] = values[round(.95 * (len(values) - 1))]
    return result


def aggregate(pairs):
    result = pooled(pairs)
    values = sorted(r["ttft_ms"] for _, rows in pairs for r in rows)
    result["ttft_ms"]["p95"] = values[round(.95 * (len(values) - 1))]
    result["round_metrics"] = [m for m, _ in pairs]
    return result


def request_check(rows, jobs, offsets):
    check(len(rows) == len(jobs) == len(offsets), "Request/input/arrival count mismatch")
    check([r["original_index"] for r in rows] == list(range(len(jobs))),
          "Missing, duplicate or reordered request indices")
    for row, job, offset in zip(rows, jobs, offsets):
        validate_row(row, job, offset)
        check(row["sampling_params"]["max_new_tokens"] == 1, "Expected one output token")
        check(all(isinstance(t, int) and not isinstance(t, bool) for t in row["output_token_ids"]),
              "Invalid output token IDs")
        lag, actual = row["send_lag_ms"], row["actual_send_offset_s"]
        check(math.isfinite(lag) and math.isfinite(actual), "Nonfinite actual arrival")
        check(abs(lag - 1000 * (actual - offset)) < .001, "Actual arrival/send lag mismatch")
    # Runs have distinct monotonic origins, but each must have one internally consistent origin.
    origins = [r["client_sent_monotonic_s"] - r["actual_send_offset_s"] for r in rows]
    check(max(origins) - min(origins) < 1e-5, "Client timestamps/actual arrivals disagree")
    return measure(rows)


def token_diff(first, second):
    check(len(first) == len(second), "Cannot compare unequal request sets")
    differences = []
    for a, b in zip(first, second):
        check(a["rid"] == b["rid"] and a["original_index"] == b["original_index"],
              "Token comparison request identity mismatch")
        if a["output_token_ids"] != b["output_token_ids"]:
            differences.append(dict(rid=a["rid"], original_index=a["original_index"],
                                    first=a["output_token_ids"], second=b["output_token_ids"]))
    return dict(compared_requests=len(first), differing_requests=len(differences), differences=differences)


def changes(current, reference):
    return dict(ttft_reduction_pct={key: 100 * (1 - current["ttft_ms"][key] / reference["ttft_ms"][key])
                if reference["ttft_ms"].get(key) and current["ttft_ms"].get(key) is not None else None
                for key in QUANTILES},
                goodput_increase_pct=100 * (current["slo_goodput_rps"] / reference["slo_goodput_rps"] - 1)
                if reference.get("slo_goodput_rps") else None)


def option(argv, flag):
    check(argv.count(flag) == 1, f"Missing/duplicate launch option: {flag}")
    return argv[argv.index(flag) + 1]


def execution_signature(launch):
    argv = launch["argv"]
    flags = ("--model-path", "--tp-size", "--max-running-requests", "--max-mamba-cache-size",
             "--max-total-tokens", "--chunked-prefill-size", "--mem-fraction-static",
             "--linear-attn-decode-backend", "--linear-attn-prefill-backend", "--random-seed",
             "--cuda-graph-backend-prefill", "--max-prefill-tokens", "--prefill-max-requests",
             "--convreplay-multi-state-capture-kmax", "--stream-interval")
    toggles = ("--disable-overlap-schedule", "--disable-decode-cuda-graph", "--enable-fp32-lm-head",
               "--enable-prefill-moe-padding-mask", "--enable-prefill-gdn-graph",
               "--enable-prefill-state-capture-graph", "--enable-prefill-mha-graph",
               "--enable-convreplay-transfer-graph", "--skip-server-warmup")
    check(all(flag in argv for flag in toggles), "Missing common execution toggle")
    return dict(options={flag: option(argv, flag) for flag in flags}, toggles=list(toggles),
                environment={key: launch["environment"][key] for key in
                             ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MEMORY_LOCAL_CAP", "TRITON_CACHE_DIR")})


def memory_check(folder, arm, buckets, evidence):
    memory = {}
    for edge in ("start", "stop"):
        ranks = []
        for rank in range(4):
            snap = read(folder / "state_plain" / f"memory_rank{rank}_{edge}.json", evidence)
            full = arm == "full"
            check(snap["rank"] == rank and snap["method"] == ("full_factor" if full else "spc_state_only"),
                  f"Wrong method/rank: {folder} {edge} rank{rank}")
            check(snap["state_capacity"] == (16 if full else 272) and snap["kv_token_capacity"] == 524288,
                  "State/KV budget mismatch")
            check(snap["local_state_cap"] == 4 and snap["asynchronous"] == full and
                  snap["allocator"] == ("dp" if full else "greedy"), "Planner policy mismatch")
            account = snap["budget_accounting"]
            check(account["state_to_factor_tokens"] == 128 and
                  account["state_temporal_bytes_per_slot"] == 128 * account["factor_raw_bytes_per_token"] and
                  account["dominant_capacity_bytes"] == 272 * account["state_temporal_bytes_per_slot"],
                  "Dominant budget mismatch")
            graph, ar = snap["prefill_graph"], snap["custom_all_reduce_v2"]
            check(graph["buckets"] == buckets and sorted(s["size"] for s in graph["shapes"]) == buckets and
                  all(s["variant_label"] is None for s in graph["shapes"]), "Graph configuration mismatch")
            check(ar["class"] == "CustomAllReduceV2" and ar["disabled"] is False and
                  ar["max_pull_size"] == 32 * 1024**2 and ar["graph_inputs_registered"] > 0 and
                  all(ar["config"][mode]["two_shot_pull_threshold"] == 32 * 1024**2
                      for mode in ("eager", "graph")), "AR32 configuration mismatch")
            check(all(math.isfinite(snap[k]) and snap[k] >= 0 for k in MEMORY_KEYS), "Invalid memory measurement")
            check(0 <= snap["occupied_state_slots"] <= snap["peak_state_slots"] <= snap["state_capacity"],
                  "Invalid State occupancy")
            if edge == "start":
                check(snap["occupied_state_slots"] == snap["runtime_families"] == 0, "Non-cold State start")
            if full:
                factor = snap["full_factor"]
                check(factor["capacity_tokens"] == 32768 and 0 <= factor["used_tokens"] <= 32768,
                      "Factor budget/occupancy mismatch")
                if edge == "start":
                    check(factor["used_tokens"] == 0, "Non-cold Factor start")
                check(snap["shared_storage"]["same_raw_and_state_storage"] and
                      snap["shared_storage"]["ownership"]["reader_refs"] == 0 and
                      factor["chunk_continuations"] == 0, "Shared storage/live reader mismatch")
            else:
                check(snap["full_factor"] is None, "SPC unexpectedly has Factors")
                check(all(snap["spc_policy"][k] == v for k, v in EXPECTED_POLICY.items()),
                      "SPC periodic policy mismatch")
            ranks.append(snap)
        memory[edge] = ranks
    for start, stop in zip(memory["start"], memory["stop"]):
        check(start["budget_accounting"] == stop["budget_accounting"], "Budget drift during run")
    return memory


def historical(contract, jobs, offsets, evidence):
    """Recompute historical accepted/replay quantiles; never invent missing history."""
    result = {}
    accepted = Path(contract["historical_accepted"])
    replay = Path(contract["historical_exact_replay"])
    summary_path = replay / "analysis/summary.json"
    if not summary_path.exists():
        return {key: dict(metrics=None, issues=[f"Missing historical evidence: {summary_path}"])
                for key in ("accepted", "exact_replay", "spc_4k")}
    saved = read(summary_path, evidence)
    paths = {"accepted": [accepted.with_name(accepted.name.removesuffix("1") + str(i)) for i in (1, 2, 3)],
             "exact_replay": [Path(r["folder"]) for r in saved["runs"]]}
    for key, folders in paths.items():
        item = dict(metrics=None, issues=[], folders=[str(p) for p in folders], measurement="historical")
        result[key] = item
        if any(not (p / "state_plain/requests.json").exists() for p in folders):
            item["issues"].append("Missing historical raw requests; quantiles not imputed")
            continue
        pairs = []
        for folder in folders:
            config = read(folder / "configuration.json", evidence)
            check(config["input_sha256"] == contract["input_sha256"] and config["rate"] == contract["rate"] and
                  config["model"] == contract["model"] and config["tp"] == contract["tp"] and
                  config["gpus"] == contract["gpus"], f"Historical workload mismatch: {folder}")
            check(read(folder / "arrival_contract.json", evidence)["offsets"] == offsets, "Historical arrivals mismatch")
            rows = read(folder / "state_plain/requests.json", evidence)
            measured = request_check(rows, jobs, offsets)
            match_metrics(measured, read(folder / "validation.json", evidence)["metrics"], str(folder))
            pairs.append((measured, rows))
        measured = aggregate(pairs)
        match_metrics(measured, saved["historical" if key == "accepted" else "current"], key)
        item.update(metrics=measured, token_rows=[rows for _, rows in pairs], verified=True)
    spc = dict(saved["spc"])
    spc["ttft_ms"] = {**spc["ttft_ms"], "p95": spc["ttft_ms"].get("p95")}
    result["spc_4k"] = dict(metrics=spc, measurement="historical", verified=False,
        issues=["4K graphs: unfair execution comparison; descriptive only."])
    if spc["ttft_ms"]["p95"] is None:
        result["spc_4k"]["issues"].append("Historical SPC P95 missing from recorded summary; not imputed")
    return result


def analyze(base):
    base = Path(base).resolve()
    evidence = {}
    contract = read(base / "contract.json", evidence)
    check(contract["stage"] == 1 and contract["rounds"] == 3, "Expected stage1, three rounds")
    check(read(base / "status.json", evidence)["status"] == "complete", "Six trials not complete")
    check(read(base / "workspace_restoration.json", evidence)["all_restored"], "Workspace not restored")
    order = contract["order"]
    check(len(order) == 6 and {(r["arm"], r["round"]) for r in order} ==
          {(a, i) for a in ("spc", "full") for i in (1, 2, 3)}, "Incomplete/duplicate six-run contract")
    source = Path(contract["input"])
    jobs = read(source, evidence)["jobs"]
    check(evidence[str(source.resolve())] == contract["input_sha256"], "Workload SHA mismatch")
    arrival_path = Path(contract["arrivals"])
    arrival = read(arrival_path, evidence)
    check(evidence[str(arrival_path.resolve())] == contract["arrivals_sha256"], "Arrival SHA mismatch")
    offsets = arrival["offsets"]
    check(len(jobs) == len(offsets) == contract["requests"], "Contract request count mismatch")
    runs, bykey, common = [], {}, None
    for entry in order:
        arm, repeat, folder = entry["arm"], entry["round"], Path(entry["folder"]).resolve()
        check(folder == base.parent / f"{base.name}_{arm}_r{repeat}", "Expected independent sibling run directory")
        config = read(folder / "configuration.json", evidence)
        for key in ("model", "tp", "gpus", "rate", "requests", "input_sha256"):
            check(config[key] == contract[key], f"Configuration mismatch: {folder} {key}")
        check(Path(config["input"]).resolve() == source.resolve(), "Source path mismatch")
        check(read(folder / "arrival_contract.json", evidence) == arrival, "Run arrival contract mismatch")
        validation = read(folder / "validation.json", evidence)
        check(validation["status"] == "passed" and validation["diagnostic"] is False and
              validation["frozen_inputs"] and validation["frozen_arrivals"], "Run validation failed/diagnostic")
        if arm == "full":
            check(config["sources"] == contract["historical_manifest"] and
                  config["template"] == contract["templates"]["full"], "Full is not accepted configuration/source")
        else:
            check(config["template"] == contract["templates"]["spc"], "SPC launch template mismatch")
        rows = read(folder / "state_plain/requests.json", evidence)
        measured = request_check(rows, jobs, offsets)
        match_metrics(measured, validation["metrics"], str(folder))
        launch = read(folder / "state_plain/server/launch.json", evidence)
        signature = execution_signature(launch)
        check(signature == execution_signature(contract["templates"][arm]),
              "Actual execution differs from contracted launch template")
        if common is None:
            common = signature
        check(signature == common, "Actual common launch execution differs across trials")
        warmup = read(folder / "execution_warmup.json", evidence)
        check(len(warmup["rows"]) == 9 and warmup["observation_disabled"] and warmup["cache_flush_follows"],
              "Execution warmup/flush mismatch")
        check(warmup["shapes"] == [[1, 1024], *[[i, 128] for i in range(1, 9)]],
              "Execution warmup shapes mismatch")
        memory = memory_check(folder, arm, contract["buckets"], evidence)
        work = dict(active_token_total=measured["active_token_total"], prompt_token_total=measured["prompt_token_total"],
                    cached_token_total=measured["cached_token_total"], per_rank_factor_delta=None)
        if arm == "full":
            work["per_rank_factor_delta"] = [{key: b["full_factor"][key] - a["full_factor"][key]
                for key in ("captured_tokens", "replay_tokens", "restored_requests")}
                for a, b in zip(memory["start"], memory["stop"])]
        graph_batches = validation.get("graph_batches")
        issues = []
        if graph_batches is None:
            log = folder / "state_plain/server/server.log"
            if log.exists():
                from run_prefill8192_serving import batches
                raw = log.read_bytes()
                evidence[str(log)] = hashlib.sha256(raw).hexdigest()
                graph_batches = batches(raw.decode(errors="replace"))
            else:
                issues.append("Measured graph batches unavailable: no validation field or server log")
        buckets = Counter(min(b for b in contract["buckets"] if b >= r["tokens"])
                          for r in graph_batches if r["graph"]) if graph_batches is not None else None
        run = dict(arm=arm, round=repeat, folder=str(folder), metrics=measured,
            completed_requests=len(rows), errors=0, validation=validation, configuration=config,
            launch=launch, memory=memory, warmup_shapes=warmup["shapes"], work=work,
            graph_batches=graph_batches, graph_bucket_counts=dict(buckets) if buckets is not None else None,
            actual_send_offsets_s=[r["actual_send_offset_s"] for r in rows], issues=issues)
        runs.append(run)
        bykey[arm, repeat] = (measured, rows)
    aggregates = {arm: aggregate([bykey[arm, i] for i in (1, 2, 3)]) for arm in ("spc", "full")}
    tokens = dict(within_method={arm: [dict(first_round=a, second_round=b,
        **token_diff(bykey[arm, a][1], bykey[arm, b][1])) for a, b in ((1, 2), (1, 3), (2, 3))]
        for arm in ("spc", "full")},
        across_methods=[dict(round=i, **token_diff(bykey["spc", i][1], bykey["full", i][1])) for i in (1, 2, 3)])
    history = historical(contract, jobs, offsets, evidence)
    historical_tokens = {}
    for key, item in history.items():
        old_rows = item.pop("token_rows", None)
        if old_rows is not None:
            historical_tokens[key] = [dict(round=i, **token_diff(old_rows[i-1], bykey["full", i][1]))
                                       for i in (1, 2, 3)]
    comparisons = {"full_vs_current_spc": changes(aggregates["full"], aggregates["spc"])}
    for arm, current in aggregates.items():
        for key, reference in history.items():
            comparisons[f"{arm}_vs_historical_{key}"] = changes(current, reference["metrics"]) if reference["metrics"] else None
    actual_pairs = [dict(round=i, max_abs_send_offset_delta_ms=max(abs(a["actual_send_offset_s"] -
        b["actual_send_offset_s"]) * 1000 for a, b in zip(bykey["spc", i][1], bykey["full", i][1])))
        for i in (1, 2, 3)]
    return dict(status="validated", contract=contract, runs=runs, aggregates=aggregates,
        historical=history, comparisons=comparisons,
        per_round_comparisons=[dict(round=i, **changes(bykey["full", i][0], bykey["spc", i][0])) for i in (1, 2, 3)],
        output_tokens=tokens, historical_output_tokens=historical_tokens,
        input_arrival_validation=dict(source_sha_verified=True, request_metadata_matches_source=True,
            planned_arrivals_identical=True, actual_send_pair_deltas=actual_pairs,
            limits="Actual prompt bytes are not logged; verified hashed source and request metadata. Actual sends have measured jitter."),
        common_execution=common, evidence_sha256=evidence,
        definitions=dict(ttft="Client send to first nonempty SSE output token, milliseconds.",
            p50="statistics.median; P95/P99 sorted sample at round(q*(N-1)), matching existing P99.",
            goodput="Requests with TTFT <= 500ms / (last client finish - first client send); completion window, not offered rate.",
            pooling="Pooled request quantiles; sum of SLO-passed requests / sum of independent run completion windows.",
            budget="1 State = 128 raw Factor tokens; 272 State vs State16+Factor32768; g/beta/aux/graphs separate.",
            memory="Per-rank start/stop allocated/reserved and allocator peaks; device-used endpoint snapshots are not device peaks.",
            work="prompt-cached client accounting; Factor counters are stop-start per rank, not summed across TP replicas.",
            scope="Current Full is the accepted implementation, not a new optimization. Historical comparisons are descriptive.",
            tokens="Differences per aligned request, all within-method round pairs and same-round cross-method pairs; no numerical certification."))


def fmt(value):
    return "missing" if value is None else f"{value:.3f}"


def write_report(base, report):
    base = Path(base)
    contract = report["contract"]
    lines = ["# Stage 1 fair execution baseline", "",
        f"{contract['model']}; TP{contract['tp']}, GPUs{contract['gpus']}; ToolMind four-family, "
        f"{contract['requests']} requests/run, {contract['rate']} req/s; seeds {contract['arrival_seed']}/{contract['server_seed']}.",
        "State272 vs State16+Factor32768; KV524288, chunk/prefill8192, 6K/8K graphs, AR32MiB; nine execution warmups then cold flush.",
        "Current Full repeats the accepted implementation; this is not a new optimization. Historical SPC uses4K graphs and is unfair as an execution baseline.", "",
        "| Measurement | Mean ms | P50 ms | P95 ms | P99 ms | Goodput req/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    rows = [(f"Historical {key}", ref["metrics"]) for key, ref in report["historical"].items()]
    rows += [(f"Current {r['arm']} round{r['round']}", r["metrics"]) for r in report["runs"]]
    rows += [(f"Current {arm} pooled3", measured) for arm, measured in report["aggregates"].items()]
    for label, m in rows:
        lines.append("| " + label + " | " + " | ".join([fmt(m["ttft_ms"].get(k)) if m else "missing"
            for k in QUANTILES] + [fmt(m.get("slo_goodput_rps")) if m else "missing"]) + " |")
    lines += ["", report["definitions"]["goodput"], report["definitions"]["pooling"],
              report["definitions"]["p50"], "", "| Comparison | Mean reduction % | P50 % | P95 % | P99 % | Goodput increase % |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in report["comparisons"].items():
        lines.append("| " + name + " | " + " | ".join([fmt(c["ttft_reduction_pct"].get(k)) if c else "missing"
            for k in QUANTILES] + [fmt(c["goodput_increase_pct"]) if c else "missing"]) + " |")
    lines += ["", "Output token differences (differing requests / compared requests):"]
    for arm, comparisons in report["output_tokens"]["within_method"].items():
        for c in comparisons:
            lines.append(f"- Within {arm} r{c['first_round']}/r{c['second_round']}: {c['differing_requests']}/{c['compared_requests']}")
    for c in report["output_tokens"]["across_methods"]:
        lines.append(f"- SPC/Full round{c['round']}: {c['differing_requests']}/{c['compared_requests']}")
    lines += ["", "Hashed input, request identities/metadata and planned arrival offsets match all six runs. "
              "Actual sends are independently checked against timestamps and send lag; they need not be identical.",
              json.dumps(report["input_arrival_validation"]["actual_send_pair_deltas"]), "",
              "| Run/rank | Edge | State used/peak/cap | Factor used/cap | Dominant GiB | Allocated GiB | Reserved GiB | Peak allocated GiB | Peak reserved GiB | Device-used GiB |",
              "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in report["runs"]:
        for edge, snaps in run["memory"].items():
            for s in snaps:
                factor = s["full_factor"]
                values = [s["budget_accounting"]["dominant_capacity_bytes"], *[s[k] for k in MEMORY_KEYS]]
                lines.append(f"| {run['arm']} r{run['round']}/TP{s['rank']} | {edge} | "
                    f"{s['occupied_state_slots']}/{s['peak_state_slots']}/{s['state_capacity']} | "
                    + (f"{factor['used_tokens']}/{factor['capacity_tokens']}" if factor else "not applicable")
                    + " | " + " | ".join(fmt(v / 1024**3) for v in values) + " |")
    lines += ["", report["definitions"]["budget"], report["definitions"]["memory"], "",
        "Four-rank budget accounting (raw/g/beta/aux), component bytes, captured graph shapes/stats, AR configuration, "
        "SPC policy, work deltas, actual arrivals, commands and configuration/source manifests are retained in summary.json.", ""]
    for run in report["runs"]:
        lines.append(f"- {run['arm']} r{run['round']}: active prefill={run['work']['active_token_total']}; "
                     f"graph buckets={run['graph_bucket_counts']}; Factor deltas={run['work']['per_rank_factor_delta']}")
        lines.extend(f"- Missing evidence: {issue}" for issue in run["issues"])
    lines.extend(f"- Historical {key}: {issue}" for key, ref in report["historical"].items() for issue in ref["issues"])
    lines += ["", "Three serial repeats do not establish whole-machine exclusivity, confidence intervals or numerical accuracy.", ""]
    output = base / "analysis"
    output.mkdir(exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tag", default="stage1_fair_baseline_r1")
    group.add_argument("--base", type=Path)
    args = parser.parse_args()
    if args.base is None:
        check(Path(args.tag).name == args.tag and args.tag not in (".", ".."), "Invalid tag")
    base = args.base if args.base is not None else BASE / args.tag
    try:
        report = analyze(base)
    except KeyError as error:
        raise ValueError(f"Missing required stage1 evidence field: {error}") from error
    write_report(base, report)
    print(json.dumps(dict(status=report["status"], runs=len(report["runs"]), analysis=str(base / "analysis"))))


if __name__ == "__main__":
    main()
