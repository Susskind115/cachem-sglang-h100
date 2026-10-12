"""CPU-only pooled analysis of three ordinary AR32 serving rounds."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics
import sys

sys.dont_write_bytecode = True
from analyze_toolmind_four_family import validate_row
from analyze_toolmind_branch_serving import metrics
from analyze_prefill_admission import distribution

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results/v0.1.20.62"
SPC = "SPC State-only (historical, one run)"
PREVIOUS = "Previous Deferix 8K (historical, two runs)"
IDENTITY = ("model", "tp", "gpus", "rate", "input_sha256", "arrival_seed")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, evidence):
    path = Path(path).resolve()
    raw = path.read_bytes()
    evidence[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def verify(hashes, base, evidence):
    check(bool(hashes), "Missing recorded evidence hashes")
    for name, expected in hashes.items():
        path = (base / name).resolve()
        actual = sha(path)
        evidence[str(path)] = actual
        check(actual == expected, f"Evidence SHA mismatch: {path}")


def match_metrics(actual, recorded, label):
    for key, value in recorded.items():
        check(key in actual, f"Missing metric {label}.{key}")
        if isinstance(value, dict):
            match_metrics(actual[key], value, f"{label}.{key}")
        elif isinstance(value, (int, float)):
            check(math.isfinite(value) and math.isclose(actual[key], value, rel_tol=1e-9, abs_tol=1e-6),
                  f"Metric disagreement: {label}.{key}")
        else:
            check(actual[key] == value, f"Metric disagreement: {label}.{key}")


def request_metrics(rows, jobs, offsets):
    check(len(rows) == len(jobs) == len(offsets) == 132, "Expected 132 complete requests")
    check(sorted(r["original_index"] for r in rows) == list(range(132)), "Duplicate/missing requests")
    checked = []
    for row in rows:
        i = row["original_index"]
        validate_row(row, jobs[i], offsets[i])
        lag = row["send_lag_ms"]
        check(math.isfinite(lag) and math.isfinite(row["actual_send_offset_s"]), "Nonfinite send lag")
        check(abs(lag - 1000 * (row["actual_send_offset_s"] - offsets[i])) < .001,
              f"Send lag disagreement: {i}")
        checked.append(dict(row, ttft_ms=1000 * (
            row["client_first_token_monotonic_s"] - row["client_sent_monotonic_s"])))
    return metrics(checked), checked


def pooled(pairs):
    rows = [row for measured, data in pairs for row in data]
    window = sum(measured["completion_window_s"] for measured, data in pairs)
    passed = sum(row["ttft_ms"] <= 500 for row in rows)
    means = [measured["ttft_ms"]["mean"] for measured, data in pairs]
    return dict(requests=len(rows), ttft_ms=distribution([r["ttft_ms"] for r in rows]),
        completion_window_s=window, completion_rps=len(rows) / window,
        slo_ms=500, slo_passed=passed, slo_goodput_rps=passed / window,
        active_token_total=sum(r["prompt_tokens"] - r["cached_tokens"] for r in rows),
        send_lag_ms=distribution([r["send_lag_ms"] for r in rows]), round_means=means,
        round_mean_variability_ms=dict(minimum=min(means), maximum=max(means),
            range=max(means) - min(means), population_stddev=statistics.pstdev(means),
            sample_stddev=statistics.stdev(means) if len(means) > 1 else None))


def capacity(lane, state, evidence):
    for rank in range(4):
        snap = read(lane / f"memory_rank{rank}_stop.json", evidence)
        check(snap["rank"] == rank and snap["state_capacity"] == state and
              snap["kv_token_capacity"] == 524288, f"Capacity mismatch: {lane}, rank{rank}")
        account = snap["budget_accounting"]
        check(account["state_to_factor_tokens"] == 128 and
              account["dominant_capacity_bytes"] == 272 * account["state_temporal_bytes_per_slot"],
              f"Dominant budget mismatch: {lane}, rank{rank}")
        if state == 16:
            check(snap["method"] == "full_factor" and snap["full_factor"]["capacity_tokens"] == 32768,
                  f"Factor capacity mismatch: {lane}, rank{rank}")
        else:
            check(snap["method"] == "spc_state_only", f"Method mismatch: {lane}")


def historical(summaries, config, jobs, arrival, evidence):
    result = {}
    # Only these frozen references enter the comparison, never the acceptance run.
    for name, rounds, state in ((SPC, 1, 272), (PREVIOUS, 2, 16)):
        reported = summaries[0].get("historical", {}).get(name)
        item = dict(measurement="historical", rounds=rounds, reported_metrics=reported,
                    metrics=None, verification="unavailable", issues=[])
        result[name] = item
        try:
            check(reported is not None, f"Missing historical metrics: {name}")
            pins = summaries[0]["history_evidence"]
            for summary in summaries:
                check(summary.get("historical", {}).get(name) == reported and
                      summary.get("history_evidence") == pins, "Round historical references disagree")
            verify(pins, Path("/"), evidence)
            paths = [Path(p) for p in pins if Path(p).name == "summary.json"]
            check(len(paths) == 1, "Expected one pinned historical summary")
            old = read(paths[0], evidence)
            base = paths[0].parent.parent
            if name == SPC:
                ref = old["historical"]["SPC State-only (historical)"]
                verify(ref["evidence_sha256"], base, evidence)
                lanes = [Path(p).parent for p in ref["evidence_sha256"]
                         if Path(p).name == "requests.json"]
                expected = ref["metrics"]
            else:
                runs = [r for r in old["runs"] if r["graph_cap"] == 8192]
                lanes = []
                for run in runs:
                    verify(run["evidence_sha256"], base, evidence)
                    requests = [base / p for p in run["evidence_sha256"] if Path(p).name == "requests.json"]
                    check(len(requests) == 1, "Missing historical request evidence")
                    lanes.append(requests[0].parent)
                expected = old["aggregates"]["8192"]
            check(len(lanes) == rounds and len(set(lanes)) == rounds, "Historical round count mismatch")
            check(reported == expected, "Historical summary metrics disagree")
            pairs = []
            for lane in lanes:
                root = lane.parents[2]
                previous_config = read(root / "configuration.json", evidence)
                check(all(previous_config[k] == config[k] for k in IDENTITY), "Historical workload mismatch")
                check(read(root / "arrival_contract.json", evidence) == arrival, "Historical arrival mismatch")
                check(read(lane / "status.json", evidence) == dict(status="completed", requests=132),
                      "Historical run incomplete")
                pairs.append(request_metrics(read(lane / "requests.json", evidence), jobs, arrival["offsets"]))
                capacity(lane, state, evidence)
            measured = pooled(pairs)
            # Historical aggregates also record the active token total and each round mean.
            match_metrics(measured, reported, name)
            item.update(metrics=reported, verified_raw_metrics=measured, verification="verified",
                        run_dirs=[str(p.parent) for p in lanes])
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            item["issues"].append(str(error))
    return result


def changes(current, reference):
    if reference is None:
        return None
    return dict(**{f"{key}_ttft_reduction_pct": 100 * (1 - current["ttft_ms"][key] /
        reference["ttft_ms"][key]) if reference["ttft_ms"][key] else None
        for key in ("mean", "p50", "p99")},
        goodput_increase_pct=100 * (current["slo_goodput_rps"] / reference["slo_goodput_rps"] - 1)
        if reference["slo_goodput_rps"] else None)


def analyze(base):
    evidence = {}
    config = read(base / "configuration.json", evidence)
    check((config["rounds"], config["requests_per_round"], config["output_tokens"], config["rate"],
           config["tp"], config["state_capacity"], config["factor_tokens"], config["kv_tokens"]) ==
          (3, 132, 1, 8, 4, 16, 32768, 524288), "Group contract mismatch")
    folders = [Path(p) for p in config["round_dirs"]]
    check(len(folders) == 3 and all(p.is_absolute() for p in folders) and
          len(set(p.resolve() for p in folders)) == 3, "Expected three distinct absolute round directories")
    workload = read(Path(config["input"]), evidence)
    check(evidence[str(Path(config["input"]).resolve())] == config["input_sha256"], "Input SHA mismatch")
    jobs = workload["jobs"]
    pairs, runs, summaries = [], [], []
    arrival = None
    for index, folder in enumerate(folders, 1):
        local = read(folder / "configuration.json", evidence)
        check(all(local[k] == config[k] for k in (*IDENTITY, "server_seed")), "Round identity mismatch")
        check(local["requests"] == 132 and local["normal_entrypoint"] is True and
              local["engine"] == config["engine"], "Round execution contract mismatch")
        sources = local["sources"]
        check(sources and all(config["source_hashes"].get(p) == h for p, h in sources.items()),
              "Round/group source hashes differ")
        for path, expected in sources.items():
            snapshot = folder / "sources" / expected
            verify({str(snapshot): expected}, folder, evidence)
        contract = read(folder / "arrival_contract.json", evidence)
        check(contract["rate"] == config["rate"] and contract["seed"] == config["arrival_seed"] and
              contract["input"] == config["input"], "Arrival metadata mismatch")
        if arrival is None:
            arrival = contract
        check(contract == arrival, "Round arrivals differ")
        lane = folder / "state_plain"
        check(read(lane / "status.json", evidence) == dict(status="completed", requests=132),
              f"Incomplete round: {folder}")
        measured, rows = request_metrics(read(lane / "requests.json", evidence), jobs, contract["offsets"])
        summary = read(folder / "analysis/summary.json", evidence)
        check(summary["status"] == "passed" and summary["requests"] == 132 and
              all(summary[k] == config[k] for k in ("model", "tp", "rate")), "Acceptance summary mismatch")
        match_metrics(measured, summary["current"], str(folder))
        capacity(lane, 16, evidence)
        pairs.append((measured, rows))
        runs.append(dict(round=index, path=str(folder), metrics=measured))
        summaries.append(summary)
    current = pooled(pairs)
    history = historical(summaries, config, jobs, arrival, evidence)
    dependencies = {str(Path(m.__file__).resolve()): sha(m.__file__) for m in list(sys.modules.values())
                    if getattr(m, "__file__", None) and str(Path(m.__file__).resolve()).startswith(str(HERE.parents[1]))}
    dependencies[str(Path(__file__).resolve())] = sha(__file__)
    return dict(status="complete", configuration=config, runs=runs, current=current, historical=history,
        descriptive_changes={name: changes(current, h["metrics"]) for name, h in history.items()},
        capacity=dict(spc_state_slots=272, deferix_state_slots=16, deferix_factor_tokens=32768,
                      state_to_factor_tokens=128, dominant_state_equivalents=272, kv_tokens=524288),
        evidence_sha256=evidence, analyzer_source_sha256=dependencies,
        limits=["TTFT: first SSE event with nonempty output_ids minus actual client send; not first visible text or server e2e latency.",
                "SLO is TTFT <= 500 ms only; no TPOT criterion; one output token per request.",
                "Pooled quantiles use all 396 requests and the existing distribution convention; round P99 values are not averaged.",
                "Goodput = sum(round SLO passes) / sum(round first-send-to-last-finish windows); no cross-process time span.",
                "Three current rounds are all retained; earlier single acceptance run is excluded. Round variation is descriptive, not significance evidence.",
                "Historical comparisons are descriptive, not causal attribution to AR or any individual implementation change.",
                "Capacity match concerns State temporal + Factor raw dominant budget only, not total VRAM; auxiliary storage, graphs and communication workspaces are separate.",
                "Historical configuration/capacity metadata without a pre-recorded hash are hashed at analysis time; request/launch evidence is checked against recorded hashes."])


def markdown(result):
    def number(value):
        return "MISSING" if value is None else f"{value:.6f}"

    lines = ["# AR32 Ordinary Serving TTFT", "",
        "Qwen3.5-35B-A3B, TP4, GPUs4-7; ToolMind four-family 132 requests/round, frozen arrivals, 8 req/s; current 3 rounds / 396 requests.", "",
        "| System | Measurement | Rounds | State / Factor tokens | Dominant State equivalents | KV tokens | Mean ms | P50 ms | P99 ms | Max ms | Goodput req/s | Evidence |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    entries = [(name, h["measurement"], h["rounds"], "272 / 0" if name == SPC else "16 / 32768",
                h["metrics"], h["verification"]) for name, h in result["historical"].items()]
    entries.append(("Current Deferix AR32 + 6K/8K", "current", 3, "16 / 32768", result["current"], "verified"))
    for name, measurement, rounds, quota, data, verified in entries:
        times = (data or {}).get("ttft_ms", {})
        values = [number(times.get(k)) for k in ("mean", "p50", "p99", "max")]
        values.append(number((data or {}).get("slo_goodput_rps")))
        lines.append(f"| {name} | {measurement} | {rounds} | {quota} | 272 | 524288 | " + " | ".join(values) + f" | {verified} |")
    lines += ["", "1 State = 128 Factor tokens; 16 + 32768/128 = 272 dominant State equivalents. This is not a total-VRAM match.", "",
        "| Current round | Mean ms | P50 ms | P99 ms | Max ms | SLO passes | Window s | Goodput req/s | Active tokens | Send lag mean / P99 / max ms |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for run in result["runs"]:
        m = run["metrics"]
        values = [number(m["ttft_ms"][k]) for k in ("mean", "p50", "p99", "max")]
        lag = " / ".join(number(m["send_lag_ms"][k]) for k in ("mean", "p99", "max"))
        lines.append(f"| {run['round']} | " + " | ".join(values) +
            f" | {m['slo_passed']}/132 | {number(m['completion_window_s'])} | {number(m['slo_goodput_rps'])} | {m['active_token_total']} | {lag} |")
    c = result["current"]
    v = c["round_mean_variability_ms"]
    lines += ["", f"Current SLO passes: {c['slo_passed']}/396; summed completion window: {number(c['completion_window_s'])} s.",
        f"Round mean min/max: {number(v['minimum'])} / {number(v['maximum'])} ms; range {number(v['range'])} ms; population SD {number(v['population_stddev'])} ms; sample SD {number(v['sample_stddev'])} ms.",
        "Pooled send lag ms: " + json.dumps(c["send_lag_ms"], sort_keys=True), "",
        "| Historical reference | Mean reduction % | P50 reduction % | P99 reduction % | Goodput increase % |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for name, delta in result["descriptive_changes"].items():
        lines.append(f"| {name} | " + " | ".join(number((delta or {}).get(k)) for k in
            ("mean_ttft_reduction_pct", "p50_ttft_reduction_pct", "p99_ttft_reduction_pct", "goodput_increase_pct")) + " |")
    for name, h in result["historical"].items():
        lines += ["", name + " round means ms: " + json.dumps((h["reported_metrics"] or {}).get("round_means"))]
        lines += ["Missing/unverified historical comparison: " + issue for issue in h["issues"]]
    lines += ["", "Positive reductions/increases are favorable; all percentages are descriptive.", "",
              *["- " + limit for limit in result["limits"]], "", "Source and raw evidence SHA256: summary.json.",
              "", "```sh", result.get("command", "CPU self-test"), "```", ""]
    return "\n".join(lines)


def self_test(base):
    # Different process clocks/windows and a pooled tail unlike the average round P99.
    pairs = []
    for start, latency in ((100, [10] * 131 + [900]), (10000, [100] * 132), (1000000, [200] * 132)):
        rows = [dict(ttft_ms=x, client_sent_monotonic_s=start + i / 8,
                     client_finished_monotonic_s=start + i / 8 + x / 1000,
                     prompt_tokens=2, cached_tokens=1, send_lag_ms=1) for i, x in enumerate(latency)]
        pairs.append((metrics(rows), rows))
    c = pooled(pairs)
    check(c["requests"] == 396 and c["slo_passed"] == 395 and c["ttft_ms"]["p99"] == 200,
          "Pooling self-test failed")
    check(c["completion_window_s"] == sum(m["completion_window_s"] for m, _ in pairs), "Window self-test failed")
    check(c["slo_goodput_rps"] == 395 / c["completion_window_s"], "Goodput self-test failed")
    check(c["ttft_ms"]["p99"] != statistics.mean(m["ttft_ms"]["p99"] for m, _ in pairs), "P99 fixture ineffective")
    check(changes(c, None) is None, "Missing historical metric was imputed")
    check(changes(dict(ttft_ms=dict(mean=50, p50=50, p99=50), slo_goodput_rps=2),
                  dict(ttft_ms=dict(mean=100, p50=100, p99=100), slo_goodput_rps=1)) ==
          dict(mean_ttft_reduction_pct=50, p50_ttft_reduction_pct=50, p99_ttft_reduction_pct=50,
               goodput_increase_pct=100), "Percentage sign self-test failed")
    if (base / "configuration.json").exists():
        result = analyze(base)
        check(result["current"]["requests"] == 396, "Actual schema check failed")
        check("Current Deferix" in markdown(result), "Markdown self-test failed")
        json.dumps(result, allow_nan=False)
        print(json.dumps(dict(current=result["current"], historical_verification={
            name: dict(status=h["verification"], issues=h["issues"]) for name, h in result["historical"].items()})))
    print("CPU self-test passed; no files written.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=RESULTS / "custom_ar32_ttft_r1")
    parser.add_argument("--output-dir", type=Path, help="New directory; defaults to INPUT/analysis")
    parser.add_argument("--self-test", action="store_true", help="CPU checks only; no files written")
    args = parser.parse_args()
    base = args.input_dir.resolve()
    try:
        if args.self_test:
            self_test(base)
            return
        output = (args.output_dir or base / "analysis").resolve()
        check(not output.exists(), "Output directory already exists; raw/existing evidence is never overwritten")
        result = analyze(base)
        for path in result["evidence_sha256"]:
            source = Path(path)
            check(output != source and not source.is_relative_to(output), "Output overlaps input evidence")
        for run in result["runs"]:
            check(not output.is_relative_to(Path(run["path"]).resolve()), "Output must be outside round directories")
        result["command"] = shlex.join([sys.executable, "-B", str(Path(__file__).resolve()),
            "--input-dir", str(base), "--output-dir", str(output)])
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        text = markdown(result)
        output.mkdir(parents=True, exist_ok=False)
        (output / "summary.json").write_text(payload)
        (output / "summary.md").write_text(text)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    print(output / "summary.json")
    print(output / "summary.md")


if __name__ == "__main__":
    main()
