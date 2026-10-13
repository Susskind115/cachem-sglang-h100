"""Validate raw whole-path runs and separate profiled costs from plain TTFT."""

import argparse
import itertools
from pathlib import Path
import statistics

import analyze_factor_reclaim_minimal as raw
import analyze_tail_reclaim_overhead as overhead
from analyze_tree_factor_serving import audit_server_log
from analyze_demand_posterior_serving import launch_identity
import run_whole_common_serving as trial

read, sha, save = trial.read, trial.sha, trial.save


def mismatches(left, right):
    a, b = ({r["original_index"]: r for r in rows} for rows in (left, right))
    assert len(a) == len(b) == 132 and a.keys() == b.keys()
    different = [i for i in sorted(a) if a[i]["output_token_ids"] != b[i]["output_token_ids"]]
    return dict(pairs=132, count=len(different), indices=different)


def pooled(samples):
    rows = [row for run, data in samples for row in data]
    xs = sorted(r["ttft_ms"] for r in rows)
    window = sum(run["metrics"]["completion_window_s"] for run, _ in samples)
    return dict(requests=len(xs), ttft_ms=dict(mean=statistics.mean(xs),
        p50=statistics.median(xs), p99=xs[round(.99 * (len(xs)-1))], max=max(xs)),
        completion_window_s=window,
        slo_goodput_rps=sum(r["ttft_ms"] <= 500 for r in rows) / window,
        active_token_total=sum(r["prompt_tokens"]-r["cached_tokens"] for r in rows),
        round_means=[run["metrics"]["ttft_ms"]["mean"] for run, _ in samples])


def analyze_lane(base, config, lane, jobs, offsets):
    arm = lane["arm"]
    run, rows = raw.analyze(base, arm, config["methods"][arm], jobs, offsets)
    audit_server_log(run)
    assert rows is not None and not run["server_errors"], run["issues"] or run["server_errors"]
    assert launch_identity(run["launch"]) == launch_identity(config["launch_templates"][arm])
    path = Path(run["path"])
    assert run["launch"]["environment"]["LIFECYCLE_OUTPUT"] == str(path)
    warm = read(path.parent / "execution_warmup.json")
    assert warm["shapes"] == [[1,1024], [1,128], [2,128], [3,128], [4,128],
                              [5,128], [6,128], [7,128], [8,128]]
    traces = []
    for edge, snapshots in run["memory"].items():
        for snapshot in snapshots:
            factor = snapshot["full_factor"]
            assert factor["reclaim_selection"] == "sequential"
            assert factor["tail_reclaim_enabled"] is False and factor["tail_reclaim_headroom_pages"] == 0
            assert all(value == 0 for value in factor["tail_reclaim_stats"].values())
            assert factor["candidate_table"]["satisfying_selections"] == 0
            if lane["mode"] == "baseline":
                assert "tail_reclaim_trace" in factor
            else:
                assert "tail_reclaim_trace" not in factor
            if edge == "stop":
                assert snapshot["shared_storage"]["ownership"]["reader_refs"] == 0
                assert factor["chunk_continuations"] == 0
                traces.append(factor["cold_tail_reclaims"])
    assert len(traces) == 4 and all(t == traces[0] for t in traces)
    profiles = {}
    for rank in range(4):
        target = path / f"whole_common_profile_rank{rank}.json"
        if config["phase"] == "profile":
            profile = read(target)
            assert profile["schema_version"] == 1 and profile["mode"] == lane["mode"]
            assert profile["rank"] == rank and profile["interval"]["complete"]
            assert profile["interval"]["window"] == 1
            assert profile["interval"]["start_ns"] < profile["interval"]["stop_ns"]
            stages = profile["stages"]
            trace_calls = len(traces[rank]["rows"]) + traces[rank]["dropped"]
            assert stages["tail_trace"]["calls"] == (trace_calls if lane["mode"] == "baseline" else 0)
            if lane["mode"] == "common_off":
                assert stages["split_candidate_discard"]["calls"] == 0
            assert stages["valuation_loss"]["calls"] > 0
            profiles[str(rank)] = profile
            run["evidence_sha256"][str(target.relative_to(base))] = sha(target)
        else:
            assert not target.exists(), "Plain lane must not collect detailed profiling"
    detail = overhead.measure(base, arm.removeprefix("full_factor_"))
    counters = run["memory"]["stop"][0]["full_factor"]
    receipts = read(path / "factor_aware_rank0.json")
    return dict(arm=arm, mode=lane["mode"], round=lane["round"], phase=config["phase"],
        path=str(path), status="passed", metrics=run["metrics"], timing=run["timing"],
        prefill_batches=run["prefill_batches"], coarse_breakdown=detail,
        profiles=profiles, factor_counters={k: counters.get(k) for k in
            ("captured_tokens", "replay_tokens", "restored_requests", "reclaim_calls", "reclaim_freed_tokens")},
        accepted_plans=sum(bool(e["accepted"]) for e in receipts["accepted"]),
        evidence_sha256=run["evidence_sha256"]), rows


def historical():
    base = trial.RESULTS
    locations = {
        "SPC State-only (historical)": [base / "toolmind_four_family_reclaim32768_r2/rate8/spc_state_only_r1/state_plain"],
        "Previous whole (historical, two rounds)": [trial.HISTORY / f"rate8/full_factor_whole_round{r}_r1/state_plain" for r in (1,2)],
        "Previous tail8 (historical, two rounds)": [trial.HISTORY / f"rate8/full_factor_tail8_round{r}_r1/state_plain" for r in (1,2)],
        "Old sequential (historical)": [base / "sequential_reclaim_r1/rate8/full_factor_sequential_r1/state_plain"],
    }
    results = {}
    samples = {}
    for name, paths in locations.items():
        pairs = []
        evidence = {}
        for path in paths:
            rows = read(path / "requests.json")
            assert read(path / "status.json") == dict(status="completed", requests=132)
            assert len(rows) == 132 and [r["original_index"] for r in rows] == list(range(132))
            pairs.append((dict(metrics=raw.metrics(rows)), rows))
            for p in (path / "requests.json", path / "status.json", path / "server/launch.json"):
                evidence[str(p)] = sha(p)
        results[name] = dict(metrics=pooled(pairs), evidence_sha256=evidence)
        samples[name] = pairs
    return results, samples


def write_analysis(base):
    config, jobs, offsets = trial.verify(base, live=False)
    pairs = [analyze_lane(base, config, lane, jobs, offsets) for lane in config["lanes"]]
    for (left, _), (right, _) in zip(pairs, pairs[1:]):
        assert left["timing"]["last_finish_s"] < right["timing"]["first_send_s"]
    history, old_samples = historical()
    aggregates = {mode: pooled([p for p in pairs if p[0]["mode"] == mode]) for mode in trial.MODES}
    comparisons = {mode: {name: raw.improvement(row["metrics"], metrics) for name, row in history.items()}
                   for mode, metrics in aggregates.items()}
    for mode in trial.MODES[1:]:
        comparisons[mode]["current baseline"] = raw.improvement(aggregates["baseline"], aggregates[mode])
    differences = {}
    for (a, aa), (b, bb) in itertools.combinations(pairs, 2):
        if a["round"] == b["round"] or a["mode"] == b["mode"]:
            differences[a["arm"] + " vs " + b["arm"]] = mismatches(aa, bb)
    old = old_samples["Old sequential (historical)"][0][1]
    for run, rows in pairs:
        differences[run["arm"] + " vs old sequential"] = mismatches(rows, old)
    result = dict(status="complete", phase=config["phase"], configuration=config,
        runs=[r for r, _ in pairs], historical=history, aggregates=aggregates,
        comparisons=comparisons, output_token_mismatches=differences,
        limitations=["Profile timings perturb execution; plain phase is the performance comparison.",
            "Host inclusive timers overlap. Per-request amortization is not additive TTFT attribution.",
            "Server forward includes host work and waits, not GPU kernels alone.",
            "Start/stop report costs are not business-request critical-path costs.",
            "Two repetitions and one workload do not prove general or statistically significant improvement.",
            "Output differences are reported; numerical precision remains uncertified."])
    folder = base / "analysis"
    folder.mkdir(exist_ok=False)
    save(folder / "summary.json", result)
    print("ANALYSIS", folder / "summary.json", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    write_analysis(parser.parse_args().base)
