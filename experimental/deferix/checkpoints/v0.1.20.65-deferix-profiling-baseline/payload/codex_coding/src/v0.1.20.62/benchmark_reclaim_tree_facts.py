"""Serial synthetic CPU microbenchmark; only the main agent runs this script.

Three or four arms, stage-one geometry/seed, three rounds per whole/tail scenario.
Untimed independent-tree verification precedes timing; timed runs use native
snapshot and maintenance counters without trace/oracle/profiling wrappers.
This measures no model, request rate, online TTFT, or GPU performance.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

from benchmark_reclaim_transaction import counters as stage1_counters
from test_reclaim_tree_facts import CONFIG, MODES, verify_facts_pair
from test_reclaim_transaction import ROOT, build_fixture, cleanup, provenance


def counters(cache):
    result = stage1_counters(cache)
    report = cache.value_adapter.report()
    result.update({name: value for name, value in report.items()
                   if name.startswith(("reclaim_validation_", "reclaim_local_", "reclaim_shared_"))})
    for name, value in report.get("cold_tail", {}).get("stats", {}).items():
        result[name if name.startswith("reclaim_cold_") else "cold_" + name] = value
    for name in ("reclaim_record_snapshot_builds", "reclaim_record_snapshot_reuses",
                 "snapshot_ms", "refresh_ms", "tree_fact_validations"):
        result[name] = report.get(name, 0)
    result["candidate_maintenance_ms"] = cache.tree_stats["candidate_maintenance_ms"]
    result["candidate_updates"] = cache.tree_stats["candidate_updates"]
    result.update({name: value for name, value in cache.tree_stats.items()
                   if name.startswith("reclaim_candidate_")})
    result.update({"candidate_" + name: value for name, value in cache.candidates.report().items()
                   if type(value) in (int, float)})
    for name in ("reclaim_tree_captures", "reclaim_tree_full_builds",
                 "reclaim_tree_reuse_captures", "reclaim_tree_reused_facts",
                 "reclaim_tree_rebuilt_facts", "reclaim_tree_reused_edges",
                 "reclaim_tree_rebuilt_edges", "reclaim_tree_fallbacks",
                 "reclaim_tree_unsupported_captures"):
        result[name] = cache.reclaim_fact_stats.get(name, 0)
    # Preserve every native facts counter, including fallback reasons. The
    # Counter gains keys during a transaction, so delta uses the union of keys.
    for name, value in cache.reclaim_fact_stats.items():
        result[name] = value
    return result


def action_signature(trace):
    return [{key: step[key] for key in ("required", "selected", "action", "expected", "actual")}
            for step in trace]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--modes", nargs="+", choices=(*MODES, "reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"), default=MODES)
    args = parser.parse_args()
    modes = tuple(args.modes)
    if len(modes) not in (3, 4) or modes[0] != "reference" or len(set(modes)) != len(modes):
        parser.error("three or four distinct modes with reference first are required")
    previous_mode, current_mode = modes[-2:]
    if current_mode == "reuse_candidates_eligible" and "reuse_candidates" in modes:
        previous_mode = "reuse_candidates"
    base = ROOT / "codex_coding/results/v0.1.20.62/reclaim_tree_facts_stage2_20261016"
    output = args.output_dir or base
    if args.output_dir is None and output.exists():
        output = base.with_name(base.name + "_" + datetime.now(timezone.utc).strftime("%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    source = provenance()
    result = dict(status="running", config=dict(CONFIG, pages=128, tail_headroom_pages=0),
                  rounds=3, arms=modes, samples=[], verification={},
                  workload_kind="synthetic CPU microbenchmark", model=None, request_rate=None,
                  geometry=dict(demand_families=12, demand_rows=48, initial_tree_records=18),
                  metric="CPU full reclaim transaction including scope, excluding fixture build",
                  capacity="128 Factor pages; tail reclaim headroom 0 pages",
                  warmup="same as stage one: fresh fixture per sample, no timed warmup",
                  online_ttft=False, spc_state_only="missing matching baseline; not applicable to this microbenchmark",
                  previous_deferix=previous_mode + ", remeasured with the same source and configuration",
                  baseline="reference, current source with transaction reuse disabled",
                  historical_stage1="not substituted for current same-source measurements",
                  timed_wrappers=False, timed_oracle=False,
                  timing_relationship="snapshot_ms is included in maintenance_ms; both are included in elapsed_ns",
                  provenance=source)
    destination = output / "raw.json"
    summary_destination = output / "summary.json"

    def save():
        destination.write_text(json.dumps(result, indent=2) + "\n")

    save()
    try:
        for scenario, tail in (("whole", False), ("tail", True)):
            verified = {}
            signatures = []
            for mode in modes[1:]:
                observed = {}
                trace = verify_facts_pair(tail=tail, candidate_mode=mode,
                                         metrics=observed, **CONFIG)
                signatures.append(action_signature(trace))
                verified[mode] = dict(steps=len(trace), semantic_parity=True, metrics=observed)
            assert all(signature == signatures[0] for signature in signatures[1:]), "arms differ semantically"
            result["verification"][scenario] = dict(arms=verified, action_signatures=signatures[0],
                                                      full_facts_oracle=True)
            if any(mode.startswith("reuse_candidates") for mode in modes):
                if "reuse_candidates_eligible" in modes or "reuse_candidates_short" in modes:
                    from test_reclaim_candidate_eligibility import verify_transaction
                else:
                    from test_reclaim_candidate_reuse import verify_transaction

                # The legacy query-count oracle wraps _service and deliberately
                # triggers the candidate proof fallback. Also verify native
                # scoring with neither loss nor service replaced.
                native = verify_transaction(tail=tail, probes=False)
                reused = sum(step["native"]["tree"].get("reclaim_candidate_retained", 0)
                             for step in native[-1])
                assert reused > 0, "Native candidate reuse was not verified"
                result["verification"][scenario]["native_candidate_parity"] = dict(
                    steps=len(native[-1]), retained=reused, score_functions_unwrapped=True)
            save()
        # Fixture/cache imports are lazy; fingerprint the complete loaded source
        # set after verification and before the first timed sample.
        source = provenance()
        result["provenance"] = source
        save()
        # Reverse mode order in round one, as in stage one; all runs are serial.
        for round_index in range(3):
            round_modes = modes if round_index % 2 == 0 else tuple(reversed(modes))
            for scenario, tail in (("whole", False), ("tail", True)):
                for mode in round_modes:
                    fixture = build_fixture(mode, tail=tail, pages=128,
                        **{key: value for key, value in CONFIG.items() if key != "shortage"})
                    cache = fixture.cache
                    try:
                        target = cache.pool.available_pages + CONFIG["shortage"]
                        before = counters(cache)
                        started = time.perf_counter_ns()
                        cache._reclaim_for_pages(target)
                        elapsed = time.perf_counter_ns() - started
                        after = counters(cache)
                        delta = {key: after.get(key, 0) - before.get(key, 0)
                                 for key in before.keys() | after.keys()}
                        assert delta["snapshot_captures"] == len(
                            result["verification"][scenario]["action_signatures"])
                        assert cache.pool.available_pages >= target
                        if mode in ("reuse_facts", "reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"):
                            assert delta["reclaim_tree_reuse_captures"] > 0
                            assert delta["reclaim_tree_full_builds"] < delta["snapshot_captures"]
                            assert delta["reclaim_record_snapshot_reuses"] > 0
                        if mode in ("reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"):
                            assert delta["reclaim_cold_group_hits"] > 0
                            assert delta["reclaim_cold_record_scans_avoided"] > 0
                        if mode == "reuse_validated":
                            assert delta["reclaim_validation_hits"] > 0
                            assert delta["reclaim_validation_checks"] > 0
                        if mode in ("reuse_local", "reuse_local_cold", "reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"):
                            assert delta["reclaim_local_hits"] > 0
                            assert delta["reclaim_local_deletions"] > 0
                            assert delta["reclaim_local_geometry_record_scans_avoided"] > 0
                            assert delta["reclaim_local_summary_record_scans_avoided"] > 0
                            assert delta.get("reclaim_validation_hits", 0) == 0
                        if mode in ("reuse_local_cold", "reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"):
                            assert delta["reclaim_cold_summary_hits"] > 0
                            assert delta["reclaim_cold_matches_materializations_avoided"] > 0
                            assert delta.get("reclaim_cold_summary_fallbacks", 0) == 0
                            assert delta["reclaim_local_matches_materializations"] == delta["reclaim_cold_groups_rebuilt"]
                        if mode in ("reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"):
                            assert delta["reclaim_shared_producer_captures"] == delta["snapshot_captures"]
                            assert delta["reclaim_shared_producer_record_checks"] == delta["tree_fact_validations"] > 0
                            assert delta["reclaim_shared_local_record_checks_avoided"] > 0
                            assert delta["reclaim_shared_cold_record_checks_avoided"] > 0
                            assert delta["reclaim_shared_local_topology_node_visits_avoided"] > 0
                        if mode.startswith("reuse_candidates"):
                            assert delta["reclaim_candidate_retained"] > 0
                            assert delta["reclaim_candidate_rebased"] > 0
                            assert delta.get("reclaim_candidate_full_fallback_unsupported_adapter", 0) == 0
                        if mode in ("reuse_candidates_short", "reuse_candidates_eligible"):
                            assert delta["reclaim_candidate_physical_skipped"] > 0
                            assert delta["reclaim_candidate_physical_checked"] > 0
                            assert delta["reclaim_candidate_structure_checks"] == delta["reclaim_candidate_dependency_checks"]
                        if mode == "reuse_candidates_eligible":
                            assert delta["reclaim_candidate_score_dependencies_skipped"] > 0
                            assert delta["reclaim_candidate_score_dependencies_built"] < delta["reclaim_candidate_structure_checks"]
                        fixture.assert_only_node_owners()
                        result["samples"].append(dict(round=round_index, scenario=scenario,
                            mode=mode, elapsed_ns=elapsed, counters=delta,
                            source_hashes=source["sources_sha256"]))
                        save()
                    finally:
                        cleanup(fixture)
        summary = {}
        for scenario in ("whole", "tail"):
            row = {}
            for mode in modes:
                selected = [sample for sample in result["samples"]
                            if sample["scenario"] == scenario and sample["mode"] == mode]
                samples = [sample["elapsed_ns"] / 1e6 for sample in selected]
                counter_names = set().union(*(sample["counters"] for sample in selected))
                row[mode] = dict(samples_ms=samples, mean_ms=statistics.mean(samples),
                    median_ms=statistics.median(samples),
                    counters_mean={name: statistics.mean(sample["counters"].get(name, 0)
                                                         for sample in selected)
                                   for name in sorted(counter_names)})
            row[current_mode + "_reduction_pct"] = {
                baseline: 100 * (1 - row[current_mode]["mean_ms"] / row[baseline]["mean_ms"])
                for baseline in modes[:-1]}
            summary[scenario] = row
        final_provenance = provenance()
        assert source["sources_sha256"] == final_provenance["sources_sha256"], "source changed during measurement"
        summary_destination.write_text(json.dumps(dict(
            workload_kind=result["workload_kind"], config=result["config"], rounds=3,
            arms=modes, baseline=result["baseline"], previous_deferix=result["previous_deferix"],
            spc_state_only=result["spc_state_only"], online_ttft=False,
            timing_relationship=result["timing_relationship"], raw_file="raw.json",
            source_hashes=source["sources_sha256"], summary=summary), indent=2) + "\n")
        result["summary_file"] = summary_destination.name
        result["status"] = "passed"
        save()
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise
    print(json.dumps(summary, indent=2))
    print(destination)
    print(summary_destination)


if __name__ == "__main__":
    main()
