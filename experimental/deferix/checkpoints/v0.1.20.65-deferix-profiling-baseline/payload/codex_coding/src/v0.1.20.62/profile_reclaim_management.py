"""Offline Python profiling of a fixed CPU reclaim transaction.

Diagnostic times include cProfile perturbation and are not serving performance.
Self times partition recorded work; cumulative times nest and must not be added.
"""

import argparse
import cProfile
import json
from pathlib import Path
import pstats
import statistics
import time

from benchmark_reclaim_tree_facts import counters
from test_reclaim_tree_facts import CONFIG
from test_reclaim_transaction import ROOT, build_fixture, cleanup, provenance


STAGES = {
    ("tree_factor_cache.py", "_maintain_candidates"): "candidate_maintenance",
    ("tree_factor_cache.py", "_reclaim_pages"): "page_yield_scan",
    ("tree_factor_cache.py", "_factor_leaf"): "leaf_check",
    ("tree_factor_cache.py", "_reclaim_snapshot"): "reclaim_receipt",
    ("cold_tail_value.py", "refresh"): "refresh_with_cold_tail",
    ("cold_tail_value.py", "_prepare_cold_group"): "cold_group_build",
    ("reclaim_cold_inputs.py", "prepare"): "cold_input_reuse",
    ("reclaim_cold_inputs.py", "_check_records"): "cold_record_check",
    ("factor_reclaim_value.py", "refresh"): "base_value_refresh",
    ("factor_reclaim_value.py", "_capture"): "value_snapshot",
    ("factor_reclaim_value.py", "_registrations"): "registration_check",
    ("factor_reclaim_value.py", "_capture_records"): "record_capture",
    ("cold_tail_value.py", "loss"): "loss_with_cold_tail",
    ("factor_reclaim_value.py", "loss"): "empirical_loss",
    ("factor_reclaim_value.py", "_service"): "service_cost",
    ("factor_reclaim_candidates.py", "replace"): "candidate_replace",
    ("factor_reclaim_candidates.py", "discard"): "candidate_discard",
    ("factor_reclaim_candidates.py", "select"): "heap_selection",
    ("replayssm_convreplay_factor.py", "can_retire_shared"): "pool_retire_check",
    ("replayssm_convreplay_factor.py", "_validate"): "pool_ref_validate",
    ("replayssm_convreplay_factor.py", "_retire_pages"): "physical_retirement",
    ("reclaim_tree_facts.py", "capture"): "tree_facts_capture",
    ("tree_factor_facts.py", "_build_tree_factor_facts"): "tree_facts_build",
    ("tree_factor_facts.py", "_reuse_transaction_topology"): "tree_topology_validation",
    ("factor_reclaim_value.py", "_capture_ready"): "ready_inventory",
    ("factor_reclaim_value.py", "_capture_demand"): "demand_capture",
    ("factor_reclaim_value.py", "_coverage_summary"): "full_coverage_summary",
    ("reclaim_group_reuse.py", "group_rows"): "group_rows_lookup",
    ("reclaim_group_reuse.py", "calculate_group_rows"): "group_rows_calculation",
    ("reclaim_group_reuse.py", "_valid_weighted_rows"): "weighted_row_validation",
    ("reclaim_local_coverage.py", "prepare"): "local_prepare",
    ("reclaim_local_coverage.py", "build"): "local_group_build",
    ("reclaim_local_coverage.py", "__post_init__"): "local_depth_owner_build",
    ("reclaim_local_coverage.py", "get"): "local_group_lookup",
    ("reclaim_local_coverage.py", "summary"): "local_summary",
    ("reclaim_local_coverage.py", "delete"): "local_delete",
    ("reclaim_local_coverage.py", "ordered_matches"): "local_matches_materialization",
    ("reclaim_local_coverage.py", "clear"): "local_clear",
    ("cold_tail_value.py", "_cold_coverage"): "cold_coverage_summary",
    ("reclaim_candidate_reuse.py", "_proof"): "candidate_proof",
    ("reclaim_candidate_reuse.py", "maintain"): "candidate_local_maintenance",
    ("reclaim_candidate_reuse.py", "selected"): "candidate_selected_check",
    ("reclaim_candidate_reuse.py", "count"): "candidate_counter_update",
    ("reclaim_candidate_reuse.py", "clear"): "candidate_context_clear",
    ("factor_reclaim_candidates.py", "rebase"): "candidate_rebase",
    ("factor_reclaim_candidates.py", "current_action"): "candidate_action_lookup",
    ("factor_reclaim_value.py", "_capture_snapshot"): "value_snapshot_body",
    ("reclaim_local_coverage.py", "materialize"): "lazy_matches_materialize",
    ("cold_tail_value.py", "_cold_context_coverage"): "cold_summary_consumer",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--mode", default="reuse_facts")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("fresh directory name required")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(parents=True, exist_ok=False)
    result = dict(status="running", mode=args.mode, config=dict(CONFIG, pages=128,
                  tail_headroom_pages=0), diagnostic=True, samples=[],
                  timing="cProfile-perturbed host times; cumulative stages overlap",
                  online_ttft=False,
                  preflight="One untimed native whole transaction loads lazy modules; every profile uses a fresh fixture")
    raw_path = output / "raw.json"
    source = None
    try:
        fixture = build_fixture(args.mode, tail=False,
            **{key: value for key, value in CONFIG.items() if key != "shortage"})
        try:
            target = fixture.cache.pool.available_pages + CONFIG["shortage"]
            fixture.cache._reclaim_for_pages(target)
            assert fixture.cache.pool.available_pages >= target
            fixture.assert_only_node_owners()
        finally:
            cleanup(fixture)
        source = provenance()
        result["provenance"] = source
        for scenario, tail in (("whole", False), ("tail", True)):
            for repeat in range(3):
                fixture = build_fixture(args.mode, tail=tail,
                    **{key: value for key, value in CONFIG.items() if key != "shortage"})
                cache = fixture.cache
                try:
                    before = counters(cache)
                    cold_before = dict(cache.value_adapter._cold_stats)
                    target = cache.pool.available_pages + CONFIG["shortage"]
                    profiler = cProfile.Profile()
                    started = time.perf_counter_ns()
                    profiler.enable()
                    try:
                        cache._reclaim_for_pages(target)
                    finally:
                        profiler.disable()
                    elapsed = time.perf_counter_ns() - started
                    after = counters(cache)
                    if args.mode == "reuse_candidates":
                        assert after.get("reclaim_candidate_retained", 0) > before.get("reclaim_candidate_retained", 0)
                        assert after.get("reclaim_candidate_full_fallback_unsupported_adapter", 0) == before.get("reclaim_candidate_full_fallback_unsupported_adapter", 0)
                    stats = pstats.Stats(profiler)
                    assert cache.pool.available_pages >= target
                    assert not any(name == "_find_and_load" for _, _, name in stats.stats), (
                        "Lazy module import entered the profile; preflight did not cover this path")
                    filename = f"{scenario}_{repeat}.prof"
                    profiler.dump_stats(str(output / filename))
                    functions = []
                    for (path, line, name), (primitive, calls, own, total, _) in stats.stats.items():
                        functions.append(dict(file=path, line=line, function=name,
                            stage=STAGES.get((Path(path).name, name)), calls=calls,
                            primitive_calls=primitive, self_ms=own * 1000,
                            inclusive_ms=total * 1000))
                    functions.sort(key=lambda row: row["self_ms"], reverse=True)
                    cold = cache.value_adapter._cold_stats
                    result["samples"].append(dict(scenario=scenario, repeat=repeat,
                        elapsed_ms=elapsed / 1e6, profile=filename, functions=functions,
                        counters={key: after.get(key, 0) - before.get(key, 0)
                                  for key in before.keys() | after.keys()},
                        cold_counters={key: cold.get(key, 0) - cold_before.get(key, 0)
                                       for key in cold.keys() | cold_before.keys()}))
                    fixture.assert_only_node_owners()
                    if source is None:
                        source = provenance()
                    else:
                        assert provenance()["sources_sha256"] == source["sources_sha256"]
                    result["provenance"] = source
                    raw_path.write_text(json.dumps(result, indent=2) + "\n")
                finally:
                    cleanup(fixture)
        summary = {}
        for scenario in ("whole", "tail"):
            samples = [row for row in result["samples"] if row["scenario"] == scenario]
            stage_rows = {}
            for name in STAGES.values():
                rows = [row for sample in samples for row in sample["functions"] if row["stage"] == name]
                stage_rows[name] = {key: sum(row[key] for row in rows) / len(samples)
                                   for key in ("calls", "self_ms", "inclusive_ms")}
            summary[scenario] = dict(elapsed_ms=statistics.mean(row["elapsed_ms"] for row in samples),
                                     stages=stage_rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        result["status"] = "passed"
    except BaseException as exc:
        result.update(status="failed", error=repr(exc))
        raise
    finally:
        raw_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(output)


if __name__ == "__main__":
    main()
