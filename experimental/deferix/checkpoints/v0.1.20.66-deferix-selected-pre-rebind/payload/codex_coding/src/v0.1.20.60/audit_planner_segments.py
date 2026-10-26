"""Count actual segment reuse and Pareto expansion in the 5500-row probe."""

from collections import Counter
import json
import sys
import subprocess
from unittest import mock

from benchmark_planner_cpu import references, history, OUT, equivalent, current_value


class SegmentCache(dict):
    def __init__(self):
        super().__init__()
        self.hits = Counter()
        self.misses = Counter()

    def get(self, key, default=None):
        if isinstance(key, tuple):
            (self.hits if key in self else self.misses)[key] += 1
        return super().get(key, default)


def main():
    value, online = references()
    planner, stock, jobs = history(online.ConvReplayOnlinePlanner)
    group = next(iter(jobs))
    inputs = []

    def collect_input(data, runtime):
        if data.family.family_id == group:
            inputs.append((data, runtime))
        return []

    tokens, evidence = jobs[group]
    with mock.patch.object(
        planner._unified_planner, "build_family_options", side_effect=collect_input
    ):
        planner.observe(tokens, evidence=evidence, native_depth=0, runtimes=stock)
    data, runtime = inputs[0]
    model = planner._unified_planner
    rows, native = model.posterior_demand(data)
    future = model.config.base_future_consumers + data.effective_sample_size
    skeletons = model._state_skeletons(rows, data, runtime, native)
    expected = model.build_family_options(data, runtime)

    # Trace the frozen implementation without changing its candidate generation.
    # This is a count audit; tracing overhead is intentionally not timed.
    code = model._factor_portfolios.__func__.__code__
    source = subprocess.check_output(
        [
            "git",
            "show",
            "befb18485:python/sglang/srt/mem_cache/convreplay_unified_value.py",
        ],
        cwd=OUT.parents[3] / "main_lib/sglang",
        text=True,
    ).splitlines()
    merges = []

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None
        if event == "line" and source[frame.f_lineno - 1].strip() == "frontier = {}":
            local = frame.f_locals
            merges.append(
                {
                    "states": local["states"],
                    "source": local["source"],
                    "next_state": local["next_state"],
                    "page_budget": local["page_budget"],
                    "incoming": sum(len(v) for v in local["frontier"].values()),
                    "local_choices": len(local["choices"]),
                    "before_pareto": sum(len(v) for v in local["combined"].values()),
                }
            )
        if event == "line" and source[frame.f_lineno - 1].strip() == "if with_costs:":
            if merges and "after_pareto" not in merges[-1]:
                merges[-1]["after_pareto"] = sum(
                    len(v) for v in frame.f_locals["frontier"].values()
                )
        if event == "line" and source[frame.f_lineno - 1].strip().startswith(
            "for index, source in enumerate(states):"
        ):
            if merges and "after_pareto" not in merges[-1]:
                merges[-1]["after_pareto"] = sum(
                    len(v) for v in frame.f_locals["frontier"].values()
                )
        return trace

    cache = SegmentCache()
    all_refs, explored_refs = Counter(), Counter()
    summaries = []
    reconstructed = {}
    baseline = model.baseline_active(rows, expected_native=native)
    bonus = min(
        model.config.exploration_bonus_ms,
        model.config.exploration_bonus_ms * data.exploration_score,
    )
    active_values = []
    old_trace = sys.gettrace()
    try:
        sys.settrace(trace)
        for count in sorted(skeletons):
            for states in skeletons[count]:
                for i, source_state in enumerate(states):
                    domain = (
                        source_state,
                        states[i + 1] if i + 1 < len(states) else None,
                    )
                    all_refs[domain] += 1
                    if len(states) < model.config.max_local_budget_state_equivalents:
                        explored_refs[domain] += 1
                portfolios = model._factor_portfolios(
                    rows,
                    states,
                    data,
                    runtime,
                    native,
                    future,
                    cache=cache,
                    with_costs=True,
                )
                buckets = Counter()
                identities = set()
                for factors, active, restore, action in portfolios:
                    resource = len(states) * 8 + sum(f.pages for f in factors)
                    buckets[resource] += 1
                    identities.add(tuple((f.source, f.stop) for f in factors))
                    active_values.append(active)
                    score = (
                        -future * (value.batch_ms(baseline) - value.batch_ms(active))
                        + future * restore
                        + action
                        - bonus
                    )
                    candidate = value.LayoutOption(
                        states,
                        factors,
                        resource / 8,
                        score,
                        baseline,
                        active,
                        restore,
                        action,
                        bonus,
                    )
                    if (
                        resource not in reconstructed
                        or score < reconstructed[resource].score_ms - 1e-12
                    ):
                        reconstructed[resource] = candidate
                summaries.append(
                    {
                        "states": states,
                        "rows": len(portfolios),
                        "unique_layouts": len(identities),
                        "budget_buckets": len(buckets),
                        "bucket_sizes": dict(buckets),
                    }
                )
    finally:
        sys.settrace(old_trace)
    equivalent(expected, [reconstructed[k] for k in sorted(reconstructed)])
    optimized = current_value.UnifiedValuePlanner(
        restore_table=value.RESTORE_CURVE, config=model.config
    )
    equivalent(expected, optimized.build_family_options(data, runtime))
    assert sum(s["rows"] for s in summaries) == 5500
    assert len(merges) == sum(explored_refs.values())
    assert all("after_pareto" in row for row in merges)

    domains = []
    for (start, end), refs in sorted(
        all_refs.items(), key=lambda x: (x[0][0], x[0][1] or 999999)
    ):
        keys = [k for k in cache if isinstance(k, tuple) and k[:2] == (start, end)]
        # Same domain at several page budgets must have identical per-stop costs.
        by_stop = {}
        for key in keys:
            for _, active, extra, factors, restore, action in cache[key]:
                identity = tuple((f.source, f.stop) for f in factors)
                costs = (active, extra, restore, action)
                if identity in by_stop:
                    assert by_stop[identity] == costs
                by_stop[identity] = costs
        domains.append(
            {
                "source": start,
                "next_state": end,
                "all_skeleton_references": refs,
                "factor_search_references": explored_refs[(start, end)],
                "valuations": sum(cache.misses[k] for k in keys),
                "cache_hits": sum(cache.hits[k] for k in keys),
                "page_budgets": [k[3] for k in keys],
                "distinct_local_choices": len(by_stop),
            }
        )
    max_active = max(active_values)
    affine = max(max_active, baseline) <= value.BATCH_CURVE[1][0]
    report = {
        "sample": {
            "group": group,
            "prefix_limit": data.current_prefix_limit,
            "local_budget": model.config.max_local_budget_state_equivalents,
            "histogram_rows": len(rows),
            "reference_commit": "befb18485",
        },
        "skeletons": {str(k): len(v) for k, v in skeletons.items()},
        "total_skeletons": sum(map(len, skeletons.values())),
        "segment_references_all": sum(all_refs.values()),
        "unique_domains_all": len(all_refs),
        "segment_references_with_factor_budget": sum(explored_refs.values()),
        "unique_domains_with_factor_budget": len(explored_refs),
        "actual_segment_valuations": sum(cache.misses.values()),
        "actual_segment_cache_hits": sum(cache.hits.values()),
        "local_choice_rows_computed": sum(
            len(v) for k, v in cache.items() if isinstance(k, tuple)
        ),
        "distinct_domain_choice_rows": sum(
            d["distinct_local_choices"] for d in domains
        ),
        "merge_rows_before_pareto": sum(r["before_pareto"] for r in merges),
        "merge_rows_after_pareto": sum(r["after_pareto"] for r in merges),
        "final_portfolio_rows": sum(s["rows"] for s in summaries),
        "unique_layouts_within_skeletons": sum(s["unique_layouts"] for s in summaries),
        "per_skeleton_budget_buckets": sum(s["budget_buckets"] for s in summaries),
        "final_family_options": len(expected),
        "affine_cost_check": {
            "valid": affine,
            "active_min": min(active_values),
            "active_max": max_active,
            "baseline_active": baseline,
            "segment_upper": value.BATCH_CURVE[1][0],
        },
        "by_state_count": {
            str(k): {
                "skeletons": len(v),
                "final_rows": sum(
                    s["rows"] for s in summaries if len(s["states"]) == k
                ),
                "budget_buckets": sum(
                    s["budget_buckets"] for s in summaries if len(s["states"]) == k
                ),
            }
            for k, v in skeletons.items()
        },
        "domains": domains,
        "merges": merges,
        "skeleton_rows": summaries,
        "outputs_match_reference_and_current": True,
        "limits": [
            "Counts are from the exact single-family 5500-row sample; no serving or GPU timing was rerun.",
            "Intermediate merge counts include earlier stages; do not add them to final portfolio counts as unique layouts.",
            "Budget-bucket compression is a measured opportunity, not an implemented optimization or a proof for nonlinear costs.",
            "Segment identity includes whether the right bound is a State or the end of the planning prefix.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "segment_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("domains", "merges", "skeleton_rows")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
