"""Expose the exact cold planner inputs, candidate pruning, and transition costs."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))

from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import (
    DemandRow,
    FactorCandidate,
    FactorRuntime,
    UnifiedRuntimeFamily,
    batch_ms,
)

OUT = ROOT / "codex_coding/results/v0.1.20.60/e107h18_family_b_cold_rate32"


def describe_layout(core, data, runtime, states, factors):
    rows, native = core.posterior_demand(data)
    baseline = core.baseline_active(rows, expected_native=native)
    active = core._portfolio_active(
        rows,
        states,
        factors,
        expected_native=native,
        illegal_endpoint_penalty_tokens=core.config.illegal_endpoint_penalty_tokens,
    )
    restore = sum(core._factor_restore(rows, f.source, f.stop) for f in factors)
    action = core._action_cost(
        runtime, states, factors, capture_row_available=data.capture_row_available
    )
    consumers = core.config.base_future_consumers + data.effective_sample_size
    gain = consumers * (batch_ms(baseline) - batch_ms(active))
    bonus = min(
        core.config.exploration_bonus_ms,
        core.config.exploration_bonus_ms * data.exploration_score,
    )
    return {
        "states": states,
        "factors": [(f.source, f.stop) for f in factors],
        "resource_state_equivalents": len(states) + sum(f.pages / 8 for f in factors),
        "baseline_weighted_active_tokens": baseline,
        "layout_weighted_active_tokens": active,
        "estimated_prefill_gain_ms": gain,
        "future_restore_cost_ms": consumers * restore,
        "action_cost_ms": action,
        "exploration_bonus_ms": bonus,
        "score_ms_lower_is_better": -gain + consumers * restore + action - bonus,
    }


def main():
    jobs = json.loads((OUT / "workload.json").read_text())["jobs"]
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    planner.generation = 0
    core = planner._unified_planner
    calls = []
    build = core.build_family_options

    def capture(data, runtime):
        options = build(data, runtime)
        calls.append((data, runtime, options))
        return options

    core.build_family_options = capture
    planner.observe(
        jobs[0]["tokens"], evidence=PrefixMatchEvidence(0, "tree_end"), native_depth=0
    )
    first = calls[-1]
    envelope = planner.observe(
        jobs[1]["tokens"],
        evidence=PrefixMatchEvidence(320, "tree_end"),
        native_depth=320,
    )
    data, runtime, options = calls[-1]
    plan = next(p for p in envelope.plans if p.group_id == data.family.family_id)
    assert plan.plan_id == "bb34213c1e571af8cedad0b0"
    rows, native = core.posterior_demand(data)
    rankings = sorted(
        [
            {
                "source": source,
                "weighted_active_tokens": core.state_active(
                    rows,
                    (source,),
                    expected_native=native,
                    illegal_endpoint_penalty_tokens=core.config.illegal_endpoint_penalty_tokens,
                ),
            }
            for source in range(64, data.current_prefix_limit + 1, 64)
        ],
        key=lambda r: (r["weighted_active_tokens"], -r["source"]),
    )
    selected = set(
        r["source"] for r in rankings[: core.config.max_state_search_candidates]
    )
    selected.update((data.natural_tail_source, data.speculative_tail_source))
    selected.discard(0)
    assert selected == {384, 448}
    old_factor = FactorCandidate(256, 320, 4, (320,))
    new_factor = FactorCandidate(384, 448, 4, (448,))
    layouts = {
        "retain_old": ((256,), (old_factor,)),
        "state384_only": ((384,), ()),
        "state448_only": ((448,), ()),
        "replace_with_new": ((384,), (new_factor,)),
        "retain_old_and_install_new": ((256, 384), (old_factor, new_factor)),
    }
    resident = UnifiedRuntimeFamily(
        family_id=data.family.family_id,
        states={256: 0},
        factors={(256, 320): FactorRuntime(256, 320, 4, {320}, 0)},
    )
    comparisons = {
        label: {
            name: describe_layout(core, data, rt, *layout)
            for name, layout in layouts.items()
        }
        for label, rt in (
            ("actual_empty_runtime", runtime),
            ("counterfactual_old_resident", resident),
        )
    }
    actual_selected = comparisons["actual_empty_runtime"]["replace_with_new"]
    returned_selected = next(
        o
        for o in options
        if o.states == (384,)
        and [(f.source, f.stop) for f in o.factors] == [(384, 448)]
    )
    assert (
        abs(actual_selected["score_ms_lower_is_better"] - returned_selected.score_ms)
        < 1e-10
    )
    weight_sum = sum(r.weight for r in rows)
    probe_rows = (DemandRow(endpoint=448, suffix=64, weight=1.0),)
    state_prefilter = core.state_active(probe_rows, (448,), expected_native=320)
    state_portfolio = core._portfolio_active(
        probe_rows,
        (448,),
        (),
        expected_native=320,
        illegal_endpoint_penalty_tokens=64,
    )
    factor_portfolio = core._portfolio_active(
        probe_rows,
        (384,),
        (new_factor,),
        expected_native=320,
        illegal_endpoint_penalty_tokens=64,
    )
    assert (state_prefilter, state_portfolio, factor_portfolio) == (64, 192, 64)
    result = {
        "plan_id": plan.plan_id,
        "configuration": asdict(core.config),
        "first_request_input": asdict(first[0]),
        "second_request_input": asdict(data),
        "actual_runtime_passed_to_solver": asdict(runtime),
        "posterior_weight_sum": weight_sum,
        "posterior": [
            {**asdict(r), "relative_weight": r.weight / weight_sum} for r in rows
        ],
        "expected_native": native,
        "future_consumers": core.config.base_future_consumers
        + data.effective_sample_size,
        "ranked_single_state_sources": rankings,
        "search_sources": sorted(selected),
        "retained_options_by_memory_size": [asdict(o) for o in options],
        "layout_comparisons": comparisons,
        "state_scoring_consistency_probe": {
            "endpoint": 448,
            "suffix": 64,
            "expected_native": 320,
            "baseline_active_tokens": 192,
            "state448_prefilter_active_tokens": state_prefilter,
            "state448_final_portfolio_active_tokens": state_portfolio,
            "state384_factor_to448_final_portfolio_active_tokens": factor_portfolio,
            "note": "State prefilter uses min(baseline, active), while the final State portfolio uses max; Factor coverage reduces active to suffix.",
        },
        "limitations": [
            "Replays only the two workload arrivals; the unrelated startup family is omitted. The selected plan ID matches the audited serving transition.",
            "Counterfactual old-resident scoring exposes cost plumbing, not a production fix or a serving speedup.",
            "Manually scored old layouts are absent from the actual pruned search; a better score cannot select a candidate that was never generated.",
            "Estimated costs use the existing fixed model, not measured milliseconds for these requests.",
        ],
    }
    # The input stats dict is shared with the family; it is empty for both arrivals.
    assert not data.family.endpoint_suffix_counts
    (OUT / "plan_value_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "retained_options_by_memory_size"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
