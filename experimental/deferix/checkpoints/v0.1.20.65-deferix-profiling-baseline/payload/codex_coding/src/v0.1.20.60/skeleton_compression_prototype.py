"""State-DP seeds followed by exhaustive contiguous-block compression.

The current local cap is four States, so each seed has at most eight
partitions. Every seed checkpoint remains physically present or logically
covered by a continuous Factor. No State capture or engine setting changes.
"""

from dataclasses import replace
import time

from audit_quality_comb_planner_cpu import ROOT
from sglang.srt.mem_cache.convreplay_unified_value import (
    FactorCandidate, LayoutOption, UnifiedValuePlanner, batch_ms,
)


def partitions(states, max_span):
    if not states:
        yield (),()
        return
    source = states[0]
    for end in range(len(states)):
        stop = states[end]
        span = stop-source
        if end and (span>max_span or 8+(span+15)//16>8*(end+1)):
            continue
        for tail_states,tail_factors in partitions(states[end+1:],max_span):
            yield ((source,)+tail_states,
                   (((source,stop),) if end else ())+tail_factors)


def solve_compression(model,data,stock,*,max_merge_span=128):
    started = time.perf_counter()
    state_model = UnifiedValuePlanner(restore_table=model.restore_table,
        config=replace(model.config,enable_factors=False))
    seeds = state_model.build_family_options(data,stock)
    seed_ms = (time.perf_counter()-started)*1000
    rows,native = model.posterior_demand(data)
    baseline = model.baseline_active(rows,expected_native=native)
    baseline_time = batch_ms(baseline)
    future = model.config.base_future_consumers+data.effective_sample_size
    exploration = min(model.config.exploration_bonus_ms,
                      model.config.exploration_bonus_ms*data.exploration_score)
    span_limit = max_merge_span if model.config.enable_factors else 0
    if model.config.max_factor_tokens is not None:
        span_limit = min(span_limit,model.config.max_factor_tokens)
    winners,seen,all_options = {},set(),[]
    for seed in seeds:
        for states,spans in partitions(seed.states,span_limit):
            key = states,spans
            if key in seen:
                continue
            seen.add(key)
            factors = tuple(FactorCandidate(source,stop,(stop-source+15)//16,
                tuple(row.endpoint for row in rows if source<row.endpoint<=stop))
                for source,stop in spans)
            used = len(states)*8+sum(f.pages for f in factors)
            assert used<=seed.resource_eighths
            assert all(s in states or any(f.source<=s<=f.stop for f in factors) for s in seed.states)
            active = model._portfolio_active(rows,states,factors,expected_native=native,
                illegal_endpoint_penalty_tokens=model.config.illegal_endpoint_penalty_tokens)
            restore = model._portfolio_restore(rows,states,factors,expected_native=native)
            action = model._action_cost(stock,states,factors,capture_row_available=data.capture_row_available)
            score = future*(batch_ms(active)-baseline_time)+future*restore+action-exploration
            option = LayoutOption(states,factors,used/8,score,baseline,active,restore,action,exploration)
            all_options.append(option)
            if used not in winners or score<winners[used].score_ms-1e-12:
                winners[used] = option
    return [winners[k] for k in sorted(winners)],dict(
        total_ms=(time.perf_counter()-started)*1000,seed_ms=seed_ms,
        seeds=len(seeds),seed_states=[s.states for s in seeds],
        layouts=len(all_options),factor_layouts=sum(bool(o.factors) for o in all_options),
        max_merge_span=max_merge_span),seeds
