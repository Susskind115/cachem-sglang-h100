"""SPC linear DP with one action class and unchanged floating-point arithmetic."""

from spc_linear_cost import OBJECTIVE


def _linear_state_skeleton_frontier(
    rows,
    sources,
    *,
    max_states,
    expected_native,
    illegal_endpoint_penalty_tokens,
    ready_states,
    pending_states,
    linear_token_cost,
    new_state_cost=0.0,
    retained_state_credit=0.0,
):
    """Retain every K and the original hull and path-tuple tie behavior."""
    from sglang.srt.mem_cache.convreplay_state_skeleton import _Line, _LowerHull

    if not sources or max_states <= 0:
        return []
    if tuple(sorted(set(sources))) != sources:
        raise ValueError("State sites must be unique and increasing")
    ordered_rows = sorted(rows, key=lambda row: row.endpoint)
    if any(row.weight < 0 for row in ordered_rows):
        raise ValueError("State DP requires nonnegative demand weights")
    cdf = []
    mass = 0.0
    index = 0
    for source in sources:
        while index < len(ordered_rows) and ordered_rows[index].endpoint < source:
            mass += ordered_rows[index].weight
            index += 1
        cdf.append(mass)
    total_mass = sum(row.weight for row in ordered_rows)
    baseline = sum(
        row.weight * max(0, row.total_tokens - expected_native) for row in rows
    )
    beta = [max(0, source - expected_native) for source in sources]
    owned = ready_states | pending_states
    categories = [(int(s not in owned), int(s in ready_states)) for s in sources]
    baseline *= linear_token_cost
    beta = [value * linear_token_cost for value in beta]
    illegal_endpoint_penalty_tokens *= linear_token_cost
    site_costs = [
        new_state_cost * new - retained_state_credit * kept
        for new, kept in categories
    ]
    previous = [
        (illegal_endpoint_penalty_tokens * cdf[i] + site_costs[i], (source,))
        for i, source in enumerate(sources)
    ]
    result = []
    for count in range(1, min(max_states, len(sources)) + 1):
        if count > 1:
            hull = None
            current = [None for _ in sources]
            for i, source in enumerate(sources):
                if i and previous[i - 1] is not None:
                    delta, states = previous[i - 1]
                    if hull is None:
                        hull = _LowerHull()
                    hull.add(
                        _Line(-beta[i - 1], delta + beta[i - 1] * cdf[i - 1], states)
                    )
                if hull is not None:
                    line = hull.best(cdf[i])
                    current[i] = (
                        line.value(cdf[i]) + site_costs[i],
                        (*line.states, source),
                    )
            previous = current
        best_states = None
        best_objective = None
        for i, entry in enumerate(previous):
            if entry is None:
                continue
            delta, states = entry
            objective = baseline + delta - beta[i] * (total_mass - cdf[i])
            # Integer path order is the reverse of the original negative tuple.
            if (
                best_states is None
                or objective < best_objective
                or (objective == best_objective and states > best_states)
            ):
                best_objective, best_states = objective, states
        result.append(best_states)
    return sorted(set(result), key=lambda states: (len(states), states))


def _state_only_active(rows, states, *, expected_native, illegal_endpoint_penalty_tokens):
    """Find legal States with a cursor, preserving row and arithmetic order."""
    total = 0.0
    sorted_states = sorted(states)
    index = 0
    for row in rows:
        baseline = max(0, row.total_tokens - expected_native)
        # Posterior rows are sorted; rewinding also preserves unsorted inputs.
        while index and sorted_states[index - 1] > row.endpoint:
            index -= 1
        while index < len(sorted_states) and sorted_states[index] <= row.endpoint:
            index += 1
        active = baseline
        if not index:
            active += illegal_endpoint_penalty_tokens
        else:
            active = min(active, row.total_tokens - sorted_states[index - 1])
        total += row.weight * active
    return total


def build_fast_family_options(core, data, runtime, model, *, fast_score=True):
    """Build the complete original menu; optionally keep the original evaluator."""
    from sglang.srt.mem_cache.convreplay_unified_value import (
        LayoutOption, STATE_LATTICE_STRIDE,
    )

    if core.config.enable_factors:
        raise ValueError("linear SPC requires State-only candidates")
    rows, expected_native = core.posterior_demand(data)
    if not rows:
        return []
    baseline_active = core.baseline_active(rows, expected_native=expected_native)
    future = core.config.base_future_consumers + data.effective_sample_size
    if future < 0:
        raise ValueError("expected consumers cannot be negative")
    sources = tuple(range(STATE_LATTICE_STRIDE, data.current_prefix_limit + 1,
                          STATE_LATTICE_STRIDE))
    budget = min(core._state_budget(), len(sources))
    states_list = _linear_state_skeleton_frontier(
        rows, sources, max_states=budget, expected_native=expected_native,
        illegal_endpoint_penalty_tokens=core.config.illegal_endpoint_penalty_tokens,
        ready_states=set(runtime.states), pending_states=runtime.pending_states,
        linear_token_cost=future * model.a_ms_per_token,
        new_state_cost=core.config.state_capture_cost_ms
        + (0 if data.capture_row_available else 0.05),
        retained_state_credit=core.config.retire_cost_ms,
    )
    core.last_state_search = dict(
        algorithm="state_dp_linear", objective=OBJECTIVE,
        legal_sources=len(sources), state_budget=budget, skeletons=len(states_list),
        state_only_exact_for_current_cost=True, factor_joint_optimality_claimed=False,
        implementation="fast",
    )
    bonus = min(core.config.exploration_bonus_ms,
                core.config.exploration_bonus_ms * data.exploration_score)
    options_by_resource = {}
    for states in sorted(states_list, key=lambda item: (len(item), tuple(-s for s in item))):
        states = tuple(sorted(states))
        if fast_score:
            active = _state_only_active(
                rows, states, expected_native=expected_native,
                illegal_endpoint_penalty_tokens=core.config.illegal_endpoint_penalty_tokens,
            )
        else:
            active = core._portfolio_active(
                rows, states, (), expected_native=expected_native,
                illegal_endpoint_penalty_tokens=core.config.illegal_endpoint_penalty_tokens,
            )
        action = core._action_cost(
            runtime, states, (), capture_row_available=data.capture_row_available,
        )
        score = action - future * model.a_ms_per_token * (baseline_active - active) - bonus
        option = LayoutOption(
            states=states, factors=(), resource_state_equivalents=len(states),
            score_ms=score, baseline_active_tokens=baseline_active,
            layout_active_tokens=active, restore_ms=0.0, action_cost_ms=action,
            exploration_bonus_ms=bonus,
        )
        current = options_by_resource.get(option.resource_eighths)
        if current is None or score < current.score_ms - 1e-12:
            options_by_resource[option.resource_eighths] = option
    return sorted(options_by_resource.values(), key=lambda item: (item.resource_eighths, item.score_ms))
