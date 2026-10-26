"""SPC linear DP with parent indices and dense forward lexicographic ranks.

For N sites and K layers, the DP takes O(NK) time and parent storage.
Ranks take O(N) scratch space per layer; only each layer's winner is traced,
in O(k) time, for O(K**2) total output work (K <= N). Hull arithmetic and
line insertion/query order are inherited unchanged from the native hull.
"""

from spc_linear_cost import OBJECTIVE
from spc_linear_fast import _state_only_active


class _IndexedLine:
    __slots__ = ("slope", "intercept", "index")

    def __init__(self, slope, intercept, index):
        self.slope = slope
        self.intercept = intercept
        self.index = index

    def value(self, x):
        return self.slope * x + self.intercept


def _path_ranks(parents, previous_ranks):
    """Rank equal-length paths by (parent rank, source index) in O(N)."""
    buckets = [[] for _ in previous_ranks]
    for index, parent in enumerate(parents):
        if parent >= 0:
            buckets[previous_ranks[parent]].append(index)
    ranks = [-1] * len(parents)
    rank = 0
    for bucket in buckets:
        for index in bucket:
            ranks[index] = rank
            rank += 1
    return ranks


def _best_terminal(costs, ranks, baseline, beta, total_mass, cdf):
    best_index = None
    best_objective = None
    for i, delta in enumerate(costs):
        if delta is None:
            continue
        objective = baseline + delta - beta[i] * (total_mass - cdf[i])
        if (
            best_index is None
            or objective < best_objective
            or (objective == best_objective and ranks[i] > ranks[best_index])
        ):
            best_objective, best_index = objective, i
    return best_index


def _backtrack(sources, parent_layers, index):
    states = []
    for parents in reversed(parent_layers):
        states.append(sources[index])
        index = parents[index]
    states.reverse()
    return tuple(states)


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
    """Keep every K, preserving fast's arithmetic and complete-path ties."""
    from sglang.srt.mem_cache.convreplay_state_skeleton import _LowerHull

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
        illegal_endpoint_penalty_tokens * cdf[i] + site_costs[i]
        for i in range(len(sources))
    ]
    ranks = list(range(len(sources)))
    parent_layers = [[-1] * len(sources)]
    result = []
    for count in range(1, min(max_states, len(sources)) + 1):
        if count > 1:
            hull = None
            current = [None for _ in sources]
            parents = [-1] * len(sources)
            for i in range(len(sources)):
                if i and previous[i - 1] is not None:
                    delta = previous[i - 1]
                    if hull is None:
                        hull = _LowerHull()
                    hull.add(
                        _IndexedLine(-beta[i - 1], delta + beta[i - 1] * cdf[i - 1],
                                     i - 1)
                    )
                if hull is not None:
                    line = hull.best(cdf[i])
                    current[i] = line.value(cdf[i]) + site_costs[i]
                    parents[i] = line.index
            ranks = _path_ranks(parents, ranks)
            parent_layers.append(parents)
            previous = current
        best_index = _best_terminal(previous, ranks, baseline, beta, total_mass, cdf)
        result.append(_backtrack(sources, parent_layers, best_index))
    return sorted(set(result), key=lambda states: (len(states), states))


def build_backpointer_family_options(
    core, data, runtime, model, *, fast_score=True, solve_cap=None,
):
    """Build the original menu, optionally limiting only its quantity layers."""
    from sglang.srt.mem_cache.convreplay_unified_value import (
        LayoutOption, STATE_LATTICE_STRIDE,
    )

    if solve_cap is not None and (type(solve_cap) is not int or solve_cap < 0):
        raise ValueError("solve_cap must be a nonnegative integer or None")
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
    if solve_cap is not None:
        budget = min(budget, solve_cap)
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
        implementation="backpointer",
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
