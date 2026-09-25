"""State-only DP over all legal sites, retaining action-cost alternatives."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class _Line:
    slope: float
    intercept: float
    states: tuple[int, ...]

    def value(self, x: float) -> float:
        return self.slope * x + self.intercept


class _LowerHull:
    """Decreasing slopes and increasing queries; ties choose the later line."""

    def __init__(self):
        self.lines = deque()

    def add(self, line: _Line) -> None:
        if self.lines and line.slope == self.lines[-1].slope:
            if line.intercept > self.lines[-1].intercept:
                return
            self.lines.pop()
        while len(self.lines) >= 2:
            a, b = self.lines[-2], self.lines[-1]
            if (b.intercept - a.intercept) * (b.slope - line.slope) < (
                line.intercept - b.intercept
            ) * (a.slope - b.slope):
                break
            self.lines.pop()
        self.lines.append(line)

    def best(self, x: float) -> _Line:
        while len(self.lines) > 1 and self.lines[1].value(x) <= self.lines[0].value(x):
            self.lines.popleft()
        return self.lines[0]


def state_skeleton_frontier(
    rows,
    sources: tuple[int, ...],
    *,
    max_states: int,
    expected_native: int,
    illegal_endpoint_penalty_tokens: float,
    ready_states: set[int],
    pending_states: set[int],
    linear_token_cost: float | None = None,
    new_state_cost: float = 0.0,
    retained_state_credit: float = 0.0,
) -> list[tuple[int, ...]]:
    """Best active-token layout for each (slots, new, retained-ready) class.

    For one class, capture and State retirement costs are constant. Keeping its
    minimum active-token layout preserves the optimum under any increasing
    batch-time curve. Pending sources are owned but earn no retirement credit.

    With P(s)=Pr[T<s] and beta(s)=max(0,s-native), the prefix-loss recurrence is
    D[m,s] = min_j (D[m-1,j] + beta(j)*P(j) - beta(j)*P(s)). The first State
    starts with penalty*P(s). Monotone lower hulls evaluate each action class
    without enumerating checkpoint combinations.

    If linear_token_cost is supplied, action costs can be folded into the same
    recurrence and the output is one minimum-score skeleton per slot budget.
    """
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
    site_costs = [0.0 for _ in sources]
    if linear_token_cost is not None:
        # On one affine batch-cost segment, fold action costs into the DP and
        # keep a single optimum per slot budget instead of an action frontier.
        baseline *= linear_token_cost
        beta = [value * linear_token_cost for value in beta]
        illegal_endpoint_penalty_tokens *= linear_token_cost
        site_costs = [
            new_state_cost * new - retained_state_credit * kept
            for new, kept in categories
        ]
        categories = [(0, 0) for _ in sources]
    previous = [
        {
            categories[i]: (
                illegal_endpoint_penalty_tokens * cdf[i] + site_costs[i],
                (source,),
            )
        }
        for i, source in enumerate(sources)
    ]
    result = []
    for count in range(1, min(max_states, len(sources)) + 1):
        if count > 1:
            hulls = {}
            current = [{} for _ in sources]
            for i, source in enumerate(sources):
                if i:
                    for category, (delta, states) in previous[i - 1].items():
                        hull = hulls.get(category)
                        if hull is None:
                            hull = hulls[category] = _LowerHull()
                        hull.add(
                            _Line(
                                -beta[i - 1], delta + beta[i - 1] * cdf[i - 1], states
                            )
                        )
                new, retained = categories[i]
                for (old_new, old_retained), hull in hulls.items():
                    line = hull.best(cdf[i])
                    current[i][(old_new + new, old_retained + retained)] = (
                        line.value(cdf[i]) + site_costs[i],
                        (*line.states, source),
                    )
            previous = current
        best_by_action = {}
        for i, entries in enumerate(previous):
            for category, (delta, states) in entries.items():
                objective = baseline + delta - beta[i] * (total_mass - cdf[i])
                candidate = (objective, tuple(-s for s in states), states)
                if (
                    category not in best_by_action
                    or candidate < best_by_action[category]
                ):
                    best_by_action[category] = candidate
        result.extend(item[2] for item in best_by_action.values())
    return sorted(set(result), key=lambda states: (len(states), states))
