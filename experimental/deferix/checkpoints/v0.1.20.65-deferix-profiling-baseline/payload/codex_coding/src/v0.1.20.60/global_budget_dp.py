"""Shadow-only multiple-choice budget DP; not wired into serving."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BudgetOption:
    units: int
    score: float
    states: tuple[int, ...] = ()
    factors: tuple[tuple[int, int, int], ...] = ()

    @property
    def layout(self):
        return self.states, self.factors


def allocate_exact(rows, budget, *, current=None):
    """Choose one option per group with additive scores and integer page units.

    Objective order: cost, occupied units, changed groups, canonical layout.
    Costs are compared exactly as supplied (no quantization or epsilon bins).
    """
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    groups = sorted(rows)
    if not groups:
        return {}, {
            "transitions": 0,
            "reachable_budgets": 1,
            "used_units": 0,
            "score": 0.0,
            "changed_groups": 0,
        }
    menus = []
    for group in groups:
        options = tuple(rows[group])
        if any(
            not isinstance(o.units, int) or o.units < 0 or not math.isfinite(o.score)
            for o in options
        ):
            raise ValueError("options need integer resources and finite scores")
        choices = tuple(
            sorted(
                (o for o in options if o.units <= budget),
                key=lambda o: (o.units, o.layout, o.score),
            )
        )
        if not choices:
            raise ValueError(f"no feasible option for {group}")
        menus.append(choices)
    # Keep one best prefix for each exact occupancy, plus row-wise backpointers.
    previous = {0: (0.0, 0, 0)}
    parents = []
    transitions = 0
    for group, options in zip(groups, menus):
        next_values = {}
        row_parents = {}
        prepared = tuple(
            (
                option.units,
                option.score,
                int(
                    current is not None
                    and option.layout != current.get(group, ((), ()))
                ),
                rank,
            )
            for rank, option in enumerate(options)
        )
        radix = len(options)
        for used, (score, changes, ranks) in previous.items():
            prefix_rank = ranks * radix
            for units, option_score, changed, rank in prepared:
                total = used + units
                if total > budget:
                    continue
                transitions += 1
                # Mixed-radix path order equals the lexicographic option order,
                # without allocating a prefix tuple for every transition.
                candidate = (
                    score + option_score,
                    changes + changed,
                    prefix_rank + rank,
                )
                if total not in next_values or candidate < next_values[total]:
                    next_values[total] = candidate
                    row_parents[total] = (used, rank)
        if not next_values:
            raise ValueError("no feasible global allocation")
        previous = next_values
        parents.append(row_parents)
    used, (score, changes, _) = min(
        previous.items(), key=lambda p: (p[1][0], p[0], p[1][1], p[1][2])
    )
    cursor = used
    selected = {}
    for group, options, back in reversed(tuple(zip(groups, menus, parents))):
        cursor, rank = back[cursor]
        selected[group] = options[rank]
    assert cursor == 0
    return {g: selected[g] for g in groups}, {
        "transitions": transitions,
        "reachable_budgets": len(previous),
        "used_units": used,
        "score": score,
        "changed_groups": changes,
    }
