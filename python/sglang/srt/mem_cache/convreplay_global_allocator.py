"""Multiple-choice DP for additive per-group recurrent-cache portfolios."""

import math

from sglang.srt.mem_cache.convreplay_runtime_plan import ARM_C_PAGES_PER_STATE


def layout_key(option):
    return tuple(option.states), tuple(
        (factor.source, factor.stop, factor.pages) for factor in option.factors
    )


def allocate_options_exact(
    family_options, *, global_budget_state_equivalents, current_layouts=None
):
    """Minimize total score, then occupancy, changed groups and canonical order.

    Each supplied menu uses exact physical occupancy in page-equivalent units.
    Additivity is an input assumption; cross-group sharing is not inferred here.
    Return the original selected option objects for installation-plan generation.
    """
    if (
        not isinstance(global_budget_state_equivalents, int)
        or global_budget_state_equivalents < 0
    ):
        raise ValueError("global State budget must be a nonnegative integer")
    budget = global_budget_state_equivalents * ARM_C_PAGES_PER_STATE
    groups = sorted(family_options)
    if not groups:
        return {}
    menus = []
    for group in groups:
        rows = []
        for option in family_options[group]:
            units = option.resource_eighths
            if (
                units < 0
                or not math.isfinite(option.score_ms)
                or not math.isclose(
                    option.resource_state_equivalents * ARM_C_PAGES_PER_STATE,
                    units,
                    rel_tol=0,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError(
                    "global options require page-aligned resources and finite scores"
                )
            if units <= budget:
                rows.append((units, layout_key(option), option.score_ms, option))
        rows.sort(key=lambda item: item[:3])
        if not rows:
            raise ValueError(f"global allocation has no feasible option for {group}")
        menus.append(rows)

    previous = {0: (0.0, 0, 0)}
    parents = []
    for group, rows in zip(groups, menus):
        next_values, row_parents = {}, {}
        prepared = tuple(
            (
                units,
                score,
                int(
                    current_layouts is not None
                    and key != current_layouts.get(group, ((), ()))
                ),
                rank,
            )
            for rank, (units, key, score, _) in enumerate(rows)
        )
        radix = len(rows)
        for used, (score, changes, order) in previous.items():
            prefix_order = order * radix
            for units, option_score, changed, rank in prepared:
                total = used + units
                if total > budget:
                    continue
                # A mixed-radix integer preserves lexicographic tie order.
                candidate = (
                    score + option_score,
                    changes + changed,
                    prefix_order + rank,
                )
                if total not in next_values or candidate < next_values[total]:
                    next_values[total] = candidate
                    row_parents[total] = (used, rank)
        if not next_values:
            raise ValueError("no feasible global allocation")
        previous = next_values
        parents.append(row_parents)
    used, _ = min(
        previous.items(), key=lambda item: (item[1][0], item[0], item[1][1], item[1][2])
    )
    selected = {}
    for group, rows, back in reversed(tuple(zip(groups, menus, parents))):
        used, rank = back[used]
        selected[group] = rows[rank][3]
    assert used == 0
    return {group: selected[group] for group in groups}
