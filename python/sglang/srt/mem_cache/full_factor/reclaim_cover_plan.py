"""Bounded exact planning for a small Factor reclaim page shortage.

The planner receives an already bounded candidate window. It solves the tiny
0/1 page-cover instance exactly by dynamic programming; callers keep policy
validation, tree execution and fallback ownership.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ReclaimCoverPlan:
    actions: tuple
    expected_pages: int
    loss_ms: float


def _valid_number(value):
    return (type(value) in (int, float) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def plan_cover(actions, required_pages, *, max_actions):
    """Return the minimum-loss distinct-group cover in canonical input order.

 Actions must already be a policy-selected bounded window. Pages above the
 shortage are capped for DP states, while the returned plan keeps their true
 yield. Ties prefer less overshoot, fewer actions, and input order.
 """
    if (type(required_pages) is not int or isinstance(required_pages, bool)
            or required_pages <= 0 or type(max_actions) is not int
            or isinstance(max_actions, bool) or max_actions <= 0):
        raise ValueError("cover planning requires positive integer bounds")

    indexed = []
    seen_groups = set()
    for index, action in enumerate(actions):
        if action.group in seen_groups:
            continue
        if (type(action.expected_pages) is not int or action.expected_pages <= 0
                or not _valid_number(action.loss_ms)):
            continue
        seen_groups.add(action.group)
        indexed.append((index, action))

    # State key is (covered pages, action count). A value is a tuple of the
    # selected input indexes; numeric totals are recomputed to avoid float keys.
    states = {(0, 0): ()}
    action_by_index = dict(indexed)
    for index, action in indexed:
        effective_pages = min(action.expected_pages, required_pages)
        for (pages, count), selected in tuple(states.items()):
            if count == max_actions:
                continue
            key = (min(required_pages, pages + effective_pages), count + 1)
            candidate = selected + (index,)
            previous = states.get(key)
            if (previous is None or _plan_key(action_by_index, candidate)
                    < _plan_key(action_by_index, previous)):
                states[key] = candidate

    feasible = [selected for (pages, _), selected in states.items() if pages == required_pages]
    if not feasible:
        return None
    selected_indexes = min(feasible, key=lambda selected: _plan_key(action_by_index, selected))
    selected_actions = tuple(action_by_index[index] for index in sorted(selected_indexes))
    # Consume in cost-ratio order so an overshooting action is tail-retargeted
    # only after cheaper prefixes have contributed toward the shortage.
    selected_actions = tuple(sorted(selected_actions, key=lambda action: (
        action.loss_ms / action.expected_pages, action.loss_ms,
        action.expected_pages, action.recency)))
    return ReclaimCoverPlan(
        actions=selected_actions,
        expected_pages=sum(action.expected_pages for action in selected_actions),
        loss_ms=math.fsum(action.loss_ms for action in selected_actions),
    )


def _plan_key(actions, selected):
    values = [actions[index] for index in selected]
    return (
        math.fsum(action.loss_ms for action in values),
        sum(action.expected_pages for action in values),
        len(values),
        selected,
    )
