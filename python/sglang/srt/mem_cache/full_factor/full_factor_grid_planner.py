"""Shadow-only full-grid State menus with frozen-inventory replacements.

Each legal READY or pending endpoint replaces the right edge of its 64-token
cell. Only this per-call candidate geometry changes; demand, costs, local DP,
and global allocation remain shared. Snapshot provenance belongs to the worker
boundary, not this solver.
"""

from sglang.srt.mem_cache.full_factor.full_factor_state_dp import FullFactorStateDPPlanner, _counters
from sglang.srt.mem_cache.full_factor.full_factor_state_planner import _validate_budget, evaluate_layout
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption


__all__ = (
    "FullFactorGridPlanner", "GridInventoryConflict", "build_grid_candidates",
    "evaluate_grid_layout", "validate_grid_layouts", "logical_grid_positions",
)


class GridInventoryConflict(ValueError):
    """An inventory cell has distinct endpoints or overlapping State phases."""

    def __init__(self, group, anchor, endpoints, *, reason="multiple_endpoints"):
        self.group = group
        self.anchor = anchor
        self.endpoints = tuple(sorted(set(endpoints)))
        self.reason = reason
        super().__init__(
            f"grid inventory conflict: group={group!r}, anchor={anchor}, "
            f"endpoints={self.endpoints!r}, reason={reason}")


def _anchor(endpoint):
    return (endpoint + 63) // 64 * 64


def _grid_inventory(data, runtime):
    group = data.family.family_id
    if group != runtime.family_id:
        raise ValueError("family/runtime ids must match")
    limit = data.current_prefix_limit
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("prefix limit must be a nonnegative integer")
    ready, pending = set(runtime.states), set(runtime.pending_states)
    if any(isinstance(s, bool) or not isinstance(s, int)
           for s in ready | pending):
        raise ValueError("inventory State endpoints must be integers")
    # Out-of-prefix inventory is not a candidate, but still carries its normal
    # retirement cost through the unchanged shared action-cost evaluator.
    ready = {s for s in ready if 0 < s <= limit}
    pending = {s for s in pending if 0 < s <= limit}
    overlapping = ready & pending
    cells = {}
    for endpoint in sorted(ready | pending):
        cells.setdefault(_anchor(endpoint), []).append(endpoint)
    for anchor, endpoints in cells.items():
        if len(endpoints) > 1:
            raise GridInventoryConflict(group, anchor, endpoints)
        if endpoints[0] in overlapping:
            raise GridInventoryConflict(
                group, anchor, endpoints, reason="ready_pending_overlap")
    return limit, ready, pending, cells


def _grid(data, runtime, *, replace_existing=True):
    limit, ready, pending, cells = _grid_inventory(data, runtime)
    sites = set(range(64, limit + 1, 64))
    if replace_existing:
        for anchor, (endpoint,) in cells.items():
            sites.discard(anchor)
            # A nonaligned tail is legal for shadow scoring, even when its cell's
            # right edge is not. Formal runtime plans currently remain lattice-only.
            sites.add(endpoint)
    return tuple(sorted(sites)), ready, pending


def build_grid_candidates(data, runtime) -> tuple[int, ...]:
    """Return every legal grid site, replaced by existing actual endpoints.

    Distinct existing endpoints in one cell are rejected, never overwritten.
    READY+pending at the same legal endpoint is also rejected as an invalid
    phase. Inventory outside the current prefix does not enter the grid.
    """
    return _grid(data, runtime)[0]


def logical_grid_positions(data, runtime, states) -> tuple[int, ...]:
    """Map actual existing endpoints back to their 64-token candidate cells."""
    # Only READY endpoints can replace a logical candidate in a formal plan;
    # pending endpoints must finish their own capture before becoming b.
    existing = set(runtime.states)
    logical = tuple(
        _anchor(state) if state in existing else state
        for state in sorted(states)
    )
    if len(logical) != len(set(logical)):
        raise GridInventoryConflict(
            data.family.family_id, -1, logical, reason="selected_same_cell")
    return logical


def _checked_grid_states(data, runtime, states, *, require_candidates):
    sites = build_grid_candidates(data, runtime)
    states = tuple(states)
    existing = set(runtime.states) | set(runtime.pending_states)
    if any(isinstance(s, bool) or not isinstance(s, int)
           or s <= 0 or s > data.current_prefix_limit
           or (s % 64 != 0 and s not in existing) for s in states):
        raise ValueError(
            "States must be aligned or existing endpoints within prefix")
    if states != tuple(sorted(set(states))):
        raise ValueError("States must be sorted and unique")
    anchors = tuple(map(_anchor, states))
    if len(anchors) != len(set(anchors)):
        raise ValueError("layout must contain at most one representative per cell")
    if require_candidates and not set(states).issubset(sites):
        raise ValueError("layout States must belong to grid candidates")
    return states


def evaluate_grid_layout(solver, data, runtime, states, *,
                         require_candidates=True) -> LayoutOption:
    """Validate geometry and delegate every cost to the shared evaluator.

    Set require_candidates=False to score an old aligned reference layout even
    when an existing endpoint has replaced one of its sites. Nonaligned sites
    must always exist in this frozen runtime inventory.
    """
    states = _checked_grid_states(
        data, runtime, states, require_candidates=require_candidates)
    return evaluate_layout(
        solver, data, runtime, states, allow_existing_nonaligned=True)


def validate_grid_layouts(solver, inputs, allocation, *, budget) -> None:
    """Check group coverage, full-grid geometry, State-only use, and budgets."""
    _validate_budget(budget)
    if solver.core.config.enable_factors:
        raise ValueError("State layout validation requires enable_factors=False")
    if set(allocation) != set(inputs):
        raise ValueError("layout groups must exactly match input groups")
    total = 0
    for group, option in allocation.items():
        data, runtime = inputs[group]
        if group != data.family.family_id:
            raise ValueError("input group key must match family id")
        states = _checked_grid_states(
            data, runtime, option.states, require_candidates=True)
        if option.factors:
            raise ValueError("State-only layouts cannot contain Factors")
        if option.resource_state_equivalents != len(states):
            raise ValueError("layout resource count must equal State count")
        if len(states) > solver.core.config.max_local_budget_state_equivalents:
            raise ValueError("layout exceeds local State budget")
        total += len(states)
    if total > budget:
        raise ValueError("layouts exceed global State budget")


class FullFactorGridPlanner(FullFactorStateDPPlanner):
    candidate_policy = "grid_replace"
    replace_existing_endpoints = True
    build_grid_candidates = staticmethod(build_grid_candidates)

    def build_menus(self, inputs, *, budget, current_layouts):
        _validate_budget(budget)
        if self.core.config.enable_factors:
            raise ValueError("State grid planning requires enable_factors=False")
        self.demand_posterior_diagnostics = {}
        self.state_dp_diagnostics = _counters()
        self.grid_diagnostics = {}
        cap = min(budget, self.core.config.max_local_budget_state_equivalents) * 8
        menus = {}
        for group, (data, runtime) in inputs.items():
            if group != data.family.family_id:
                raise ValueError("input group key must match family id")
            sites, ready, pending = _grid(
                data, runtime, replace_existing=self.replace_existing_endpoints
            )
            rows, native = self.rows(data)
            # Keep the inherited DP, including action costs, empty baseline,
            # numerical tie handling, cache keys, and budget behavior, intact.
            options = self._state_menu(
                rows, native, data, runtime, sites, cap=cap, budget=budget)
            menus[group] = options
            self.grid_diagnostics[group] = dict(
                sites=list(sites), candidate_count=len(sites),
                new_count=len(set(sites) - ready - pending),
                ready_count=len(ready), pending_count=len(pending),
                replacement_count=sum(s % 64 != 0 for s in ready | pending),
                replaced_ready_count=sum(s % 64 != 0 for s in ready),
                replaced_pending_count=sum(s % 64 != 0 for s in pending),
                replacements=[dict(
                    anchor=_anchor(s), endpoint=s,
                    phase="ready" if s in ready else "pending",
                    anchor_within_prefix=_anchor(s) <= data.current_prefix_limit,
                ) for s in sorted(ready | pending) if s % 64],
                menu_options=[dict(
                    states=list(option.states), selected_count=len(option.states),
                    selected_new_count=len(set(option.states) - ready - pending),
                    selected_ready_count=len(set(option.states) & ready),
                    selected_pending_count=len(set(option.states) & pending),
                ) for option in options],
            )
        self.diagnostics = dict(
            groups=len(inputs), cache_entries=len(self.cache),
            demand_posterior_diagnostics=dict(self.demand_posterior_diagnostics),
            **self.state_dp_diagnostics,
        )
        return menus
