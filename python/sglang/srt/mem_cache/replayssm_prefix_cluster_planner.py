"""Cluster-aware block-Trie placement for the executable ReplaySSM runtime."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class ReplaySSMClusterPath:
    token_blocks: tuple[tuple[int, ...], ...]
    demand_by_boundary: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.demand_by_boundary) != len(self.token_blocks) + 1:
            raise ValueError("cluster path demand array must include ROOT")
        if any(not block for block in self.token_blocks):
            raise ValueError("cluster path cannot contain an empty token block")
        if any(value < 0 for value in self.demand_by_boundary):
            raise ValueError("cluster demand weights must be non-negative")


@dataclass(frozen=True)
class ReplaySSMClusterPlacementCosts:
    state_bytes: int
    factor_bytes: int
    state_load_ms: float
    factor_replay_ms: float
    recompute_ms: float

    def __post_init__(self) -> None:
        if self.state_bytes < 1 or self.factor_bytes < 1:
            raise ValueError("cluster placement bytes must be positive")
        if min(self.state_load_ms, self.factor_replay_ms, self.recompute_ms) < 0:
            raise ValueError("cluster placement costs must be non-negative")


@dataclass(frozen=True)
class ReplaySSMClusterPlannerConfig:
    state_stride_blocks: int
    exact_target_limit: int = 8
    beam_width: int = 128

    def __post_init__(self) -> None:
        if self.state_stride_blocks < 1:
            raise ValueError("State stride in Factor blocks must be positive")
        if self.exact_target_limit < 0 or self.beam_width < 2:
            raise ValueError("cluster search limits are invalid")


@dataclass(frozen=True)
class ReplaySSMClusterPlacement:
    state_prefixes: tuple[tuple[int, ...], ...]
    factor_edges: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    hbm_bytes: int
    expected_restore_ms: float
    baseline_restore_ms: float
    exact_windows: int
    heuristic_windows: int

    @property
    def expected_saved_ms(self) -> float:
        return self.baseline_restore_ms - self.expected_restore_ms


@dataclass(frozen=True)
class _Node:
    node_id: int
    parent: int | None
    depth: int
    prefix: tuple[int, ...]


@dataclass(frozen=True)
class _WindowOption:
    states: tuple[int, ...]
    factors: tuple[int, ...]
    state_count: int
    factor_count: int
    expected_restore_ms: float
    baseline_restore_ms: float


def solve_cluster_placement(
    paths: tuple[ReplaySSMClusterPath, ...],
    *,
    costs: ReplaySSMClusterPlacementCosts,
    config: ReplaySSMClusterPlannerConfig,
    hbm_budget_bytes: int,
    state_budget_bytes: int,
    factor_budget_bytes: int,
) -> ReplaySSMClusterPlacement:
    if min(hbm_budget_bytes, state_budget_bytes, factor_budget_bytes) < 0:
        raise ValueError("cluster placement budgets must be non-negative")
    nodes, _children, demands = _build_trie(paths)
    windows = _build_windows(nodes, demands, config.state_stride_blocks)
    frontiers = []
    exact_windows = 0
    heuristic_windows = 0
    for anchor, target_demands in windows:
        exact = len(target_demands) <= config.exact_target_limit
        candidates = (
            _exact_factor_subsets(tuple(target_demands))
            if exact
            else _beam_factor_subsets(target_demands, config.beam_width)
        )
        options = _window_frontier(
            nodes,
            anchor,
            target_demands,
            candidates,
            costs,
        )
        frontiers.append(options)
        exact_windows += int(exact)
        heuristic_windows += int(not exact)
    selected = _solve_global(
        frontiers,
        costs=costs,
        hbm_budget_bytes=hbm_budget_bytes,
        state_budget_bytes=state_budget_bytes,
        factor_budget_bytes=factor_budget_bytes,
    )
    states = set()
    factors = set()
    expected = 0.0
    baseline = 0.0
    for frontier, option_index in zip(frontiers, selected, strict=True):
        option = frontier[option_index]
        states.update(option.states)
        factors.update(option.factors)
        expected += option.expected_restore_ms
        baseline += option.baseline_restore_ms
    state_prefixes = tuple(sorted((nodes[node].prefix for node in states), key=_prefix_key))
    factor_edges = tuple(
        sorted(
            (
                (nodes[nodes[child].parent].prefix, nodes[child].prefix)
                for child in factors
                if nodes[child].parent is not None
            ),
            key=lambda edge: (_prefix_key(edge[0]), _prefix_key(edge[1])),
        )
    )
    return ReplaySSMClusterPlacement(
        state_prefixes=state_prefixes,
        factor_edges=factor_edges,
        hbm_bytes=len(states) * costs.state_bytes + len(factors) * costs.factor_bytes,
        expected_restore_ms=expected,
        baseline_restore_ms=baseline,
        exact_windows=exact_windows,
        heuristic_windows=heuristic_windows,
    )


def evaluate_cluster_placement(
    paths: tuple[ReplaySSMClusterPath, ...],
    *,
    state_prefixes: tuple[tuple[int, ...], ...],
    factor_edges: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    state_load_ms: float,
    factor_replay_ms: float,
    recompute_ms: float,
) -> float:
    if min(state_load_ms, factor_replay_ms, recompute_ms) < 0:
        raise ValueError("cluster evaluation costs must be non-negative")
    nodes, _children, demands = _build_trie(paths)
    prefix_to_node = {node.prefix: node.node_id for node in nodes}
    try:
        states = {prefix_to_node[prefix] for prefix in state_prefixes}
        factors = {prefix_to_node[child] for _parent, child in factor_edges}
    except KeyError as error:
        raise ValueError("cluster placement references an unknown prefix") from error
    total = 0.0
    for target, demand in demands.items():
        if target == 0 or demand <= 0:
            continue
        sources = [0] + [
            state for state in states if _is_ancestor(nodes, state, target)
        ]
        best = float("inf")
        for source in sources:
            restore = 0.0 if source == 0 else state_load_ms
            for edge in _path_after(nodes, source, target):
                restore += (
                    factor_replay_ms if edge in factors else recompute_ms
                )
            best = min(best, restore)
        total += demand * best
    return total


def _build_trie(paths):
    nodes = [_Node(0, None, 0, ())]
    children: dict[int, dict[tuple[int, ...], int]] = {0: {}}
    demands: dict[int, float] = {}
    for path in paths:
        current = 0
        if path.demand_by_boundary[0]:
            demands[0] = demands.get(0, 0.0) + path.demand_by_boundary[0]
        prefix = []
        for depth, block in enumerate(path.token_blocks, start=1):
            prefix.extend(block)
            child = children[current].get(block)
            if child is None:
                child = len(nodes)
                nodes.append(_Node(child, current, depth, tuple(prefix)))
                children[current][block] = child
                children[child] = {}
            current = child
            weight = path.demand_by_boundary[depth]
            if weight:
                demands[current] = demands.get(current, 0.0) + weight
    return tuple(nodes), children, demands


def _build_windows(nodes, demands, stride):
    grouped: dict[int, dict[int, float]] = {}
    for target, demand in demands.items():
        if target == 0 or demand <= 0:
            continue
        anchor_depth = nodes[target].depth - nodes[target].depth % stride
        anchor = _ancestor_at_depth(nodes, target, anchor_depth)
        grouped.setdefault(anchor, {})[target] = demand
    return tuple((anchor, grouped[anchor]) for anchor in sorted(grouped))


def _window_frontier(nodes, anchor, target_demands, factor_subsets, costs):
    baseline = sum(
        demand * nodes[target].depth * costs.recompute_ms
        for target, demand in target_demands.items()
    )
    candidates = [_WindowOption((), (), 0, 0, baseline, baseline)]
    if anchor == 0:
        return tuple(candidates)
    state_cost = sum(
        demand
        * (
            costs.state_load_ms
            + (nodes[target].depth - nodes[anchor].depth) * costs.recompute_ms
        )
        for target, demand in target_demands.items()
    )
    candidates.append(_WindowOption((anchor,), (), 1, 0, state_cost, baseline))
    for subset in factor_subsets:
        if not subset:
            continue
        factors = set()
        for target in subset:
            factors.update(_path_after(nodes, anchor, target))
        restore = 0.0
        for target, demand in target_demands.items():
            recompute = costs.state_load_ms + (
                nodes[target].depth - nodes[anchor].depth
            ) * costs.recompute_ms
            path = _path_after(nodes, anchor, target)
            factor = (
                costs.state_load_ms + len(path) * costs.factor_replay_ms
                if set(path) <= factors
                else float("inf")
            )
            restore += demand * min(recompute, factor)
        candidates.append(
            _WindowOption(
                (anchor,),
                tuple(sorted(factors)),
                1,
                len(factors),
                restore,
                baseline,
            )
        )
    return _pareto(candidates, costs)


def _solve_global(
    frontiers,
    *,
    costs,
    hbm_budget_bytes,
    state_budget_bytes,
    factor_budget_bytes,
):
    states = {(0, 0): (0.0, ())}
    for frontier in frontiers:
        expanded = {}
        for (state_count, factor_count), (objective, choices) in states.items():
            for option_index, option in enumerate(frontier):
                next_states = state_count + option.state_count
                next_factors = factor_count + option.factor_count
                state_bytes = next_states * costs.state_bytes
                factor_bytes = next_factors * costs.factor_bytes
                if (
                    state_bytes > state_budget_bytes
                    or factor_bytes > factor_budget_bytes
                    or state_bytes + factor_bytes > hbm_budget_bytes
                ):
                    continue
                key = next_states, next_factors
                candidate = objective + option.expected_restore_ms, choices + (option_index,)
                if key not in expanded or candidate < expanded[key]:
                    expanded[key] = candidate
        if not expanded:
            raise ValueError("cluster placement has no budget-feasible solution")
        states = _global_pareto(expanded, costs)
    return min(states.values(), key=lambda item: (item[0], item[1]))[1]


def _pareto(options, costs):
    by_counts = {}
    for option in options:
        key = option.state_count, option.factor_count
        current = by_counts.get(key)
        if current is None or (
            option.expected_restore_ms,
            option.states,
            option.factors,
        ) < (current.expected_restore_ms, current.states, current.factors):
            by_counts[key] = option
    ordered = sorted(
        by_counts.values(),
        key=lambda option: (
            option.state_count * costs.state_bytes
            + option.factor_count * costs.factor_bytes,
            option.expected_restore_ms,
            option.states,
            option.factors,
        ),
    )
    result = []
    best = float("inf")
    for option in ordered:
        if option.expected_restore_ms < best - 1e-12:
            result.append(option)
            best = option.expected_restore_ms
    return tuple(result)


def _global_pareto(states, costs):
    ordered = sorted(
        states.items(),
        key=lambda item: (
            item[0][0] * costs.state_bytes + item[0][1] * costs.factor_bytes,
            item[1],
        ),
    )
    result = {}
    best = float("inf")
    for key, value in ordered:
        if value[0] < best - 1e-12:
            result[key] = value
            best = value[0]
    return result


def _exact_factor_subsets(targets):
    return tuple(
        subset
        for size in range(len(targets) + 1)
        for subset in combinations(targets, size)
    )


def _beam_factor_subsets(target_demands, width):
    ranked = tuple(
        target
        for target, _demand in sorted(
            target_demands.items(), key=lambda item: (-item[1], item[0])
        )
    )
    candidates = {()}
    prefix = []
    for target in ranked[:width]:
        candidates.add((target,))
        prefix.append(target)
        candidates.add(tuple(sorted(prefix)))
    return tuple(sorted(candidates))


def _ancestor_at_depth(nodes, node, depth):
    current = node
    while nodes[current].depth > depth:
        parent = nodes[current].parent
        assert parent is not None
        current = parent
    return current


def _is_ancestor(nodes, ancestor, child):
    current = child
    while current != ancestor:
        parent = nodes[current].parent
        if parent is None:
            return False
        current = parent
    return True


def _path_after(nodes, anchor, target):
    path = []
    current = target
    while current != anchor:
        path.append(current)
        parent = nodes[current].parent
        if parent is None:
            raise ValueError("cluster target is outside its State window")
        current = parent
    return tuple(reversed(path))


def _prefix_key(prefix):
    return len(prefix), prefix
