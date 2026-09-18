"""SciPy/HiGHS backend for the asynchronous ReplaySSM MILP protocol."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array
from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMMILPClusterCandidate,
    ReplaySSMMILPPlanningResult,
    ReplaySSMMILPPlanningSnapshot,
    ReplaySSMMILPRequestTarget,
    estimate_latency_v3,
    estimate_profile_latency,
    evaluate_latency_candidate,
    physical_factor_page_groups,
    physical_factor_page_churn,
    state_needs_backfill,
)


def _constrain_physical_memory(
    snapshot, state_vars, factor_vars, add_variable, constrain
):
    model = snapshot.memory_model
    if model is None:
        constrain(
            {
                **{v: snapshot.state_bytes for v in state_vars.values()},
                **{v: snapshot.factor_bytes for v in factor_vars.values()},
            },
            ub=snapshot.hbm_budget_bytes,
        )
        return
    memory = {
        **{v: model.state_large_bytes for v in state_vars.values()},
        **{v: model.factor_large_bytes for v in factor_vars.values()},
    }
    outside_large = (
        model.outside_states * model.state_large_bytes
        + model.outside_factors * model.factor_large_bytes
    )
    max_states = (
        snapshot.state_budget_bytes // snapshot.state_bytes + model.outside_states
    )
    max_factors = (
        snapshot.factor_budget_bytes // snapshot.factor_bytes + model.outside_factors
    )
    for group, (state_slots, factor_slots, capacity, slab_bytes) in enumerate(
        model.slab_groups
    ):
        maximum = (
            state_slots * max_states + factor_slots * max_factors + capacity - 1
        ) // capacity
        slab_vars = [add_variable(("slab", group, index)) for index in range(maximum)]
        slots = {
            **{v: state_slots for v in state_vars.values()},
            **{v: factor_slots for v in factor_vars.values()},
        }
        slots.update({v: -capacity for v in slab_vars})
        constrain(
            slots,
            ub=-(
                model.outside_states * state_slots
                + model.outside_factors * factor_slots
            ),
        )
        memory.update({v: slab_bytes for v in slab_vars})
        for previous, current in pairwise(slab_vars):
            constrain({previous: 1.0, current: -1.0}, lb=0.0)
    constrain(memory, ub=snapshot.hbm_budget_bytes - outside_large)


def _estimate_snapshot_latency(
    snapshot,
    *,
    recovery_tokens: int,
    factor_tokens: int,
    new_tokens: int,
    state_loaded: bool,
    source_context_tokens: int | None = None,
) -> float:
    if snapshot.objective_mode == "latency_v3":
        assert snapshot.latency_v3_model is not None
        return estimate_latency_v3(
            snapshot.latency_profile,
            snapshot.latency_v3_model,
            recovery_tokens=recovery_tokens,
            factor_tokens=factor_tokens,
            new_tokens=new_tokens,
            state_loaded=state_loaded,
            source_context_tokens=source_context_tokens,
        )
    return estimate_profile_latency(
        snapshot.latency_profile,
        recovery_tokens=recovery_tokens,
        factor_tokens=factor_tokens,
        new_tokens=new_tokens,
        state_loaded=state_loaded,
    )


@dataclass(frozen=True)
class _Node:
    node_id: int
    parent_id: int | None
    depth_blocks: float
    prefix_tokens: tuple[int, ...]


@dataclass(frozen=True)
class _Problem:
    namespace: str
    nodes: tuple[_Node, ...]
    demands: tuple[tuple[int, float], ...]
    request_demands: tuple[tuple[int, int, float], ...]
    current_state_prefixes: frozenset[tuple[int, ...]]
    current_factor_edges: frozenset[tuple[tuple[int, ...], tuple[int, ...]]]
    request_targets: tuple[ReplaySSMMILPRequestTarget, ...] = ()


def solve_snapshot(
    snapshot: ReplaySSMMILPPlanningSnapshot,
) -> ReplaySSMMILPPlanningResult:
    if snapshot.objective_mode in ("latency_v2", "latency_v3"):
        return _solve_latency_snapshot(snapshot)
    return _solve_cost_snapshot(snapshot)


def _supports_state(prefix, problem, snapshot):
    return snapshot.allow_state_backfill or not state_needs_backfill(
        prefix,
        problem.current_state_prefixes,
        problem.current_factor_edges,
        snapshot.state_stride_blocks * 16,
        request_targets=problem.request_targets,
    )


def _state_admission(prefix, problem, snapshot):
    if prefix in problem.current_state_prefixes:
        return 0.0
    model = snapshot.latency_v3_model
    backfill = 0.0 if model is None else (model.state_backfill_ms or 0.0)
    return snapshot.state_admission_ms + backfill * state_needs_backfill(
        prefix,
        problem.current_state_prefixes,
        problem.current_factor_edges,
        snapshot.state_stride_blocks * 16,
        request_targets=problem.request_targets,
    )


def _factor_page_groups(nodes, factors):
    """Group exact sub-block views that can share one physical page."""
    logical_edges = tuple(
        (
            nodes[nodes[edge].parent_id].prefix_tokens,
            nodes[edge].prefix_tokens,
        )
        for edge in factors
        if nodes[edge].parent_id is not None
    )
    prefix_to_node = {node.prefix_tokens: node.node_id for node in nodes}
    return tuple(
        (
            prefix_to_node[group[-1][1]],
            tuple(prefix_to_node[child] for _parent, child in group),
        )
        for group in physical_factor_page_groups(logical_edges)
    )


def _solve_cost_snapshot(
    snapshot: ReplaySSMMILPPlanningSnapshot,
) -> ReplaySSMMILPPlanningResult:
    problems = tuple(_build_problem(cluster) for cluster in snapshot.clusters)
    variable_names = []
    objective = []

    def add_variable(name, coefficient=0.0):
        index = len(variable_names)
        variable_names.append(name)
        objective.append(float(coefficient))
        return index

    rows: list[dict[int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    def constrain(coefficients, lb=-np.inf, ub=np.inf):
        rows.append(dict(coefficients))
        lower.append(float(lb))
        upper.append(float(ub))

    state_vars = {}
    factor_vars = {}
    candidates_by_problem = []
    for problem_index, problem in enumerate(problems):
        states, factors = _placement_candidates(
            problem.nodes,
            problem.demands,
            snapshot.state_stride_blocks,
            problem.current_state_prefixes,
        )
        states = tuple(
            node
            for node in states
            if _supports_state(problem.nodes[node].prefix_tokens, problem, snapshot)
        )
        candidates_by_problem.append((states, factors))
        for node in states:
            prefix = problem.nodes[node].prefix_tokens
            admission = _state_admission(prefix, problem, snapshot)
            state_vars[problem_index, node] = add_variable(
                ("state", problem_index, node), admission
            )
        for edge in factors:
            parent = problem.nodes[edge].parent_id
            assert parent is not None
            logical_edge = (
                problem.nodes[parent].prefix_tokens,
                problem.nodes[edge].prefix_tokens,
            )
            admission = (
                0.0
                if logical_edge in problem.current_factor_edges
                else snapshot.factor_admission_ms
            )
            factor_vars[problem_index, edge] = add_variable(
                ("factor", problem_index, edge),
                admission + problem.nodes[edge].depth_blocks * 1e-6,
            )
        for edge in factors:
            parent = problem.nodes[edge].parent_id
            assert parent is not None
            usable_states = [
                state for state in states if _is_ancestor(problem.nodes, state, parent)
            ]
            coefficients = {factor_vars[problem_index, edge]: 1.0}
            coefficients.update(
                {state_vars[problem_index, state]: -1.0 for state in usable_states}
            )
            constrain(coefficients, ub=0.0)

        for target, demand in problem.demands:
            sources = [0] + [
                state for state in states if _is_ancestor(problem.nodes, state, target)
            ]
            source_vars = {}
            for source in sources:
                state_cost = 0.0 if source == 0 else snapshot.state_load_ms
                recompute_edges = (
                    problem.nodes[target].depth_blocks
                    - problem.nodes[source].depth_blocks
                )
                source_vars[source] = add_variable(
                    ("source", problem_index, target, source),
                    demand * (state_cost + recompute_edges * snapshot.recompute_ms),
                )
                if source != 0:
                    constrain(
                        {
                            source_vars[source]: 1.0,
                            state_vars[problem_index, source]: -1.0,
                        },
                        ub=0.0,
                    )
            constrain(
                {variable: 1.0 for variable in source_vars.values()},
                lb=1.0,
                ub=1.0,
            )
            for edge in _path_after(problem.nodes, 0, target):
                factor_variable = factor_vars.get((problem_index, edge))
                if factor_variable is None:
                    continue
                factor_use = add_variable(
                    ("factor_use", problem_index, target, edge),
                    demand
                    * (
                        _edge_fraction(problem.nodes, edge)
                        * (snapshot.factor_replay_ms - snapshot.recompute_ms)
                    ),
                )
                constrain({factor_use: 1.0, factor_variable: -1.0}, ub=0.0)
                active_sources = [
                    source
                    for source in sources
                    if problem.nodes[source].depth_blocks
                    < problem.nodes[edge].depth_blocks
                ]
                coefficients = {factor_use: 1.0}
                coefficients.update(
                    {source_vars[source]: -1.0 for source in active_sources}
                )
                constrain(coefficients, ub=0.0)

    constrain(
        {variable: snapshot.state_bytes for variable in state_vars.values()},
        ub=snapshot.state_budget_bytes,
    )
    constrain(
        {variable: snapshot.factor_bytes for variable in factor_vars.values()},
        ub=snapshot.factor_budget_bytes,
    )
    _constrain_physical_memory(
        snapshot, state_vars, factor_vars, add_variable, constrain
    )
    constrain(
        {variable: 1.0 for variable in state_vars.values()},
        ub=snapshot.state_budget_bytes // snapshot.state_bytes,
    )
    constrain(
        {variable: 1.0 for variable in factor_vars.values()},
        ub=snapshot.factor_budget_bytes // snapshot.factor_bytes,
    )

    row_indices = []
    column_indices = []
    matrix_values = []
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            row_indices.append(row_index)
            column_indices.append(column)
            matrix_values.append(value)
    matrix = coo_array(
        (matrix_values, (row_indices, column_indices)),
        shape=(len(rows), len(variable_names)),
    ).tocsr()
    started = time.perf_counter()
    result = milp(
        c=np.asarray(objective),
        integrality=np.ones(len(variable_names), dtype=np.uint8),
        bounds=Bounds(np.zeros(len(variable_names)), np.ones(len(variable_names))),
        constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
        options={
            "time_limit": snapshot.time_limit_seconds,
            "mip_rel_gap": 0.0,
            "presolve": True,
        },
    )
    solve_ms = (time.perf_counter() - started) * 1000
    values_by_name = (
        {}
        if result.x is None
        else {name: result.x[index] for index, name in enumerate(variable_names)}
    )
    candidates = []
    state_count = 0
    factor_count = 0
    for problem_index, problem in enumerate(problems):
        states, factors = candidates_by_problem[problem_index]
        selected_states = tuple(
            state
            for state in states
            if values_by_name.get(("state", problem_index, state), 0.0) > 0.5
        )
        selected_factors = tuple(
            edge
            for edge in factors
            if values_by_name.get(("factor", problem_index, edge), 0.0) > 0.5
        )
        state_count += len(selected_states)
        factor_count += len(selected_factors)
        candidates.append(
            ReplaySSMMILPClusterCandidate(
                namespace=problem.namespace,
                state_prefixes=tuple(
                    sorted(
                        (problem.nodes[node].prefix_tokens for node in selected_states),
                        key=_prefix_key,
                    )
                ),
                factor_edges=tuple(
                    sorted(
                        (
                            (
                                problem.nodes[
                                    problem.nodes[edge].parent_id
                                ].prefix_tokens,
                                problem.nodes[edge].prefix_tokens,
                            )
                            for edge in selected_factors
                        ),
                        key=lambda edge: (_prefix_key(edge[0]), _prefix_key(edge[1])),
                    )
                ),
            )
        )
    expected_restore = _evaluate_restore(problems, candidates, snapshot)
    admission = _evaluate_admission(problems, candidates, snapshot)
    objective_value = float("inf") if result.fun is None else float(result.fun)
    dual_bound = getattr(result, "mip_dual_bound", None)
    relative_gap = getattr(result, "mip_gap", None)
    statuses = {
        0: "optimal",
        1: "limit",
        2: "infeasible",
        3: "unbounded",
        4: "error",
    }
    return ReplaySSMMILPPlanningResult(
        snapshot_epoch=snapshot.snapshot_epoch,
        control_epoch=snapshot.control_epoch,
        topology_hash=snapshot.topology_hash,
        cost_version=snapshot.cost_version,
        status=statuses.get(result.status, f"status_{result.status}"),
        success=bool(result.x is not None and result.status in (0, 1)),
        priced_objective_ms=objective_value,
        expected_restore_ms=expected_restore,
        admission_ms=admission,
        lower_bound_ms=(objective_value if dual_bound is None else float(dual_bound)),
        relative_gap=(float("inf") if relative_gap is None else float(relative_gap)),
        solve_ms=solve_ms,
        candidates=tuple(candidates),
        state_count=state_count,
        factor_count=factor_count,
        message=str(result.message),
    )


def _solve_latency_snapshot(
    snapshot: ReplaySSMMILPPlanningSnapshot,
) -> ReplaySSMMILPPlanningResult:
    problems = tuple(_build_problem(cluster) for cluster in snapshot.clusters)
    variable_names = []
    objective = []
    objective_offset = 0.0

    def add_variable(name, coefficient=0.0):
        index = len(variable_names)
        variable_names.append(name)
        objective.append(float(coefficient))
        return index

    rows: list[dict[int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    def constrain(coefficients, lb=-np.inf, ub=np.inf):
        rows.append(dict(coefficients))
        lower.append(float(lb))
        upper.append(float(ub))

    state_vars = {}
    factor_vars = {}
    factor_page_vars = {}
    factor_page_members = {}
    candidates_by_problem = []
    required_states = set(snapshot.required_state_prefixes)
    required_factors = set(snapshot.required_factor_edges)
    for problem_index, problem in enumerate(problems):
        states, factors = _placement_candidates(
            problem.nodes,
            problem.demands,
            snapshot.state_stride_blocks,
            problem.current_state_prefixes,
            request_demands=problem.request_demands,
            execution_buckets=(
                snapshot.latency_v3_model.execution_buckets
                if snapshot.latency_v3_model is not None
                else ()
            ),
        )
        states = tuple(
            node
            for node in states
            if _supports_state(problem.nodes[node].prefix_tokens, problem, snapshot)
        )
        candidates_by_problem.append((states, factors))
        problem_page_members = {
            representative: members
            for representative, members in _factor_page_groups(problem.nodes, factors)
        }
        factor_page_members[problem_index] = problem_page_members
        for node in states:
            prefix = problem.nodes[node].prefix_tokens
            current = prefix in problem.current_state_prefixes
            coefficient = (
                -snapshot.state_retirement_ms
                if current
                else _state_admission(prefix, problem, snapshot)
            )
            if current:
                objective_offset += snapshot.state_retirement_ms
            state_vars[problem_index, node] = add_variable(
                ("state", problem_index, node), coefficient
            )
            if prefix in required_states:
                constrain(
                    {state_vars[problem_index, node]: 1.0},
                    lb=1.0,
                    ub=1.0,
                )
        current_backings = {}
        for group in physical_factor_page_groups(problem.current_factor_edges):
            parent_prefix, child_prefix = group[-1]
            current_backings.setdefault(parent_prefix, []).append(child_prefix)
        for page, page_edges in problem_page_members.items():
            parent = problem.nodes[problem.nodes[page_edges[0]].parent_id]
            longest = max((problem.nodes[edge].prefix_tokens for edge in page_edges), key=len)
            current = any(
                longest[: min(len(longest), len(old))] == old[: min(len(longest), len(old))]
                for old in current_backings.get(parent.prefix_tokens, ())
            )
            coefficient = (
                -snapshot.factor_retirement_ms
                if current
                else snapshot.factor_admission_ms
            )
            if current:
                objective_offset += snapshot.factor_retirement_ms
            factor_page_vars[problem_index, page] = add_variable(
                ("factor_page", problem_index, page),
                coefficient
                + max(problem.nodes[edge].depth_blocks for edge in page_edges) * 1e-6,
            )
            for edge in page_edges:
                parent_prefix = problem.nodes[
                    problem.nodes[edge].parent_id
                ].prefix_tokens
                child_prefix = problem.nodes[edge].prefix_tokens
                factor_vars[problem_index, edge] = factor_page_vars[problem_index, page]
                if (parent_prefix, child_prefix) in required_factors:
                    constrain(
                        {factor_page_vars[problem_index, page]: 1.0},
                        lb=1.0,
                        ub=1.0,
                    )
        for edge in factors:
            parent = problem.nodes[edge].parent_id
            assert parent is not None
            usable_states = [
                state for state in states if _is_ancestor(problem.nodes, state, parent)
            ]
            coefficients = {factor_vars[problem_index, edge]: 1.0}
            coefficients.update(
                {state_vars[problem_index, state]: -1.0 for state in usable_states}
            )
            constrain(coefficients, ub=0.0)

        for target_index, (target, suffix_tokens, demand) in enumerate(
            problem.request_demands
        ):
            sources = [0] + [
                state for state in states if _is_ancestor(problem.nodes, state, target)
            ]
            physical_target = max(
                (
                    state
                    for state in states
                    if _is_ancestor(problem.nodes, state, target)
                ),
                key=lambda state: len(problem.nodes[state].prefix_tokens),
                default=0,
            )
            physical_target_tokens = len(
                problem.nodes[physical_target].prefix_tokens
            ) if physical_target else 0
            if snapshot.allow_factor_early_stop:
                choices = []
                for source in sources:
                    recovery = len(problem.nodes[target].prefix_tokens) - len(
                        problem.nodes[source].prefix_tokens
                    )
                    for stop, required in _latency_recovery_options(
                        problem.nodes, source, target, factors
                    ):
                        covered = len(problem.nodes[stop].prefix_tokens) - len(
                            problem.nodes[source].prefix_tokens
                        )
                        pricing_recovery = recovery
                        pricing_new_tokens = suffix_tokens
                        if (
                            source != 0
                            and covered == 0
                            and snapshot.latency_v3_model is not None
                            and snapshot.latency_v3_model.partial_state_source_model
                        ):
                            pricing_recovery = physical_target_tokens - len(
                                problem.nodes[source].prefix_tokens
                            )
                            pricing_new_tokens = (
                                len(problem.nodes[target].prefix_tokens)
                                - physical_target_tokens
                                + suffix_tokens
                            )
                        value = _estimate_snapshot_latency(
                            snapshot,
                            recovery_tokens=pricing_recovery,
                            factor_tokens=covered,
                            new_tokens=pricing_new_tokens,
                            state_loaded=source != 0,
                            source_context_tokens=len(
                                problem.nodes[source].prefix_tokens
                            ),
                        ) + (snapshot.state_load_ms if source != 0 else 0.0)
                        value += (
                            recovery - covered
                        ) * snapshot.joint_recompute_ms_per_token
                        choice = add_variable(
                            (
                                "recovery_option",
                                problem_index,
                                target_index,
                                source,
                                stop,
                            ),
                            demand * value,
                        )
                        choices.append(choice)
                        if source != 0:
                            constrain(
                                {choice: 1.0, state_vars[problem_index, source]: -1.0},
                                ub=0.0,
                            )
                        for edge in required:
                            constrain(
                                {choice: 1.0, factor_vars[problem_index, edge]: -1.0},
                                ub=0.0,
                            )
                constrain({choice: 1.0 for choice in choices}, lb=1.0, ub=1.0)
                continue
            source_vars = {}
            for source in sources:
                recovery_tokens = len(problem.nodes[target].prefix_tokens) - len(
                    problem.nodes[source].prefix_tokens
                )
                pricing_recovery = recovery_tokens
                pricing_new_tokens = suffix_tokens
                if (
                    source != 0
                    and snapshot.latency_v3_model is not None
                    and snapshot.latency_v3_model.partial_state_source_model
                ):
                    pricing_recovery = physical_target_tokens - len(
                        problem.nodes[source].prefix_tokens
                    )
                    pricing_new_tokens = (
                        len(problem.nodes[target].prefix_tokens)
                        - physical_target_tokens
                        + suffix_tokens
                    )
                source_var = add_variable(
                    ("source", problem_index, target_index, source),
                    demand
                    * _estimate_snapshot_latency(
                        snapshot,
                        recovery_tokens=pricing_recovery,
                        factor_tokens=0,
                        new_tokens=pricing_new_tokens,
                        state_loaded=source != 0,
                        source_context_tokens=len(
                            problem.nodes[source].prefix_tokens
                        ),
                    )
                    + (demand * snapshot.state_load_ms if source != 0 else 0.0),
                )
                objective[source_var] += (
                    demand * recovery_tokens * snapshot.joint_recompute_ms_per_token
                )
                source_vars[source] = source_var
                if source != 0:
                    constrain(
                        {
                            source_var: 1.0,
                            state_vars[problem_index, source]: -1.0,
                        },
                        ub=0.0,
                    )
                previous_reachable = source_var
                covered_tokens = 0
                previous_cost = _estimate_snapshot_latency(
                    snapshot,
                    recovery_tokens=pricing_recovery,
                    factor_tokens=0,
                    new_tokens=pricing_new_tokens,
                    state_loaded=source != 0,
                    source_context_tokens=len(problem.nodes[source].prefix_tokens),
                )
                for edge in _path_after(problem.nodes, source, target):
                    factor_var = factor_vars.get((problem_index, edge))
                    if factor_var is None:
                        break
                    use = add_variable(
                        (
                            "latency_factor_use",
                            problem_index,
                            target_index,
                            source,
                            edge,
                        )
                    )
                    constrain({use: 1.0, factor_var: -1.0}, ub=0.0)
                    constrain({use: 1.0, previous_reachable: -1.0}, ub=0.0)
                    if not snapshot.allow_factor_early_stop:
                        constrain(
                            {use: 1.0, factor_var: -1.0, previous_reachable: -1.0},
                            lb=-1.0,
                        )
                    edge_tokens = len(problem.nodes[edge].prefix_tokens) - len(
                        problem.nodes[problem.nodes[edge].parent_id].prefix_tokens
                    )
                    covered_tokens += edge_tokens
                    current_cost = _estimate_snapshot_latency(
                        snapshot,
                        recovery_tokens=recovery_tokens,
                    factor_tokens=covered_tokens,
                    new_tokens=suffix_tokens,
                    state_loaded=source != 0,
                    source_context_tokens=len(problem.nodes[source].prefix_tokens),
                    )
                    # Contiguous use makes marginal costs telescope, including
                    # partial tails and nonmonotonic bucket costs.
                    objective[use] = demand * (current_cost - previous_cost)
                    objective[use] -= (
                        demand * edge_tokens * snapshot.joint_recompute_ms_per_token
                    )
                    previous_reachable = use
                    previous_cost = current_cost
            constrain(
                {variable: 1.0 for variable in source_vars.values()},
                lb=1.0,
                ub=1.0,
            )

    constrain(
        {variable: snapshot.state_bytes for variable in state_vars.values()},
        ub=snapshot.state_budget_bytes,
    )
    constrain(
        {variable: snapshot.factor_bytes for variable in factor_page_vars.values()},
        ub=snapshot.factor_budget_bytes,
    )
    _constrain_physical_memory(
        snapshot, state_vars, factor_page_vars, add_variable, constrain
    )
    constrain(
        {variable: 1.0 for variable in state_vars.values()},
        ub=snapshot.state_budget_bytes // snapshot.state_bytes,
    )
    constrain(
        {variable: 1.0 for variable in factor_page_vars.values()},
        ub=snapshot.factor_budget_bytes // snapshot.factor_bytes,
    )

    row_indices = []
    column_indices = []
    matrix_values = []
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            row_indices.append(row_index)
            column_indices.append(column)
            matrix_values.append(value)
    matrix = coo_array(
        (matrix_values, (row_indices, column_indices)),
        shape=(len(rows), len(variable_names)),
    ).tocsr()
    started = time.perf_counter()
    result = milp(
        c=np.asarray(objective),
        integrality=np.ones(len(variable_names), dtype=np.uint8),
        bounds=Bounds(np.zeros(len(variable_names)), np.ones(len(variable_names))),
        constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
        options={
            "time_limit": snapshot.time_limit_seconds,
            "mip_rel_gap": 0.0,
            "presolve": True,
        },
    )
    solve_ms = (time.perf_counter() - started) * 1000
    values_by_name = (
        {}
        if result.x is None
        else {name: result.x[index] for index, name in enumerate(variable_names)}
    )
    candidates = []
    state_count = 0
    factor_count = 0
    for problem_index, problem in enumerate(problems):
        states, factors = candidates_by_problem[problem_index]
        selected_states = tuple(
            state
            for state in states
            if values_by_name.get(("state", problem_index, state), 0.0) > 0.5
        )
        selected_pages = {
            page
            for page in factor_page_members[problem_index]
            if values_by_name.get(("factor_page", problem_index, page), 0.0) > 0.5
        }
        selected_factors = tuple(
            edge
            for page in selected_pages
            for edge in factor_page_members[problem_index][page]
        )
        state_count += len(selected_states)
        factor_count += len(selected_pages)
        candidates.append(
            ReplaySSMMILPClusterCandidate(
                namespace=problem.namespace,
                state_prefixes=tuple(
                    sorted(
                        (problem.nodes[node].prefix_tokens for node in selected_states),
                        key=_prefix_key,
                    )
                ),
                factor_edges=tuple(
                    sorted(
                        (
                            (
                                problem.nodes[
                                    problem.nodes[edge].parent_id
                                ].prefix_tokens,
                                problem.nodes[edge].prefix_tokens,
                            )
                            for edge in selected_factors
                        ),
                        key=lambda edge: (_prefix_key(edge[0]), _prefix_key(edge[1])),
                    )
                ),
            )
        )
    expected_restore = sum(
        evaluate_latency_candidate(
            cluster,
            candidate,
            profile=snapshot.latency_profile,
            allow_factor_early_stop=snapshot.allow_factor_early_stop,
            state_load_ms=snapshot.state_load_ms,
            joint_recompute_ms_per_token=snapshot.joint_recompute_ms_per_token,
            latency_v3_model=(
                snapshot.latency_v3_model
                if snapshot.objective_mode == "latency_v3"
                else None
            ),
        )
        for cluster, candidate in zip(snapshot.clusters, candidates, strict=True)
    )
    churn = _evaluate_churn(problems, candidates, snapshot)
    raw_objective = float("inf") if result.fun is None else float(result.fun)
    objective_value = raw_objective + objective_offset
    dual_bound = getattr(result, "mip_dual_bound", None)
    relative_gap = getattr(result, "mip_gap", None)
    statuses = {
        0: "optimal",
        1: "limit",
        2: "infeasible",
        3: "unbounded",
        4: "error",
    }
    return ReplaySSMMILPPlanningResult(
        snapshot_epoch=snapshot.snapshot_epoch,
        control_epoch=snapshot.control_epoch,
        topology_hash=snapshot.topology_hash,
        cost_version=snapshot.cost_version,
        status=statuses.get(result.status, f"status_{result.status}"),
        success=bool(result.x is not None and result.status in (0, 1)),
        priced_objective_ms=objective_value,
        expected_restore_ms=expected_restore,
        admission_ms=churn,
        lower_bound_ms=(
            objective_value
            if dual_bound is None
            else float(dual_bound) + objective_offset
        ),
        relative_gap=float("inf") if relative_gap is None else float(relative_gap),
        solve_ms=solve_ms,
        candidates=tuple(candidates),
        state_count=state_count,
        factor_count=factor_count,
        message=str(result.message),
    )


def _latency_recovery_options(nodes, source, target, factors):
    """Include partial terminal edges even when the target is farther down a path."""
    yield source, ()
    if source == 0:
        return
    available = set(factors)
    target_prefix = nodes[target].prefix_tokens
    for edge in factors:
        parent = nodes[edge].parent_id
        child_prefix = nodes[edge].prefix_tokens
        if (
            parent is None
            or not _is_ancestor(nodes, source, parent)
            or len(child_prefix) > len(target_prefix)
            or target_prefix[: len(child_prefix)] != child_prefix
        ):
            continue
        required = tuple(_path_after(nodes, source, parent)) + (edge,)
        if all(item in available for item in required):
            yield edge, required


def _build_problem(cluster) -> _Problem:
    nodes = [_Node(0, None, 0, ())]
    children: dict[int, dict[tuple[int, ...], int]] = {0: {}}
    demands: dict[int, float] = {}
    for path in cluster.paths:
        current = 0
        prefix = []
        if path.demand_by_boundary[0]:
            demands[0] = demands.get(0, 0.0) + path.demand_by_boundary[0]
        for depth, block in enumerate(path.token_blocks, start=1):
            prefix.extend(block)
            child = children[current].get(block)
            if child is None:
                child = len(nodes)
                nodes.append(_Node(child, current, depth, tuple(prefix)))
                children[current][block] = child
                children[child] = {}
            current = child
            demand = path.demand_by_boundary[depth]
            if demand:
                demands[current] = demands.get(current, 0.0) + demand
    prefix_to_node = {node.prefix_tokens: node.node_id for node in nodes}
    for partial in cluster.partial_targets:
        parent = prefix_to_node.get(partial.parent_prefix)
        if parent is None:
            raise ValueError("MILP partial target parent is outside the block Trie")
        child = prefix_to_node.get(partial.child_prefix)
        if child is None:
            child = len(nodes)
            nodes.append(
                _Node(
                    child,
                    parent,
                    len(partial.child_prefix) / 16,
                    partial.child_prefix,
                )
            )
            prefix_to_node[partial.child_prefix] = child
        elif nodes[child].parent_id != parent:
            raise ValueError("MILP partial target has inconsistent parent")
        demands[child] = demands.get(child, 0.0) + partial.demand
    if cluster.request_targets:
        request_demands = []
        request_totals: dict[int, float] = {}
        for target in cluster.request_targets:
            node = prefix_to_node.get(target.prefix)
            if node is None:
                raise ValueError("MILP request target is outside the block Trie")
            request_demands.append((node, target.suffix_tokens, target.demand))
            request_totals[node] = request_totals.get(node, 0.0) + target.demand
        demands = request_totals
    else:
        request_demands = [
            (node, 0, demand) for node, demand in sorted(demands.items())
        ]
    return _Problem(
        namespace=cluster.namespace,
        nodes=tuple(nodes),
        demands=tuple(sorted(demands.items())),
        request_demands=tuple(request_demands),
        current_state_prefixes=frozenset(cluster.current_state_prefixes),
        current_factor_edges=frozenset(cluster.current_factor_edges),
        request_targets=cluster.request_targets,
    )


def _placement_candidates(
    nodes,
    demands,
    state_stride,
    current_state_prefixes=frozenset(),
    *,
    request_demands=(),
    execution_buckets=(),
):
    useful = set()
    for target, _demand in demands:
        useful.update(_path_after(nodes, 0, target))
    useful_children = {}
    for node in useful:
        parent = nodes[node].parent_id
        if parent is not None:
            useful_children.setdefault(parent, set()).add(node)
    states = set()
    for target, _demand in demands:
        states.add(_ancestor_at_aligned_depth(nodes, target, state_stride))
    for branch, children in useful_children.items():
        if len(children) > 1:
            states.add(_ancestor_at_aligned_depth(nodes, branch, state_stride))
    prefix_to_node = {node.prefix_tokens: node.node_id for node in nodes}
    if execution_buckets:
        stride_tokens = state_stride * 16
        active_boundaries = set(execution_buckets)
        active_boundaries.update(
            previous + 1 for previous in (0, *execution_buckets[:-1])
        )
        for target, suffix, _demand in request_demands:
            prefix = nodes[target].prefix_tokens
            total = len(prefix) + suffix
            for active in active_boundaries:
                stop = total - active
                for length in (
                    stop // stride_tokens * stride_tokens,
                    (stop + stride_tokens - 1) // stride_tokens * stride_tokens,
                ):
                    if 0 < length <= len(prefix):
                        node = prefix_to_node.get(prefix[:length])
                        if node is not None and node in useful:
                            states.add(node)
    states.update(
        prefix_to_node[prefix]
        for prefix in current_state_prefixes
        if prefix in prefix_to_node
    )
    states.discard(0)
    states = tuple(sorted(states))
    partial_parents = {
        nodes[edge].parent_id for edge in useful if nodes[edge].depth_blocks % 1
    }
    useful.update(
        node.node_id
        for node in nodes
        if node.parent_id in partial_parents and not node.depth_blocks % 1
    )
    factors = tuple(
        edge
        for edge in sorted(useful)
        if any(_is_ancestor(nodes, state, nodes[edge].parent_id) for state in states)
    )
    return states, factors


def _ancestor_at_aligned_depth(nodes, node, stride):
    target_depth = nodes[node].depth_blocks
    aligned_depth = math.floor(target_depth / stride) * stride
    current = node
    while nodes[current].depth_blocks > aligned_depth:
        parent = nodes[current].parent_id
        assert parent is not None
        current = parent
    return current


def _evaluate_restore(problems, candidates, snapshot):
    total = 0.0
    for problem, candidate in zip(problems, candidates, strict=True):
        prefix_to_node = {node.prefix_tokens: node.node_id for node in problem.nodes}
        states = {prefix_to_node[prefix] for prefix in candidate.state_prefixes}
        factors = {prefix_to_node[child] for _parent, child in candidate.factor_edges}
        for target, demand in problem.demands:
            sources = [0] + [
                state for state in states if _is_ancestor(problem.nodes, state, target)
            ]
            best = float("inf")
            for source in sources:
                restore = 0.0 if source == 0 else snapshot.state_load_ms
                for edge in _path_after(problem.nodes, source, target):
                    restore += (
                        snapshot.factor_replay_ms * _edge_fraction(problem.nodes, edge)
                        if edge in factors
                        else snapshot.recompute_ms * _edge_fraction(problem.nodes, edge)
                    )
                best = min(best, restore)
            total += demand * best
    return total


def _evaluate_admission(problems, candidates, snapshot):
    total = 0.0
    for problem, candidate in zip(problems, candidates, strict=True):
        total += sum(
            _state_admission(prefix, problem, snapshot)
            for prefix in candidate.state_prefixes
        )
        total += snapshot.factor_admission_ms * len(
            set(candidate.factor_edges) - problem.current_factor_edges
        )
    return total


def _evaluate_churn(problems, candidates, snapshot):
    total = 0.0
    for problem, candidate in zip(problems, candidates, strict=True):
        candidate_states = set(candidate.state_prefixes)
        added_pages, removed_pages = physical_factor_page_churn(
            problem.current_factor_edges, candidate.factor_edges
        )
        total += sum(
            _state_admission(prefix, problem, snapshot) for prefix in candidate_states
        )
        total += snapshot.factor_admission_ms * added_pages
        total += snapshot.state_retirement_ms * len(
            problem.current_state_prefixes - candidate_states
        )
        total += snapshot.factor_retirement_ms * removed_pages
    return total


def _path_after(nodes, source, target):
    path = []
    current = target
    while current != source:
        path.append(current)
        parent = nodes[current].parent_id
        if parent is None:
            raise ValueError("MILP source is not an ancestor of target")
        current = parent
    return tuple(reversed(path))


def _is_ancestor(nodes, ancestor, child):
    if child is None:
        return False
    current = child
    while current != ancestor:
        parent = nodes[current].parent_id
        if parent is None:
            return False
        current = parent
    return True


def _prefix_key(prefix):
    return len(prefix), prefix


def _edge_fraction(nodes, edge):
    parent = nodes[edge].parent_id
    assert parent is not None
    return nodes[edge].depth_blocks - nodes[parent].depth_blocks
