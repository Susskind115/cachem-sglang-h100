"""New linear_q_v2 surrogate; deliberately NOT the precise v1 cost model.

Q(x) = alpha*min(x,f) + beta*max(x-f,0), with current contiguous,
zero-origin common-path Factor coverage f. Service is Q(e)-Q(max(s,n))
+ beta*suffix + common_transfer_ms (native and State targets clamp to e).
Unlike v1 this credits partial coverage even when e > f. It ignores bucket
steps, graph/eager transitions, chunk boundaries, and prefix-position effects.
Prefill fixed overhead is amortized into a through-origin beta; prefix-position
effects are averaged over valid measured points. The transfer is a model-only
constant on EVERY demand row, including native and empty layouts, not a count
of physical transfers and never a capture action. Both it and suffix cancel in
layout deltas. No coefficient is fitted to planner or benchmark outcomes.

The hull recurrence takes O(K*M) time and O(K*M) backpointer storage, after
O(R+M+inventory) preparation. Materializing the K returned paths takes O(K^2),
which is bounded by O(K*M). No per-source demand matrices or old epsilon/path
replays are used. The independent quadratic DP is a correctness reference.
Both keep the inherited full64 actual-endpoint replacement geometry and menus;
the existing exact allocator remains outside this module.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Integral, Real
from statistics import median

import numpy as np

from sglang.srt.mem_cache.full_factor.full_factor_grid_planner import FullFactorGridPlanner, evaluate_grid_layout
from sglang.srt.mem_cache.full_factor.linear_state_prior import LinearStatePriorConfig, tail_prior_rows
from sglang.srt.mem_cache.convreplay_state_skeleton import _LowerHull
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption


__all__ = ("LinearCostModel", "LinearStatePriorConfig", "FullFactorLinearHullPlanner",
           "FullFactorLinearDPPlanner", "evaluate_linear_layout")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _fit(points):
    """Unweighted nonnegative through-origin least squares, no y clipping."""
    denominator = math.fsum(x * x for x, _ in points)
    slope = max(0.0, math.fsum(x * y for x, y in points) / denominator)
    residuals = [slope * x - y for x, y in points]
    return slope, dict(
        method="unweighted_nonnegative_through_origin_least_squares",
        count=len(points), points_sha256=_digest(points),
        rmse_ms=math.sqrt(math.fsum(r * r for r in residuals) / len(points)),
        max_abs_residual_ms=max(map(abs, residuals)),
        mean_residual_ms=math.fsum(residuals) / len(points),
        residual_policy="predicted_minus_observed; negative observations not clipped",
        points=[dict(tokens=x, observed_ms=y, predicted_ms=slope * x,
                     residual_ms=r) for (x, y), r in zip(points, residuals)])


@dataclass(frozen=True)
class LinearCostModel:
    """Immutable fitted ms/token slopes. Planners fit from their loaded curves.

    from_planner(planner) is the calibration factory. Direct construction is
    useful for inspecting Q; planner constructors never accept arbitrary slopes.
    metadata returns a fresh JSON dictionary so callers cannot mutate the fit.
    """

    alpha: float
    beta: float
    common_transfer_ms: float = 0.0
    _metadata_json: str = "{}"

    def __post_init__(self):
        for value in (self.alpha, self.beta, self.common_transfer_ms):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError("linear costs must be finite nonnegative numbers")

    def q(self, x, coverage):
        x = np.asarray(x)
        return self.alpha * np.minimum(x, coverage) + self.beta * np.maximum(x - coverage, 0)

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    @classmethod
    def from_planner(cls, planner):
        # The already validated measured snapshots are authoritative. Never fit
        # interpolated/padded lookup results or impossible context rows.
        from sglang.srt.mem_cache.full_factor.chunk_prefill_cost import EAGER_POINTS, GRAPH_BUCKETS, PREFIX_LENGTHS

        lengths = tuple(map(int, planner.restore_buckets))
        if planner.chain_restore is None:
            physical = planner.physical_state_ms
            values = planner.restore_values
            source = "restore_ms"
            recovery_hash = _digest(dict(lengths=lengths, values=list(map(float, values)),
                                         physical_state_ms=physical))
        else:
            lengths += tuple(8192 + x for x in lengths)
            physical = planner.chain_restore.physical_state_ms
            values = planner.chain_restore.cost(np.asarray(lengths))
            source = "complete_chain_ms"
            recovery_hash = planner.chain_restore.key
        recovery_points = [(x, float(y) - physical) for x, y in zip(lengths, values)]
        alpha, recovery_fit = _fit(recovery_points)
        prefill_points, prefixes, excluded = [], [], 0
        for row, prefix in enumerate(PREFIX_LENGTHS):
            for tokens, table in ((GRAPH_BUCKETS, planner.prefill._graph),
                                  (EAGER_POINTS, planner.prefill._eager)):
                for column, active in enumerate(tokens):
                    if prefix + active > 16384:
                        excluded += 1
                        continue
                    prefill_points.append((active, float(table[row, column])))
                    prefixes.append(prefix)
        beta, prefill_fit = _fit(prefill_points)
        prefill_fit.update(excluded_invalid_context_points=excluded,
                           prefix_tokens=prefixes, max_context_tokens=16384)
        metadata = dict(
            score_model="linear_q_v2", units="ms/token",
            alpha_ms_per_token=alpha, beta_ms_per_token=beta,
            common_transfer_ms=physical,
            recovery_source=source, recovery_curve_sha256=recovery_hash,
            prefill_curve_sha256=planner.prefill.key,
            recovery_fit=recovery_fit, prefill_fit=prefill_fit,
            coverage_policy="scalar contiguous zero-origin common path [0,f]; no gaps or branches",
            service_policy="Q(e)-Q(clamp(max(s,n),0,e))+beta*suffix+common_transfer_ms",
            transfer_policy="surrogate-only shared constant on every row; cancels in deltas; not capture cost or runtime transfer count",
            assumptions=[
                "new surrogate, not precise v1; partial coverage credited even for endpoint > f",
                "no bucket, graph/eager, or chunk-boundary cost discontinuities",
                "beta loses prefix-length dependency; prefix-position effect averaged over valid measured points",
                "ordinary prefill fixed overhead amortized by through-origin beta",
                "alpha fits recovery after subtracting physical_state_ms, with nonnegative slope constraint",
                "beta fits only measured prefill points with prefix+active <= max_context",
                "suffix statistics preserved; common beta*suffix cancels in layout deltas",
                "native history uses existing rounded median, clamped to [0,prefix_limit]",
                "shared State-only action cost is additive; READY retention saves retirement, pending retention is free",
                "no coefficients fitted to outcome; miss probability mass remains excluded as in shared rows",
                "linear model used only inside calibrated context <=16384; no performance claim",
                "empty demand preserves v1 only-empty menu, not action-optimal READY retention; optimality claim requires nonempty demand",
            ],
            tie_policy="raw float comparisons without epsilon or replay; exact ties choose later predecessor then later terminal State (reverse-lexicographically largest path)",
        )
        metadata["fit_sha256"] = _digest(metadata)
        return cls(alpha, beta, physical, _canonical(metadata))


@dataclass(frozen=True)
class _HullLine:
    slope: float
    intercept: float
    index: int

    def value(self, x):
        return self.slope * x + self.intercept


class _LinearPlanner(FullFactorGridPlanner):
    def __init__(self, *args, state_prior_config=LinearStatePriorConfig(), **kwargs):
        if not isinstance(state_prior_config, LinearStatePriorConfig):
            raise TypeError("state_prior_config must be a LinearStatePriorConfig")
        self.state_prior_config = state_prior_config
        self.state_prior_diagnostics = {}
        self._state_prior_rows = {}
        self._linear_menu_reports = {}
        super().__init__(*args, **kwargs)
        self._validate_state_prior_mode()
        self._linear_source_key = None
        self._ensure_model()

    def _validate_state_prior_mode(self):
        if (self.state_prior_config.mode != "none"
                and self.state_prior_config.strength > 0
                and self.demand_posterior_config.mode != "frequency"):
            raise ValueError("linear State tail prior requires frequency demand mode")

    def rows(self, data):
        self._validate_state_prior_mode()
        original = super().rows(data)
        config = self.state_prior_config
        enabled = config.mode != "none" and config.strength > 0
        prior = tail_prior_rows(data.current_prefix_limit, config) if enabled else ()
        # The shared report counts only legal, positive, real empirical rows.
        # Do not use ESS, forecast_mass, misses, or the legacy State prior.
        empirical_mass = self.demand_posterior_diagnostics.get(
            data.family.family_id, {}).get("empirical_mass", 0.0)
        if enabled and not math.isfinite(empirical_mass):
            raise ValueError("linear State prior empirical mass must be finite")
        prior_mass = config.strength if prior else 0.0
        if prior_mass:
            self._coverage_for(data)
            if any(e + suffix > 16384 for e, suffix, _ in original[0]):
                raise ValueError("row lengths exceed the calibrated context")
        # Ratios avoid overflowing N + strength for finite large counts.
        scale = max(empirical_mass, prior_mass)
        denominator = empirical_mass / scale + prior_mass / scale if scale else 0.0
        fraction = (prior_mass / scale / denominator) if prior_mass else 0.0
        depth = self._coverage.get(data.family.family_id, 0)
        inside = math.fsum(weight for endpoint, _, weight in prior if endpoint <= depth)
        outside = math.fsum(weight for endpoint, _, weight in prior if endpoint > depth)
        report = dict(
            **asdict(config), effective_support=tuple(e for e, _, _ in prior),
            effective_support_size=len(prior), empirical_mass=empirical_mass,
            prior_mass=prior_mass, prior_fraction=fraction,
            prefix_limit=data.current_prefix_limit, actual_coverage=depth,
            prior_mass_inside_coverage=prior_mass * inside,
            prior_mass_outside_coverage=prior_mass * outside,
            prior_probability_inside_coverage=fraction * inside,
            prior_probability_outside_coverage=fraction * outside,
        )
        previous = self.state_prior_diagnostics.get(data.family.family_id, {})
        report["menu_options"] = (previous.get("menu_options", [])
                                  if all(previous.get(k) == v for k, v in report.items())
                                  else [])
        self.state_prior_diagnostics[data.family.family_id] = report
        self._state_prior_rows[data.family.family_id] = tuple(
            (e, suffix, fraction * weight) for e, suffix, weight in prior)
        if not prior_mass:
            return original
        empirical_fraction = empirical_mass / scale / denominator
        mixed = {(e, suffix): empirical_fraction * weight
                 for e, suffix, weight in original[0]}
        for e, suffix, weight in self._state_prior_rows[data.family.family_id]:
            mixed[(e, suffix)] = mixed.get((e, suffix), 0.0) + weight
        return tuple((e, suffix, weight) for (e, suffix), weight in sorted(mixed.items())), original[1]

    def _ensure_model(self):
        key = (self.curve_key, self.prefill.key,
               None if self.chain_restore is None else self.chain_restore.key)
        if key != self._linear_source_key:
            self.linear_cost = LinearCostModel.from_planner(self)
            self._linear_source_key = key

    @property
    def linear_cost_metadata(self):
        self._ensure_model()
        return self.linear_cost.metadata

    def set_coverage(self, coverage):
        # The parent's validation handles type, sign, and copying. Reject an
        # invalid whole snapshot before replacing the last valid one.
        if not isinstance(coverage, Mapping) or any(
                isinstance(depth, bool) or not isinstance(depth, int)
                or not 0 <= depth <= 16384 for depth in coverage.values()):
            raise ValueError("coverage must contain integer depths within calibrated context")
        super().set_coverage(coverage)

    def _coverage_for(self, data):
        depth = self._coverage.get(data.family.family_id, 0)
        if not 0 <= depth <= data.current_prefix_limit <= 16384:
            raise ValueError("coverage must be within the current common-path prefix <=16384")
        return depth

    @staticmethod
    def _native(data, native):
        return max(0, min(native, data.current_prefix_limit))

    def cost_context(self, data):
        self._ensure_model()
        self._coverage_for(data)
        return super().cost_context(data) + (
            "linear_q_v2", self.linear_cost_metadata["fit_sha256"], self.state_prior_config)

    def service_components(self, totals, targets, endpoints, data):
        self._ensure_model()
        depth = self._coverage_for(data)
        totals, targets, endpoints = np.broadcast_arrays(totals, targets, endpoints)
        if any(v.dtype.kind not in "iuf" or np.any(~np.isfinite(v))
               or np.any(v != np.floor(v)) for v in (totals, targets, endpoints)):
            raise ValueError("service lengths must be finite integers")
        if (np.any(targets > endpoints) or np.any(endpoints < 0)
                or np.any(endpoints > data.current_prefix_limit)
                or np.any(totals < endpoints) or np.any(totals > 16384)):
            raise ValueError("invalid native/State target, endpoint, suffix, or context")
        native = self._native(data, int(round(median(data.native_history)))
                              if data.native_history else 0)
        # The shared evaluator supplies its raw native median as a target;
        # clamp a negative median here as well as in the local recurrence.
        effective = np.maximum(np.maximum(targets, 0), np.minimum(endpoints, native))
        recovered = np.minimum(endpoints, depth) - np.minimum(effective, depth)
        active = totals - endpoints + np.maximum(endpoints - depth, 0) - np.maximum(effective - depth, 0)
        recovery = self.linear_cost.alpha * recovered + self.linear_cost.common_transfer_ms
        return recovery + self.linear_cost.beta * active, active, recovery

    def build_menus(self, inputs, *, budget, current_layouts):
        self.state_prior_diagnostics = {}
        self._state_prior_rows = {}
        self._validate_state_prior_mode()
        self._ensure_model()
        self.linear_diagnostics = dict(score_model="linear_q_v2", algorithm=self.algorithm,
                                       hull_insertions=0, hull_queries=0, groups={})
        result = super().build_menus(inputs, budget=budget, current_layouts=current_layouts)
        self.diagnostics["linear"] = self.linear_diagnostics
        self.diagnostics["score_model"] = "linear_q_v2"
        self.diagnostics["state_prior_config"] = asdict(self.state_prior_config)
        self.diagnostics["state_prior_diagnostics"] = self.state_prior_diagnostics
        return result

    def _prepare(self, rows, native, data, runtime, sites):
        depth = self._coverage_for(data)
        native = self._native(data, native)
        if any(isinstance(v, bool) or not isinstance(v, Integral)
               or v < 0 for e, suffix, _ in rows for v in (e, suffix)):
            raise ValueError("row endpoints and suffixes must be nonnegative integers")
        if any(e > data.current_prefix_limit or e + suffix > 16384
               for e, suffix, _ in rows):
            raise ValueError("row lengths exceed the prefix or calibrated context")
        if any(a[:2] > b[:2] for a, b in zip(rows, rows[1:])):
            raise ValueError("linear planner requires sorted endpoint/suffix rows")
        if any(not math.isfinite(w) or w < 0 for _, _, w in rows):
            raise ValueError("linear planner requires finite nonnegative row weights")
        endpoints = np.asarray([e for e, _, _ in rows], dtype=np.int64)
        totals = np.asarray([e + suffix for e, suffix, _ in rows], dtype=np.int64)
        weights = np.asarray([w for _, _, w in rows], dtype=float)
        baseline = self.service_components(totals, np.minimum(endpoints, native), endpoints, data)
        self.state_dp_diagnostics["service_evaluations"] += 1
        self.state_dp_diagnostics["service_rows"] += len(rows)
        prior_weights = {(e, suffix): w for e, suffix, w in
                         self._state_prior_rows.get(data.family.family_id, ())}
        mass, cursor, cdf = 0.0, 0, []
        prior_mass, prior_cdf = 0.0, []
        for source in sites:
            while cursor < len(rows) and rows[cursor][0] < source:
                mass += rows[cursor][2]
                prior_mass += prior_weights.get(rows[cursor][:2], 0.0)
                cursor += 1
            cdf.append(mass)
            prior_cdf.append(prior_mass)
        while cursor < len(rows):
            mass += rows[cursor][2]
            prior_mass += prior_weights.get(rows[cursor][:2], 0.0)
            cursor += 1
        future = self.core.config.base_future_consumers + data.effective_sample_size
        if not math.isfinite(future) or future < 0:
            raise ValueError("future consumer multiplier must be finite and nonnegative")
        sources = np.maximum(np.asarray(sites), native)
        active_gain = np.maximum(sources - depth, 0) - max(native - depth, 0)
        restore_gain = self.linear_cost.alpha * (np.minimum(sources, depth) - min(native, depth))
        gains = future * (self.linear_cost.beta * active_gain + restore_gain)
        empty_action = self.core._action_cost(runtime, (), (),
                                             capture_row_available=data.capture_row_available)
        # Exact State-only additive contract of UnifiedValuePlanner._action_cost.
        # Factor retirement belongs entirely to empty_action; pending States
        # are owned but get no READY retirement credit.
        config = self.core.config
        increments = [(-config.retire_cost_ms if s in runtime.states else
                       0.0 if s in runtime.pending_states else
                       config.state_capture_cost_ms + (0 if data.capture_row_available else 0.05))
                      for s in sites]
        return dict(cdf=cdf, mass=mass, gains=gains, increments=increments,
                    prior_cdf=prior_cdf, prior_mass=prior_mass, option_gains={},
                    empty_action=empty_action, active_gain=active_gain,
                    restore_gain=restore_gain,
                    baseline_active=float(baseline[1] @ weights),
                    baseline_restore=float(baseline[2] @ weights))

    def _option(self, indices, problem, sites):
        p = problem
        assigned = [(p["cdf"][indices[k + 1]] if k + 1 < len(indices) else p["mass"])
                    - p["cdf"][i] for k, i in enumerate(indices)]
        action = math.fsum([p["empty_action"], *(p["increments"][i] for i in indices)])
        score = action - math.fsum(float(p["gains"][i]) * w for i, w in zip(indices, assigned))
        active = p["baseline_active"] - math.fsum(float(p["active_gain"][i]) * w for i, w in zip(indices, assigned))
        restore = p["baseline_restore"] - math.fsum(float(p["restore_gain"][i]) * w for i, w in zip(indices, assigned))
        # Split the already assigned intervals; no service rescoring or DP replay.
        state_gains = []
        for k, (i, weight) in enumerate(zip(indices, assigned)):
            prior_weight = ((p["prior_cdf"][indices[k + 1]]
                             if k + 1 < len(indices) else p["prior_mass"])
                            - p["prior_cdf"][i])
            gain = float(p["gains"][i])
            state_gains.append(dict(
                state=sites[i], empirical_gain_ms=gain * (weight - prior_weight),
                prior_gain_ms=gain * prior_weight, total_gain_ms=gain * weight))
        p["option_gains"][tuple(sites[i] for i in indices)] = dict(
            state_gains=state_gains,
            empirical_gain_ms=math.fsum(s["empirical_gain_ms"] for s in state_gains),
            prior_gain_ms=math.fsum(s["prior_gain_ms"] for s in state_gains),
            total_gain_ms=math.fsum(s["total_gain_ms"] for s in state_gains))
        return LayoutOption(tuple(sites[i] for i in indices), (), len(indices), score,
                            p["baseline_active"], active, restore, action, 0)

    def _state_menu(self, rows, native, data, runtime, sites, *, cap=32, budget=None):
        # Shared grid build_menus owns budgets, row construction and diagnostics.
        # Cache identity includes all semantic inputs plus the new fitted model.
        key = (self.algorithm, rows, native, data.current_prefix_limit,
               data.effective_sample_size, data.capture_row_available,
               runtime.inventory_key(), sites, cap, budget, self.core.config,
               self.demand_posterior_config, self.state_prior_config,
               self.state_prior_diagnostics.get(data.family.family_id, {}).get("empirical_mass"),
               self.cost_context(data))
        stats = self.state_dp_diagnostics
        if key in self.cache:
            stats["cache_hits"] += 1
            self.cache.move_to_end(key)
            self._record_menu_diagnostics(key, data)
            return self.cache[key]
        stats["cache_misses"] += 1
        maximum = min(len(sites), cap // 8)
        problem = self._prepare(rows, native, data, runtime, sites)
        # Keep the shared empty-demand contract (only the empty layout).
        result = [self._option((), problem, sites)]
        if rows and maximum:
            result.extend(self._solve(problem, sites, maximum))
        result = self._finish_options(result, data, runtime)
        group_report = dict(
            rows=len(rows), candidates=len(sites), max_states=maximum,
            coverage=self._coverage_for(data), returned_options=len(result))
        menu_report = [dict(
            states=list(option.states), **problem["option_gains"][option.states],
            action_cost_ms=option.action_cost_ms, score_ms=option.score_ms,
        ) for option in result]
        self._linear_menu_reports[key] = (group_report, menu_report)
        self._record_menu_diagnostics(key, data)
        self.cache[key] = result
        while len(self.cache) > 128:
            expired, _ = self.cache.popitem(last=False)
            self._linear_menu_reports.pop(expired, None)
            stats["cache_evictions"] += 1
        return result

    def _record_menu_diagnostics(self, key, data):
        group = data.family.family_id
        group_report, menu_report = self._linear_menu_reports[key]
        self.linear_diagnostics["groups"][group] = deepcopy(group_report)
        if group in self.state_prior_diagnostics:
            self.state_prior_diagnostics[group]["menu_options"] = deepcopy(menu_report)

    def _finish_options(self, options, data, runtime):
        return options


class FullFactorLinearHullPlanner(_LinearPlanner):
    """O(K*M) monotone hull recurrence over the inherited grid candidates.

    P(s)=mass(e<s), g(s)=future*(Q(max(s,n))-Q(n)). For a prefix ending
    at j, D[k,j]=delta[j]+min_i(D[k-1,i]+g[i]*P[i]-g[i]*P[j]), i<j.
    Terminal cost is empty_action+D[k,j]-g[j]*(mass-P[j]). The hull uses
    decreasing slopes -g[i] and nondecreasing queries P[j], including zeros.
    Exact equalities choose later sources; floating near-ties are not replayed
    against v1 and can differ from the quadratic reference by rounding.
    """

    algorithm = "linear_hull"

    def _solve(self, problem, sites, maximum):
        p, count = problem, len(sites)
        previous = list(p["increments"])
        parents = [[-1] * count]
        for used in range(1, maximum + 1):
            if used > 1:
                hull = _LowerHull()
                current, parent = [math.inf] * count, [-1] * count
                for j in range(used - 1, count):
                    i = j - 1
                    hull.add(_HullLine(-float(p["gains"][i]),
                                       previous[i] + float(p["gains"][i]) * p["cdf"][i], i))
                    self.linear_diagnostics["hull_insertions"] += 1
                    line = hull.best(p["cdf"][j])
                    self.linear_diagnostics["hull_queries"] += 1
                    self.state_dp_diagnostics["dp_transitions"] += 1
                    current[j] = line.value(p["cdf"][j]) + p["increments"][j]
                    parent[j] = line.index
                previous = current
                parents.append(parent)
            last = min(range(used - 1, count), key=lambda j: (
                previous[j] - float(p["gains"][j]) * (p["mass"] - p["cdf"][j]), -j))
            path, cursor = [], last
            for level in range(used - 1, -1, -1):
                path.append(cursor)
                cursor = parents[level][cursor]
            yield self._option(tuple(reversed(path)), p, sites)


class FullFactorLinearDPPlanner(_LinearPlanner):
    """O(K*M^2) reference with explicit intervals, no hull implementation.

    Each entry stores a predecessor, without copying paths on every edge.
    Completed paths are independently evaluated through service_components
    and the shared frozen-layout evaluator, rather than the hull's summaries.
    This intentionally trades speed for a separate check of interval algebra.
    """

    algorithm = "linear_dp"

    def _finish_options(self, options, data, runtime):
        return [evaluate_linear_layout(self, data, runtime, option.states)
                for option in options]

    def _solve(self, problem, sites, maximum):
        p, count = problem, len(sites)
        previous = list(p["increments"])
        parents = [[-1] * count]
        for used in range(1, maximum + 1):
            if used > 1:
                current, parent = [math.inf] * count, [-1] * count
                for j in range(used - 1, count):
                    for i in range(used - 2, j):
                        interval_gain = float(p["gains"][i]) * (p["cdf"][j] - p["cdf"][i])
                        score = previous[i] - interval_gain + p["increments"][j]
                        self.state_dp_diagnostics["dp_transitions"] += 1
                        if score <= current[j]:
                            current[j], parent[j] = score, i
                previous = current
                parents.append(parent)
            last = min(range(used - 1, count), key=lambda j: (
                previous[j] - float(p["gains"][j]) * (p["mass"] - p["cdf"][j]), -j))
            path, cursor = [], last
            for level in range(used - 1, -1, -1):
                path.append(cursor)
                cursor = parents[level][cursor]
            yield self._option(tuple(reversed(path)), p, sites)


def evaluate_linear_layout(solver, data, runtime, states, *, require_candidates=True):
    """Score NEW surrogate service via the shared geometry/layout evaluator.

    Accepts either linear planner. Pass a v1 planner to evaluate_grid_layout
    separately when a precise rescore is needed. This function never does one.
    """
    if not isinstance(solver, _LinearPlanner):
        raise TypeError("evaluate_linear_layout requires a linear surrogate planner")
    solver._coverage_for(data)
    return evaluate_grid_layout(solver, data, runtime, states,
                                require_candidates=require_candidates)
