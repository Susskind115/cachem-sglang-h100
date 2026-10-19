"""Fixed six-point affine calibration and the original State-only linear DP."""

from dataclasses import dataclass
import hashlib
import json
import math


OBJECTIVE = "action_cost - future*a*(baseline_active-layout_active) - exploration_bonus"


@dataclass(frozen=True)
class LinearCostModel:
    a_ms_per_token: float
    b_ms: float
    points: tuple
    points_sha256: str
    residuals_ms: tuple
    residual_sum_squares_ms2: float
    rmse_ms: float

    def receipt(self):
        return dict(
            method="equal_weight_affine_ols_all_six_batch_curve_points",
            a_ms_per_token=self.a_ms_per_token,
            b_ms=self.b_ms,
            points=[list(point) for point in self.points],
            points_sha256=self.points_sha256,
            points_hash_encoding="sha256(json.dumps(points,separators=(',',':'),allow_nan=False))",
            residual_definition="observed_ms - (a_ms_per_token*tokens + b_ms)",
            residuals_ms=list(self.residuals_ms),
            residual_sum_squares_ms2=self.residual_sum_squares_ms2,
            rmse_ms=self.rmse_ms,
        )


def fit_linear_cost_model(points):
    """Fit every original calibration point equally, before online observations."""
    points = tuple(tuple(point) for point in points)
    if len(points) != 6 or any(
        len(point) != 2 or not all(math.isfinite(value) for value in point)
        for point in points
    ):
        raise ValueError("linear SPC calibration requires all six finite BATCH_CURVE points")
    mean_x = math.fsum(x for x, _ in points) / len(points)
    mean_y = math.fsum(y for _, y in points) / len(points)
    variance = math.fsum((x - mean_x) ** 2 for x, _ in points)
    if variance <= 0:
        raise ValueError("linear SPC calibration requires distinct token counts")
    a = math.fsum((x - mean_x) * (y - mean_y) for x, y in points) / variance
    if not math.isfinite(a) or a <= 0:
        raise ValueError("linear SPC calibration requires a positive slope")
    b = mean_y - a * mean_x
    residuals = tuple(y - (a * x + b) for x, y in points)
    residual_sum_squares = math.fsum(value * value for value in residuals)
    encoded = json.dumps(points, separators=(",", ":"), allow_nan=False).encode("ascii")
    return LinearCostModel(
        a, b, points, hashlib.sha256(encoded).hexdigest(), residuals,
        residual_sum_squares, math.sqrt(residual_sum_squares / len(points)),
    )


def build_linear_family_options(core, input_data, runtime, model):
    """Reuse the native frontier and evaluator helpers, changing only token cost."""
    from sglang.srt.mem_cache.convreplay_unified_value import (
        LayoutOption, STATE_LATTICE_STRIDE, state_skeleton_frontier,
    )

    if core.config.enable_factors:
        raise ValueError("linear SPC requires State-only candidates")
    rows, expected_native = core.posterior_demand(input_data)
    if not rows:
        return []
    baseline_active = core.baseline_active(rows, expected_native=expected_native)
    future = core.config.base_future_consumers + input_data.effective_sample_size
    if future < 0:
        raise ValueError("expected consumers cannot be negative")
    sources = tuple(range(STATE_LATTICE_STRIDE, input_data.current_prefix_limit + 1,
                          STATE_LATTICE_STRIDE))
    budget = min(core._state_budget(), len(sources))
    states_list = state_skeleton_frontier(
        rows, sources, max_states=budget, expected_native=expected_native,
        illegal_endpoint_penalty_tokens=core.config.illegal_endpoint_penalty_tokens,
        ready_states=set(runtime.states), pending_states=runtime.pending_states,
        linear_token_cost=future * model.a_ms_per_token,
        new_state_cost=core.config.state_capture_cost_ms
        + (0 if input_data.capture_row_available else 0.05),
        retained_state_credit=core.config.retire_cost_ms,
    )
    core.last_state_search = dict(
        algorithm="state_dp_linear", objective=OBJECTIVE,
        legal_sources=len(sources), state_budget=budget, skeletons=len(states_list),
        state_only_exact_for_current_cost=True, factor_joint_optimality_claimed=False,
    )
    bonus = min(core.config.exploration_bonus_ms,
                core.config.exploration_bonus_ms * input_data.exploration_score)
    options_by_resource = {}
    # Match the original build's descending skeleton order and first-winner tie.
    for states in sorted(states_list, key=lambda item: (len(item), tuple(-s for s in item))):
        states = tuple(sorted(states))
        active = core._portfolio_active(
            rows, states, (), expected_native=expected_native,
            illegal_endpoint_penalty_tokens=core.config.illegal_endpoint_penalty_tokens,
        )
        action = core._action_cost(
            runtime, states, (), capture_row_available=input_data.capture_row_available,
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
