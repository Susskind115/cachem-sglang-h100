"""Reuse producer-independent searches without hiding changed demand or stock."""

import copy
from dataclasses import asdict, replace
from unittest import mock

import pytest

from sglang.srt.mem_cache import convreplay_unified_value as value


def fixture():
    model = value.UnifiedValuePlanner(
        restore_table=value.RESTORE_CURVE,
        config=value.UnifiedPlannerConfig(max_factor_tokens=256),
    )
    data = value.FamilyPlanInput(
        value.UnifiedFamilyStats("g", 32, {(336, 64): 4, (400, 64): 4, (448, 64): 4}),
        512,
        (0,),
        32,
        0.1,
        True,
    )
    stock = value.UnifiedRuntimeFamily("g", states={320: 0})
    return model, data, stock


def assert_options_equal(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a.states == b.states and a.factors == b.factors
        for key in asdict(a):
            if isinstance(getattr(a, key), float):
                assert getattr(a, key) == pytest.approx(
                    getattr(b, key), rel=1e-12, abs=1e-9
                )


def test_producer_change_reuses_search_and_preserves_each_budget_winner():
    model, data, stock = fixture()
    model.build_family_options(data, stock)
    other = replace(data, capture_row_available=False)
    expected = value.UnifiedValuePlanner(
        restore_table=value.RESTORE_CURVE, config=model.config
    ).build_family_options(other, stock)
    with mock.patch.object(
        model,
        "_state_skeletons",
        side_effect=AssertionError("repeated numerical search"),
    ):
        actual = model.build_family_options(other, stock)
    assert_options_equal(actual, expected)


@pytest.mark.parametrize(
    "change",
    [
        "counts",
        "future",
        "prefix",
        "native",
        "pending",
        "ready",
        "generation",
        "config",
        "curve",
    ],
)
def test_changed_inputs_invalidate_prepared_options(change):
    model, data, stock = fixture()
    model.build_family_options(data, stock)
    if change == "counts":
        data.family.endpoint_suffix_counts[(336, 64)] = 100
    elif change == "future":
        data.effective_sample_size += 1
    elif change == "prefix":
        data.current_prefix_limit = 448
    elif change == "native":
        data.native_history = (384,)
    elif change == "pending":
        stock.pending_states.add(384)
    elif change == "ready":
        stock.states[384] = 0
    elif change == "generation":
        stock.state_ids[320] = ("pool", 2)
    elif change == "config":
        model.config = replace(model.config, factor_install_cost_ms_per_page=0.3)
    curve = (
        tuple((x, y * 1.1) for x, y in value.BATCH_CURVE)
        if change == "curve"
        else value.BATCH_CURVE
    )
    with mock.patch.object(value, "BATCH_CURVE", curve):
        with mock.patch.object(
            model, "_state_skeletons", wraps=model._state_skeletons
        ) as search:
            actual = model.build_family_options(data, stock)
        assert search.call_count == 1
        expected = value.UnifiedValuePlanner(
            restore_table=value.RESTORE_CURVE, config=model.config
        ).build_family_options(data, stock)
    assert_options_equal(actual, expected)


def test_returned_option_mutation_does_not_modify_cached_plan():
    model, data, stock = fixture()
    options = model.build_family_options(data, stock)
    expected = copy.deepcopy(options)
    options[0].score_ms = 1e9
    next(o for o in options if o.factors).factors[0].stop = 99999
    options.clear()
    assert_options_equal(model.build_family_options(data, stock), expected)


@pytest.mark.parametrize("suffix", [64, 900, 1024, 2000])
def test_scalar_dp_matches_general_pareto_at_curve_boundaries(suffix):
    model, data, stock = fixture()
    data.family.endpoint_suffix_counts = {
        (336, suffix): 1,
        (400, suffix): 1,
        (448, suffix): 1,
    }
    rows, native = model.posterior_demand(data)
    states = (256, 320, 384)
    future = model.config.base_future_consumers + data.effective_sample_size
    base, action, general = model._factor_frontier(
        rows, states, data, stock, native, future, scalar=False
    )
    new_base, new_action, fast = model._factor_frontier(
        rows, states, data, stock, native, future, scalar=True
    )
    assert (base, action) == (new_base, new_action)

    def best(entries):
        ordered = sorted(entries, key=lambda e: (e[0], e[1]))
        return min(
            ordered,
            key=lambda e: (
                future * value.batch_ms(base + e[0]) + future * e[3] + action + e[4]
            ),
        )

    for pages in general:
        expected, actual = best(general[pages]), best(fast[pages])
        assert actual[2] == expected[2]
        assert actual[0] == pytest.approx(expected[0])
    if base > value.BATCH_CURVE[1][0]:
        assert fast == general


def test_segment_cache_is_independent_of_remaining_budget():
    model, data, stock = fixture()
    with mock.patch.object(
        model, "factor_prefix_candidates", wraps=model.factor_prefix_candidates
    ) as segments:
        model.build_family_options(data, stock)
    # Eight sites define 28 adjacent pairs and eight final segments.
    assert segments.call_count == 36


def test_lru_bound_does_not_limit_observed_families():
    model, data, stock = fixture()
    data.current_prefix_limit = 64
    data.family.endpoint_suffix_counts = {(64, 32): 1}
    for index in range(65):
        data.family.family_id = str(index)
        assert model.build_family_options(data, stock)
    assert len(model._family_option_cache) == 64
    assert "0" not in model._family_option_cache and "64" in model._family_option_cache
    data.family.family_id = "0"
    assert model.build_family_options(data, stock)
