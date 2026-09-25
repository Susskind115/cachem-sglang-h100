"""Fixed endpoint effects are reusable; weights and ownership remain current."""

from dataclasses import replace
from unittest import mock

import pytest

from sglang.srt.mem_cache import convreplay_unified_value as value
from test_convreplay_cpu_planning import fixture, assert_options_equal


@pytest.mark.parametrize(
    "change",
    ["weights", "suffix", "future", "state_inventory", "factor_ownership", "family"],
)
def test_changed_weights_or_ownership_reuse_geometry_but_refresh_costs(change):
    model, data, stock = fixture()
    stock.factors[(320, 352)] = value.FactorRuntime(320, 352, 2, {352}, 0)
    model.build_family_options(data, stock)
    before = list(model._factor_geometry_cache.values())
    if change == "weights":
        data.family.endpoint_suffix_counts[(336, 64)] = 50
    elif change == "suffix":
        data.family.endpoint_suffix_counts = {
            (e, 1024): count
            for (e, _), count in data.family.endpoint_suffix_counts.items()
        }
    elif change == "future":
        data.effective_sample_size = 200
    elif change == "state_inventory":
        stock.states = {448: 0}
        stock.pending_states = {320}
    elif change == "factor_ownership":
        factor = stock.factors.pop((320, 352))
        stock.pending_factors[(320, 352)] = factor
    else:
        data.family.family_id = "another-family"
        stock.family_id = "another-family"
    with mock.patch.object(
        model,
        "factor_prefix_candidates",
        side_effect=AssertionError("rebuilt fixed geometry"),
    ):
        actual = model.build_family_options(data, stock)
    assert list(model._factor_geometry_cache.values())[0] is before[0]
    fresh = value.UnifiedValuePlanner(
        restore_table=value.RESTORE_CURVE, config=model.config
    )
    with mock.patch.object(fresh, "_prepare_factor_geometry", return_value={}):
        expected = fresh.build_family_options(data, stock)
    assert_options_equal(actual, expected)


@pytest.mark.parametrize(
    "change", ["endpoint", "native", "limit", "partial_factor", "curve", "span_cap"]
)
def test_changed_structure_rebuilds_geometry(change):
    model, data, stock = fixture()
    model.build_family_options(data, stock)
    if change == "endpoint":
        data.family.endpoint_suffix_counts[(352, 64)] = 10
    elif change == "native":
        data.native_history = (320,)
    elif change == "limit":
        data.current_prefix_limit = 448
    elif change == "partial_factor":
        stock.factors[(320, 350)] = value.FactorRuntime(320, 350, 2, {350}, 0)
    elif change == "span_cap":
        model.config = replace(model.config, max_factor_tokens=128)
    curve = (
        tuple((x, y * 1.1) for x, y in value.RESTORE_CURVE)
        if change == "curve"
        else value.RESTORE_CURVE
    )
    with mock.patch.object(value, "RESTORE_CURVE", curve):
        with mock.patch.object(
            model, "factor_prefix_candidates", wraps=model.factor_prefix_candidates
        ) as build:
            actual = model.build_family_options(data, stock)
        assert build.call_count > 0
        fresh = value.UnifiedValuePlanner(
            restore_table=value.RESTORE_CURVE, config=model.config
        )
        with mock.patch.object(fresh, "_prepare_factor_geometry", return_value={}):
            expected = fresh.build_family_options(data, stock)
    assert_options_equal(actual, expected)


def test_dense_table_size_limit_keeps_scalar_fallback():
    model, data, stock = fixture()
    rows = tuple(value.DemandRow(i, 64, 1 / 3000) for i in range(1, 3001))
    skeletons = {1: [(i,) for i in range(64, 4097, 64)]}
    data.current_prefix_limit = 4096
    assert model._prepare_factor_geometry(rows, skeletons, data, stock, 0, 10) == {}
    assert not model._factor_geometry_cache


def test_geometry_lru_is_bounded_and_does_not_return_mutable_candidates():
    model, data, stock = fixture()
    for native in range(9):
        data.native_history = (native,)
        options = model.build_family_options(data, stock)
    assert len(model._factor_geometry_cache) == 8
    factor = next(o for o in options if o.factors).factors[0]
    factor.stop = 99999
    data.effective_sample_size += 1
    assert all(
        f.stop < 99999
        for o in model.build_family_options(data, stock)
        for f in o.factors
    )
