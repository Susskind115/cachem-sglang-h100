"""Production global budget DP versus independent Cartesian enumeration."""

from itertools import product
import random

import pytest

from sglang.srt.mem_cache.convreplay_global_allocator import (
    allocate_options_exact,
    layout_key,
)
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption, FactorCandidate
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner


def option(units, score, source=64):
    states = () if not units else ((source,) if units < 16 else (source, source + 64))
    pages = units - 8 * len(states)
    factors = (
        (FactorCandidate(states[-1], states[-1] + pages * 16, pages, ()),)
        if pages
        else ()
    )
    return LayoutOption(states, factors, units / 8, score, 0, 0, 0, 0, 0)


def brute(rows, budget, current):
    groups = sorted(rows)
    menus = [
        sorted(rows[g], key=lambda o: (o.resource_eighths, layout_key(o), o.score_ms))
        for g in groups
    ]
    best = None
    winner = None
    for ranks in product(*(range(len(m)) for m in menus)):
        choices = [menu[rank] for menu, rank in zip(menus, ranks)]
        used = sum(o.resource_eighths for o in choices)
        if used > 8 * budget:
            continue
        key = (
            sum(o.score_ms for o in choices),
            used,
            sum(
                layout_key(o) != current.get(g, ((), ()))
                for g, o in zip(groups, choices)
            ),
            ranks,
        )
        if best is None or key < best:
            best, winner = key, dict(zip(groups, choices))
    return winner


@pytest.mark.parametrize("seed", range(40))
def test_dp_matches_exhaustive_before_and_after_single_row_update(seed):
    rng = random.Random(seed)
    rows = {
        f"g{g}": [
            option(0, rng.choice((0, 1))),
            *(
                option(
                    rng.choice((8, 9, 12, 16, 18)),
                    rng.randint(-30, 5) / 2,
                    64 * (i + 1),
                )
                for i in range(4)
            ),
        ]
        for g in range(1 + seed % 4)
    }
    current = {g: layout_key(rng.choice(menu)) for g, menu in rows.items()}
    for budget in (0, 1, 2, 3, 4):
        expected = brute(rows, budget, current)
        actual = allocate_options_exact(
            rows, global_budget_state_equivalents=budget, current_layouts=current
        )
        assert actual == expected
        reordered = {g: list(reversed(m)) for g, m in reversed(tuple(rows.items()))}
        assert (
            allocate_options_exact(
                reordered,
                global_budget_state_equivalents=budget,
                current_layouts=current,
            )
            == expected
        )
    rows["g0"].append(option(9, -50, 512))
    assert allocate_options_exact(
        rows, global_budget_state_equivalents=3, current_layouts=current
    ) == brute(rows, 3, current)


def test_eighteen_states_are_144_units_and_cover_eight_groups():
    rows = {
        str(g): [option(0, 0), option(8, -100), option(16, -140), option(24, -150)]
        for g in range(8)
    }
    chosen = allocate_options_exact(rows, global_budget_state_equivalents=18)
    assert sum(o.resource_eighths for o in chosen.values()) == 144
    assert all(len(o.states) > 0 for o in chosen.values())
    assert sum(o.score_ms for o in chosen.values()) == -1140


def test_ties_keep_existing_target_and_do_not_fill_unused_capacity():
    a, b = option(8, -1, 64), option(8, -1, 128)
    assert (
        allocate_options_exact(
            {"g": [a, b]},
            global_budget_state_equivalents=2,
            current_layouts={"g": layout_key(b)},
        )["g"]
        is b
    )
    empty = option(0, 0)
    assert (
        allocate_options_exact(
            {"g": [empty, option(8, 0)]}, global_budget_state_equivalents=18
        )["g"]
        is empty
    )


def test_online_default_is_dp_and_greedy_remains_explicit():
    assert ConvReplayOnlinePlanner(policy="unified").global_allocator == "dp"
    assert (
        ConvReplayOnlinePlanner(
            policy="unified", global_allocator="greedy"
        ).global_allocator
        == "greedy"
    )
    with pytest.raises(ValueError):
        ConvReplayOnlinePlanner(global_allocator="unknown")


@pytest.mark.parametrize(
    "rows,budget",
    [
        ({"g": []}, 1),
        ({"g": [option(8, 0)]}, 0),
        ({}, -1),
        ({"g": [option(0, float("nan"))]}, 1),
    ],
)
def test_invalid_or_infeasible_table_is_rejected(rows, budget):
    with pytest.raises(ValueError):
        allocate_options_exact(rows, global_budget_state_equivalents=budget)
