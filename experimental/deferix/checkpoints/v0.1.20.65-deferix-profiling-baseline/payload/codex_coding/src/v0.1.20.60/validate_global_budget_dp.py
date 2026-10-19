"""Exhaustive validation and one consistent Family8B candidate-table audit."""

import copy
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import random
import statistics
import time
from unittest import mock

from global_budget_dp import BudgetOption, allocate_exact

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.60/p8_global_budget_dp"


def brute_force(rows, budget, current=None):
    groups = sorted(rows)
    menus = [
        sorted(rows[g], key=lambda o: (o.units, o.layout, o.score)) for g in groups
    ]
    best = None
    selected = None
    for ranks in product(*(range(len(menu)) for menu in menus)):
        choices = [menu[rank] for menu, rank in zip(menus, ranks)]
        used = sum(o.units for o in choices)
        if used > budget:
            continue
        score = sum(o.score for o in choices)
        changed = sum(
            current is not None and o.layout != current.get(g, ((), ()))
            for g, o in zip(groups, choices)
        )
        key = score, used, changed, ranks
        if best is None or key < best:
            best = key
            selected = dict(zip(groups, choices))
    if best is None:
        raise ValueError("infeasible")
    return selected, best


def check(rows, budget, current=None):
    before = copy.deepcopy(rows)
    expected, objective = brute_force(rows, budget, current)
    actual, stats = allocate_exact(rows, budget, current=current)
    assert actual == expected, (budget, objective, stats, actual, expected)
    assert stats["used_units"] <= budget
    assert rows == before
    # Input dictionary and menu order do not affect deterministic decisions.
    reversed_rows = {
        g: list(reversed(options)) for g, options in reversed(tuple(rows.items()))
    }
    assert allocate_exact(reversed_rows, budget, current=current)[0] == actual
    return stats


def small_tests():
    rng = random.Random(601844)
    checks = 0
    for case in range(160):
        rows = {}
        current = {}
        for group in range(1 + case % 4):
            name = f"g{group}"
            options = [BudgetOption(0, rng.choice((0, 0.5, 1.0)))]
            for i in range(1, 5):
                states = (64,) if i % 2 else (64, 128)
                pages = rng.randrange(0, 5)
                factors = (
                    ((states[-1], states[-1] + 16 * pages, pages),) if pages else ()
                )
                options.append(
                    BudgetOption(
                        8 * len(states) + pages,
                        rng.randrange(-20, 5) / 2,
                        states,
                        factors,
                    )
                )
            rows[name] = options
            current[name] = rng.choice(options).layout
        for budget in (0, 8, 12, 18, 32):
            check(rows, budget, current)
            checks += 1
        changed = copy.deepcopy(rows)
        changed["g0"] = changed["g0"] + [BudgetOption(9, -30, (192,), ((192, 208, 1),))]
        check(changed, 18, current)
        assert rows["g0"] != changed["g0"]
        checks += 1
    assert allocate_exact({}, 0)[0] == {}
    empty = BudgetOption(0, 0)
    rows = {"g": [empty, BudgetOption(8, 0, (64,)), BudgetOption(16, 2, (64, 128))]}
    assert allocate_exact(rows, 32)[0]["g"] == empty
    a, b = BudgetOption(8, -1, (64,)), BudgetOption(8, -1, (128,))
    assert allocate_exact({"g": [a, b]}, 8, current={"g": b.layout})[0]["g"] == b
    assert allocate_exact({"g": [a, b]}, 8)[0]["g"] == a
    for bad_rows, budget in (
        ({"g": [a]}, 0),
        ({"g": []}, 8),
        ({"g": [BudgetOption(-1, 0)]}, 8),
        ({"g": [BudgetOption(0, float("nan"))]}, 8),
        ({}, -1),
    ):
        try:
            allocate_exact(bad_rows, budget)
        except ValueError:
            pass
        else:
            raise AssertionError((bad_rows, budget))
    return {
        "exhaustive_comparisons": checks,
        "random_tables": 160,
        "single_row_updates": 160,
        "shuffle_invariance_checked": True,
        "invalid_and_tie_cases_passed": True,
    }


def family_audit():
    import benchmark_planner_cpu as bench
    from sglang.srt.mem_cache import convreplay_online_planner as online
    from sglang.srt.mem_cache.convreplay_unified_value import allocate_options_globally

    planner, stock, jobs = bench.history(online.ConvReplayOnlinePlanner)
    captured = []
    greedy_result = []

    def tap(rows, *, global_budget_state_equivalents):
        captured.append(copy.deepcopy(rows))
        allocation = allocate_options_globally(
            rows, global_budget_state_equivalents=global_budget_state_equivalents
        )
        greedy_result.append(copy.deepcopy(allocation))
        return allocation

    group = next(iter(jobs))
    tokens, evidence = jobs[group]
    with mock.patch.object(online, "allocate_options_globally", side_effect=tap):
        envelope = planner.observe(
            tokens, evidence=evidence, native_depth=0, runtimes=stock
        )
    assert len(captured) == 1
    source = captured[0]

    def convert(option):
        return BudgetOption(
            option.resource_eighths,
            float(option.score_ms),
            tuple(option.states),
            tuple((f.source, f.stop, f.pages) for f in option.factors),
        )

    rows = {g: [convert(o) for o in options] for g, options in source.items()}
    current = {
        g: (
            tuple(sorted(r.states)),
            tuple(sorted((f.source, f.stop, f.pages) for f in r.factors.values())),
        )
        for g, r in stock.items()
    }
    dp, stats = allocate_exact(rows, 144, current=current)
    greedy = {g: convert(o) for g, o in greedy_result[0].items()}
    assert sum(o.score for o in dp.values()) <= sum(o.score for o in greedy.values())
    timings = {"greedy": [], "dp": []}
    for repeat in range(21):
        order = ("greedy", "dp") if repeat % 2 == 0 else ("dp", "greedy")
        for name in order:
            started = time.perf_counter()
            if name == "greedy":
                allocate_options_globally(source, global_budget_state_equivalents=18)
            else:
                allocate_exact(rows, 144, current=current)
            timings[name].append((time.perf_counter() - started) * 1000)

    def summary(allocation):
        return {
            "units": sum(o.units for o in allocation.values()) / 8,
            "score_ms": sum(o.score for o in allocation.values()),
            "covered_groups": sum(bool(o.states) for o in allocation.values()),
            "factor_groups": sum(bool(o.factors) for o in allocation.values()),
            "allocation": {g: asdict(o) for g, o in allocation.items()},
        }

    # Equal resource/score columns may include State/Factor alternatives; input
    # comes from one invocation and is kept identical between allocators.
    assert len(rows) == 8
    return {
        "scope": "One current planner invocation reconstructed from 1040 recorded Family8B observations and final State inventory. Not a new serving run.",
        "generation": envelope.generation,
        "family_arrivals": {g: f.request_count for g, f in planner.families.items()},
        "budget_state_equivalents": 18,
        "columns": "exact physical occupancy in 1/8 State units",
        "menus": {g: [asdict(o) for o in options] for g, options in rows.items()},
        "current_inventory": current,
        "greedy": summary(greedy),
        "dp": summary(dp),
        "dp_work": stats,
        "cpu_timing": {
            name: {"median_ms": statistics.median(values), "samples_ms": values}
            for name, values in timings.items()
        },
        "empty_option_costs": {
            g: [o.score for o in options if o.units == 0] for g, options in rows.items()
        },
    }


def main():
    validation = small_tests()
    print(json.dumps(validation), flush=True)
    audit = family_audit()
    report = {
        "stage": "v0.1.20.60",
        "validation": validation,
        "family8b": audit,
        "limitations": [
            "Shadow prototype only. Production allocator, valuation model, lifecycle and serving defaults remain unchanged.",
            "Optimality is within supplied per-group menus under additive resource and cost assumptions; not a global placement oracle.",
            "The menus preserve the existing empty-option score of zero; they do not fix its omitted retirement cost.",
            "Shared frontier interactions and cross-group shared payloads are outside this disjoint-family test.",
            "CPU timing covers allocation only, excluding per-family candidate construction, runtime transitions and inference.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "validation": validation,
                "greedy": audit["greedy"],
                "dp": audit["dp"],
                "timing": {k: v["median_ms"] for k, v in audit["cpu_timing"].items()},
                "dp_work": audit["dp_work"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
