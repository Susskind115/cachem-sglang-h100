"""Record small optimality witnesses and CPU State-skeleton search costs."""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))

from test_convreplay_state_skeleton import core, make_input
from sglang.srt.mem_cache.convreplay_unified_value import (
    UnifiedRuntimeFamily,
    UnifiedPlannerConfig,
    UnifiedValuePlanner,
    RESTORE_CURVE,
)

OUT = ROOT / "codex_coding/results/v0.1.20.60/p1_step4_state_skeleton/validation.json"


def main():
    planner = core(
        max_state_count=2,
        max_state_search_candidates=2,
        state_capture_cost_ms=0,
        retire_cost_ms=0,
        illegal_endpoint_penalty_tokens=0,
    )
    data = make_input({(320, 64): 1, (448, 64): 1})
    options = planner.build_family_options(data, UnifiedRuntimeFamily("g"))
    assert [(o.states, o.layout_active_tokens) for o in options] == [
        ((320,), 128),
        ((320, 448), 64),
    ]
    retained = core(
        max_state_count=1, max_state_search_candidates=2, state_capture_cost_ms=10
    )
    resident_options = retained.build_family_options(
        make_input({(448, 64): 1}), UnifiedRuntimeFamily("g", states={256: 0})
    )
    assert min(resident_options, key=lambda o: o.score_ms).states == (256,)
    timings = []
    for length in (2048, 16384, 65536):
        for warm in (False, True):
            model = core()
            demand = make_input(
                {(length - 400, 64): 1, (length - 200, 64): 1, (length - 50, 64): 1},
                limit=length,
                native=(length - 512,) if warm else (),
            )
            runtime = UnifiedRuntimeFamily("g", states={64: 0, length // 2: 0})
            started = time.perf_counter()
            layouts = model.build_family_options(demand, runtime)
            elapsed = (time.perf_counter() - started) * 1000
            assert all(len(o.states) <= 4 for o in layouts)
            timings.append(
                {
                    "prefix_limit": length,
                    "cached_baseline": warm,
                    "search_ms_single_call": elapsed,
                    **model.last_state_search,
                }
            )
    factor = UnifiedValuePlanner(
        restore_table=RESTORE_CURVE,
        config=UnifiedPlannerConfig(enable_factors=True, prior_strength=0),
    )
    factor.build_family_options(
        make_input({(336, 64): 1, (448, 64): 1}),
        UnifiedRuntimeFamily("g", states={256: 0}),
    )
    small_factor_search = dict(factor.last_state_search)
    factor.build_family_options(
        make_input({(3700, 64): 1, (4000, 64): 1}, limit=4096),
        UnifiedRuntimeFamily("g", states={256: 0}),
    )
    report = {
        "stage": "v0.1.20.60",
        "step": "P1 step 4 State skeleton search",
        "two_depth_example": [asdict(o) for o in options],
        "resident_retention_example": [asdict(o) for o in resident_options],
        "cpu_search_timings": timings,
        "factor_small_search": small_factor_search,
        "factor_large_search": factor.last_state_search,
        "exhaustive_test_matrix": {
            "random_distributions": 40,
            "budgets_per_distribution": 3,
            "additional_nonlinear_curve_case_budgets": 3,
        },
        "limits": [
            "State-only optimality is within the current cost function, legal 64-token lattice and configured memory/checkpoint budgets.",
            "The default per-family budget remains four State-equivalents and the global default remains 96; the mode-specific one/two-State cap is removed.",
            "Factor mode enumerates all State skeletons only in small spaces. Its large-space frontier and existing Factor-span generator do not establish joint global optimality.",
            "CPU times are single-call diagnostics with synthetic demand, not serving TTFT measurements.",
            "Installation, retirement, capture capacity and the existing native-depth proxy are unchanged in this step.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
