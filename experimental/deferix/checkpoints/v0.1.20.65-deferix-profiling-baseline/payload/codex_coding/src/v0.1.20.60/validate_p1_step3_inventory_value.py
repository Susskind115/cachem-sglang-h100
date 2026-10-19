"""CPU checks for real inventory accounting and State-only cost consistency."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))

from test_convreplay_inventory_value import inventory_fixture, solver
from test_convreplay_online_planner import _state_only_frontier_request
from sglang.srt.mem_cache.convreplay_unified_value import (
    DemandRow,
    FactorCandidate,
    route_runtime,
    runtime_units,
)

OUT = ROOT / "codex_coding/results/v0.1.20.60/p1_step3_inventory_value/validation.json"


def main():
    manager, _, _, _ = inventory_fixture(include_pending=False)
    stock = manager.planner_inventory()["g"]
    core = solver()
    old = FactorCandidate(256, 320, 4, (320,))
    new = FactorCandidate(384, 448, 4, (448,))
    costs = {
        "retain_old": core._action_cost(
            stock, (256,), (old,), capture_row_available=True
        ),
        "replace_with_new": core._action_cost(
            stock, (384,), (new,), capture_row_available=True
        ),
        "retain_old_and_install_new": core._action_cost(
            stock, (256, 384), (old, new), capture_row_available=True
        ),
    }
    assert costs["retain_old"] == 0
    assert math.isclose(costs["replace_with_new"], 2.7)
    assert math.isclose(costs["retain_old_and_install_new"], 2.6)
    assert runtime_units(stock) == 1.5
    pending_manager, _, _, _ = inventory_fixture()
    pending = pending_manager.planner_inventory()["g"]
    assert runtime_units(pending) == 3
    assert (
        core._action_cost(pending, (256, 384), (old, new), capture_row_available=True)
        == 0
    )
    route = route_runtime(
        pending,
        position=0,
        token_count=512,
        prefix_legal_limit=448,
        baseline_cached_tokens=0,
    )
    assert route["endpoint"] == 320
    rows = (DemandRow(448, 64, 1),)
    prefilter = core.state_active(rows, (448,), expected_native=320)
    final = core._portfolio_active(
        rows, (448,), (), expected_native=320, illegal_endpoint_penalty_tokens=0
    )
    assert prefilter == final == 64
    frontier_manager, req = _state_only_frontier_request()
    group = frontier_manager._online_planner.last_event["producer_group"]
    boundary = next(
        i["boundary"]
        for i in req.sampling_params.custom_params["convreplay_multi_state_captures"]
        if i["group"] == group
    )
    assert boundary == 320
    report = {
        "stage": "v0.1.20.60",
        "step": "P1 step 3 inventory and State valuation",
        "estimated_action_cost_ms": costs,
        "resident_state_equivalents_with_shared_factor_view": runtime_units(stock),
        "resident_and_pending_state_equivalents": runtime_units(pending),
        "pending_objects_charged_again_ms": 0,
        "route_with_pending_target448": route,
        "state448_prefilter_active_tokens": prefilter,
        "state448_final_active_tokens": final,
        "state_only_frontier_boundary": boundary,
        "limits": [
            "CPU metadata and model-cost validation only; these milliseconds are cost-model constants, not measured latency.",
            "The inventory covers DefeRix-owned runtime registrations, including their pending allocations; ordinary UnifiedTree Mamba slots are not enumerated by this adapter.",
            "The snapshot scans registered CPU metadata once per replan, not GPU payloads or the prefix tree. Per-group incremental indexing remains a possible performance follow-up.",
            "Legacy native-depth proxy, limited State candidate search, future-consumer heuristic and physical retirement execution are not redesigned here.",
            "Prefix-view reuse does not imply that unused parent pages have already been released. Actual occupied pages remain in the inventory footprint.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
