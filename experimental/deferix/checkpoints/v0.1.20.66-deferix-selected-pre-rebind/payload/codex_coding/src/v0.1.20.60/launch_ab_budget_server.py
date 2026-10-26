"""Install measured A/B layouts through real producers in the existing probe."""

from collections import Counter
import json
import os
from pathlib import Path
import sys

import launch_dense_cost_server as hooks
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner, _OnlineFamily
from sglang.srt.mem_cache.convreplay_runtime_plan import ConvReplayPlanEnvelope, PLAN_SCHEMA_VERSION
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption, FactorCandidate

ROOT = hooks.ROOT
REPORT = json.loads(Path(os.environ["AB_PLANNING_FILE"]).read_text())
FIXTURE = json.loads((ROOT / "codex_coding/results/v0.1.20.60/dense_fork_global16/workload.json").read_text())


def planned_observe(planner, tokens, *, evidence=None, native_depth=None, runtimes=None):
    group = next((f"dense-{i}" for i, f in enumerate(hooks.TRUNKS)
                  if tokens[:256] == f["trunk_tokens"][:256]), None)
    if group is None:
        raise ValueError("Unexpected producer prefix")
    if not getattr(planner, "_dense_initialized", False):
        planner.families = {}
        for i, record in enumerate(hooks.TRUNKS):
            trunk = record["trunk_tokens"]
            g = f"dense-{i}"
            counts = dict(Counter((r["endpoint"], r["suffix_tokens"]) for r in FIXTURE["jobs"] if r["family"] == i))
            planner.families[g] = _OnlineFamily(g, planner._join_key(trunk), list(trunk),
                planning_prefix=list(trunk), observed_endpoint=1024, request_count=100,
                endpoint_suffix_counts=counts)
        planner._dense_initialized = True
    planner.last_event = dict(family_id=group, source=896, observed_endpoint=1024,
                             producer_group=group, producer_source=896)
    if getattr(planner, "_dense_published", False):
        return None
    lane = planner._dense_lane
    budget = int(lane.replace("state", "").replace("ab", ""))
    allocations = REPORT["budgets"][str(budget)]["A" if lane.startswith("state") else "selected"]
    plans, used = [], 0
    for g, family in planner.families.items():
        row = allocations[g]
        if lane == "state16":
            row = {**row, "states": [896, 960], "factors": []}
        factors = tuple(FactorCandidate(f["source"], f["stop"], f["pages"], tuple(f["logical_stops"])) for f in row["factors"])
        states = tuple(row["states"])
        units = len(states)*8 + sum(f.pages for f in factors)
        used += units
        option = LayoutOption(states, factors, units/8, row["score_ms"], row["baseline_active_tokens"],
                              row["layout_active_tokens"], row["restore_ms"], row["action_cost_ms"], 0.0)
        plan = planner._build_unified_plan(family, option)
        if plan is not None:
            plans.append(plan)
    assert used <= budget*8
    planner.generation += 1
    planner._dense_published = True
    envelope = ConvReplayPlanEnvelope(PLAN_SCHEMA_VERSION, planner.generation, tuple(plans))
    envelope.validate()
    hooks.LOG.info("AB_FIXED_PLAN lane=%s units=%d budget=%d", lane, used, budget*8)
    return envelope


ConvReplayOnlinePlanner.observe = planned_observe


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
