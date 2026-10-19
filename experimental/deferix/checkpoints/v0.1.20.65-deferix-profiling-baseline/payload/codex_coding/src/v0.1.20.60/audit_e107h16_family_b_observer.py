"""Trace family-prefix collapse with past-only token evidence and saved serving logs."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import FamilyPlanInput, UnifiedFamilyStats

RUN = ROOT / "codex_coding/results/v0.1.20.60/e107h15_family_b_cold_rate4"
OUT = ROOT / "codex_coding/results/v0.1.20.60/e107h16_observer_audit.json"


def lcp(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def audit(jobs, native_mode):
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    # Serving observed one unrelated startup request before the measured trace.
    planner.generation = 0
    previous = []
    records = []
    for job in jobs:
        best_prior = max((lcp(job["tokens"], p) for p in previous), default=0)
        envelope = planner.observe(job["tokens"])
        event = planner.last_event
        family = planner.families[event["family_id"]]
        plan = next((p for p in envelope.plans if p.group_id == family.family_id), None) if envelope else None
        data = FamilyPlanInput(
            family=UnifiedFamilyStats(family.family_id, family.request_count, dict(family.endpoint_suffix_counts)),
            current_prefix_limit=len(family.common_prefix),
            native_history=tuple(family.native_history),
            effective_sample_size=float(family.request_count), exploration_score=0.0,
            capture_row_available=True, natural_tail_source=family.natural_tail_source,
            speculative_tail_source=family.speculative_tail_source,
        )
        posterior, expected_native = planner._unified_planner.posterior_demand(data)
        spans = [] if plan is None else [(f.source, f.stop) for f in plan.factors]
        records.append({
            "index": job["original_index"], "role": job["role"],
            "declared_endpoint": job["endpoint"], "prompt_tokens": len(job["tokens"]),
            "past_only_max_token_lcp": best_prior,
            "observer_endpoint": family.observed_endpoint,
            "recorded_suffix": len(job["tokens"]) - family.observed_endpoint,
            "common_prefix_limit": len(family.common_prefix),
            "empirical_endpoints_kept_by_posterior": sorted({e for e, _ in family.endpoint_suffix_counts if e <= len(family.common_prefix)}),
            "empirical_endpoints_filtered": sorted({e for e, _ in family.endpoint_suffix_counts if e > len(family.common_prefix)}),
            "posterior_endpoints": [r.endpoint for r in posterior],
            "expected_native": expected_native,
            "selected_states": [] if plan is None else plan.selected_lattice_states,
            "selected_factors": spans,
            "plan_id": None if plan is None else plan.plan_id,
            "installed_256_448_still_allowed_by_plan": (256, 448) in spans,
        })
        if native_mode == "past_prefix_upper_bound":
            planner.record_native_depth(family.family_id, best_prior)
        previous.append(job["tokens"])
    return records, family, data, planner


def main():
    jobs = json.loads((RUN / "workload.json").read_text())["jobs"]
    serving = json.loads((RUN / "deferix/result.json").read_text())
    window = serving["server_log_window"]
    log = (RUN / "deferix/server/server.log").read_bytes()[window["start"]:window["end"]].decode(errors="replace")
    controls = {}
    for mode in ("none", "past_prefix_upper_bound"):
        rows, family, data, planner = audit(jobs, mode)
        consumers = [r for r in rows if r["role"] == "consumer"]
        assert all(r["past_only_max_token_lcp"] == r["declared_endpoint"] for r in consumers)
        corrected = Counter((r["past_only_max_token_lcp"], r["prompt_tokens"] - r["past_only_max_token_lcp"])
                            for r in consumers)
        data.family.endpoint_suffix_counts = dict(corrected)
        same_limit, _ = planner._unified_planner.posterior_demand(data)
        # On this single known backbone, the measured producer already provided 448 tokens.
        data.current_prefix_limit = 448
        trunk_limit, _ = planner._unified_planner.posterior_demand(data)
        controls[mode] = {
            "consumer_observer_histogram": dict(Counter(r["observer_endpoint"] for r in consumers)),
            "consumer_past_only_lcp_histogram": dict(Counter(r["past_only_max_token_lcp"] for r in consumers)),
            "rows": rows,
            "correct_histogram_original_limit_posterior_endpoints": [r.endpoint for r in same_limit],
            "correct_histogram_known_backbone_limit_posterior_endpoints": [r.endpoint for r in trunk_limit],
        }
    report = {
        "serving_result": str(RUN / "deferix/result.json"),
        "measured_consumer_logical_routes": len(serving["logical_routes"]),
        "measured_installs": re.findall(
            r"TP0\] ConvReplay planned natural install begin plan=(\S+) group=(\S+) source=(\d+) stop=(\d+)", log),
        "measured_registered_spans": re.findall(
            r"TP0\] ConvReplay tree logical span registered group=(\S+) source=(\d+) stop=(\d+)", log),
        "controls": controls,
        "limitations": [
            "Past-token LCP is content evidence, not a guarantee that all its KV remains resident.",
            "Native-history modes are sensitivity checks, not an exact reconstruction of unlogged serving full-KV matches.",
            "The hypothetical limit of 448 is valid for this verified backbone only; arbitrary families require branch-specific content identity.",
            "No production behavior or serving measurements changed during this audit.",
        ],
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "measured_installs": report["measured_installs"],
        "measured_registered_spans": report["measured_registered_spans"],
        "controls": {name: {**data, "rows": data["rows"][:6]} for name, data in controls.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
