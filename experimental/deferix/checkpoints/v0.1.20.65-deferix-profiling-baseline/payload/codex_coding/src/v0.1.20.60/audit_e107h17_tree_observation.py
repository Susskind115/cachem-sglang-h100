"""Compare legacy observations with real, past-only UnifiedTree matches on CPU."""

import json
import sys
from array import array
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))

import test_unified_radix_cache_unittest as fixtures
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.radix_cache import RadixKey

WORKLOAD = (
    ROOT / "codex_coding/results/v0.1.20.60/e107h15_family_b_cold_rate4/workload.json"
)
OUT = ROOT / "codex_coding/results/v0.1.20.60/e107h17_tree_observation/replay.json"


def main():
    jobs = json.loads(WORKLOAD.read_text())["jobs"]
    with mock.patch.object(fixtures, "get_device", return_value="cpu"):
        cache, allocator, _ = fixtures.build_fixture(
            fixtures.CacheConfig(
                kv_size=16384,
                num_layers=1,
                full_attention_layer_ids=(0,),
                head_num=1,
                head_dim=8,
                max_context_len=1024,
            )
        )
    legacy = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    planner = ConvReplayOnlinePlanner(policy="unified", min_join_tokens=256)
    rows = []
    for job in jobs:
        tokens = job["tokens"]
        result = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", tokens), limit=len(tokens) - 1),
            )
        )
        evidence = result.prefix_match_evidence
        legacy.observe(tokens)
        envelope = planner.observe(tokens, evidence=evidence)
        family = planner.families[planner.last_event["family_id"]]
        plan = (
            next((p for p in envelope.plans if p.group_id == family.family_id), None)
            if envelope
            else None
        )
        rows.append(
            {
                "index": job["original_index"],
                "role": job["role"],
                "declared_endpoint": job["endpoint"],
                "legacy_observed_endpoint": legacy.last_event["observed_endpoint"],
                "tree_matched_tokens": evidence.matched_tokens,
                "stop_reason": evidence.stop_reason,
                "exact": evidence.exact,
                "family": family.family_id,
                "planning_limit": len(family.planning_prefix),
                "selected_states": list(plan.selected_lattice_states) if plan else [],
                "selected_factors": [(f.source, f.stop) for f in plan.factors]
                if plan
                else [],
            }
        )
        # Full prompt retention is an explicit metadata control, not serving residency.
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens))
            )
        )
    consumers = [r for r in rows if r["role"] == "consumer"]
    assert all(r["tree_matched_tokens"] == r["declared_endpoint"] for r in consumers)
    assert len(planner.families) == 1
    exact = Counter(r["tree_matched_tokens"] for r in consumers if r["exact"])
    assert exact == Counter({e: 15 if e == 448 else 16 for e in range(336, 449, 16)})
    assert family.endpoint_suffix_counts == {(e, 64): n for e, n in exact.items()}
    assert len(family.planning_prefix) >= 448
    report = {
        "workload": str(WORKLOAD),
        "requests": len(jobs),
        "legacy_consumer_histogram": dict(
            Counter(r["legacy_observed_endpoint"] for r in consumers)
        ),
        "tree_exact_consumer_histogram": dict(exact),
        "censored_consumers": [r for r in consumers if not r["exact"]],
        "planning_limit": len(family.planning_prefix),
        "rows": rows,
        "limitations": [
            "CPU metadata replay retains every completed prompt; serving can retain less KV.",
            "No latency or GPU correctness claim. No native-history proxy is used.",
            "The first endpoint-448 consumer exhausts the cached trunk: a lower bound, not an exact fork.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
