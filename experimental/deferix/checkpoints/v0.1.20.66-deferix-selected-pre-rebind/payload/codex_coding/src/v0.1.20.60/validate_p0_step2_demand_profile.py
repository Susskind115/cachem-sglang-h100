"""Replay the fixed Family B trace through one real CPU tree and both planners."""

import json
import math
import sys
from array import array
from dataclasses import asdict
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))

import test_unified_radix_cache_unittest as fixtures
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.radix_cache import RadixKey

SOURCE = (
    ROOT / "codex_coding/results/v0.1.20.60/e107h15_family_b_cold_rate4/workload.json"
)
OUTPUT = ROOT / "codex_coding/results/v0.1.20.60/p0_step2_demand_profile/replay.json"


def attach_input_capture(planner):
    captured = {}
    build = planner._unified_planner.build_family_options

    def record(data, runtime):
        captured[data.family.family_id] = data
        return build(data, runtime)

    planner._unified_planner.build_family_options = record
    return captured


def main():
    jobs = json.loads(SOURCE.read_text())["jobs"]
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
    planners = {
        name: ConvReplayOnlinePlanner(
            policy="unified",
            enable_factors=enabled,
            min_join_tokens=256,
        )
        for name, enabled in (("state_only", False), ("state_factor", True))
    }
    captured = {
        name: attach_input_capture(planner) for name, planner in planners.items()
    }
    rows = []
    reference = {}
    for job in jobs:
        tokens = job["tokens"]
        evidence = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", tokens), limit=len(tokens) - 1),
            )
        ).prefix_match_evidence
        reference = {key: value * 0.99 for key, value in reference.items()}
        if evidence.has_overlap:
            key = evidence.matched_tokens, len(tokens) - evidence.matched_tokens
            reference[key] = reference.get(key, 0) + 1
        outcomes = {}
        for name, planner in planners.items():
            planner.observe(tokens, evidence=evidence)
            group = planner.last_event["family_id"]
            family = planner.families[group]
            snapshot = family.demand_profile.snapshot()
            assert set(dict(snapshot.joint_counts)) == set(reference)
            assert all(
                math.isclose(value, reference[key], rel_tol=1e-12)
                for key, value in snapshot.joint_counts
            )
            demand, _ = planner._unified_planner.posterior_demand(captured[name][group])
            assert math.isclose(math.fsum(r.weight for r in demand), 1, abs_tol=1e-12)
            outcomes[name] = [asdict(r) for r in demand]
        assert outcomes["state_only"] == outcomes["state_factor"]
        rows.append(
            {
                "index": job["original_index"],
                "overlap": evidence.matched_tokens,
                "stop_reason": evidence.stop_reason,
                "probability_rows": outcomes["state_only"],
            }
        )
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)), value=allocator.alloc(len(tokens))
            )
        )
    snapshots = {}
    for name, planner in planners.items():
        assert len(planner.families) == 1
        family = next(iter(planner.families.values()))
        assert family.endpoint_suffix_counts == {
            (320, 128): 1,
            **{(e, 64): 16 for e in range(336, 449, 16)},
        }
        snap = family.demand_profile.snapshot()
        assert (snap.arrivals, snap.hits, snap.misses, snap.unavailable) == (
            130,
            129,
            1,
            0,
        )
        snapshots[name] = asdict(snap) | {
            "effective_sample_size": snap.effective_sample_size,
            "hit_rate": snap.hit_rate,
            "hit_mass": snap.hit_mass,
        }
    report = {
        "stage": "v0.1.20.60",
        "step": "P0 step 2 shared demand probabilities",
        "source": str(SOURCE),
        "requests": 130,
        "gamma": 0.99,
        "verified": {
            "same_probability_in_both_modes_at_every_arrival": True,
            "posterior_normalized_at_every_arrival": True,
            "lazy_decay_equals_direct_decay": True,
            "hits": 129,
            "misses": 1,
        },
        "final_snapshots": snapshots,
        "rows": rows,
        "limits": [
            "Metadata-only serial CPU tree replay with complete retained Full-KV; not a concurrent serving result.",
            "Normalization and decay do not fix the known State-only Factor-scoring and resident-inventory issues.",
            "Existing prior shape, consumer-horizon heuristic, exploration policy and synthetic frontier construction are not calibrated in this step.",
            "The joint endpoint/suffix distribution is preserved; the current solver receives its conditional suffix mean for linear token estimation.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "verified": report["verified"],
                "effective_sample_size": snap.effective_sample_size,
                "weighted_hit_mass": snap.hit_mass,
                "output": str(OUTPUT),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
