"""Audit frozen source lineage and existing whole-leaf measurements, CPU only.

This does not run serving or change runtime code. A frozen source comparison
cannot by itself attribute latency; raw evidence and launch differences remain
separate from source deltas.
"""

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re

import analyze_tail_reclaim_overhead as overhead

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
PHASES = ("sequential_reclaim_r1", "tail_reclaim_r1", "tail_headroom_r2", "reclaim_strategy_confirmation_r1")
LANES = (("old_whole_126", PHASES[0], "sequential"),
         ("initial_tail_whole", PHASES[1], "whole"),
         ("current_whole_round1", PHASES[3], "whole_round1"),
         ("current_whole_round2", PHASES[3], "whole_round2"))
MODULES = tuple(str(ROOT / "codex_coding/src/v0.1.20.62" / p) for p in (
    "tree_factor_cache.py", "factor_reclaim_candidates.py", "factor_reclaim_value.py",
    "cold_tail_value.py", "full_factor_paged_cache.py", "launch_cold_tail_factor.py"))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine_sections(text):
    return {chunk.splitlines()[0].split(" b/", 1)[1]: chunk
            for chunk in re.split(r"(?=^diff --git )", text, flags=re.M)
            if chunk.startswith("diff --git ")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=RESULTS / "reclaim_common_path_audit_r1")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configs, manifests, evidence = {}, {}, {}
    for name in PHASES:
        base = RESULTS / name
        configs[name] = read(base / "configuration.json")
        manifests[name] = read(base / "source_manifest.json")
        for field in ("configuration.json", "source_manifest.json"):
            evidence[str(base / field)] = sha(base / field)
        for path, entry in manifests[name].items():
            assert sha(base / entry["snapshot"]) == entry["sha256"] == configs[name]["source_hashes"][path]
    hashes = {path: {name: manifests[name][path]["sha256"] for name in PHASES} for path in MODULES}
    changes = []
    patches = {}
    for left, right in zip(PHASES, PHASES[1:]):
        before, after = configs[left]["source_hashes"], configs[right]["source_hashes"]
        common = before.keys() & after.keys()
        old_engine, new_engine = [engine_sections(configs[name]["engine_tracked_diff"]) for name in (left, right)]
        changes.append(dict(before=left, after=right,
            changed_common_sources=[path for path in sorted(common) if before[path] != after[path]],
            unchanged_common_count=sum(before[path] == after[path] for path in common),
            added_sources=sorted(after.keys() - before.keys()),
            engine_diff_sections_changed=sorted(k for k in old_engine.keys() | new_engine.keys()
                                                if old_engine.get(k) != new_engine.get(k))))
        for path in MODULES:
            if before[path] == after[path]:
                continue
            old = (RESULTS / left / manifests[left][path]["snapshot"]).read_text()
            new = (RESULTS / right / manifests[right][path]["snapshot"]).read_text()
            key = f"{left}_to_{right}_{Path(path).name}.patch"
            patches[key] = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile=left+"/"+Path(path).name, tofile=right+"/"+Path(path).name))
    lanes = {}
    for label, phase, arm in LANES:
        base = RESULTS / phase
        detail = overhead.measure(base, arm)
        lane = base / "rate8" / f"full_factor_{arm}_r1/state_plain"
        launch = read(lane / "server/launch.json")
        memory = read(lane / "memory_rank0_stop.json")
        receipt = read(lane / "factor_aware_rank0.json")
        f = memory["full_factor"]
        summary = dict(mean_request=detail["mean_request"], rank0=detail["per_rank_delta"]["0"],
            counters={k: f.get(k) for k in ("captured_tokens", "replay_tokens", "restored_requests", "published", "live_records")},
            accepted_plans=sum(e["accepted"] for e in receipt["accepted"]),
            returned_plans=len(receipt["accepted"]),
            state_layout=memory["planned_states_per_family"],
            launch=launch, path=str(lane), input_evidence_sha256=detail["inputs"])
        if label != LANES[0][0]:
            original = lanes[LANES[0][0]]["launch"]
            summary["launch_diff"] = dict(
                argv_unified_diff=list(difflib.unified_diff(original["argv"], launch["argv"], lineterm="")),
                changed_environment_keys=sorted(k for k in original["environment"].keys() | launch["environment"].keys()
                    if original["environment"].get(k) != launch["environment"].get(k)))
        lanes[label] = summary
        evidence.update(detail["inputs"])
        for path in (lane / "server/launch.json", lane / "factor_aware_rank0.json"):
            evidence[str(path)] = sha(path)
    result = dict(phases=changes, module_hashes=hashes, measurements=lanes, evidence_sha256=evidence,
        limitation="Source lineage and existing observations only; no old/current matched replay or causal attribution was performed.",
        script_sha256=sha(Path(__file__)))
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, text in patches.items():
        (args.output / name).write_text(text)
    print(json.dumps(dict(output=str(args.output), phases=changes,
        measurements={k: {name: v[name] for name in ("mean_request", "rank0", "accepted_plans", "returned_plans")}
                      for k, v in lanes.items()}), indent=2))


if __name__ == "__main__":
    main()
