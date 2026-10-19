"""Serial CPU contracts and collector/classifier interchange verification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("tag must be a directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    tests = []
    for name in ("test_factor_zero_classifier.py", "test_factor_zero_route_audit.py", "test_factor_zero_capture.py"):
        command = [sys.executable, "-B", str(HERE / name)]
        result = subprocess.run(command, env=env, text=True, capture_output=True)
        (output / (name + ".log")).write_text(result.stdout + result.stderr)
        tests.append(dict(command=command, returncode=result.returncode))
        print(name, result.returncode, flush=True)
    assert all(row["returncode"] == 0 for row in tests), "CPU contract failed"
    from test_factor_zero_capture import captured_cache_class, cpu_fixture, capture
    from analyze_factor_zero_diagnostic import hydrate_snapshot, audit_action
    from factor_zero_classifier import SnapshotClassifier

    with patch.dict(os.environ, {"LIFECYCLE_OUTPUT": str(output)}), captured_cache_class() as cls:
        cache, tree, _ = cpu_fixture(cls)
        capture(cache, tree, "fixture")
        victim = cache.select_reclaim_record(1)
        assert victim is not None
        cache.reclaim_record(victim, 1)
        receipt = cache.report()["zero_diagnostic"]
        trace = json.loads(Path(receipt["path"]).read_text())
        action = trace["actions"][0]
        snapshot = hydrate_snapshot(trace["snapshots"][action["snapshot_id"]], trace)
        result = SnapshotClassifier(snapshot).classify(action)
        assert result["score_match"] is True, result
        audit = audit_action(action, result, snapshot, trace)
        cache.clear()
    sources = [HERE / name for name in ("factor_zero_capture.py", "factor_zero_classifier.py",
               "factor_zero_route_audit.py", "analyze_factor_zero_diagnostic.py",
               "launch_factor_zero_diagnostic.py", "run_factor_zero_diagnostic.py")]
    payload = dict(passed=True, tests=tests, collector_classifier_interchange=result,
                   route_audit=audit, diagnostic_only=True,
                   source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("PASS collector/classifier/route interchange", flush=True)


if __name__ == "__main__":
    main()
