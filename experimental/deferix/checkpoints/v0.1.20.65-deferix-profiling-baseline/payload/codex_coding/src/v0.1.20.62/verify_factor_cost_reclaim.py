"""Preserve serial CPU contract outputs for the maintained reclaim experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TESTS = (
    "test_factor_reclaim_candidates.py",
    "test_factor_reclaim_value.py",
    "test_full_factor_cost_reclaim.py",
    "test_full_factor_paged_cache.py",
    "test_full_factor_prefix_reclaim.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("tag must be one directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    rows = []
    for name in TESTS:
        command = [sys.executable, "-B", str(HERE / name)]
        started = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=environment,
                                capture_output=True, text=True)
        (output / (name + ".log")).write_text(result.stdout + result.stderr)
        rows.append(dict(test=name, command=command, returncode=result.returncode,
                         wall_seconds=time.perf_counter() - started))
        print(name, "PASS" if result.returncode == 0 else "FAIL", flush=True)
    sources = [HERE / name for name in TESTS] + [HERE / name for name in (
        "factor_reclaim_candidates.py", "factor_reclaim_value.py",
        "full_factor_cost_reclaim.py", "full_factor_paged_cache.py",
        "full_factor_prefix_reclaim.py", "launch_toolmind_paged_full.py",
    )]
    summary = dict(passed=all(row["returncode"] == 0 for row in rows), tests=rows,
                   source_hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in sources},
                   scope="CPU contracts; no GPU precision or performance certification")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
