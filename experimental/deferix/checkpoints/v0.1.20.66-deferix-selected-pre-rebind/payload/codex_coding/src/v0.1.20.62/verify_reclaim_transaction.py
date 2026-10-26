"""Serial CPU regression runner; preserve logs and source provenance."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TESTS = (
    "test_reclaim_candidate_eligibility.py",
    "test_reclaim_candidate_reuse.py",
    "test_reclaim_shared_validation.py",
    "test_reclaim_cold_consumer.py",
    "test_reclaim_local_coverage.py",
    "test_reclaim_local_unit.py",
    "test_reclaim_validated_inputs.py",
    "test_group_rows_validation_unit.py",
    "test_snapshot_cpu_replay.py",
    "test_factor_snapshot_phases.py",
    "test_factor_coverage_summary.py",
    "test_factor_tree_fact_value.py",
    "test_reclaim_cold_inputs.py",
    "test_reclaim_cold_inputs_unit.py",
    "test_reclaim_tree_facts.py",
    "test_tree_factor_facts.py",
    "test_factor_reclaim_value.py",
    "test_reclaim_transaction.py",
    "test_reclaim_transaction_launch.py",
    "test_full_factor_paged_cache.py",
    "test_tree_factor_cache.py",
    "test_reclaim_group_reuse.py",
    "test_reclaim_group_reuse_integration.py",
    "test_reclaim_group_reuse_install.py",
    "test_lazy_candidate_pressure.py",
    "test_tail_reclaim_headroom.py",
    "test_tree_factor_tail_reclaim.py",
    "test_sequential_tree_reclaim.py",
    "test_factor_reclaim_candidates.py",
    "test_cold_tail_value.py",
)
SOURCES = (
    "full_factor_paged_cache.py", "tree_factor_cache.py",
    "factor_reclaim_value.py", "reclaim_group_reuse.py",
    "reclaim_group_reuse_install.py", "tree_factor_facts.py",
    "factor_reclaim_candidates.py", "cold_tail_value.py",
    "launch_lazy_candidate_pressure.py", "run_lazy_candidate_pressure.py",
    "reclaim_tree_facts.py",
    "reclaim_cold_inputs.py",
    "snapshot_cpu_replay.py",
    "reclaim_local_coverage.py",
    "reclaim_validation.py",
    "reclaim_candidate_reuse.py",
)


def hashes(paths):
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    sources = [HERE / name for name in (*args.tests, *SOURCES)] + [Path(__file__)]
    core = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache"
    sources += [core / name for name in (
        "replayssm_convreplay_factor.py", "replayssm_convreplay_hot_arena.py",
        "unified_radix_cache.py", "unified_cache/unified_tree_core.py",
    )]
    before = hashes(sources)
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = []
    for name in args.tests:
        command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   str(HERE / name)]
        with (output / (name + ".log")).open("w") as stream:
            try:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=180)
                code = result.returncode
            except subprocess.TimeoutExpired:
                stream.write("\nCPU suite exceeded 180-second limit.\n")
                code = 124
        rows.append(dict(test=name, command=command, returncode=code))
        stable = hashes(sources) == before
        summary = dict(status="running", tests=rows, source_hashes=before,
                       sources_unchanged=stable, python=sys.executable,
                       environment={key: env[key] for key in
                                    ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                       scope="CPU semantics and launch contracts; no serving performance measurement")
        if code or not stable:
            summary["status"] = "failed"
        elif len(rows) == len(args.tests):
            summary["status"] = "passed"
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(name, "PASS" if code == 0 else "FAIL", flush=True)
        if summary["status"] == "failed":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
