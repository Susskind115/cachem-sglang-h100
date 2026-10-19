"""Record focused CPU regression and immutable provenance for the State prior."""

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
    "test_linear_state_prior.py", "test_linear_state_prior_worker.py",
    "test_full_factor_linear_planner.py", "test_full_factor_grid_planner.py",
    "test_full_factor_linear_async_integration.py", "test_chunk_prefill_planner.py",
    "test_reclaim_transaction_launch.py",
)
SOURCES = (
    "linear_state_prior.py", "full_factor_linear_planner.py", "chunk_prefill_planner.py",
    "launch_lazy_candidate_pressure.py", "run_lazy_candidate_pressure.py",
    "launch_factor_aware_planner.py", "full_factor_state_planner.py",
    "full_factor_state_dp.py", "full_factor_grid_planner.py", "factor_aware_value.py",
    "run_linear_prior_online.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
    paths = [HERE / name for name in (*TESTS, *SOURCES)] + [Path(__file__)]
    core = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache"
    paths += [core / name for name in ("convreplay_async_planner.py", "convreplay_ab_planner.py",
                                      "convreplay_demand_posterior.py", "convreplay_unified_value.py")]
    def hashes():
        return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    before = hashes()
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
               *(str(HERE / name) for name in TESTS)]
    with (output / "tests.log").open("x") as stream:
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=300)
    unchanged = before == hashes()
    summary = dict(status="passed" if result.returncode == 0 and unchanged else "failed",
                   command=command, cwd=str(ROOT), source_hashes=before,
                   sources_unchanged=unchanged, exit_code=result.returncode,
                   log=str(output / "tests.log"))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary | {"source_hashes": f"{len(before)} source files"}, indent=2))
    print((output / "tests.log").read_text()[-4000:])
    raise SystemExit(0 if summary["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
