"""Persist CPU tests for delayed dynamic caps and unchanged default DP."""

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
    "test_spc_dynamic_cap.py", "test_compare_spc_dynamic_cap.py", "test_spc_solve_cap.py",
    "test_spc_linear_backpointer.py", "test_spc_backpointer_contract.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
    paths = [HERE / name for name in (*TESTS, "spc_dynamic_cap.py",
             "compare_spc_dynamic_cap.py", "spc_linear_backpointer.py",
             "spc_linear_fast.py", "spc_linear_cost.py", "spc_linear_snapshot.py",
             Path(__file__).name)]

    def hashes():
        return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in paths}

    before = hashes()
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       PYTHONPATH=str(ROOT / "main_lib/sglang/python"))
    command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
               *(str(HERE / name) for name in TESTS)]
    with (output / "tests.log").open("x") as stream:
        code = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                              stderr=subprocess.STDOUT, timeout=300).returncode
    unchanged = before == hashes()
    result = dict(status="passed" if code == 0 and unchanged else "failed",
                  command=command, source_hashes=before, sources_unchanged=unchanged,
                  exit_code=code)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print((output / "tests.log").read_text()[-4000:])
    print(json.dumps(dict(status=result["status"], output=str(output))))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
