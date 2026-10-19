"""Serial single-GPU storage, paged-kernel and real-tree regression checks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import verify_shared_pool as cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.isdecimal():
        parser.error("Allocate exactly one GPU with CUDA_VISIBLE_DEVICES")
    output = cpu.ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
    commands = (
        [sys.executable, "-B", str(cpu.HERE / "probe_shared_pool_cuda.py"),
         "--tag", args.tag + "_storage"],
        [sys.executable, "-B", str(cpu.HERE / "test_full_factor_paged_kernels.py"), "--gpu"],
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
         *(str(cpu.UNIT / name) for name in (
             "test_convreplay_plan_transition.py", "test_convreplay_factor_transition.py",
             "test_convreplay_budget.py", "test_replayssm_convreplay_hot_arena.py"))],
    )
    paths = tuple(dict.fromkeys((*cpu.SOURCES, Path(__file__).resolve(),
                                cpu.HERE / "test_full_factor_paged_kernels.py",
                                *(cpu.UNIT / name for name in (
                                    "test_convreplay_plan_transition.py", "test_convreplay_factor_transition.py",
                                    "test_convreplay_budget.py", "test_replayssm_convreplay_hot_arena.py")))))

    def hashes():
        return {str(path.relative_to(cpu.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in paths}

    before = hashes()
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=visible, SGLANG_USE_CPU_ENGINE="0",
                       PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(cpu.CORE.parents[1]))
    runs = []
    error = None
    try:
        for index, command in enumerate(commands):
            log = output / f"check{index}.log"
            with log.open("x") as stream:
                code = subprocess.run(command, cwd=cpu.ROOT, env=environment, stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=300).returncode
            runs.append(dict(command=command, log=str(log), exit_code=code))
            print(log.read_text()[-2500:], flush=True)
            if code:
                raise RuntimeError(f"GPU check {index} failed: {code}")
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as failure:
        error = str(failure)
    unchanged = before == hashes()
    result = dict(status="passed" if error is None and unchanged else "failed", error=error,
                  visible_devices=visible, runs=runs, source_hashes=before, sources_unchanged=unchanged,
                  scope="Mechanism regression only; no serving performance or global precision certification")
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], output=str(output))))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
