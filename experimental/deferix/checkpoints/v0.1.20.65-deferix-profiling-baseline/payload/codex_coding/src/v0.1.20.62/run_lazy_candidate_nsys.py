"""Freeze and run one serial eager/lazy Full trial, optionally under Nsight."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import run_capacity65536_8k_replay as current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--arm", choices=("eager", "lazy"), required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = current.BASE / args.tag
    if output.exists():
        raise FileExistsError(output)
    driver = current.driver
    driver.guard.require_idle(driver.guard.resource_snapshot())
    original_templates = current.templates

    def templates():
        result = deepcopy(original_templates())
        full = result["full_factor"]
        full["argv"][1] = str(current.HERE / "launch_lazy_candidate_nsys.py")
        full["argv"].extend(["--candidate-maintenance", args.arm])
        if args.profile:
            full["environment"].update(
                DEFERIX_FOCUSED_TAIL_DIR=str(output / "rate8/full_factor_r1/state_plain"),
                DEFERIX_FOCUSED_TAIL_CUDA="0", DEFERIX_TP_NSYS="1")
        return result

    current.templates = templates
    config = current.prepare(output)
    # This offline analyzer is not loaded by serving and may be built in parallel.
    config["source_hashes"].pop(str(current.HERE / "analyze_lazy_candidate_nsys.py"), None)
    config.update(rounds=1, order=[dict(method="full_factor", repeat=1)],
                  candidate_maintenance=args.arm, profiling=args.profile,
                  scope="Eager/lazy candidate timing only; unchanged 132-request 8K/AR32 contract")
    driver.save(output / "configuration.json", config)
    command = [sys.executable, "-B", str(current.HERE / "run_capacity65536_replay.py"),
               "--tag", args.tag, "--child", "--method", "full_factor", "--repeat", "1"]
    if args.profile:
        command = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                   "--cpuctxsw=none", "--cuda-graph-trace=node", "--wait=all",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                   "--kill=none", "--export=sqlite", "-o", str(output / "trace"), *command]
    driver.save(output / "command.json", dict(argv=command, cwd=str(current.ROOT)))
    driver.save(output / "status.json", dict(status="running", arm=args.arm))
    try:
        with (output / "driver.log").open("x") as log:
            code = driver.guard.run_owned_child(command, log)
        if code:
            raise RuntimeError(f"Trial failed {code}; see {output / 'driver.log'}")
        validation = driver.read(output / "rate8/full_factor_r1/validation.json")
        driver.save(output / "status.json", dict(status="complete", arm=args.arm,
                    metrics=validation["metrics"]))
        print(validation["metrics"], flush=True)
    except BaseException as exc:
        driver.save(output / "status.json", dict(status="failed", error=repr(exc)))
        raise
    finally:
        driver.save(output / "resources_after.json", driver.guard.resource_snapshot())


if __name__ == "__main__":
    main()
