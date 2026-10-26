"""Three serial repetitions of SPC4, reference linear272 and equivalent fast272."""

import argparse
import asyncio
from pathlib import Path
import signal
import sys

import run_spc_relax_linear as previous

HERE, ROOT, BASE = previous.HERE, previous.ROOT, previous.BASE
driver, guard = previous.driver, previous.guard
ORDER = (("baseline", "reference", "fast"), ("fast", "baseline", "reference"),
         ("reference", "fast", "baseline"))


def prepare_trial(output, arm):
    config = previous.prepare_trial(output, "baseline" if arm == "baseline" else "linear")
    template = config["launch_templates"]["spc_state_only"]
    template["argv"][1] = str(HERE / "launch_spc_linear_fast.py")
    implementation = "fast" if arm == "fast" else "reference"
    template["argv"].extend(["--spc-linear-implementation", implementation])
    config.update(experiment="spc_linear_fast", experiment_arm=arm,
                  spc_linear_implementation=implementation,
                  scope="Exact-equivalent linear implementation; all K menus, objective and ties preserved")
    driver.save(output / "configuration.json", config)
    return config


async def run_trial(output):
    await previous.run_trial(output)
    config = driver.read(output / "configuration.json")
    lane = output / "rate8/spc_state_only_r1/state_plain"
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = driver.read(lane / f"memory_rank{rank}_{edge}.json")
            assert snap["spc_relax"]["linear_implementation"] == config["spc_linear_implementation"]
    result = driver.read(output / "status.json")
    result["implementation_receipts_verified"] = True
    driver.save(output / "status.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = BASE / args.tag
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        asyncio.run(run_trial(output))
        return
    guard.require_idle(guard.resource_snapshot())
    output.mkdir(exist_ok=False)
    runs = [dict(arm=arm, repeat=repeat, path=str(BASE / f"{args.tag}_{arm}_r{repeat}"))
            for repeat, arms in enumerate(ORDER, 1) for arm in arms]
    if any(Path(run["path"]).exists() for run in runs):
        raise FileExistsError("Trial already exists; choose a new tag")
    for run in runs:
        prepare_trial(Path(run["path"]), run["arm"])
        previous.previous.share_archived_sources(Path(runs[0]["path"]), Path(run["path"]))
    driver.save(output / "matrix.json", dict(
        experiment="SPC linear implementation", runs=runs, model="Qwen3.5-35B-A3B", tp=4,
        gpus=[4, 5, 6, 7], requests=132, rate=8, arrival_seed=25402, server_seed=42,
        global_budget=272, state_capacity=272, kv_tokens=524288, graph_max_tokens=8192,
        graph_buckets=guard.BUCKETS, ar_pull_mib=32, state_capture="exact",
        allocator="greedy", asynchronous=False, rounds=3, formal_baseline_replaced=False,
        local_caps=dict(baseline=4, reference=272, fast=272),
        scope="Only implementation changes between reference and fast; no changed scoring/early-stop",
    ))
    completed = []
    try:
        for run in runs:
            guard.require_idle(guard.resource_snapshot())
            name = f"{run['arm']}_r{run['repeat']}"
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--tag", Path(run["path"]).name, "--child"]
            driver.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {name}", flush=True)
            with (output / f"{name}.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            if code:
                raise RuntimeError(f"{name} failed: {code}")
            result = driver.read(Path(run["path"]) / "status.json")
            assert result["status"] == "complete" and result["implementation_receipts_verified"]
            measured = result["completed"][0]["metrics"]
            completed.append(dict(run, metrics=measured))
            print(f"DONE {name}: mean TTFT {measured['ttft_ms']['mean']:.3f} ms", flush=True)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", error=repr(error), completed=completed))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


if __name__ == "__main__":
    main()
