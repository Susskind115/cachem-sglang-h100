"""Three-arm SPC experiment: original cap4/cap272 and linear-cost cap272."""

import argparse
import asyncio
from pathlib import Path
import signal
import sys

import run_spc_relax as previous

HERE, ROOT, BASE = previous.HERE, previous.ROOT, previous.BASE
driver, guard = previous.driver, previous.guard
ORDER = (("baseline", "relax", "linear"), ("linear", "baseline", "relax"),
         ("relax", "linear", "baseline"))


def prepare_trial(output, arm):
    config = previous.prepare_trial(output, "baseline" if arm == "baseline" else "relax")
    template = config["launch_templates"]["spc_state_only"]
    template["argv"][1] = str(HERE / "launch_spc_relax_linear.py")
    cost_mode = "linear" if arm == "linear" else "original"
    template["argv"].extend(["--spc-cost-mode", cost_mode])
    config.update(
        experiment="spc_relax_linear", experiment_arm=arm, spc_cost_mode=cost_mode,
        scope="Original SPC4, original SPC272, linear SPC272; identical greedy/sync/exact/refresh/prior",
        calibration="Equal-weight affine least squares over all six original BATCH_CURVE points; no outcome tuning",
    )
    driver.save(output / "configuration.json", config)
    return config


async def run_trial(output):
    await previous.run_trial(output)
    config = driver.read(output / "configuration.json")
    lane = output / "rate8/spc_state_only_r1/state_plain"
    reports = []
    for rank in range(4):
        for boundary in ("start", "stop"):
            snap = driver.read(lane / f"memory_rank{rank}_{boundary}.json")
            receipt = snap["spc_relax"]
            assert receipt["cost_mode"] == config["spc_cost_mode"]
            if config["spc_cost_mode"] == "linear":
                assert receipt["linear_cost_model"] is not None
                reports.append(receipt["linear_cost_model"])
                if boundary == "stop":
                    assert receipt["groups"], "No measured linear State menus"
                    for group in receipt["groups"].values():
                        assert set(group["algorithm_counts"]) <= {"state_dp_linear"}
    if reports:
        assert all(report == reports[0] for report in reports)
    status = driver.read(output / "status.json")
    status["cost_mode_receipts_verified"] = True
    driver.save(output / "status.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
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
    if output.exists():
        assert driver.read(output / "status.json")["status"] == "prepared"
        matrix = driver.read(output / "matrix.json")
        runs = matrix["runs"]
    else:
        output.mkdir(exist_ok=False)
        runs = [dict(arm=arm, repeat=repeat, path=str(BASE / f"{args.tag}_{arm}_r{repeat}"))
                for repeat, arms in enumerate(ORDER, 1) for arm in arms]
        if any(Path(run["path"]).exists() for run in runs):
            raise FileExistsError("Trial already exists; choose a new tag")
        for run in runs:
            prepare_trial(Path(run["path"]), run["arm"])
            previous.share_archived_sources(Path(runs[0]["path"]), Path(run["path"]))
        matrix = dict(
            experiment="SPC relax linear", runs=runs, development="v0.1.20.62",
            model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7], requests=132, rate=8,
            arrival_seed=25402, server_seed=42, state_capacity=272, global_budget=272,
            local_caps=dict(baseline=4, relax=272, linear=272),
            cost_modes=dict(baseline="original", relax="original", linear="linear"),
            kv_tokens=524288, state_capture="exact", allocator="greedy", asynchronous=False,
            graph_max_tokens=8192, graph_buckets=guard.BUCKETS, ar_pull_mib=32, rounds=3,
            calibration="Equal-weight affine OLS over all six original cost points; no outcome tuning",
            scope="Existing linear_token_cost hull path and consistent linear menu scoring; no other solver changes",
            formal_baseline_replaced=False,
            stop="Nine serial trials or first execution/resource failure; no additional tuning",
        )
        driver.save(output / "matrix.json", matrix)
        driver.save(output / "status.json", dict(status="prepared", completed=[]))
    if args.prepare_only:
        print(f"Prepared {output}")
        return
    completed = []
    try:
        for run in runs:
            guard.require_idle(guard.resource_snapshot())
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--tag", Path(run["path"]).name, "--child"]
            name = f"{run['arm']}_r{run['repeat']}"
            driver.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {name}", flush=True)
            with (output / f"{name}.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            if code:
                raise RuntimeError(f"{name} failed: {code}; raw logs retained")
            status = driver.read(Path(run["path"]) / "status.json")
            assert status["status"] == "complete" and status["cost_mode_receipts_verified"]
            measured = status["completed"][0]["metrics"]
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
