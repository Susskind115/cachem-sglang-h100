"""SPC-only local-budget experiment; formal baseline and greedy remain unchanged."""

import argparse
import asyncio
from pathlib import Path
import signal
import sys

import run_lazy_candidate_pressure as pressure
from run_linear_execution_online import share_archived_sources

HERE, ROOT, BASE = pressure.HERE, pressure.ROOT, pressure.BASE
driver, guard = pressure.driver, pressure.driver.guard
ORDER = (("baseline", "relax"), ("relax", "baseline"), ("baseline", "relax"))


def prepare_trial(output, arm):
    settings = argparse.Namespace(
        arm="spc", state_planner="ab", rounds=1, audit=False,
        spc_observability=False, factor_reclaim_context="reference",
        linear_state_prior="none", linear_state_prior_strength=2.0,
        planner_execution="async", shared_pool_budget=0,
    )
    # prepare() installs a template closure; restore it between sibling trials.
    original_templates = pressure.current.templates
    try:
        config = pressure.prepare(output, settings)
    finally:
        pressure.current.templates = original_templates
    template = config["launch_templates"]["spc_state_only"]
    template["argv"][1] = str(HERE / "launch_spc_relax.py")
    cap = 4 if arm == "baseline" else 272
    template["argv"].extend(["--spc-local-state-cap", str(cap)])
    argv = template["argv"]
    assert guard.value(argv, "--convreplay-online-cache-budget") == "272"
    assert guard.value(argv, "--convreplay-materialized-state-capacity") == "272"
    assert guard.value(argv, "--convreplay-state-capture") == "exact"
    assert "--convreplay-online-async-planner" not in argv
    assert "--convreplay-online-ab-cost-path" not in argv
    assert "--convreplay-full-factor-shared-budget" not in argv
    assert template["environment"].get("MEMORY_LOCAL_CAP", "4") == "4"
    config.update(
        experiment="spc_relax", experiment_arm=arm, spc_local_state_cap=cap,
        state_equivalent_budget=272,
        state_planner="spc", planner_execution="sync",
        source_basis="Current engine; SPC272 exact with identical greedy and cache/refresh behavior",
        scope="Only group local State budget 4 versus272; no formal baseline replacement",
        limits=["Three repetitions per arm; counts and layouts are not precision certification.",
                "Both arms use identical lightweight menu/observe timing wrappers.",
                "Historical Deferix numbers are context, not contemporaneous controls."],
    )
    driver.save(output / "configuration.json", config)
    return config


async def run_trial(output):
    config = driver.read(output / "configuration.json")
    driver.trial.validate = pressure.pressure.validate
    await driver.child(output, "spc_state_only", 1)
    lane = output / "rate8/spc_state_only_r1/state_plain"
    for rank in range(4):
        for boundary in ("start", "stop"):
            snap = driver.read(lane / f"memory_rank{rank}_{boundary}.json")
            assert snap["state_capacity"] == 272
            assert snap["local_state_cap"] == config["spc_local_state_cap"]
            assert snap["allocator"] == "greedy" and not snap["asynchronous"]
            assert snap["replay_execution"]["state_capture"] == "exact"
            assert snap["replay_execution"]["buckets"] == guard.BUCKETS
            assert snap["replay_execution"]["ar"]["max_pull_size"] == 33554432
            assert "spc_relax" in snap
            layouts = snap["planned_states_per_family"]
            assert sum(map(len, layouts.values())) <= 272
            assert max(map(len, layouts.values()), default=0) <= config["spc_local_state_cap"]
    validation = driver.read(output / "rate8/spc_state_only_r1/validation.json")
    driver.save(output / "status.json", dict(status="complete", completed=[dict(
        repeat=1, metrics=validation["metrics"])]))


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
            raise FileExistsError("A trial path already exists; choose a new tag")
        for run in runs:
            prepare_trial(Path(run["path"]), run["arm"])
            share_archived_sources(Path(runs[0]["path"]), Path(run["path"]))
        matrix = dict(
            experiment="SPC relax", runs=runs, development="v0.1.20.62",
            model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7],
            requests=132, rate=8, arrival_seed=25402, server_seed=42,
            local_caps=dict(baseline=4, relax=272), global_budget=272,
            state_capacity=272, kv_tokens=524288, state_capture="exact",
            allocator="greedy", asynchronous=False, graph_max_tokens=8192,
            graph_buckets=guard.BUCKETS, ar_pull_mib=32,
            scope="Only local State planning cap; unchanged refresh/cache/cost/greedy/capture",
            formal_baseline_replaced=False, rounds=3,
            stop="Six serial trials or first execution/resource failure; no tuning or extra matrix",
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
            result = driver.read(Path(run["path"]) / "status.json")
            assert result["status"] == "complete"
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
