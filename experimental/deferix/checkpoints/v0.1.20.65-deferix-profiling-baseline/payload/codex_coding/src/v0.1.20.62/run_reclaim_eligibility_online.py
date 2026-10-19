"""Serial online acceptance of transaction-local Factor candidate reuse."""

import argparse
from pathlib import Path
import signal
import sys

import run_stage1_fair_baseline as guard


HERE, ROOT, BASE = guard.HERE, guard.ROOT, guard.BASE
ARMS = {
    "spc": ("spc", "reference"),
    "reference": ("lazy", "reference"),
    "previous": ("lazy", "reuse_candidates"),
    "eligible": ("lazy", "reuse_candidates_eligible"),
}
ORDER = (
    ("spc", "reference", "previous", "eligible"),
    ("eligible", "previous", "reference", "spc"),
    ("reference", "spc", "eligible", "previous"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = BASE / args.tag
    guard.require_idle(guard.resource_snapshot())
    output.mkdir(exist_ok=False)
    runs = [dict(arm=arm, repeat=repeat,
                 path=str(BASE / f"{args.tag}_{arm}_r{repeat}"))
            for repeat, arms in enumerate(ORDER, 1) for arm in arms]
    for run in runs:
        if Path(run["path"]).exists():
            raise FileExistsError(run["path"])
    guard.save(output / "matrix.json", dict(
        development="v0.1.20.62", runs=runs, model="Qwen3.5-35B-A3B",
        gpus=[4, 5, 6, 7], tp=4, requests=132, rate=8,
        arrival_seed=25402, server_seed=42, factor_capacity=32768,
        full_states=16, spc_states=272, graph_max_tokens=8192, ar_pull_mib=32,
        state_planner="ab", full_capture="leftsnap", spc_capture="exact",
        reclaim_policy="tail8", profiling=False, audit=False,
        arms={arm: dict(candidate_maintenance=mode, factor_reclaim_context=context)
              for arm, (mode, context) in ARMS.items()},
        purpose="Measure online TTFT and management cost with unchanged planner and scoring",
        stop="Complete 12 serial trials and analysis; stop on invalidity; no tuning or default promotion",
        limits=["Three repeats; no predeclared performance adoption threshold",
                "Nominal dominant budget matched; auxiliary memory is reported separately",
                "Dynamic batching and asynchronous State readiness may change work",
                "Output token differences are reported; no precision certification"],
    ))
    completed = []

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for run in runs:
            guard.require_idle(guard.resource_snapshot())
            arm, context = ARMS[run["arm"]]
            command = [sys.executable, "-B", str(HERE / "run_lazy_candidate_pressure.py"),
                       "--tag", Path(run["path"]).name, "--arm", arm, "--rounds", "1",
                       "--state-planner", "ab", "--factor-reclaim-context", context]
            name = f"{run['arm']}_r{run['repeat']}"
            guard.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            guard.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {name}", flush=True)
            with (output / f"{name}.log").open("x") as log:
                code = guard.run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed: {name}, exit {code}; retained {name}.log")
            status = guard.read(Path(run["path"]) / "status.json")
            assert status["status"] == "complete"
            metrics = status["completed"][0]["metrics"]
            completed.append(dict(run, metrics=metrics))
            print(f"DONE {name}: mean TTFT {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
        guard.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as exc:
        guard.save(output / "status.json", dict(status="failed", error=repr(exc), completed=completed))
        raise
    finally:
        guard.save(output / "resources_after.json", guard.resource_snapshot())


if __name__ == "__main__":
    main()
