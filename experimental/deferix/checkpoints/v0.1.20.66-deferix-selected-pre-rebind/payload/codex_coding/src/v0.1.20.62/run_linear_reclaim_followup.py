"""Six serial linear-hull trials with unchanged Factor policy and workload."""

import argparse
from pathlib import Path
import signal
import sys

import run_stage1_fair_baseline as guard

HERE, ROOT, BASE = guard.HERE, guard.ROOT, guard.BASE
MODES = {"reference": "reference", "eligible": "reuse_candidates_eligible"}
ORDER = (("reference", 1), ("eligible", 1), ("eligible", 2),
         ("reference", 2), ("reference", 3), ("eligible", 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = BASE / args.tag
    guard.require_idle(guard.resource_snapshot())
    output.mkdir(exist_ok=False)
    runs = [dict(arm=arm, repeat=repeat, path=str(BASE / f"{args.tag}_{arm}_r{repeat}"))
            for arm, repeat in ORDER]
    for item in runs:
        if Path(item["path"]).exists():
            raise FileExistsError(item["path"])
    guard.save(output / "matrix.json", dict(
        development="v0.1.20.62", runs=runs, model="Qwen3.5-35B-A3B", tp=4,
        gpus=[4, 5, 6, 7], requests=132, rate=8, server_seed=42, arrival_seed=25402,
        factor_capacity=32768, state_capacity=16, state_capture="leftsnap",
        state_planner="linear_hull", graph_cap=8192, ar_pull_mib=32,
        reclaim_policy="tail8", candidate_maintenance="lazy", audit=False,
        modes=MODES,
        recent_reference=str(BASE / "reclaim_eligibility_online_20261016/analysis/summary.json"),
        purpose="Check whether shared reclaim optimization benefits the unchanged linear-hull planner",
        stop="Six serial trials and analysis; no policy changes, profiling, default promotion or additional matrix",
    ))
    completed = []

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for item in runs:
            guard.require_idle(guard.resource_snapshot())
            name = f"{item['arm']}_r{item['repeat']}"
            command = [sys.executable, "-B", str(HERE / "run_lazy_candidate_pressure.py"),
                       "--tag", Path(item["path"]).name, "--arm", "lazy", "--rounds", "1",
                       "--state-planner", "linear_hull", "--factor-reclaim-context", MODES[item["arm"]]]
            guard.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            guard.save(output / "status.json", dict(status="running", current=item, completed=completed))
            print(f"BEGIN {name}", flush=True)
            with (output / f"{name}.log").open("x") as log:
                code = guard.run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed: {name}, exit {code}")
            status = guard.read(Path(item["path"]) / "status.json")
            assert status["status"] == "complete"
            metrics = status["completed"][0]["metrics"]
            completed.append(dict(item, metrics=metrics))
            print(f"DONE {name}: mean TTFT {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
        guard.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as exc:
        guard.save(output / "status.json", dict(status="failed", error=repr(exc), completed=completed))
        raise
    finally:
        guard.save(output / "resources_after.json", guard.resource_snapshot())


if __name__ == "__main__":
    main()
