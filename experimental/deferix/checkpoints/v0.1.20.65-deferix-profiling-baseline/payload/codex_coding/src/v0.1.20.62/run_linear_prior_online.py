"""Fixed serial SPC/linear-frequency/linear-tail cold-start comparison."""

import argparse
from pathlib import Path
import signal
import sys

import run_stage1_fair_baseline as guard

HERE, ROOT, BASE = guard.HERE, guard.ROOT, guard.BASE
ORDER = (("spc", "none", "tail"), ("tail", "none", "spc"), ("none", "spc", "tail"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    guard.require_idle(guard.resource_snapshot())
    output = BASE / args.tag
    output.mkdir(exist_ok=False)
    runs = [dict(arm=arm, repeat=repeat, path=str(BASE / f"{args.tag}_{arm}_r{repeat}"))
            for repeat, arms in enumerate(ORDER, 1) for arm in arms]
    for run in runs:
        if Path(run["path"]).exists():
            raise FileExistsError(run["path"])
    guard.save(output / "matrix.json", dict(
        development="v0.1.20.62", runs=runs, model="Qwen3.5-35B-A3B", tp=4,
        gpus=[4, 5, 6, 7], requests=132, rate=8, arrival_seed=25402, server_seed=42,
        factor_capacity=32768, full_states=16, spc_states=272,
        full_capture="leftsnap", spc_capture="exact", graph_max_tokens=8192,
        ar_pull_mib=32, full_planner="linear_hull", full_reclaim="reuse_candidates_eligible",
        prior_strength=2.0, lattice_sigma=0.1, support_lattices=16,
        prior_suffix=0, profiling=False, audit=False,
        decision="Does a linear-only tail prior produce earlier useful States and improve serving?",
        limits=["Three serial rounds per arm; preserve every valid sample",
                "Actual published Factor coverage only; no future-coverage forecast",
                "No prior counts added to real histogram, ESS or future consumers",
                "Async scheduling, capture and Factor policy unchanged",
                "No numerical certification or automatic default promotion"],
        stop="Complete fixed nine-run matrix and analysis; no alpha sweep or synchronous variant",
    ))
    completed = []

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for run in runs:
            guard.require_idle(guard.resource_snapshot())
            arm = run["arm"]
            command = [sys.executable, "-B", str(HERE / "run_lazy_candidate_pressure.py"),
                       "--tag", Path(run["path"]).name, "--arm", "spc" if arm == "spc" else "lazy",
                       "--rounds", "1"]
            if arm != "spc":
                command.extend(["--state-planner", "linear_hull", "--factor-reclaim-context",
                                "reuse_candidates_eligible", "--linear-state-prior", arm,
                                "--linear-state-prior-strength", "2"])
            name = f"{arm}_r{run['repeat']}"
            guard.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            guard.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {name}", flush=True)
            with (output / f"{name}.log").open("x") as log:
                code = guard.run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed: {name}, exit {code}; raw logs retained")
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
