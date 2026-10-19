"""Nine serial SPC/async/sync trials using the same linear tail prior."""

import argparse
import os
from pathlib import Path
import signal
import sys

import run_stage1_fair_baseline as guard

HERE, ROOT, BASE = guard.HERE, guard.ROOT, guard.BASE
ORDER = (("spc", "async", "sync"), ("sync", "async", "spc"), ("async", "spc", "sync"))


def share_archived_sources(first, current):
    """Deduplicate equal frozen copies; never link to editable development files."""
    report = dict(files=0, bytes=0)
    if first == current:
        return report
    for path in (current / "sources").rglob("*"):
        if not path.is_file():
            continue
        previous = first / "sources" / path.relative_to(current / "sources")
        if not previous.is_file() or previous.stat().st_size != path.stat().st_size:
            continue
        if guard.sha(previous) != guard.sha(path):
            continue
        temporary = path.with_name("." + path.name + ".shared")
        if temporary.exists():
            raise FileExistsError(temporary)
        size = path.stat().st_size
        os.link(previous, temporary)
        os.replace(temporary, path)
        report["files"] += 1
        report["bytes"] += size
    return report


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
        full_states=16, spc_states=272, factor_capacity=32768,
        graph_max_tokens=8192, ar_pull_mib=32, full_capture="leftsnap", spc_capture="exact",
        full_planner="linear_hull", prior_mode="tail", prior_strength=2.0,
        reclaim_context="reuse_candidates_eligible", profiling=False, audit=False,
        scope="Startup sync/async execution only, shared solver/prior/cost and lifecycle",
        sync_boundary="After admission, before prepare_state_only_batch capture metadata",
        pending_policy="Latest frozen snapshot before the batch boundary; original refresh rules",
        topology="Pure TP, dp_size=pp_size=1, no DP attention, overlap disabled",
        storage="Identical frozen source copies within this matrix are hardlinked; raw logs kept separately",
        stop="Nine serial trials and analysis; no hot switching, policy tuning or extra workload",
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
                                "reuse_candidates_eligible", "--linear-state-prior", "tail",
                                "--linear-state-prior-strength", "2", "--planner-execution", arm])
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
            shared = share_archived_sources(Path(runs[0]["path"]), Path(run["path"]))
            guard.save(output / f"{name}_source_storage.json", shared)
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
