"""One ordinary cache pair with identical thread placement and external observation."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(args):
    output = RESULTS / args.tag
    for path in (output, RESULTS / f"{args.tag}_off", RESULTS / f"{args.tag}_on"):
        if path.exists():
            raise FileExistsError(path)
    output.mkdir()
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
               (Path(__file__), HERE / "cpu_frequency_sidecar.py", HERE / "tp_main_cpu_placement.py")}
    trials = []
    for mode in ("off", "on"):
        folder = output / mode
        folder.mkdir()
        tag = f"{args.tag}_{mode}"
        command = [sys.executable, "-B", str(HERE / "run_focused_tail.py"),
            "--tree-facts", "on", "--coverage-summary", "on", "--record-facts-cache", mode,
            "--no-observer", "--tp-main-cpus", *map(str, args.cpus), "--tag", tag]
        monitor = ["taskset", "-c", str(args.observer_cpu), sys.executable, "-B",
            str(HERE / "cpu_frequency_sidecar.py"), "--cpus", *map(str, args.cpus),
            "--observer-cpu", str(args.observer_cpu), "--interval", "0.2", "--duration", "300",
            "--output", str(folder / "observer"), "--ready-file", str(folder / "ready"),
            "--stop-file", str(folder / "stop")]
        trials.append(dict(mode=mode, command=command, monitor=monitor,
                           output=str(RESULTS / tag), command_shell=shlex.join(command),
                           monitor_shell=shlex.join(monitor)))
    save(output / "contract.json", dict(trials=trials, cpus=args.cpus,
        observer_cpu=args.observer_cpu, sources=sources,
        scope="One132-request ordinary OFF/ON pair; fixed main-thread placement, external sidecar in both arms",
        constraints="No governor/frequency/system changes, no foreground host/Nsight/frequency probes; existing auxiliary threads not explicitly repinned",
        limits=["Sidecar CPU-wide estimates include other tasks and historical sampling windows.",
                "Main-thread placement is not exclusive core reservation or a fixed-frequency intervention.",
                "New threads may inherit their creator's narrowed affinity; receipts retain all thread masks.",
                "New pair cannot isolate placement effects from historical environmental changes."]
    ))
    for trial in trials:
        mode = trial["mode"]
        folder = output / mode
        print(f"Starting pinned cache {mode}", flush=True)
        with (folder / "monitor.log").open("w") as log:
            monitor = subprocess.Popen(trial["monitor"], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 10
            while not (folder / "ready").exists():
                if monitor.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Monitor not ready: {folder}")
                time.sleep(0.02)
            with (folder / "run.log").open("w") as log:
                result = subprocess.run(trial["command"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            if result.returncode:
                raise RuntimeError(f"Serving failed: {folder}")
        finally:
            (folder / "stop").touch()
            try:
                monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                monitor.terminate()
                monitor.wait(timeout=10)
        assert monitor.returncode == 0
        observed = json.loads((folder / "observer/summary.json").read_text())
        assert observed["reason"] == "stop_file" and not observed["error"]
        assert observed["observer_affinity"]["pinned"]
        run = Path(trial["output"])
        valid = json.loads((run / "validation.json").read_text())
        assert valid["status"] == "passed" and not valid["diagnostic"]
        for rank in range(4):
            for edge in ("start", "stop"):
                assert (run / f"state_plain/placement_rank{rank}_{edge}.json").is_file()
            start, stop = (json.loads((run / f"state_plain/placement_rank{rank}_{edge}.json").read_text())
                           for edge in ("start", "stop"))
            assert start["effective_affinity"] == [args.cpus[rank]]
            assert stop["effective_affinity"] == start["original_affinity"]
            assert start["native_tid"] == stop["native_tid"]
            owner = str(start["native_tid"])
            assert stop["all_thread_affinities_before"][owner] == str(args.cpus[rank])
            assert all(mask == start["all_thread_affinities"][tid]
                       for tid, mask in start["all_thread_affinities_before"].items()
                       if tid != owner and tid in start["all_thread_affinities"])
        save(folder / "completed.json", dict(metrics=valid["metrics"], placement_receipts_present=True))
        print(f"Completed cache {mode}: mean TTFT {valid['metrics']['ttft_ms']['mean']:.3f}ms", flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected for p, expected in sources.items())
    save(output / "status.json", dict(status="complete", sources_unchanged=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="pinned_external_frequency_r1")
    parser.add_argument("--cpus", type=int, nargs=4, default=[40, 61, 69, 77])
    parser.add_argument("--observer-cpu", type=int, default=0)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be one new directory name")
    main(args)
