"""Bounded four-run cache comparison with ordinary and frequency/Nsight lanes."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="online_cpu_frequency_r1")
    parser.add_argument("--port", type=int, default=31900)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a single new directory name")
    folder = RESULTS / args.tag
    trials = []
    for lane, mode in (("ordinary", "off"), ("ordinary", "on"),
                       ("diagnostic", "on"), ("diagnostic", "off")):
        tag = f"{args.tag}_{lane}_{mode}"
        if (RESULTS / tag).exists():
            raise FileExistsError(RESULTS / tag)
        command = [sys.executable, "-B", str(HERE / "run_focused_tail.py"),
                   "--tree-facts", "on", "--coverage-summary", "on",
                   "--record-facts-cache", mode, "--port", str(args.port), "--tag", tag]
        command += (["--no-observer"] if lane == "ordinary" else
                    ["--host-probe", "--cpu-frequency", "--cuda-events", "all", "--nsys"])
        trials.append(dict(lane=lane, mode=mode, output=str(RESULTS / tag),
                           command=command, command_shell=shlex.join(command)))
    folder.mkdir(exist_ok=False)
    source = Path(__file__).read_bytes()
    save(folder / "contract.json", dict(
        trials=trials, source_sha256=hashlib.sha256(source).hexdigest(),
        goal="Test online association of CPU frequency, preparation skew and collective waiting",
        resources="GPUs4-7, TP4; sequential runs; no active analysis agents during measurement",
        controls="Frozen ToolMind132,8req/s,seeds25402/42,State16+Factor32768,KV524288,nine warmups+cold flush",
        limits=["One ordinary pair and one instrumented pair; do not pool their TTFTs.",
                "No CPU affinity/governor changes; frequency is boundary evidence, not a controlled intervention.",
                "Cache default remains OFF. No precision certification, archive, or commit."]
    ))
    statuses = []
    for index, trial in enumerate(trials):
        print(f"Starting {index + 1}/4: {trial['lane']} cache {trial['mode']}", flush=True)
        started = time.time_ns()
        with (folder / f"{trial['lane']}_{trial['mode']}.log").open("w") as log:
            result = subprocess.run(trial["command"], cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        status = dict(lane=trial["lane"], mode=trial["mode"],
                      started_unix_ns=started, ended_unix_ns=time.time_ns(),
                      exit_code=result.returncode)
        statuses.append(status)
        save(folder / "status.json", dict(trials=statuses, complete=False))
        if result.returncode:
            raise RuntimeError(f"Failed {trial['lane']} {trial['mode']}; retained {folder}")
        valid = json.loads((Path(trial["output"]) / "validation.json").read_text())
        assert valid["status"] == "passed" and valid["requests"] == 132
        print(f"Completed {index + 1}/4: mean TTFT {valid['metrics']['ttft_ms']['mean']:.3f} ms", flush=True)
    save(folder / "status.json", dict(trials=statuses, complete=True))


if __name__ == "__main__":
    main()
