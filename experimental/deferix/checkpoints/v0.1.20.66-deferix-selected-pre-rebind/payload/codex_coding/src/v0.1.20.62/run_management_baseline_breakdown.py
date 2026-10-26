"""Three ordinary baseline repeats followed by one coarse TP4 diagnosis."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "codex_coding/results/v0.1.20.62"


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(args):
    output = BASE / args.tag
    trials = []
    for label in ("ordinary1", "ordinary2", "ordinary3", "coarse"):
        folder = BASE / f"{args.tag}_{label}"
        if folder.exists():
            raise FileExistsError(folder)
        command = [sys.executable, "-B", str(HERE / "run_focused_tail.py"),
            "--tree-facts", "on", "--coverage-summary", "on", "--record-facts-cache", "off",
            "--tag", folder.name]
        command += ["--coarse-only", "--management-counts"] if label == "coarse" else ["--no-observer"]
        trials.append(dict(label=label, folder=str(folder), command=command, shell=shlex.join(command)))
    output.mkdir(exist_ok=False)
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__), HERE / "run_focused_tail.py", HERE / "launch_factor_management.py",
         HERE / "focused_tail_observer.py", HERE / "factor_management_counts.py")}
    save(output / "contract.json", dict(trials=trials, sources=sources,
        baseline="tree-facts on, coverage-summary on, record cache off, hash candidate off",
        scope="Rank-aware management breakdown and repeated invalidation causes; no candidate implementation",
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4,5,6,7], requests=132, rate=8,
        state=16, factor_tokens=32768, kv_tokens=524288, arrival_seed=25402, server_seed=42,
        warmup="nine execution shapes then cold flush", graphs="AR32/6K+8K/chunk8192",
        excluded="CPU frequency probes, affinity changes, Nsight, CUDA events, detailed management timer wrappers",
        stop="Three ordinary runs and one valid coarse diagnostic; optional narrowly targeted subdivision only if coarse evidence cannot identify priorities"))
    completed = []
    for trial in trials:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p,h in sources.items())
        print(f"Starting {trial['label']}", flush=True)
        with (output / f"{trial['label']}.log").open("w") as stream:
            process = subprocess.run(trial["command"], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if process.returncode:
            save(output / "status.json", dict(status="failed", failed=trial["label"], completed=completed))
            raise RuntimeError(f"Run failed: {trial['folder']}")
        valid = json.loads((Path(trial["folder"]) / "validation.json").read_text())
        assert valid["status"] == "passed" and valid["record_facts_cache"] == "off"
        completed.append(dict(label=trial["label"], metrics=valid["metrics"]))
        save(output / "status.json", dict(status="running", completed=completed))
        print(f"Completed {trial['label']}: TTFT {valid['metrics']['ttft_ms']['mean']:.3f}ms", flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p,h in sources.items())
    save(output / "status.json", dict(status="complete", completed=completed, sources_unchanged=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="management_baseline_breakdown_r1")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("Use a single fresh tag")
    main(args)
