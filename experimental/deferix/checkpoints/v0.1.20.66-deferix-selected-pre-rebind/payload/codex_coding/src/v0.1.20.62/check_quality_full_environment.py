"""Record read-only environment and source evidence before/after the matrix."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "main_lib/sglang"


def command(argv, cwd=ROOT):
    return subprocess.check_output(argv, cwd=cwd, text=True).strip()


def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62/quality_full_baseline_272"
    path = base / f"environment_{args.phase}.json"
    if path.exists():
        raise FileExistsError(path)
    dirty_paths = command(["git", "diff", "--name-only", "HEAD"], ENGINE).splitlines()
    dirty_paths += command(["git", "ls-files", "--others", "--exclude-standard"], ENGINE).splitlines()
    hashes = {p: hashlib.sha256((ENGINE / p).read_bytes()).hexdigest()
              for p in dirty_paths if (ENGINE / p).is_file()}
    data = dict(time_unix_s=time.time(), phase=args.phase,
        engine_head=command(["git", "rev-parse", "HEAD"], ENGINE),
        engine_status=command(["git", "status", "--short"], ENGINE),
        engine_dirty_sha256=hashes,
        gpu=command(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]),
        compute_processes=command(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]),
        uptime=command(["uptime"]),
        driver=command(["nvidia-smi", "--query-gpu=index,driver_version", "--format=csv,noheader,nounits"]),
        device_scope=[4, 5, 6, 7],
        experiment="quality-comb; 1 State = 128 Factor tokens; SPC272 versus full State16 + Factor32768",
    )
    if args.phase == "after":
        before = json.loads((base / "environment_before.json").read_text())
        assert data["engine_head"] == before["engine_head"]
        assert data["engine_dirty_sha256"] == before["engine_dirty_sha256"]
        data["engine_unchanged"] = True
    base.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2)+"\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["before", "after"], required=True)
    main(parser.parse_args())
