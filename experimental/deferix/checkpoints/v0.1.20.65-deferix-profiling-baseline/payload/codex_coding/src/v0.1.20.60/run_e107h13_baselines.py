"""Complete the two authorized baseline lanes with durable client output."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.60/e107h13_padded_baselines"
RUNNER = Path(__file__).with_name("run_e107h10_contemporaneous_baselines.py")
PYTHON = "/home/wuhang/miniconda3/envs/cachem/bin/python"


def now():
    return datetime.now(timezone.utc).isoformat()


def run():
    partial = OUT / "state_only"
    if partial.exists() and not (partial / "result.json").exists():
        text = (partial / "server/server.log").read_text(errors="replace")
        (partial / "interruption.json").write_text(json.dumps({
            "status": "client_interrupted", "recorded_utc": now(),
            "completed_requests_in_server_log": text.count("TP0] ReqTimeStats(rid=e107h2d_"),
            "performance_result": None,
            "reason": "The client process disappeared before saving its result; server was stopped explicitly.",
        }, indent=2) + "\n")
    receipts = []
    for system, directory, padding in (
        ("state_only", "state_only_completed", True),
        ("sglang", "sglang_native", False),
    ):
        dest = OUT / directory
        if (dest / "result.json").exists():
            raise FileExistsError(f"Refusing to repeat an already measured lane: {dest}")
        argv = [PYTHON, str(RUNNER), "--system", system, "--output-dir", str(dest)]
        if padding:
            argv.append("--allow-smallest-bucket-padding")
        receipt = {"system": system, "argv": argv, "started_utc": now()}
        receipts.append(receipt)
        (OUT / "driver_status.json").write_text(json.dumps({
            "status": "running", "lanes": receipts,
        }, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)
        completed = subprocess.run(argv, cwd=ROOT)
        receipt.update(exit_code=completed.returncode, finished_utc=now())
        if completed.returncode:
            (OUT / "driver_status.json").write_text(json.dumps({
                "status": "failed", "lanes": receipts,
            }, indent=2) + "\n")
            raise SystemExit(completed.returncode)
    (OUT / "driver_status.json").write_text(json.dumps({
        "status": "completed", "lanes": receipts,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.detach:
        with (OUT / "driver.log").open("x") as log:
            child = subprocess.Popen(
                [PYTHON, str(Path(__file__).resolve())], cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        (OUT / "driver.pid").write_text(f"{child.pid}\n")
        print(json.dumps({"pid": child.pid, "output": str(OUT)}))
    else:
        run()
