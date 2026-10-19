"""Replay locally captured shadow snapshots without starting a serving process."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

from full_factor_shadow import evaluate_job, make_solvers
from sglang.srt.mem_cache.convreplay_unified_value import UnifiedPlannerConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads((args.worker_directory / "settings.json").read_text())
    settings = receipt["settings"]
    for key, digest in settings["cost_hashes"].items():
        if hashlib.sha256(Path(settings[key]).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Cost input changed: {key}")
    config = UnifiedPlannerConfig(**receipt["config"])
    mirror, candidate = make_solvers(config, settings)
    paths = sorted((args.worker_directory / "snapshots").glob("*.pkl"))
    if not paths:
        raise ValueError("No captured snapshots")
    with args.output.open("x") as stream:
        for path in paths:
            # These pickle files must be the locally captured, trusted jobs.
            payload = path.read_bytes()
            job = pickle.loads(payload)
            job["_shadow_submitted_at"] = time.perf_counter()
            before = pickle.dumps(job, protocol=5)
            result = evaluate_job(job, mirror, candidate)
            result.update(offline_replay=True, input_sha256=hashlib.sha256(payload).hexdigest(),
                          input_unchanged=before == pickle.dumps(job, protocol=5))
            if not result["input_unchanged"] or (result["type"] != "shadow_rejected" and any(
                    not result[name]["feasible"] or result[name]["score_errors"]
                    for name in ("mirror", "candidate"))):
                raise AssertionError(f"Invalid shadow evaluation: {path}")
            stream.write(json.dumps(result) + "\n")
    print(f"Replayed {len(paths)} frozen snapshots; active lifecycle untouched")


if __name__ == "__main__":
    main()
