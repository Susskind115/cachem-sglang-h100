"""Translate the accepted E2 configuration to the explicit core launcher."""

import argparse
import json
from pathlib import Path
import shlex
import sys

from run_lifecycle_integration_e2 import relocate


ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / "codex_coding/results/v0.1.20.66/e2_lifecycle_20261027_gpu0_3_r1/candidate"
CONTROLS = {
    "--reclaim-policy": "tail8", "--prefill-graph-cap": "8192",
    "--factor-tree-facts": "on", "--factor-coverage-summary": "on",
    "--candidate-maintenance": "lazy", "--factor-reclaim-context": "reuse_candidates_eligible",
    "--linear-state-prior": "tail", "--linear-state-prior-strength": "2.0",
    "--planner-execution": "async", "--boundary-identity-reuse": "on",
    "--records-check-mode": "off", "--native-information-reuse": "on",
    "--native-information-features": "all", "--lightweight-withdraw-delta": "on",
    "--lightweight-split-publish": "on", "--native-sequence-identity": "on",
    "--ready-prefix-inheritance": "on", "--withdraw-fact-count-fix": "on",
    "--cross-transaction-group-rows": "on", "--group-rows-key-rebind": "off",
}


def build(output, *, observe=False):
    config = json.loads((PARENT / "configuration.json").read_text())
    original = json.loads((PARENT / "contract.json").read_text())["workspace"]
    template = relocate(config["launch_templates"]["full_factor"], original, ROOT)
    argv, seen = template["argv"][2:], set()
    serving = []
    while argv:
        item = argv.pop(0)
        if item in CONTROLS:
            if item in seen or not argv or argv.pop(0) != CONTROLS[item]:
                raise ValueError(f"Selected control changed: {item}")
            seen.add(item)
        else:
            serving.append(item)
    if seen != CONTROLS.keys():
        raise ValueError(f"Selected controls missing: {CONTROLS.keys() - seen}")
    serving[serving.index("--port") + 1] = "32540"
    env = template["environment"]
    profile = dict(
        recovery_cost_path=env["FACTOR_AWARE_RECOVERY_COST"],
        prefill_cost_path=env["PREFILL_CHUNK_COST"], chain_cost_path=env["FACTOR_CHAIN_COST"],
        observation_output=str(output / "observations") if observe else None,
        state_prior_mode="tail", state_prior_strength=2.0,
        demand_mode=env["DEFERIX_DEMAND_MODE"],
        demand_strength=float(env["DEFERIX_DEMAND_PRIOR_STRENGTH"]),
        position_bins=int(env["DEFERIX_DEMAND_POSITION_BINS"]),
        length_bins=int(env["DEFERIX_DEMAND_LENGTH_BINS"]),
        local_state_cap=int(env["MEMORY_LOCAL_CAP"]),
        cold_strength=float(env["DEFERIX_COLD_TAIL_STRENGTH"]),
    )
    path = output / "deferix.json"
    command = [sys.executable, "-m", "sglang.launch_deferix", *serving,
               "--deferix-config-path", str(path)]
    environment = {key: env[key] for key in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MAX_JOBS",
                   "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "NO_PROXY", "no_proxy") if key in env}
    environment["PYTHONPATH"] = str(ROOT / "main_lib/sglang/python")
    output.mkdir(parents=True, exist_ok=False)
    path.write_text(json.dumps(profile, indent=2) + "\n")
    (output / "launch.json").write_text(json.dumps(dict(argv=command, environment=environment,
        source_configuration=str(PARENT / "configuration.json"), gpu_started=False), indent=2) + "\n")
    (output / "launch.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\nexec env " +
        " ".join(shlex.quote(key + "=" + value) for key, value in environment.items()) +
        " " + shlex.join(command) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    print(build(args.output.resolve(), observe=args.observe))
