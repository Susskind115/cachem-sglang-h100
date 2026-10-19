"""Preserve the measured external serving sources in the engine repository."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "main_lib/sglang"
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
DEST = ENGINE / "experimental/deferix/checkpoints/v0.1.20.62-ar32"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(destination):
    manifest = json.loads((destination / "manifest.json").read_text())
    for relative, expected in manifest["payload_sha256"].items():
        path = destination / "payload" / relative
        data = path.read_bytes()
        assert sha(data) == expected, relative
        if path.suffix == ".py":
            ast.parse(data,filename=str(path))
    for relative, expected in manifest["engine_source_sha256"].items():
        assert sha((ENGINE / relative).read_bytes()) == expected, relative
    print(json.dumps(dict(verified=True,payload_files=len(manifest["payload_sha256"]),
                          engine_files=len(manifest["engine_source_sha256"]))))


def main():
    config_path = RESULTS / "custom_ar32_ttft_r1/configuration.json"
    config = json.loads(config_path.read_text())
    evidence_path = RESULTS / "custom_ar32_ttft_r1/analysis/summary.json"
    evidence = json.loads(evidence_path.read_text())
    accepted = json.loads((RESULTS / "custom_ar32_serving_acceptance_r1/configuration.json").read_text())
    head = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ENGINE,text=True).strip()
    assert head == config["engine"]["head"]
    assert not subprocess.check_output(["git","diff","--name-only","HEAD"],cwd=ENGINE)
    payload, engine_files, external = {}, {}, {}
    for name, expected in config["source_hashes"].items():
        path = Path(name)
        data = path.read_bytes()
        assert sha(data) == expected, name
        if path.is_relative_to(ENGINE):
            engine_files[str(path.relative_to(ENGINE))] = expected
        elif path.is_relative_to(ROOT / "codex_coding/src") or path.name in (
            "planning_fast.json","prefill_cost.json","restore_cost.json","recovery_cost.json"):
            payload[str(path.relative_to(ROOT))] = data
        else:
            external[str(path)] = expected
    # Preserve the new launch tests and measurement analyzer alongside frozen inputs.
    for name in ("test_custom_ar32_serving_launch.py","test_custom_ar32_config.py",
                 "analyze_custom_ar32_ttft.py","checkpoint_ar32_version.py"):
        path = Path(__file__).with_name(name)
        payload[str(path.relative_to(ROOT))] = path.read_bytes()
    manifest = dict(schema_version=1,engine_base_commit=head,development="v0.1.20.62",
        description="Measured Full Factor default: tail8, 6K/8K prefill graphs, 32MiB pull AR for graph and eager, ordinary eager Factor capture.",
        entrypoint="codex_coding/src/v0.1.20.62/launch_reclaim_strategy_confirmation.py",
        payload_sha256={name:sha(data) for name,data in sorted(payload.items())},
        engine_source_sha256=engine_files,external_runtime_and_measurement_inputs=external,
        evidence={str(config_path):sha(config_path.read_bytes()),str(evidence_path):sha(evidence_path.read_bytes())},
        measured_configuration=dict(model=config["model"],tp=4,gpus=[4,5,6,7],rate=8,
            rounds=3,requests_per_round=132,state_capacity=16,factor_tokens=32768,kv_tokens=524288),
        measured_metrics=evidence["current"],
        limits=["This commits a workspace-relative source checkpoint, not a migration of the active runtime.",
                "Models, raw request data and historical measurement artifacts remain external and hash-referenced.",
                "No documentation-project commit, remote push, or runtime behavior change is part of this checkpoint."])
    DEST.mkdir(parents=True,exist_ok=False)
    for name,data in sorted(payload.items()):
        target = DEST / "payload" / name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
    (DEST / "manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    launch = {key:accepted["template"][key] for key in ("argv","environment")}
    (DEST / "launch.json").write_text(json.dumps(launch,indent=2,allow_nan=False)+"\n")
    (DEST / "README.md").write_text(
        "# Deferix v0.1.20.62 AR32 checkpoint\n\n"
        "This checkpoint preserves the measured serving source files that live outside the engine Git repository. "
        "The active entrypoint remains the workspace launch_reclaim_strategy_confirmation.py; this directory is not a second runtime.\n\n"
        "The payload mirrors workspace-relative paths. manifest.json binds every payload file to its SHA256, "
        "pins the engine base and tracked execution sources, and references external inputs. "
        "launch.json records the accepted ordinary serving command and environment. "
        "Restoring a version means restoring this payload to its recorded workspace layout with the pinned engine code; "
        "model weights and raw measurement inputs are not bundled.\n\n"
        "Defaults: tail8 sequential reclamation; prefill buckets through8192 including6144; V2 pull workspace and "
        "graph/eager admission32MiB. --custom-ar-pull-mib 16 selects the previous communication policy. "
        "Ordinary eager captures Full Factor. No frozen-batch, dual-graph, or precision-probe hooks are enabled.\n\n"
        "Validation before checkpoint:29 launch/config CPU tests and three ordinary132-request serving runs. "
        "Pooled mean TTFT156.998ms, P50126.972ms, P99543.981ms; no universal precision or stable speedup claim.\n\n"
        "Verify with the included checkpoint_ar32_version.py --verify CHECKPOINT_DIRECTORY from the original workspace.\n")
    verify(DEST)
    print(DEST)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    verify(args.verify) if args.verify else main()
