"""Verify isolated restored sources and emit a server recipe, without serving."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

sys.dont_write_bytecode = True


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_file(workspace, relative):
    path = workspace / relative
    if not path.is_file() or not path.resolve().is_relative_to(workspace):
        raise RuntimeError(f"Restored dependency missing or escapes workspace: {relative}")
    for parent in (path, *path.parents):
        if parent == workspace:
            break
        if parent.is_symlink():
            raise RuntimeError(f"Restored dependency uses a symlink: {parent}")
    return path


def relocated(value, original, workspace):
    if value == original:
        return str(workspace)
    if value.startswith(original + "/"):
        return str(workspace / value[len(original) + 1:])
    return value


def verify(checkpoint, workspace, output):
    checkpoint, workspace = checkpoint.resolve(), workspace.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    original = manifest["recorded_workspace"]
    if workspace == Path(original).resolve():
        raise RuntimeError("Isolation verification cannot target active workspace")
    tool = checkpoint / "tools/restore_deferix_checkpoint.py"
    result = subprocess.run([sys.executable, "-B", str(tool), "--checkpoint", str(checkpoint),
                             "--workspace", str(workspace), "--verify"],
                            capture_output=True, text=True, check=True)
    restore_report = json.loads(result.stdout)
    for key, prefix in (("payload_sha256", ""), ("engine_source_sha256", "main_lib/sglang/")):
        for relative, expected in manifest[key].items():
            if sha(local_file(workspace, prefix + relative)) != expected:
                raise RuntimeError(f"Restored bytes differ: {relative}")
    launcher_relative = manifest["entrypoint"]
    launcher = local_file(workspace, launcher_relative)
    module = runpy.run_path(str(launcher), run_name="checkpoint_source_audit")
    if Path(module["ROOT"]) != workspace:
        raise RuntimeError("Launcher resolved the active workspace")
    for name in ("BASELINE_SOURCE", "CURRENT_SOURCE"):
        path = Path(module[name])
        local_file(workspace, str(path.relative_to(workspace)))
    old, new = module["audited_codes"]()
    if old.co_name != "group_rows" or new.co_name != "group_rows":
        raise RuntimeError("Wrong effective method")
    launch = json.loads((checkpoint / "launch.json").read_text())
    argv = [relocated(item, original, workspace) for item in launch["argv"]]
    environment = {key: relocated(value, original, workspace)
                   for key, value in launch["environment"].items()}
    if argv[1] != str(launcher) or environment["PYTHONPATH"] != str(workspace / "main_lib/sglang/python"):
        raise RuntimeError("Launch source root mismatch")
    flags = {"--group-rows-key-rebind": "off", "--records-check-mode": "off",
             "--native-information-reuse": "on", "--native-information-features": "all",
             "--cross-transaction-group-rows": "on", "--ready-prefix-inheritance": "on",
             "--native-sequence-identity": "on", "--lightweight-withdraw-delta": "on",
             "--lightweight-split-publish": "on", "--withdraw-fact-count-fix": "on",
             "--boundary-identity-reuse": "on", "--candidate-maintenance": "lazy",
             "--planner-execution": "async", "--convreplay-state-capture": "leftsnap"}
    for flag, expected in flags.items():
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != expected:
            raise RuntimeError(f"Selected control changed: {flag}")
    for key in ("FACTOR_AWARE_RECOVERY_COST", "PREFILL_CHUNK_COST", "FACTOR_CHAIN_COST"):
        local_file(workspace, str(Path(environment[key]).relative_to(workspace)))
    cost = Path(argv[argv.index("--convreplay-online-ab-cost-path") + 1])
    local_file(workspace, str(cost.relative_to(workspace)))
    config = json.loads((checkpoint / "evidence/configuration.json").read_text())
    workload = local_file(workspace, str(Path(config["input"]).relative_to(original)))
    if sha(workload) != config["input_sha256"]:
        raise RuntimeError("Workload differs from selected run")
    # Outputs/caches must be local and fresh; never recreate a historical output.
    future = workspace / "codex_coding/results/v0.1.20.66/future_selected_baseline"
    environment["LIFECYCLE_OUTPUT"] = str(future / "state_plain")
    environment["TRITON_CACHE_DIR"] = str(workspace / "compiler_cache/cachem")
    if any(value.startswith(original + "/")
           and not value.startswith(str(workspace) + "/")
           for value in [*argv, *environment.values()]):
        raise RuntimeError("Relocated launch still references original workspace")
    recipe = dict(argv=argv, environment=environment, cwd=str(workspace),
                  workload=str(workload), arrival_contract=str(checkpoint / "evidence/arrival_contract.json"),
                  clear_inherited_environment_prefixes=["DEFERIX_", "FULL_FACTOR_", "FACTOR_", "LIFECYCLE_"],
                  constraints="Do not execute before reviewing GPU/port availability; create output/cache directories; "
                              "supply the frozen arrival sequence through a reviewed client driver. "
                              "No new E2E or runtime bootstrap has been performed.")
    output.mkdir(parents=True)
    (output / "relocated_server_launch.json").write_text(json.dumps(recipe, indent=2) + "\n")
    report = dict(ok=True, source_restore=restore_report, historical_method_authenticated=True,
                  baseline_method_sha256=sha(Path(module["BASELINE_SOURCE"])),
                  current_method_sha256=sha(Path(module["CURRENT_SOURCE"])),
                  launcher_root=str(module["ROOT"]), selected_flags=flags,
                  payload_restored_files=len(manifest["payload_sha256"]),
                  engine_verified_files=len(manifest["engine_source_sha256"]),
                  all_manifest_bytes_match=True, no_payload_symlink_escape=True,
                  source_imports_executed="Only stdlib-only GroupRows launcher; bootstrap was not called",
                  serving_started=False, gpu_used=False, performance_verified=False,
                  external_model=argv[argv.index("--model-path") + 1],
                  limits=["Native environment binaries and model weights not bundled",
                          "No full runtime or import-closure execution certification",
                          "Historical experiment runners retain original HEAD/result assertions"])
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    verify(args.checkpoint, args.workspace, args.output)
