"""Freeze and package the selected pre-rebind Deferix without running serving."""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(os.path.abspath(__file__)).parents[3]
ENGINE = ROOT / "main_lib/sglang"
BASE = ROOT / "codex_coding/results/v0.1.20.65/pre_rebind_replay_e2e_20261023_r1/baseline"
NAME = "v0.1.20.66-deferix-selected-pre-rebind"
DEST = ENGINE / "experimental/deferix/checkpoints" / NAME
OUT = ROOT / "codex_coding/results/v0.1.20.66/checkpoint_selected_pre_rebind_20261026"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ENGINE), *args])


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if sha(source) != sha(target):
        raise RuntimeError(f"Copy changed: {source}")


def capture():
    if OUT.exists() or DEST.exists():
        raise FileExistsError("Preserve existing checkpoint/capture; no overwrite")
    config = json.loads((BASE / "configuration.json").read_text())
    entries, drift = {}, []
    for absolute, expected in config["source_hashes"].items():
        relative = str(Path(absolute).relative_to(ROOT))
        source = BASE / "sources" / relative
        if sha(source) != expected:
            raise RuntimeError(f"Frozen baseline corrupted: {relative}")
        current = ROOT / relative
        actual = sha(current) if current.is_file() else None
        if actual != expected:
            drift.append(dict(path=relative, current=actual, selected=expected))
        entries[relative] = expected
    core_drift = [row for row in drift if row["path"].startswith("main_lib/sglang/")]
    if core_drift:
        raise RuntimeError(f"Core differs from selected baseline: {core_drift}")
    if git("diff", "--cached", "--name-only").strip():
        raise RuntimeError("Existing staged changes need separate review")
    patch = git("diff", "--binary", "HEAD")
    if hashlib.sha256(patch).hexdigest() != config["engine_tracked_diff_sha256"]:
        raise RuntimeError("Tracked core patch differs from selected baseline")
    changed = git("diff", "--name-only", "HEAD").decode().splitlines()
    untracked = git("ls-files", "--others", "--exclude-standard").decode().splitlines()
    for relative in changed + untracked:
        if "main_lib/sglang/" + relative not in entries:
            raise RuntimeError(f"Unreviewed core file: {relative}")
    OUT.mkdir(parents=True)
    (OUT / "engine-before.patch").write_bytes(patch)
    for relative in changed + untracked:
        copy(ENGINE / relative, OUT / "core-before" / relative)
    for relative in entries:
        copy(BASE / "sources" / relative, OUT / "selected-sources" / relative)
    packages = sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                      if d.metadata["Name"])
    write(OUT / "environment-current.json", dict(
        captured_at=datetime.now(timezone.utc).isoformat(), python=sys.executable,
        python_version=sys.version, packages=packages,
        note="Current environment inventory, not a historical environment equality certificate"))
    subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], check=True,
                   stdout=(OUT / "pip-freeze-current.txt").open("w"))
    evidence = ["configuration.json", "command.json", "arrival_contract.json", "engine.patch",
                "profile_contract.json", "model_location_receipt.json", "status.json"]
    for name in evidence:
        copy(BASE / name, OUT / "evidence" / name)
    lane = "rate8/full_factor_r1/state_plain"
    for name in ["server/launch.json", "requests.json", "status.json"] + [
            f"memory_rank{rank}_{phase}.json" for rank in range(4) for phase in ("start", "stop")]:
        copy(BASE / lane / name, OUT / "evidence" / "runtime" / name)
    copy(BASE.parent / "analysis/findings.md", OUT / "evidence/findings.md")
    write(OUT / "capture.json", dict(
        name=NAME, selected_run=str(BASE), prior_engine_commit=git("rev-parse", "HEAD").decode().strip(),
        source_sha256=entries, working_source_drift=drift,
        commit_paths=changed + untracked, core_matches_selected=True,
        tracked_patch_sha256=hashlib.sha256(patch).hexdigest(),
        scope="Preserve selected baseline; no new optimization, serving, or performance claim"))
    print(json.dumps(dict(capture=str(OUT), sources=len(entries), drift=drift,
                         commit_paths=changed + untracked), indent=2))


def package():
    receipt = json.loads((OUT / "capture.json").read_text())
    if DEST.exists():
        raise FileExistsError(DEST)
    if git("status", "--porcelain").strip():
        raise RuntimeError("Commit reviewed core files before packaging")
    core_commit = git("rev-parse", "HEAD").decode().strip()
    expected_paths = set(receipt["commit_paths"])
    actual_paths = set(git("diff", "--name-only", receipt["prior_engine_commit"], core_commit).decode().splitlines())
    if actual_paths != expected_paths:
        raise RuntimeError("Core commit paths differ from reviewed capture")
    for relative in expected_paths:
        if sha(ENGINE / relative) != sha(OUT / "core-before" / relative):
            raise RuntimeError(f"Core changed during preservation: {relative}")
    DEST.mkdir(parents=True)
    payload, core = {}, {}
    for relative, expected in receipt["source_sha256"].items():
        frozen = OUT / "selected-sources" / relative
        if sha(frozen) != expected:
            raise RuntimeError(f"Pre-commit capture changed: {relative}")
        if relative.startswith("main_lib/sglang/"):
            local = relative.removeprefix("main_lib/sglang/")
            if sha(ENGINE / local) != expected:
                raise RuntimeError(f"Committed core does not match baseline: {local}")
            core[local] = expected
        else:
            copy(frozen, DEST / "payload" / relative)
            payload[relative] = expected
    config = json.loads((BASE / "configuration.json").read_text())
    workload = Path(config["input"])
    relative = str(workload.relative_to(ROOT))
    if sha(workload) != config["input_sha256"]:
        raise RuntimeError("Selected workload changed")
    copy(workload, DEST / "payload" / relative)
    payload[relative] = sha(workload)
    for source in (OUT / "evidence").rglob("*"):
        if source.is_file():
            copy(source, DEST / "evidence" / source.relative_to(OUT / "evidence"))
    for name in ("environment-current.json", "pip-freeze-current.txt", "capture.json", "engine-before.patch"):
        copy(OUT / name, DEST / name)
    for name in ("restore_deferix_checkpoint.py", "test_restore_deferix_checkpoint.py"):
        copy(ROOT / "codex_coding/src/v0.1.20.62" / name, DEST / "tools" / name)
    for name in ("save_selected_deferix_checkpoint.py", "verify_selected_deferix_restore.py"):
        copy(ROOT / "codex_coding/src/v0.1.20.66" / name, DEST / "tools" / name)
    write(DEST / "restore-map.json", {p: dict(sha256=h, source="selected run source snapshot")
                                      for p, h in payload.items()})
    launch = json.loads((DEST / "evidence/runtime/server/launch.json").read_text())
    write(DEST / "launch.json", {k: launch[k] for k in ("argv", "environment")})
    (DEST / "README.md").write_text(f"""# Selected pre-rebind Deferix checkpoint

Development: v0.1.20.66. Selected measurement: 2026-10-23, mean TTFT 107.620 ms.
Core commit: `{core_commit}`. This is a preservation commit, not an optimization.
The source/configuration can be restored; latency and numerical equivalence are
not guaranteed by a checkpoint. No new serving measurement was performed.

## Contents and identity

`payload/` preserves the selected external source bytes, cost tables, workload,
and the historical GroupRows method required by key-rebind OFF. Cross-transaction
GroupRows remains ON. Native information all, uint32 identities, boundary reuse,
READY inheritance and lightweight withdraw/split/publish remain ON; heavy records
scope and native-tree no-hash remain OFF. `evidence/` preserves the actual launch,
arrival contract, measurements and four-rank configuration receipts.

Core files are provided by the pinned commit. An independent full-history Git
bundle and a complete recovery archive are saved alongside the validation results
under `{OUT}`. They permit recovery without this original Git repository.
Model weights, native binaries, Conda environment and compiler caches are external.
Environment files describe the environment at preservation time, not a historical
environment match. All source files are checksummed in `manifest.json`.

## Restore in a new workspace

Clone the independent `engine.bundle` into `<workspace>/main_lib/sglang`, then
checkout the pinned commit in detached mode. Use an empty workspace, not the
active development tree. Run this checkpoint's existing guarded restore tool:

```sh
python tools/restore_deferix_checkpoint.py --help
```

The tool verifies the core and payload before applying external files. It does
not checkout Git, restore model weights, or launch serving. The validation receipt
contains the exact exercised restore command and paths.

`verify_selected_deferix_restore.py` verifies restored hashes, authenticates the
old/new GroupRows method, and writes a relocated server launch description without
executing it. Source bytes stay unchanged. The archived historical experiment
runners retain old result/HEAD assertions and are evidence, not a portable rerun
entrypoint. For future E2E use the restored serving entrypoint and frozen workload
and arrival contract, after separately reviewing resources and the client driver.

This checkpoint is immutable baseline material. Develop in a separate checkout;
do not point baseline imports at the active workspace. Do not overwrite evidence.
""")
    ancillary = {str(p.relative_to(DEST)): sha(p) for p in DEST.rglob("*")
                 if p.is_file() and not p.is_relative_to(DEST / "payload")}
    manifest = dict(schema_version=2, name=NAME, status="selected_baseline_preserved",
                    engine_base_commit=core_commit, engine_source_sha256=core,
                    payload_sha256=payload, ancillary_sha256=ancillary,
                    entrypoint="codex_coding/src/v0.1.20.65/launch_group_rows_key_rebind_e2e.py",
                    recorded_workspace=str(ROOT), selected_run=str(BASE),
                    external_requirements=dict(model_weights_bundled=False, native_dependencies_bundled=False),
                    created_at_utc=datetime.now(timezone.utc).isoformat())
    write(DEST / "manifest.json", manifest)
    print(json.dumps(dict(checkpoint=str(DEST), core_commit=core_commit,
                         engine_files=len(core), payload_files=len(payload)), indent=2))


def refresh_tools():
    """Update only unsealed checkpoint tooling; selected business bytes stay fixed."""
    tracked = git("ls-files", "--", str(DEST.relative_to(ENGINE))).strip()
    if tracked:
        raise RuntimeError("Cannot update an already tracked/sealed checkpoint")
    manifest = json.loads((DEST / "manifest.json").read_text())
    for name in ("save_selected_deferix_checkpoint.py", "verify_selected_deferix_restore.py"):
        copy(ROOT / "codex_coding/src/v0.1.20.66" / name, DEST / "tools" / name)
        manifest["ancillary_sha256"]["tools/" + name] = sha(DEST / "tools" / name)
    write(DEST / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "package", "refresh-tools"))
    args = parser.parse_args()
    {"capture": capture, "package": package, "refresh-tools": refresh_tools}[args.phase]()
