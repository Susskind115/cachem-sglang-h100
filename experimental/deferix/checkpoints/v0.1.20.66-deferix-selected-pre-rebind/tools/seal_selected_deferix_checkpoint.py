"""Attach preservation evidence and build a self-contained source recovery pack."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET

from save_selected_deferix_checkpoint import ROOT, ENGINE, DEST, OUT, NAME, copy, git, sha, write


def main():
    archive = OUT / (NAME + "-recovery.tar.gz")
    if archive.exists() or git("ls-files", "--", str(DEST.relative_to(ENGINE))).strip():
        raise RuntimeError("Checkpoint already sealed or tracked")
    validation = json.loads((OUT / "restore_validation/validation.json").read_text())
    if not validation["ok"] or not validation["all_manifest_bytes_match"]:
        raise RuntimeError("Isolated validation is not complete")
    bundle = OUT / "engine.bundle"
    bundle_check = subprocess.run(["git", "-C", str(ENGINE), "bundle", "verify", str(bundle)],
                                  capture_output=True, text=True, check=True)
    (OUT / "bundle-verification.txt").write_text(bundle_check.stdout + bundle_check.stderr)
    test_cmd = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                str(DEST / "tools/test_restore_deferix_checkpoint.py"),
                "--junitxml", str(OUT / "restore-tool-tests.xml")]
    tests = subprocess.run(test_cmd, capture_output=True, text=True)
    (OUT / "restore-tool-tests.log").write_text(tests.stdout + tests.stderr)
    tests.check_returncode()
    suites = ET.parse(OUT / "restore-tool-tests.xml").getroot().findall("testsuite")
    if sum(int(item.attrib["tests"]) for item in suites) != 64:
        raise RuntimeError("Unexpected restoration test count")
    for name in ("bundle-verification.txt", "restore-tool-tests.xml", "restore-tool-tests.log"):
        copy(OUT / name, DEST / "evidence/preservation" / name)
    copy(OUT / "restore_validation/validation.json", DEST / "validation.json")
    copy(OUT / "restore_validation/relocated_server_launch.json", DEST / "evidence/preservation/relocated_server_launch.json")
    copy(OUT / "restore_backup/manifest.json", DEST / "evidence/preservation/restore-operation.json")
    copy(Path(__file__), DEST / "tools" / Path(__file__).name)
    manifest = json.loads((DEST / "manifest.json").read_text())
    core_commit = manifest["engine_base_commit"]
    workspace = OUT / "isolated_workspace"
    commands = dict(
        capture=[sys.executable, "-B", "codex_coding/src/v0.1.20.66/save_selected_deferix_checkpoint.py", "capture"],
        package=[sys.executable, "-B", "codex_coding/src/v0.1.20.66/save_selected_deferix_checkpoint.py", "package"],
        clone=["git", "clone", "--no-checkout", str(bundle), str(workspace / "main_lib/sglang")],
        checkout=["git", "-C", str(workspace / "main_lib/sglang"), "checkout", "--detach", core_commit],
        restore=[sys.executable, "-B", str(OUT / "isolated_checkpoint/tools/restore_deferix_checkpoint.py"),
                 "--checkpoint", str(OUT / "isolated_checkpoint"), "--workspace", str(workspace),
                 "--restore", "--backup", str(OUT / "restore_backup")],
        verify=[sys.executable, "-B", str(OUT / "isolated_checkpoint_r2/tools/verify_selected_deferix_restore.py"),
                "--checkpoint", str(OUT / "isolated_checkpoint_r2"), "--workspace", str(workspace),
                "--output", str(OUT / "restore_validation")],
        tests=test_cmd,
        failures=[dict(command="unittest discovery of pytest tests", result="0 tests; replaced with pytest, 64 pass"),
                  dict(command="initial isolated verification", result="Substring path guard rejected nested isolated workspace; "
                       "fixed to distinguish the restored root; no source payload changes")])
    write(DEST / "evidence/preservation/commands.json", commands)
    write(DEST / "recovery.json", dict(
        engine_commit=core_commit, bundle_name="engine.bundle", bundle_sha256=sha(bundle),
        bundle_complete_history=True, bundle_bytes=bundle.stat().st_size,
        archive_name=archive.name, archive_location=str(archive),
        source_restore_verified=True, gpu_e2e_verified=False,
        warning="Bundle and checkpoint together restore sources; model weights and native environment remain external."))
    readme = DEST / "README.md"
    readme.write_text(readme.read_text() + f"""
## Standalone recovery commands

Extract `{archive.name}` into a recovery-material directory; it contains
`engine.bundle` and `{NAME}/`. Choose a NEW `restore_root` directory. Then:

```sh
git clone /path/to/recovery-material/engine.bundle "$restore_root/main_lib/sglang"
git -C "$restore_root/main_lib/sglang" checkout --detach {core_commit}
python /path/to/recovery-material/{NAME}/tools/restore_deferix_checkpoint.py \\
  --checkpoint /path/to/recovery-material/{NAME} --workspace "$restore_root" \\
  --restore --backup /path/to/new-restore-backup
python /path/to/recovery-material/{NAME}/tools/verify_selected_deferix_restore.py \\
  --checkpoint /path/to/recovery-material/{NAME} --workspace "$restore_root" \\
  --output /path/to/new-verification-output
```

These commands do not launch a server. The complete Git bundle was cloned into an
independent repository (no worktree or object alternates), and all 3518 pinned
files matched after restoration. The restore tool's 64 tests passed. Exact
commands and initial verification-tool failures are retained in
`evidence/preservation/commands.json`. The relocated server recipe preserves
serving flags but is not a complete benchmark runner; it still requires a
reviewed client using the preserved arrival schedule and resource preflight.
""")
    manifest["ancillary_sha256"] = {str(p.relative_to(DEST)): sha(p) for p in DEST.rglob("*")
                                    if p.is_file() and p.name != "manifest.json"
                                    and not p.is_relative_to(DEST / "payload")}
    # Include ancillary manifests with other names/locations as well.
    manifest["ancillary_sha256"].update({str(p.relative_to(DEST)): sha(p) for p in DEST.rglob("manifest.json")
                                        if p != DEST / "manifest.json" and not p.is_relative_to(DEST / "payload")})
    write(DEST / "manifest.json", manifest)
    command = ["tar", "-czf", str(archive), "-C", str(OUT), "engine.bundle",
               "-C", str(DEST.parent), NAME]
    subprocess.run(command, check=True)
    expected = {"engine.bundle": sha(bundle)}
    expected.update({NAME + "/" + str(p.relative_to(DEST)): sha(p)
                     for p in DEST.rglob("*") if p.is_file()})
    seen = set()
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.isdir():
                continue
            if not member.isfile() or member.name not in expected or member.name in seen:
                raise RuntimeError(f"Unexpected recovery archive member: {member.name}")
            seen.add(member.name)
            digest = hashlib.sha256()
            with stream.extractfile(member) as content:
                for chunk in iter(lambda: content.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected[member.name]:
                raise RuntimeError(f"Archive member differs: {member.name}")
    if seen != set(expected):
        raise RuntimeError("Missing recovery archive members")
    receipt = dict(ok=True, engine_commit=core_commit, checkpoint=str(DEST),
                   checkpoint_manifest_sha256=sha(DEST / "manifest.json"),
                   archive=str(archive), archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
                   archive_verified_files=len(seen), bundle_sha256=sha(bundle),
                   restored_payload_files=492, verified_core_files=3026, restore_tests_passed=64,
                   gpu_used=False, e2e_run=False)
    write(OUT / "recovery_receipt.json", receipt)
    (OUT / "SHA256SUMS").write_text(f"{sha(bundle)}  engine.bundle\n{sha(archive)}  {archive.name}\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
