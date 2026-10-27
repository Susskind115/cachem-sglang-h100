"""Preserve U2's external overlay and local evidence alongside the core commit."""

import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "main_lib/sglang"
DEST = CORE / "experimental/deferix/integration/u2_leases"
U1 = CORE / "experimental/deferix/integration/u1_prepare"
RESULTS = ROOT / "codex_coding/results/v0.1.20.66/u2_lease_integration_20261027"
LAUNCHER = "codex_coding/src/v0.1.20.61/launch_full_factor.py"
SUPPORT = (LAUNCHER, *(
    "codex_coding/src/v0.1.20.66/" + name for name in (
        "test_lease_entry_contract.py", "test_lease_factor_differential.py",
        "run_runtime_lease_cpu_regressions.py", "validate_lease_integration.sh",
        "record_lease_integration.py",
    )
))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (DEST / "validation.json").exists():
        raise FileExistsError("Preserve the existing U2 validation record")
    reports = {}
    for name, expected in (("lease_and_prepare", 26), ("runtime_fixture_r2", 74)):
        report = RESULTS / (name + ".xml")
        root = ET.parse(report).getroot()
        cases = list(root.iter("testcase"))
        if len(cases) != expected or any(
            case.find(kind) is not None
            for case in cases for kind in ("failure", "error", "skipped")
        ):
            raise RuntimeError(f"Validation did not pass: {name}")
        reports[name] = dict(tests=len(cases), sha256=sha(report))
    DEST.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for relative in SUPPORT:
        source, target = ROOT / relative, DEST / "support" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative] = sha(target)
        if sha(source) != hashes[relative]:
            raise RuntimeError(f"Source changed during copy: {relative}")
    original = U1 / "support" / LAUNCHER
    (DEST / "external-adapters.diff").write_text("".join(difflib.unified_diff(
        original.read_text().splitlines(keepends=True),
        (ROOT / LAUNCHER).read_text().splitlines(keepends=True),
        fromfile="a/" + LAUNCHER, tofile="b/" + LAUNCHER,
    )))
    evidence = {}
    for source in sorted(RESULTS.iterdir()):
        if source.suffix not in (".xml", ".log"):
            continue
        target = DEST / "evidence" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        evidence[source.name] = sha(target)
    validation = dict(
        stage="U2 explicit lease integration",
        status="local_validation_passed_E2_pending",
        reference_core="87d96fc5a14e8e05a97cbc4cad665668f3a63f53",
        parent_commit=subprocess.check_output(
            ["git", "-C", str(CORE), "rev-parse", "HEAD"], text=True).strip(),
        runtime_sha256=sha(CORE / "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"),
        support_sha256=hashes, reference_launcher_sha256=sha(original),
        reports=reports, evidence_sha256=evidence,
        real_factor_state_checkpoints=9,
        earlier_attempts={
            "runtime_regressions": "Collection failed: upstream test_utils indexes empty CUDA_VISIBLE_DEVICES",
            "runtime_regressions_cpu": "60 passed; 14 fixture failures with no device selected",
            "runtime_regressions_cpu_engine": "60 passed; 14 fixture failures allocating CUDA speculative scratch",
            "runtime_fixture": "Collection failed: test harness restored sys.modules too early; corrected in r2",
        },
        gpu_used=False, e2_completed=False, performance_claim=False,
        accepted_baseline_replaced=False,
    )
    for target in (DEST / "validation.json", RESULTS / "summary.json"):
        target.write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(dict(status=validation["status"], reports=reports,
                          support_files=len(hashes)), indent=2))


if __name__ == "__main__":
    main()
