"""Save U5 aliases, provenance and verification evidence with the core code."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "main_lib/sglang"
RESULTS = ROOT / "codex_coding/results/v0.1.20.66/u5_stable_modules_20261027"
DEST = CORE / "experimental/deferix/integration/u5_modules"
SCRIPTS = (
    "inventory_factor_modules.py", "migrate_factor_modules.py", "migrate_group_rows_reference.py",
    "prepare_factor_module_reference.py", "test_factor_module_contract.py",
    "test_factor_module_identity.py", "test_factor_module_differential.py",
    "check_factor_source_assertion.py", "validate_factor_modules.sh", "record_factor_modules.py",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (DEST / "validation.json").exists():
        raise FileExistsError("Preserve existing U5 receipt")
    reports = {}
    for path in sorted((RESULTS / "final").rglob("*.xml")):
        cases = list(ET.parse(path).getroot().iter("testcase"))
        assert cases and not any(case.find(kind) is not None for case in cases
                                 for kind in ("failure", "error", "skipped")), path
        reports[str(path.relative_to(RESULTS))] = dict(tests=len(cases), sha256=sha(path))
    assert len(reports) == 11, reports
    differential = json.loads((RESULTS / "differential_r6/summary.json").read_text())
    assert differential["status"] == "pass"
    known = json.loads((RESULTS / "preexisting_source_assertion.json").read_text())
    assert known["pre_migration_assertion_failed"] and known["relocated_ast_equal"]
    modules = json.loads((RESULTS / "dependencies.json").read_text())["modules"]
    support = [row["path"] for row in modules.values()]
    support += ["codex_coding/src/v0.1.20.65/launch_group_rows_key_rebind_e2e.py",
                "codex_coding/src/v0.1.20.65/test_group_rows_key_rebind_e2e.py"]
    support += ["codex_coding/src/v0.1.20.66/" + name for name in SCRIPTS]
    support += [str((RESULTS / name).relative_to(ROOT)) for name in
                ("dependencies.json", "migration.json", "preexisting_source_assertion.json")]
    hashes = {}
    for relative in support:
        source, target = ROOT / relative, DEST / "support" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative] = sha(target)
        assert sha(source) == hashes[relative]
    with tarfile.open(DEST / "source_before.tar.gz", "w:gz") as archive:
        for path in sorted((RESULTS / "source_before").rglob("*.py")):
            archive.add(path, arcname=str(path.relative_to(RESULTS)), recursive=False)
    evidence = list((RESULTS / "final").rglob("*.log")) + list((RESULTS / "final").rglob("*.xml"))
    evidence += list(RESULTS.glob("*.log")) + [RESULTS / "reference_sources.json",
        RESULTS / "preexisting_source_assertion.json", RESULTS / "differential_r6/summary.json"]
    evidence_hashes = {}
    for path in evidence:
        relative = path.relative_to(RESULTS)
        target = DEST / "evidence" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        evidence_hashes[str(relative)] = sha(target)
    import_audits = {}
    for path in sorted((RESULTS / "differential_r6").glob("*.imports.json")):
        report = json.loads(path.read_text())
        assert report["escaped"] == []
        import_audits[path.name] = dict(sources=len(report["sources"]), escaped=[], sha256=sha(path))
    assert len(import_audits) == 6
    package = CORE / "python/sglang/srt/mem_cache/full_factor"
    validation = dict(
        unit="U5 stable Full Factor implementations", status="local_validation_passed_E3_pending",
        parent_commit=subprocess.check_output(["git", "-C", str(CORE), "rev-parse", "HEAD"], text=True).strip(),
        modules=33, selected_pre_rebind_method_separate=True,
        source_before_archive_sha256=sha(DEST / "source_before.tar.gz"),
        core_sources={str(p.relative_to(CORE)): sha(p) for p in sorted(package.glob("*")) if p.is_file()},
        support_sha256=hashes, reports=reports, evidence_sha256=evidence_hashes,
        differential=differential, import_audits=import_audits, known_historical_test=known,
        gpu_used=False, e2_parent_accepted_by_user=True, e3_completed=False,
        accepted_baseline_replaced=False, performance_claim=False,
    )
    for target in (DEST / "validation.json", RESULTS / "summary.json"):
        target.write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(dict(status=validation["status"], reports=reports,
                          differential=differential), indent=2))


if __name__ == "__main__":
    main()
