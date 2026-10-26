"""Version the U1 external adapter changes and local validation with the core."""

import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "main_lib/sglang"
DEST = ENGINE / "experimental/deferix/integration/u1_prepare"
CHECKPOINT = ENGINE / "experimental/deferix/checkpoints/v0.1.20.66-deferix-selected-pre-rebind"
RESULTS = ROOT / "codex_coding/results/v0.1.20.66/u1_prepare_integration_20261026"
PRODUCTION = (
    "codex_coding/src/v0.1.20.61/launch_full_factor.py",
    "codex_coding/src/v0.1.20.62/launch_deferix_timing_probe.py",
)
SUPPORT = PRODUCTION + (
    "codex_coding/src/v0.1.20.62/test_state_capture_probe.py",
    "codex_coding/src/v0.1.20.62/test_full_factor_eager_capture.py",
    "codex_coding/src/v0.1.20.62/test_deferix_timing_probe.py",
    "codex_coding/src/v0.1.20.65/test_factor_coarse_management_probe.py",
    "codex_coding/src/v0.1.20.65/test_source_mapped_management_probe.py",
    "codex_coding/src/v0.1.20.66/test_prepare_entry_contract.py",
    "codex_coding/src/v0.1.20.66/test_prepare_factor_differential.py",
    "codex_coding/src/v0.1.20.66/check_native_tree_preexisting_failure.py",
    "codex_coding/src/v0.1.20.66/record_prepare_integration.py",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError("Preserve existing U1 record")
    reports = {}
    for name in ("initial_regressions", "prepare_regressions", "probe_regressions",
                 "entry_and_timing", "pressure_differential", "final_bootstrap"):
        path = RESULTS / (name + ".xml")
        root = ET.parse(path).getroot()
        cases = list(root.iter("testcase"))
        failures = []
        for case in cases:
            for failure in (*case.findall("failure"), *case.findall("error")):
                failures.append(dict(test=case.attrib["name"], detail=failure.text))
        if failures and not (name == "prepare_regressions" and len(failures) == 1
                             and failures[0]["test"] == "test_real_factor_restore_uses_ready_native_source_and_promotes_without_hash"
                             and "unexpected keyword argument 'integer_tokens'" in failures[0]["detail"]):
            raise RuntimeError(f"Unresolved validation failure: {name}")
        reports[name] = dict(testcases=len(cases), failures=failures, sha256=sha(path))
    known = json.loads((RESULTS / "preexisting_native_failure.json").read_text())
    if known["reproduced_with_frozen_state_entry"] is not True:
        raise RuntimeError("Known unrelated failure was not isolated")
    mapped = json.loads((RESULTS / "source_mapped/run_0001/summary.json").read_text())
    if mapped["success"] is not True:
        raise RuntimeError("Source-mapped probe regression failed")
    DEST.mkdir(parents=True)
    hashes = {}
    for relative in SUPPORT:
        source, destination = ROOT / relative, DEST / "support" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[relative] = sha(destination)
        if hashes[relative] != sha(source):
            raise RuntimeError(f"Source changed while copying: {relative}")
    patches, baseline_hashes = [], {}
    for relative in PRODUCTION:
        original = CHECKPOINT / "payload" / relative
        baseline_hashes[relative] = sha(original)
        patches.extend(difflib.unified_diff(original.read_text().splitlines(keepends=True),
                                           (ROOT / relative).read_text().splitlines(keepends=True),
                                           fromfile="a/" + relative, tofile="b/" + relative))
    (DEST / "external-adapters.diff").write_text("".join(patches))
    validation = dict(
        stage="U1 prepare integration", status="local_validation_passed_E1_pending",
        reference_core_commit="18de4791e2c6a660bc4fb44e5bf43a8c8bdc5a9b",
        parent_commit=subprocess.check_output(["git", "-C", str(ENGINE), "rev-parse", "HEAD"], text=True).strip(),
        reports=reports, source_mapped_probe_regression=mapped,
        known_disabled_native_tree_failure=known,
        support_sha256=hashes, external_baseline_sha256=baseline_hashes,
        gpu_used=False, e2e_completed=False, performance_claim=False,
        accepted_baseline_replaced=False,
    )
    for target in (DEST / "validation.json", RESULTS / "summary.json"):
        target.write_text(json.dumps(validation, indent=2) + "\n")
    for name in reports:
        shutil.copy2(RESULTS / (name + ".xml"), DEST / (name + ".xml"))
    shutil.copy2(RESULTS / "pressure_differential.log", DEST / "pressure_differential.txt")
    shutil.copy2(RESULTS / "source_mapped/run_0001/summary.json", DEST / "source_mapped_summary.json")
    (DEST / "README.md").write_text("""# U1: explicit Full Factor prepare entry

Status: local CPU validation passed; E1 original-load serving validation pending.
The accepted pre-rebind baseline is unchanged. This is a structural change, not
a performance optimization or full-runtime equivalence certification.

The core Runtime now invokes its unchanged State preparation body and then its
attached Full Factor store. The external constructor binds the existing store
only after construction succeeds; it no longer replaces the prepare method.
State normal early returns still proceed to Factor; State exceptions do not.
The timing adapter observes the new private State boundary, keeping State and
Factor spans separate. No new manager, cache, registry, event ledger or GPU
synchronization is introduced. Other initializer/restore/publication hooks are
not yet migrated. Multiple-runtime support is not claimed for those paths.

## Reconstruct this integration revision

Core commit alone is not a complete serving configuration yet. First restore
the selected baseline checkpoint at its pinned core revision into an ISOLATED
workspace. Then checkout the U1 commit on that isolated core, and copy this
directory's `support/` tree onto the isolated workspace with the same relative
paths. The exact support hashes and baseline adapter hashes are in
`validation.json`; `external-adapters.diff` is for review, not a runtime patch.
Do not apply the overlay to the immutable checkpoint. This small versioned
overlay preserves interim external edits while their implementation is migrated
in later units. It is not imported on the serving path and adds no runtime cost.

The legacy replay drivers still authenticate old core/source hashes. Use a
reviewed candidate E1 driver; do not disable their guards or label the modified
workspace as the frozen baseline.

## Validation

Tests and executable reproductions are in the mirrored `support/codex_coding/src`
paths and should run from their normal workspace locations. CPU runs use
CUDA_VISIBLE_DEVICES='', SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32,
OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and MAX_JOBS=1 with
the cachem interpreter on PATH. Example:

```sh
python -B -m pytest -q -p no:cacheprovider \\
  codex_coding/src/v0.1.20.66/test_prepare_entry_contract.py \\
  codex_coding/src/v0.1.20.66/test_prepare_factor_differential.py
```

The State control-flow test uses the real frozen method and wrapper. The Factor
test compares real CPU page/ref state under pressure using native uint32 hashing;
its recorded counters specify which valuation path was exercised. Neither is a
performance test. One disabled no-hash native-tree test has a pre-existing
descriptor keyword incompatibility, reproduced with the frozen State entry; it
is retained in the report and not fixed as part of U1.

Review `validation.json`, the JUnit results and `pressure_differential.txt` before
E1. No GPU serving or TTFT measurement has been performed for this candidate.
""")
    print(json.dumps({"status": validation["status"], "record": str(DEST),
                      "support_files": len(hashes), "reports": list(reports)}, indent=2))


if __name__ == "__main__":
    main()
