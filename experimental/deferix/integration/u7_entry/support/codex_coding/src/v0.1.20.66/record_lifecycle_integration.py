"""Version explicit lifecycle adapters and CPU evidence without a history bundle."""

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "main_lib/sglang"
INTEGRATION = CORE / "experimental/deferix/integration"
CHECKPOINT = CORE / "experimental/deferix/checkpoints/v0.1.20.66-deferix-selected-pre-rebind/payload"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", choices=("u3_restore", "u4_publication", "u6_planner", "u7_entry"), required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--production", nargs="+", required=True)
    parser.add_argument("--support", nargs="+", required=True)
    parser.add_argument("--reports", nargs="+", required=True)
    args = parser.parse_args()
    destination = INTEGRATION / args.unit
    if (destination / "validation.json").exists():
        raise FileExistsError("Preserve previous integration receipt")
    reports = {}
    for relative in args.reports:
        report = args.results / relative
        cases = list(ET.parse(report).getroot().iter("testcase"))
        if not cases or any(case.find(kind) is not None for case in cases
                            for kind in ("failure", "error", "skipped")):
            raise RuntimeError(f"Incomplete validation: {report}")
        reports[relative] = dict(tests=len(cases), sha256=sha(report))
    paths = list(dict.fromkeys((*args.production, *args.support,
                               str(Path(__file__).resolve().relative_to(ROOT)))))
    hashes = {}
    for relative in paths:
        source, target = ROOT / relative, destination / "support" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative] = sha(target)
        if sha(source) != hashes[relative]:
            raise RuntimeError(f"Source changed during capture: {relative}")
    units = ("u6_planner", "u5_modules", "u4_publication", "u3_restore", "u2_leases", "u1_prepare")
    start = {"u7_entry": 0, "u6_planner": 1, "u4_publication": 3, "u3_restore": 4}[args.unit]
    prior = [INTEGRATION / name / "support" for name in units[start:]]
    patches, originals = [], {}
    for relative in args.production:
        original = next(base / relative for base in (*prior, CHECKPOINT)
                        if (base / relative).is_file())
        originals[relative] = dict(path=str(original.relative_to(CORE)), sha256=sha(original))
        patches.extend(difflib.unified_diff(
            original.read_text().splitlines(keepends=True),
            (ROOT / relative).read_text().splitlines(keepends=True),
            fromfile="a/" + relative, tofile="b/" + relative))
    (destination / "external-adapters.diff").write_text("".join(patches))
    evidence = {}
    for source in sorted(args.results.rglob("*")):
        if source.suffix not in (".xml", ".log"):
            continue
        relative = source.relative_to(args.results)
        target = destination / "evidence" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        evidence[str(relative)] = sha(target)
    result = dict(
        unit=args.unit, status=("local_validation_passed_E3_pending" if args.unit in
                               ("u6_planner", "u7_entry") else "local_validation_passed_E2_pending"),
        parent_commit=subprocess.check_output(
            ["git", "-C", str(CORE), "rev-parse", "HEAD"], text=True).strip(),
        runtime_sha256=sha(CORE / "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"),
        support_sha256=hashes, external_baselines=originals,
        reports=reports, evidence_sha256=evidence,
        gpu_used=False, e2_completed=False, performance_claim=False,
        accepted_baseline_replaced=False,
    )
    for target in (destination / "validation.json", args.results / "summary.json"):
        target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(unit=args.unit, status=result["status"], reports=reports), indent=2))


if __name__ == "__main__":
    main()
