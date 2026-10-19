"""Read-only AST audit for .62; never execute inspected source modules."""

import argparse
import ast
import hashlib
import json
import subprocess
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
ACCEPTED = RESULTS / "coverage_summary_plain_r1_candidate1"
OLD = ROOT / "main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-ar32/payload"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", action="append", default=[])
    args = parser.parse_args()
    config = json.loads((ACCEPTED / "configuration.json").read_text())
    recorded = {Path(p): h for p, h in config["sources"].items()}
    by_name = defaultdict(list)
    for path in (ROOT / "codex_coding/src").glob("**/*.py"):
        by_name[path.stem].append(path)
    incoming = defaultdict(set)
    dynamic = defaultdict(set)
    seen = set()
    queue = deque(ROOT / p for p in args.entry) if args.entry else deque(
        p for p in recorded if p.suffix == ".py" and "main_lib" not in p.parts)
    extras = ["analyze_focused_tail.py", "test_tree_factor_facts.py",
              "test_factor_coverage_summary.py"]
    for name in ([] if args.entry else extras):
        path = ROOT / "codex_coding/src/v0.1.20.62" / name
        if path.exists():
            queue.append(path)
    while queue:
        path = queue.popleft()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        text = path.read_text()
        saved = ACCEPTED / "diagnostic_sources" / path.name
        if path in recorded and sha(path) != recorded[path] and saved.exists() and sha(saved) == recorded[path]:
            text = saved.read_text()
        tree = ast.parse(text, filename=str(path))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend((n.name, node.lineno, "import") for n in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append((node.module, node.lineno, "import"))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if value.endswith(".py") and "\n" not in value:
                    names.append((Path(value).stem, node.lineno, "literal"))
        for name, line, kind in names:
            if "." in name:
                continue
            matches = by_name.get(name, [])
            local = path.parent / (name + ".py")
            if local in matches:
                matches = [local]
            if len(matches) != 1:
                continue
            target = matches[0]
            edge = f"{path.relative_to(ROOT)}:{line} ({kind})"
            incoming[target].add(edge)
            if kind == "literal":
                dynamic[target].add(edge)
            if kind == "import":
                queue.append(target)
    missing = []
    for path in sorted(seen - recorded.keys()):
        old = OLD / path.relative_to(ROOT)
        saved = ACCEPTED / "diagnostic_sources" / path.name
        missing.append(dict(path=str(path.relative_to(ROOT)),
            required_by=sorted(incoming[path]), current_sha256=sha(path),
            old_payload=str(old.relative_to(ROOT)) if old.exists() else None,
            old_equals_current=sha(old) == sha(path) if old.exists() else None,
            saved_source=str(saved.relative_to(ROOT)) if saved.exists() else None))
        relative = str(path.relative_to(ROOT))
        blob = subprocess.run(["git", "show", "HEAD:" + relative], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        missing[-1]["root_git_head_matches"] = (
            hashlib.sha256(blob.stdout).hexdigest() == sha(path)
            if blob.returncode == 0 else None)
    supplements = []
    for relative in (
        "custom_ar32_serving_acceptance_r1/configuration.json",
        "batch_bucket_probe_r3/configuration.json",
        "batch_bucket_probe_r3/arrival_contract.json",
    ):
        path = RESULTS / relative
        data = json.loads(path.read_text())
        supplements.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
            in_manifest=path in recorded,
            cost_paths={k: v for k, v in data.items() if k in ("prefill_cost", "restore_cost")},
            input=data.get("input"), sources_count=len(data.get("sources", {}))))
    manifest_data = [{"path": str(p.relative_to(ROOT)), "sha256": expected,
                      "current_matches": sha(p) == expected}
                     for p, expected in recorded.items() if p.suffix != ".py"]
    def local_references(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield from local_references(key)
                yield from local_references(item)
        elif isinstance(value, list):
            for item in value:
                yield from local_references(item)
        elif isinstance(value, str) and "\n" not in value:
            candidate = Path(value)
            if candidate.is_absolute() and candidate.is_relative_to(ROOT):
                yield candidate
            elif value.startswith(("codex_coding/", "main_lib/")):
                yield ROOT / value
    calibration_refs = {}
    for p in recorded:
        if p.name in ("prefill_cost.json", "restore_cost.json", "recovery_cost.json", "planning_fast.json"):
            calibration_refs[str(p.relative_to(ROOT))] = [
                dict(path=str(q.relative_to(ROOT)), in_manifest=q in recorded, exists=q.exists())
                for q in sorted(set(local_references(json.loads(p.read_text()))))]
    print(json.dumps(dict(recorded_count=len(recorded), visited_count=len(seen),
        visited=sorted(str(p.relative_to(ROOT)) for p in seen),
        manifest_data=manifest_data, supplements=supplements,
        calibration_metadata_references=calibration_refs,
        missing=missing, dynamic_references={str(p.relative_to(ROOT)): sorted(v)
            for p, v in sorted(dynamic.items()) if p not in recorded}), indent=2))


if __name__ == "__main__":
    main()
