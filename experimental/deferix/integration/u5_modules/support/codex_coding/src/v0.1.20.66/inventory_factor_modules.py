"""Static local dependency inventory for the selected Full Factor implementation."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
VERSIONS = ("v0.1.20.65", "v0.1.20.62", "v0.1.20.61", "v0.1.20.60")
ROOTS = ("native_information_full_factor", "factor_reclaim_candidates", "factor_reclaim_value")


def inventory():
    candidates = {}
    for version in VERSIONS:
        for path in (ROOT / "codex_coding/src" / version).glob("*.py"):
            candidates.setdefault(path.stem, []).append(path)
    modules, pending = {}, list(ROOTS)
    while pending:
        name = pending.pop()
        if name in modules:
            continue
        options = candidates[name]
        if len(options) != 1:
            raise ValueError(f"Ambiguous module {name}: {options}")
        path = options[0]
        source = path.read_text()
        tree = ast.parse(source)
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            elif isinstance(node, ast.Import):
                names = [item.name.split(".")[0] for item in node.names]
            else:
                continue
            for dependency in names:
                if dependency in candidates:
                    imports.append(dict(module=dependency, line=node.lineno,
                                        top_level=node in tree.body))
                    if dependency not in modules:
                        pending.append(dependency)
        modules[name] = dict(path=str(path.relative_to(ROOT)),
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             lines=len(source.splitlines()), dependencies=imports)
    return dict(roots=ROOTS, modules=dict(sorted(modules.items())),
                total_lines=sum(row["lines"] for row in modules.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, row in result["modules"].items():
        print(name, row["lines"], [item["module"] for item in row["dependencies"]])
    print("total lines", result["total_lines"])
