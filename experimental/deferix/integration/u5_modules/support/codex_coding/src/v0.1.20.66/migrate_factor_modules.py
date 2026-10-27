"""One-shot mechanical relocation of the reviewed Full Factor dependency set.

Only import paths and module-lookup names change. Old names become module aliases,
not copied namespaces. Normalized AST equality rejects business-body edits.
"""

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = "sglang.srt.mem_cache.full_factor"
DEST = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/full_factor"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(PACKAGE + "."):
            node.module = node.module[len(PACKAGE) + 1:]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PACKAGE + "."):
                    alias.name = alias.name[len(PACKAGE) + 1:]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(PACKAGE + "."):
            node.value = node.value[len(PACKAGE) + 1:]
    return ast.dump(tree, include_attributes=False)


def relocate(source, names):
    lines = source.splitlines(keepends=True)
    offsets, total = [], 0
    for line in lines:
        offsets.append(total)
        total += len(line)
    changes = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module in names:
            original = ast.get_source_segment(source, node)
            replacement = re.sub(r"^(from\s+)" + re.escape(node.module) + r"\b",
                                 r"\g<1>" + PACKAGE + "." + node.module, original)
        elif isinstance(node, ast.Import) and any(item.name in names for item in node.names):
            replacement_node = copy.deepcopy(node)
            for item in replacement_node.names:
                if item.name in names:
                    if item.asname is None:
                        raise ValueError("Review binding of an unaliased module import before moving")
                    item.name = PACKAGE + "." + item.name
            replacement = ast.unparse(replacement_node)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
            replacement = json.dumps(PACKAGE + "." + node.value)
        else:
            continue
        start = offsets[node.lineno - 1] + node.col_offset
        stop = offsets[node.end_lineno - 1] + node.end_col_offset
        changes.append((start, stop, replacement))
    for start, stop, replacement in sorted(changes, reverse=True):
        source = source[:start] + replacement + source[stop:]
    return source, len(changes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    modules = inventory["modules"]
    if len(modules) != 33 or any(name.startswith(("test_", "launch_", "run_")) for name in modules):
        raise ValueError("Dependency scope differs from the reviewed 33-module set")
    if DEST.exists():
        raise FileExistsError("Do not overwrite an existing migration")
    transformed = {}
    for name, row in modules.items():
        source = ROOT / row["path"]
        if sha(source) != row["sha256"]:
            raise RuntimeError(f"Source changed since inventory: {name}")
        original = source.read_text()
        moved, edits = relocate(original, modules)
        if normalized(original) != normalized(moved):
            raise RuntimeError(f"Non-import AST change: {name}")
        transformed[name] = moved, edits
    DEST.mkdir(parents=True)
    (DEST / "__init__.py").write_text('"""Full Factor storage, reclamation and valuation implementations.\n\nImport concrete modules explicitly; this package does not install serving policy.\n"""\n')
    receipt = {}
    for name, row in modules.items():
        source = ROOT / row["path"]
        original = args.inventory.parent / "source_before" / row["path"]
        original.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, original)
        moved, edits = transformed[name]
        target = DEST / (name + ".py")
        target.write_text(moved)
        shim = ('"""Compatibility import for the core Full Factor implementation."""\n\n'
                'import sys as _sys\n'
                f'from {PACKAGE} import {name} as _implementation\n\n'
                '_sys.modules[__name__] = _implementation\n')
        source.write_text(shim)
        receipt[name] = dict(original_path=row["path"], original_sha256=row["sha256"],
                             core_path=str(target.relative_to(ROOT)), core_sha256=sha(target),
                             shim_sha256=sha(source), import_edits=edits,
                             normalized_ast_equal=True)
    (args.inventory.parent / "migration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(modules=len(receipt), lines=inventory["total_lines"],
                          business_ast_unchanged=True, package=PACKAGE)))


if __name__ == "__main__":
    main()
