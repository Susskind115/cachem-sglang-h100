"""Relocate the reviewed solver dependency closure, preserving business ASTs."""

import ast
import hashlib
import json
from pathlib import Path
import shutil

from migrate_factor_modules import PACKAGE, normalized, relocate


ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/full_factor"
RESULTS = ROOT / "codex_coding/results/v0.1.20.66/u6_planner_20261027"
NAMES = ("linear_planner_job", "linear_state_prior", "full_factor_linear_planner",
         "full_factor_grid_planner", "full_factor_state_dp", "full_factor_state_planner",
         "chunk_prefill_planner", "factor_aware_value", "factor_aware_async", "runtime_plan_reuse")


def main():
    names = set(NAMES) | {p.stem for p in DEST.glob("*.py")}
    receipt = {}
    for name in NAMES:
        source = ROOT / "codex_coding/src/v0.1.20.62" / (name + ".py")
        target = DEST / (name + ".py")
        if target.exists():
            raise FileExistsError(target)
        original = source.read_text()
        # Preserve the binding for the only unaliased local module import.
        prepared = original.replace("import factor_aware_value\n", "import factor_aware_value as factor_aware_value\n")
        moved, edits = relocate(prepared, names)
        old_tree, new_tree = ast.parse(original), ast.parse(moved)
        # Alias spelling is equivalent to the original bare module binding.
        for node in ast.walk(old_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "factor_aware_value" and alias.asname is None:
                        alias.asname = alias.name
        assert normalized(ast.unparse(old_tree)) == normalized(ast.unparse(new_tree)), name
        before = RESULTS / "source_before" / source.relative_to(ROOT)
        before.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, before)
        target.write_text(moved)
        source.write_text('"""Compatibility import for the core Full Factor planner."""\n\n'
                          'import sys as _sys\n'
                          f'from {PACKAGE} import {name} as _implementation\n\n'
                          '_sys.modules[__name__] = _implementation\n')
        receipt[name] = dict(original=str(before.relative_to(ROOT)), core=str(target.relative_to(ROOT)),
                             original_sha256=hashlib.sha256(before.read_bytes()).hexdigest(),
                             core_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), import_edits=edits)
    (RESULTS / "migration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(modules=len(receipt), ast_equal_except_imports=True)))


if __name__ == "__main__":
    main()
