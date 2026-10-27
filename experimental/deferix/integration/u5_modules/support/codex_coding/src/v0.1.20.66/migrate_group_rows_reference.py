"""Move only the selected pre-rebind method out of a historical results file."""

import ast
import hashlib
from pathlib import Path
import textwrap

from migrate_factor_modules import PACKAGE, normalized


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "codex_coding/results/v0.1.20.65/group_carry_regression_profile_20261023_r1/baseline/sources/codex_coding/src/v0.1.20.62/reclaim_group_reuse.py"
TARGET = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/full_factor/group_rows_pre_rebind.py"


def main():
    source = SOURCE.read_bytes()
    assert hashlib.sha256(source).hexdigest() == "6e8b3c55465aea6aafafaecad8b3730be9ee310deae60d325fedf486a91aed97"
    tree = ast.parse(source)
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "ReclaimGroupReuse")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef)
                  and node.name == "group_rows")
    lines = source.decode().splitlines(keepends=True)
    original = textwrap.dedent("".join(lines[method.lineno - 1:method.end_lineno]))
    moved = original.replace("from factor_reclaim_value import ",
                             f"from {PACKAGE}.factor_reclaim_value import ")
    assert normalized(original) == normalized(moved)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    TARGET.write_text('"""Selected pre-rebind GroupRows body, retained for exact mode selection.\n\n'
                      'The startup adapter installs this code with reclaim_group_reuse globals.\n'
                      'No independent cache, class or registry is created here.\n"""\n\n' + moved)
    print(hashlib.sha256(TARGET.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
