"""Check that U5 changed imports only, including the selected GroupRows body."""

import ast
import hashlib
import json
from pathlib import Path
import unittest

from migrate_factor_modules import normalized


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.66/u5_stable_modules_20261027"
CORE = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/full_factor"


class FactorModuleContract(unittest.TestCase):
    def test_all_implementation_asts_and_shims(self):
        modules = json.loads((RESULTS / "dependencies.json").read_text())["modules"]
        for name, row in modules.items():
            with self.subTest(module=name):
                original = RESULTS / "source_before" / row["path"]
                self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), row["sha256"])
                moved = CORE / (name + ".py")
                self.assertEqual(normalized(original.read_text()), normalized(moved.read_text()))
                shim = (ROOT / row["path"]).read_text()
                self.assertIn("_sys.modules[__name__] = _implementation", shim)
                self.assertNotIn("import *", shim)
                self.assertNotIn("sys.path", moved.read_text())
                for node in ast.walk(ast.parse(moved.read_text())):
                    if isinstance(node, ast.ImportFrom):
                        self.assertNotIn(node.module, modules)
                    elif isinstance(node, ast.Import):
                        self.assertFalse(set(alias.name for alias in node.names) & modules.keys())

    def test_selected_pre_rebind_method_only_changes_imports(self):
        old = ROOT / "codex_coding/results/v0.1.20.65/group_carry_regression_profile_20261023_r1/baseline/sources/codex_coding/src/v0.1.20.62/reclaim_group_reuse.py"
        self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(),
                         "6e8b3c55465aea6aafafaecad8b3730be9ee310deae60d325fedf486a91aed97")
        def method(source):
            tree = ast.parse(normalized_source(source))
            return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                        and node.name == "group_rows")
        original = method(old.read_text())
        moved = method((CORE / "group_rows_pre_rebind.py").read_text())
        self.assertEqual(ast.dump(original), ast.dump(moved))


def normalized_source(source):
    # Preserve the exact method AST; only relocate this known import target.
    return source.replace("from sglang.srt.mem_cache.full_factor.factor_reclaim_value import ",
                          "from factor_reclaim_value import ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
