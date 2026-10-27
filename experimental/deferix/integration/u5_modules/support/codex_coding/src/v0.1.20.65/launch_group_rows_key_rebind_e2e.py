"""Experiment-only code selection for the five-line GroupRows key rebind."""

import argparse
import ast
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys
from types import CodeType

# Keep lexical paths: results may be symlinked outside the workspace.
ROOT = Path(os.path.abspath(__file__)).parents[3]
BASELINE_SOURCE = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/full_factor/group_rows_pre_rebind.py"
CURRENT_SOURCE = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/full_factor/reclaim_group_reuse.py"
EXPECTED_BASELINE_SHA = "6d4625e4a9785517b207df1ecf53d617d9c4af112f0911271f6651d69b328932"
EXPECTED_CURRENT_SHA = "bc379a30c4b9b853eff11923e427769ef434fb02386e2263e8dce6d90230fc05"
FLAG = "--group-rows-key-rebind"
ENV = "DEFERIX_GROUP_ROWS_KEY_REBIND"
REBIND_BLOCK = ast.parse('''
if (cached[0][2] is not weighted
        and getattr(getattr(adapter, "store", None),
                    "use_cross_transaction_group_rows", False) is True):
    # Keep the current input reference for later withdraw hits.
    self.groups[group] = key, prefix, costs, result
''').body[0]


def _method(source):
    tree = ast.parse(source)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ReclaimGroupReuse"]
    if len(classes) > 1:
        raise ValueError("Expected unique ReclaimGroupReuse AST")
    body = classes[0].body if classes else tree.body
    methods = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == "group_rows"]
    if len(methods) != 1:
        raise ValueError("Expected unique group_rows AST")
    return methods[0]


def _dump(node):
    return ast.dump(node, include_attributes=False)


def _compile_method(node, filename):
    # Compile only the method AST. Never execute the old module or its classes.
    unit = ast.Module(body=[node], type_ignores=[])
    code = compile(unit, str(filename), "exec", dont_inherit=True)
    return next(c for c in code.co_consts if isinstance(c, CodeType) and c.co_name == "group_rows")


def _signature(code):
    return (code.co_code, code.co_consts, code.co_names, code.co_varnames,
            code.co_freevars, code.co_cellvars, code.co_argcount,
            code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags,
            code.co_exceptiontable)


def audited_codes():
    baseline = BASELINE_SOURCE.read_bytes()
    current = CURRENT_SOURCE.read_bytes()
    if hashlib.sha256(baseline).hexdigest() != EXPECTED_BASELINE_SHA:
        raise ValueError("Baseline source SHA256 drift")
    if hashlib.sha256(current).hexdigest() != EXPECTED_CURRENT_SHA:
        raise ValueError("Current source SHA256 drift")
    old, new = _method(baseline), _method(current)
    stripped = deepcopy(new)
    matches = 0
    for parent in ast.walk(stripped):
        for _, children in ast.iter_fields(parent):
            if isinstance(children, list):
                for child in list(children):
                    if isinstance(child, ast.If) and _dump(child) == _dump(REBIND_BLOCK):
                        if child.end_lineno - child.lineno + 1 != 5:
                            raise ValueError("Expected exactly five rebind lines")
                        children.remove(child)
                        matches += 1
    if matches != 1 or _dump(stripped) != _dump(old):
        raise ValueError("Method AST drift beyond the unique five-line rebind")
    return _compile_method(old, BASELINE_SOURCE), _compile_method(new, CURRENT_SOURCE)


def bootstrap(argv):
    if sum(arg.split("=", 1)[0] == FLAG for arg in argv) > 1:
        raise ValueError("Duplicate group rows key rebind control")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(FLAG, choices=("off", "on"), default=os.environ.get(ENV, "on"))
    options, remaining = parser.parse_known_args(argv)
    mode = options.group_rows_key_rebind
    if mode not in ("off", "on"):
        raise ValueError("Invalid group rows key rebind environment")
    old_code, current_code = audited_codes()
    os.environ[ENV] = mode
    from launch_cross_transaction_group_rows import bootstrap as parent_bootstrap
    entry = parent_bootstrap(remaining)
    if entry.base.full.FullFactorCache.use_cross_transaction_group_rows is not True:
        raise ValueError("Group rows key rebind requires parent cross transaction group rows on")
    import reclaim_group_reuse as groups
    method = groups.ReclaimGroupReuse.group_rows
    if (_signature(method.__code__) != _signature(current_code)
            or method.__globals__ is not vars(groups)):
        raise ValueError("Live group_rows code/globals drift")
    enabled = mode == "on"
    if not enabled:
        method.__code__ = old_code
    selected_code = method.__code__
    original = entry.base.budget.accounting.memory_snapshot
    effective_source = CURRENT_SOURCE if enabled else BASELINE_SOURCE
    effective_sha = EXPECTED_CURRENT_SHA if enabled else EXPECTED_BASELINE_SHA

    def snapshot(runtime):
        if (groups.ReclaimGroupReuse.group_rows is not method
                or method.__code__ is not selected_code):
            raise ValueError("Effective group_rows function/code changed after bootstrap")
        result = original(runtime)
        result["group_rows_key_rebind"] = dict(
            enabled=enabled, baseline_sha256=EXPECTED_BASELINE_SHA,
            current_sha256=EXPECTED_CURRENT_SHA, effective_source=str(effective_source),
            effective_source_sha256=effective_sha)
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
