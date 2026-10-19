"""Replay legacy fixtures with the committed FactorPool, without worktree edits."""

import ast
import importlib
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path("/home/wuhang/wuhang/cachem_wh")
REPO = ROOT / "main_lib/sglang"
FACTOR = "python/sglang/srt/mem_cache/replayssm_convreplay_factor.py"
ARENA = "python/sglang/srt/mem_cache/replayssm_convreplay_hot_arena.py"
sys.path.insert(0, str(REPO / "python"))


def committed(path):
    return subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"HEAD:{path}"], text=True
    )


def method(tree, class_name, name):
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return ast.dump(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name))


head_source = committed(FACTOR)
head_tree = ast.parse(head_source)
current_tree = ast.parse((REPO / FACTOR).read_text())
for class_name, name in (
    ("ReplaySSMConvReplayFactorPool", "publish"),
    ("ReplaySSMConvReplayFactorPool", "_publish"),
    ("ReplaySSMConvReplayFactorPool", "_allocate_page_slots"),
    ("ReplaySSMConvReplayPhysicalFactorPool", "publish_captured"),
):
    assert method(head_tree, class_name, name) == method(current_tree, class_name, name)
assert committed(ARENA) == (REPO / ARENA).read_text()
revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
print(f"BASELINE FactorPool = HEAD {revision}; allocator/publish AST identical; HotArena identical to HEAD", flush=True)

importlib.import_module("sglang.srt.mem_cache")
name = "sglang.srt.mem_cache.replayssm_convreplay_factor"
module = types.ModuleType(name)
module.__file__ = f"git:HEAD:{FACTOR}"
module.__package__ = "sglang.srt.mem_cache"
sys.modules[name] = module
exec(compile(head_tree, module.__file__, "exec"), module.__dict__)
setattr(sys.modules[module.__package__], "replayssm_convreplay_factor", module)
assert not hasattr(module.ReplaySSMConvReplayPhysicalFactorPool, "reserve_prefix")

import pytest

sys.exit(pytest.main([
    "-q", "-p", "no:cacheprovider", "--tb=short",
    str(ROOT / "codex_coding/src/v0.1.20.55/test_convreplay_conv_window_pool.py"),
]))
