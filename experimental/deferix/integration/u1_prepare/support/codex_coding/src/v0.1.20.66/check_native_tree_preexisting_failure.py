"""Replay one unrelated no-hash regression with the frozen State entry on CPU."""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CPU-only reproduction requires CUDA_VISIBLE_DEVICES=''")
sys.path.insert(0, str(ROOT / "codex_coding/src/v0.1.20.65"))
import test_native_tree_state as tests

source = subprocess.check_output([
    "git", "-C", str(ROOT / "main_lib/sglang"), "show",
    "18de4791e2c6a660bc4fb44e5bf43a8c8bdc5a9b:python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py",
], text=True)
node = next(n for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.FunctionDef) and n.name == "prepare_state_only_batch")
namespace = dict(vars(tests.runtime_module))
exec(compile(ast.Module(body=[node], type_ignores=[]), "<frozen-state-entry>", "exec"), namespace)
name = "test_real_factor_restore_uses_ready_native_source_and_promotes_without_hash"
stream = io.StringIO()
with patch.object(tests.runtime_module.ReplaySSMConvReplayRuntimeManager,
                  "prepare_state_only_batch", namespace[node.name]):
    suite = unittest.TestSuite([tests.NativeStateTests(name)])
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
expected = "NativeTreeFullFactorCache._descriptor() got an unexpected keyword argument 'integer_tokens'"
matched = len(result.errors) == 1 and not result.failures and expected in result.errors[0][1]
output = ROOT / "codex_coding/results/v0.1.20.66/u1_prepare_integration_20261026/preexisting_native_failure.json"
output.write_text(json.dumps(dict(
    reproduced_with_frozen_state_entry=matched, test=name, output=stream.getvalue(),
    scope="No-hash native-tree path is disabled in the selected baseline; no fix included in U1",
    limitation="Frozen State entry substituted only; other current modules remain loaded",
), indent=2) + "\n")
print(json.dumps(dict(reproduced_with_frozen_state_entry=matched, report=str(output))))
raise SystemExit(0 if matched else 1)
