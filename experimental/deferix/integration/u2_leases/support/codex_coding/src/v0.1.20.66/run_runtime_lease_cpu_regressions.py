"""Run existing lifecycle tests using the established non-speculative CPU fixture.

Only test-fixture device selection and unused speculative scratch are adapted.
Runtime, tree, State and Factor pools execute unchanged. This is not GPU coverage.
"""

import importlib
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
TESTS = ROOT / "main_lib/sglang/test/registered/unit/mem_cache"
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(TESTS))


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=''")
    import pytest
    import torch

    # Same import isolation and scratch exclusion as test_tree_factor_cache.cpu_tree.
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {
        "sglang.test.test_utils": SimpleNamespace(CustomTestCase=unittest.TestCase),
        }))
        fixtures = importlib.import_module("test_unified_radix_cache_unittest")
        original_pool = fixtures.HybridReqToTokenPool

        def cpu_pool(*args, **kwargs):
            kwargs["speculative_num_draft_tokens"] = None
            return original_pool(*args, **kwargs)

        stack.enter_context(patch.object(fixtures, "get_device", return_value="cpu"))
        stack.enter_context(patch.object(fixtures, "HybridReqToTokenPool", side_effect=cpu_pool))
        stack.enter_context(patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("GPU forbidden")))
        result = pytest.main([
            "-q", "-p", "no:cacheprovider",
            *(str(TESTS / name) for name in (
                "test_convreplay_plan_transition.py",
                "test_convreplay_factor_transition.py",
                "test_convreplay_online_planner.py",
            )),
            *sys.argv[1:],
        ])
    assert not torch.cuda.is_initialized()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
