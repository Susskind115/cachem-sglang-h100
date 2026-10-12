"""Run with python -B codex_coding/src/v0.1.20.62/test_custom_ar32_config.py."""

import ast
import builtins
from collections import namedtuple
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from custom_ar32_config import configure_env, describe_communicator


ENABLE = "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2"
CAP = "SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB"
PULL = "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB"
PUSH = "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB"
ALIAS = "SGLANG_USE_JIT_ALL_REDUCE"
MIB = 1024 * 1024


class ConfigureEnvTest(unittest.TestCase):
    def test_polluted_environment_is_cleaned_in_both_modes(self):
        base = {
            ENABLE: "0", CAP: "65536", PULL: "8192", PUSH: "4096",
            ALIAS: "0", "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "SGLANG_ENABLE_CUSTOM_ALL_REDUCE_V2_MULTINODE": "0",
        }
        original = base.copy()
        for extended in (False, True):
            with self.subTest(extended=extended):
                result = configure_env(base, extended)
                expected = {
                    ENABLE: "1", CAP: "16384",
                    "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                    "SGLANG_ENABLE_CUSTOM_ALL_REDUCE_V2_MULTINODE": "0",
                }
                if extended:
                    expected[PULL] = "32768"
                self.assertEqual(result, expected)
                self.assertIsNot(result, base)
                self.assertEqual(base, original)

    def test_clean_environment_and_mode_switches(self):
        baseline = configure_env({}, False)
        candidate = configure_env({}, True)
        self.assertEqual(baseline, {ENABLE: "1", CAP: "16384"})
        self.assertEqual(candidate, {**baseline, PULL: "32768"})
        self.assertEqual(configure_env(candidate, False), baseline)
        self.assertEqual(configure_env(baseline, True), candidate)
        for extended in (False, True):
            result = configure_env(candidate, extended)
            self.assertEqual(configure_env(result, extended), result)

    def test_process_environment_is_unchanged(self):
        before = dict(os.environ)
        for extended in (False, True):
            result = configure_env(os.environ, extended)
            self.assertEqual(dict(os.environ), before)
            result["CUSTOM_AR_TEST_ONLY"] = "1"
            self.assertEqual(dict(os.environ), before)

    def test_names_match_current_sglang_definitions(self):
        root = Path(__file__).resolve().parents[3]
        source = (root / "main_lib/sglang/python/sglang/srt/environ.py").read_text()
        tree = ast.parse(source)
        names = {
            node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        self.assertTrue({ENABLE, CAP, PULL, PUSH}.issubset(names))
        aliases = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_print_deprecated_env"
            and [getattr(arg, "value", None) for arg in node.args] == [ALIAS, ENABLE]
        ]
        self.assertEqual(len(aliases), 1)


class DescribeCommunicatorTest(unittest.TestCase):
    def test_actual_namedtuple_heuristics_are_json_objects(self):
        Range = namedtuple("Range", "min_bytes max_bytes")
        Heuristic = namedtuple(
            "Heuristic",
            "one_shot_push_threshold one_shot_pull_threshold two_shot_pull_threshold mc",
        )
        graph = Heuristic(2 * MIB, 4 * MIB, 32 * MIB, Range(0, 0))
        eager = Heuristic(1 * MIB, 2 * MIB, 16 * MIB, Range(4 * MIB, 8 * MIB))
        comm = SimpleNamespace(
            max_pull_size=32 * MIB, max_push_size=2 * MIB,
            config=SimpleNamespace(graph=graph, eager=eager),
        )
        result = describe_communicator(comm)
        expected = {
            "class": "SimpleNamespace",
            "max_pull_size": 32 * MIB, "max_push_size": 2 * MIB,
            "config": {
                "graph": {
                    "one_shot_push_threshold": 2 * MIB,
                    "one_shot_pull_threshold": 4 * MIB,
                    "two_shot_pull_threshold": 32 * MIB,
                    "mc": {"min_bytes": 0, "max_bytes": 0},
                },
                "eager": {
                    "one_shot_push_threshold": 1 * MIB,
                    "one_shot_pull_threshold": 2 * MIB,
                    "two_shot_pull_threshold": 16 * MIB,
                    "mc": {"min_bytes": 4 * MIB, "max_bytes": 8 * MIB},
                },
            },
        }
        self.assertEqual(json.loads(json.dumps(result)), expected)

    def test_snapshot_does_not_share_mutable_state(self):
        comm = SimpleNamespace(
            max_pull_size=16 * MIB, max_push_size=1 * MIB,
            config=SimpleNamespace(graph={"thresholds": [1, 2]}, eager=None),
        )
        result = describe_communicator(comm)
        comm.max_pull_size = 32 * MIB
        comm.config.graph["thresholds"].append(3)
        self.assertEqual(result["max_pull_size"], 16 * MIB)
        self.assertEqual(result["config"]["graph"], {"thresholds": [1, 2]})
        result["config"]["graph"]["thresholds"].append(4)
        self.assertEqual(comm.config.graph, {"thresholds": [1, 2, 3]})

    def test_disabled_instance_has_explicit_null_fields(self):
        comm = SimpleNamespace(disabled=True)
        self.assertEqual(describe_communicator(comm), {
            "class": "SimpleNamespace", "max_pull_size": None,
            "max_push_size": None, "config": {"graph": None, "eager": None},
        })

    def test_helper_loads_and_runs_without_torch_or_sglang(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "sglang"}:
                raise AssertionError("Unexpected heavyweight import: " + name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            helper = runpy.run_path(str(Path(__file__).with_name("custom_ar32_config.py")))
            self.assertEqual(helper["configure_env"]({}, True)[PULL], "32768")
            json.dumps(helper["describe_communicator"](SimpleNamespace()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
