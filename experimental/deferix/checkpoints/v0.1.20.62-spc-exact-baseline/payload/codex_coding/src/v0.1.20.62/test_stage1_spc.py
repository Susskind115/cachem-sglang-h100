"""CPU-only launch contract, bootstrap ordering and actual SPC policy checks."""

import ast
import builtins
from collections import namedtuple
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import launch_stage1_spc as launch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECEIPT = ROOT / "codex_coding/results/v0.1.20.62/quality_spc_periodic_272/rate8/spc_state_only_r1/state_plain/server/launch.json"
ENV = dict(FACTOR_MEMORY_METHOD="spc_state_only", MEMORY_LOCAL_CAP="4",
           FULL_FACTOR_SKIP_LEGACY_INSTALL="1")
V2 = "sglang.srt.distributed.device_communicators.custom_all_reduce_v2"


def template_argv(remove_buckets=True):
    argv = json.loads(RECEIPT.read_text())["argv"][2:]
    argv[argv.index("--port") + 1] = "31900"
    for name in ("--chunked-prefill-size", "--max-prefill-tokens"):
        argv[argv.index(name) + 1] = "8192"
    if remove_buckets:
        start = argv.index("--cuda-graph-bs-prefill")
        end = start + 1
        while end < len(argv) and not argv[end].startswith("--"):
            end += 1
        del argv[start:end]
    return argv + ["--prefill-graph-cap", "8192"]


def runtime_fields():
    planner = SimpleNamespace(
        refresh_interval=8, refresh_warmup_requests=1, global_allocator="greedy",
        async_planning=False, enable_factors=False, ab_cost_path=None, _ab_planner=None,
        budget_state_equivalents=272, refresh_count=3, deferred_count=14,
        _last_refresh_counts={"family": 17}, families={"family": SimpleNamespace(request_count=18)},
        _unified_planner=SimpleNamespace(config=SimpleNamespace(max_local_budget_state_equivalents=4)),
    )
    Shape = namedtuple("Shape", "size variant_label")
    comm = type("CustomAllReduceV2", (), {})()
    comm.max_pull_size, comm.max_push_size = 32 * 1024 * 1024, 1024 * 1024
    comm.disabled, comm._graph_counter = False, 5
    comm.config = SimpleNamespace(**{mode: dict(two_shot_pull_threshold=32 * 1024 * 1024)
                                     for mode in ("eager", "graph")})
    return dict(_online_planner=planner, _async_worker=None,
                materialized_state_pool=SimpleNamespace(capacity=272),
                model_runner=SimpleNamespace(
                    server_args=SimpleNamespace(chunked_prefill_size=8192, max_prefill_tokens=8192),
                    token_to_kv_pool=SimpleNamespace(size=524288),
                    tp_group=SimpleNamespace(ca_comm=comm),
                    prefill_cuda_graph_runner=SimpleNamespace(
                        capture_num_tokens=launch.BUCKETS[:], gdn_graph_stats=dict(replays=0),
                        backend=SimpleNamespace(_graphs={Shape(size, None): object()
                                                        for size in launch.BUCKETS}))))


@contextmanager
def cpu_boot(environment=None):
    calls = []
    original_payload = dict(method="spc_state_only", state_capacity=272,
                            kv_token_capacity=524288, full_factor=None)

    class Runtime:
        def __init__(self, fields=None):
            self.__dict__.update(fields or runtime_fields())

    def snapshot(runtime, *args, **kwargs):
        calls.append((runtime, args, kwargs))
        return original_payload

    accounting = SimpleNamespace(Runtime=Runtime, memory_snapshot=snapshot, full=None)
    base = ModuleType("launch_quality_full_baseline")
    base.accounting, base.hooks = accounting, SimpleNamespace(flush=lambda: None)
    imports = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "launch_quality_full_baseline":
            imports.append((name, dict(os.environ)))
            return base
        if name.split(".")[0] in ("torch", "sglang") or name.startswith((
                "launch_cold_", "launch_tail_", "launch_full_")):
            raise AssertionError("Unexpected GPU/Factor import: " + name)
        return original_import(name, *args, **kwargs)

    with patch.dict(sys.modules), patch.dict(os.environ, ENV if environment is None else environment, clear=True):
        sys.modules.pop(V2, None)
        with patch("builtins.__import__", side_effect=guarded_import):
            yield base, imports, calls, original_payload


class LaunchTests(unittest.TestCase):
    def test_import_is_cpu_only_and_does_not_change_environment(self):
        original_import = builtins.__import__

        def guard(name, *args, **kwargs):
            if name.split(".")[0] in ("torch", "sglang") or name == "launch_quality_full_baseline":
                raise AssertionError(name)
            return original_import(name, *args, **kwargs)

        with patch.dict(os.environ, ENV, clear=True), patch("builtins.__import__", side_effect=guard):
            module = runpy.run_path(str(HERE / "launch_stage1_spc.py"))
            self.assertTrue(callable(module["bootstrap"]))
            self.assertEqual(dict(os.environ), ENV)

    def test_old_template_and_runner_argv_use_accepted_buckets(self):
        # Read the acceptance constant without importing its serving dependencies.
        tree = ast.parse((HERE / "run_custom_ar32_serving_acceptance.py").read_text())
        buckets = next(ast.literal_eval(node.value) for node in tree.body
                       if isinstance(node, ast.Assign) and any(
                           isinstance(target, ast.Name) and target.id == "BUCKETS"
                           for target in node.targets))
        for remove in (False, True):
            argv = template_argv(remove)
            result = launch.parse_experiment(argv)
            start = result.index("--cuda-graph-bs-prefill")
            self.assertEqual(list(map(int, result[start + 1:])), buckets)
            self.assertEqual(launch.parse_experiment(result), result)
            self.assertNotIn("--prefill-graph-cap", result)
            for name, value in launch.ENGINE_VALUES.items():
                self.assertEqual(result[result.index(name) + 1], value)
            self.assertEqual(argv, template_argv(remove))

    def test_wrong_policy_and_capacity_are_rejected(self):
        for name in launch.ENGINE_VALUES:
            argv = template_argv()
            argv[argv.index(name) + 1] = "wrong"
            with self.subTest(name=name), self.assertRaises(ValueError):
                launch.parse_experiment(argv)
        for extra in (["--convreplay-online-async-planner"],
                      ["--convreplay-online-ab-cost-path=/tmp/ab.json"],
                      ["--reclaim-policy", "tail8"],
                      ["--convreplay-online-refresh-warmup-requests", "1"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                launch.parse_experiment(template_argv() + extra)

    def test_bootstrap_orders_ar_before_hooks_and_is_idempotent(self):
        polluted = dict(ENV, SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2="0",
                        SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB="8192",
                        SGLANG_USE_JIT_ALL_REDUCE="0")
        with cpu_boot(polluted) as (base, imports, calls, _):
            first = launch.bootstrap(template_argv())
            snapshot, initialize = base.accounting.memory_snapshot, base.accounting.Runtime.__init__
            self.assertIs(first[0], base)
            env = imports[0][1]
            self.assertEqual(env["SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2"], "1")
            self.assertEqual(env["SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB"], "32768")
            self.assertEqual(env["SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB"], "16384")
            self.assertNotIn("SGLANG_USE_JIT_ALL_REDUCE", env)
            self.assertEqual(launch.bootstrap(template_argv()), first)
            self.assertIs(base.accounting.memory_snapshot, snapshot)
            self.assertIs(base.accounting.Runtime.__init__, initialize)
            self.assertEqual(calls, [])

    def test_bad_environment_fails_before_import(self):
        for key in ENV:
            env = dict(ENV, **{key: "wrong"})
            with self.subTest(key=key), cpu_boot(env) as (_, imports, _, _):
                with self.assertRaises(ValueError):
                    launch.bootstrap(template_argv())
                self.assertEqual(imports, [])
                self.assertEqual(dict(os.environ), env)

    def test_spawn_reapplies_bootstrap_without_server_and_preserves_argv(self):
        argv = [str(HERE / "launch_stage1_spc.py"), *template_argv()]
        with cpu_boot() as (base, _, calls, _), patch.object(sys, "argv", argv):
            module = runpy.run_path(argv[0], run_name="__mp_main__")
            self.assertIs(module["base"], base)
            self.assertEqual(module["serving_argv"], launch.parse_experiment(argv[1:]))
            self.assertEqual(sys.argv, argv)
            self.assertEqual(calls, [])

    def test_runtime_initialization_and_control_snapshots(self):
        with cpu_boot() as (base, _, calls, original):
            launch.bootstrap(template_argv())
            runtime = base.accounting.Runtime()
            self.assertEqual(calls, [])
            for edge in ("start", "stop"):
                result = base.accounting.memory_snapshot(runtime, edge)
                self.assertEqual(result["spc_policy"], launch.spc_policy(runtime))
                self.assertEqual(result["prefill_graph"]["buckets"], launch.BUCKETS)
                self.assertEqual(len(result["prefill_graph"]["shapes"]), len(launch.BUCKETS))
                self.assertTrue(all(shape["variant_label"] is None
                                    for shape in result["prefill_graph"]["shapes"]))
                self.assertEqual(result["custom_all_reduce_v2"]["max_pull_size"], 32 * 1024 * 1024)
                self.assertFalse(result["custom_all_reduce_v2"]["disabled"])
                self.assertEqual(result["custom_all_reduce_v2"]["graph_inputs_registered"], 5)
                self.assertIsNone(result["full_factor"])
                json.dumps(result, allow_nan=False)
            self.assertEqual(len(calls), 2)
            self.assertNotIn("spc_policy", original)
            result["spc_policy"]["last_refresh_counts"]["family"] = 999
            self.assertEqual(runtime._online_planner._last_refresh_counts["family"], 17)

    def test_actual_runtime_mismatch_fails_at_init_and_boundary(self):
        changes = []
        for name, value in (("refresh_warmup_requests", 8), ("refresh_interval", 1),
                            ("global_allocator", "dp"), ("async_planning", True),
                            ("enable_factors", True), ("ab_cost_path", "ab.json"),
                            ("_ab_planner", object()), ("budget_state_equivalents", 16)):
            changes.append(lambda r, n=name, v=value: setattr(r._online_planner, n, v))
        changes.extend([
            lambda r: setattr(r._online_planner._unified_planner.config, "max_local_budget_state_equivalents", 8),
            lambda r: setattr(r.materialized_state_pool, "capacity", 16),
            lambda r: setattr(r.model_runner.token_to_kv_pool, "size", 1024),
            lambda r: setattr(r.model_runner.server_args, "max_prefill_tokens", 4096),
            lambda r: setattr(r, "_async_worker", object()),
        ])
        with cpu_boot() as (base, _, calls, _):
            launch.bootstrap(template_argv())
            for change in changes:
                fixture = SimpleNamespace(**runtime_fields())
                change(fixture)
                with self.assertRaises(ValueError):
                    base.accounting.Runtime(vars(fixture))
                runtime = base.accounting.Runtime()
                change(runtime)
                with self.assertRaises(ValueError):
                    base.accounting.memory_snapshot(runtime)
            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
