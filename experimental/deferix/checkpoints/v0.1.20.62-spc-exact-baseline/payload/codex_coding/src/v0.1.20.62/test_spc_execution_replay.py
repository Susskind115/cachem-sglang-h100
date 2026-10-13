"""CPU checks: python -B codex_coding/src/v0.1.20.62/test_spc_execution_replay.py."""

import ast
import builtins
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import launch_spc_execution_replay as launch
from test_stage1_spc import ENV, V2, cpu_boot, runtime_fields


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONFIG = "sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2"


def argv_for(mode, extra=()):
    argv = ["--model-path", "/unused/cpu-test", "--tp", "4", "--port", "31900"]
    for flag, value in launch.stage1.ENGINE_VALUES.items():
        argv.extend([flag, value])
    argv.extend(["--convreplay-online-state-only", "--enable-convreplay-online-planner",
                 "--enable-prefill-gdn-graph", "--spc-execution-mode", mode])
    return argv + list(extra)


def tuning(arch=9):
    # Run the actual tuning table with CPU device metadata, never CUDA calls.
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(
        get_device_capability=lambda: (arch, 0),
        get_device_properties=lambda: SimpleNamespace(multi_processor_count=132),
    )
    source = ROOT / "main_lib/sglang/python/sglang/srt/distributed/device_communicators/configs/custom_all_reduce_v2.py"
    with patch.dict(sys.modules, torch=torch):
        module = runpy.run_path(str(source))
    return module["get_all_reduce_config"](4)


def replay_fields(mode, tuned):
    fields = runtime_fields()
    settings = launch.MODES[mode]
    comm = fields["model_runner"].tp_group.ca_comm
    comm.world_size = 4
    comm.max_pull_size = settings["pull_mib"] * launch.MIB
    comm.max_push_size = min(tuned.max_push_bytes, 16 * launch.MIB)
    if mode == "current":
        tuned = tuned._replace(**{
            context: getattr(tuned, context)._replace(two_shot_pull_threshold=comm.max_pull_size)
            for context in ("graph", "eager")
        })
    comm.config = tuned.clip(max_push_bytes=comm.max_push_size, max_pull_bytes=comm.max_pull_size)
    graph = fields["model_runner"].prefill_cuda_graph_runner
    shape_type = type(next(iter(graph.backend._graphs)))
    graph.capture_num_tokens = settings["buckets"][:]
    graph.max_num_tokens = settings["buckets"][-1]
    graph.backend._graphs = {shape_type(size, None): object() for size in graph.capture_num_tokens}
    return fields


@contextmanager
def replay_boot(mode, arch=9, environment=None):
    tuned = tuning(arch)
    config = ModuleType(CONFIG)
    config.get_all_reduce_config = lambda tp: tuned if tp == 4 else None
    with cpu_boot(environment) as fixture:
        base, imports, calls, original = fixture
        guarded_import = builtins.__import__

        def import_config(name, *args, **kwargs):
            if name == CONFIG:
                return config
            return guarded_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_config):
            launch.bootstrap(argv_for(mode))
            runtime = base.accounting.Runtime(replay_fields(mode, tuned))
            yield base, runtime, imports, calls, original


class ReplayTests(unittest.TestCase):
    def test_import_is_lightweight_and_has_no_environment_side_effects(self):
        original_import = builtins.__import__

        def guard(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "sglang"} or name == "launch_quality_full_baseline":
                raise AssertionError("Heavy import: " + name)
            return original_import(name, *args, **kwargs)

        with patch.dict(os.environ, ENV, clear=True), patch("builtins.__import__", side_effect=guard):
            module = runpy.run_path(str(HERE / "launch_spc_execution_replay.py"))
            self.assertTrue(callable(module["bootstrap"]))
            self.assertEqual(dict(os.environ), ENV)

    def test_mode_normalizes_shared_template_and_preserves_engine_contract(self):
        for mode, settings in launch.MODES.items():
            for buckets in ([], launch.stage1.BUCKETS[:-2], launch.stage1.BUCKETS):
                extra = ["--cuda-graph-bs-prefill", *map(str, buckets)] if buckets else []
                argv = argv_for(mode, extra)
                before = argv[:]
                parsed_mode, result = launch.parse_experiment(argv)
                self.assertEqual(parsed_mode, mode)
                start = result.index("--cuda-graph-bs-prefill")
                self.assertEqual(list(map(int, result[start + 1:])), settings["buckets"])
                self.assertNotIn("--spc-execution-mode", result)
                self.assertNotIn("--custom-ar-pull-mib", result)
                self.assertNotIn("--prefill-graph-cap", result)
                for flag, value in launch.stage1.ENGINE_VALUES.items():
                    self.assertEqual(result[result.index(flag) + 1], value)
                self.assertEqual(argv, before)
        default = argv_for("current")[:-2]
        self.assertEqual(launch.parse_experiment(default), launch.parse_experiment(argv_for("current")))
        self.assertEqual(launch.parse_experiment(argv_for("current"))[1],
                         launch.stage1.parse_experiment(default))

    def test_conflicting_execution_or_spc_settings_are_rejected(self):
        for mode in launch.MODES:
            good = launch.MODES[mode]
            for flag, value in (("--prefill-graph-cap", good["buckets"][-1]),
                                ("--custom-ar-pull-mib", good["pull_mib"])):
                launch.parse_experiment(argv_for(mode, [f"{flag}={value}"]))
            extras = [
                ["--spc-execution-mode", mode], ["--spc-execution-mode", "legacy"],
                ["--prefill-graph-cap", "1234"], ["--custom-ar-pull-mib", "64"],
                ["--prefill-graph-cap", str(good["buckets"][-1])] * 2,
                ["--cuda-graph-bs-prefill", "777"], ["--convreplay-online-async-planner"],
                ["--convreplay-online-ab-cost-path=unused.json"], ["--reclaim-policy", "whole"],
                ["--convreplay-online-refresh-warmup-requests", "8"],
            ]
            for extra in extras:
                with self.subTest(mode=mode, extra=extra), self.assertRaises(ValueError):
                    launch.parse_experiment(argv_for(mode, extra))
            for flag in launch.stage1.ENGINE_VALUES:
                argv = argv_for(mode)
                argv[argv.index(flag) + 1] = "wrong"
                with self.subTest(mode=mode, flag=flag), self.assertRaises(ValueError):
                    launch.parse_experiment(argv)

    def test_bootstrap_cleans_ar_before_base_import_and_is_idempotent(self):
        polluted = dict(ENV, SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2="0",
                        SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB="8192",
                        SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB="4096",
                        SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB="65536",
                        SGLANG_USE_JIT_ALL_REDUCE="0")
        for mode in launch.MODES:
            with replay_boot(mode, environment=polluted) as (base, _, imports, calls, _):
                env = imports[0][1]
                self.assertEqual(env["SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2"], "1")
                self.assertEqual(env["SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB"], "16384")
                self.assertEqual(env.get("SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB"),
                                 "32768" if mode == "current" else None)
                self.assertNotIn("SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB", env)
                self.assertNotIn("SGLANG_USE_JIT_ALL_REDUCE", env)
                snapshot, init = base.accounting.memory_snapshot, base.accounting.Runtime.__init__
                self.assertIs(launch.bootstrap(argv_for(mode))[0], base)
                self.assertIs(base.accounting.memory_snapshot, snapshot)
                self.assertIs(base.accounting.Runtime.__init__, init)
                self.assertEqual(calls, [])
                with self.assertRaisesRegex(ValueError, "Cannot change"):
                    launch.install_hooks(base.accounting, "legacy" if mode == "current" else "current")

    def test_bad_environment_and_frozen_ar_import_fail_before_base_import(self):
        for mode in launch.MODES:
            for key in ENV:
                env = dict(ENV, **{key: "wrong"})
                with cpu_boot(env) as (_, imports, _, _), self.assertRaises(ValueError):
                    launch.bootstrap(argv_for(mode))
                self.assertEqual(imports, [])
            with cpu_boot() as (_, imports, _, _):
                sys.modules[V2] = SimpleNamespace(
                    _DEFAULT_MAX_SIZE=16 * launch.MIB,
                    _FORCE_PULL_SIZE_KB=32768 if mode == "legacy" else None,
                    _FORCE_PUSH_SIZE_KB=None,
                )
                with self.assertRaisesRegex(RuntimeError, "already imported"):
                    launch.bootstrap(argv_for(mode))
                self.assertEqual(imports, [])

    def test_spawn_entrypoint_reapplies_mode_without_mutating_argv_or_starting_server(self):
        for mode in launch.MODES:
            argv = [str(HERE / "launch_spc_execution_replay.py"), *argv_for(mode)]
            with cpu_boot() as (base, imports, calls, _), patch.object(sys, "argv", argv):
                module = runpy.run_path(argv[0], run_name="__mp_main__")
                self.assertIs(module["base"], base)
                self.assertEqual(module["serving_argv"], launch.parse_experiment(argv[1:])[1])
                self.assertEqual(sys.argv, argv)
                self.assertEqual(len(imports), 1)
                self.assertEqual(calls, [])

    def test_snapshots_reuse_stage1_policy_and_validate_actual_tuned_ar(self):
        for mode in launch.MODES:
            for arch in (8, 9, 10):
                with self.subTest(mode=mode, arch=arch), replay_boot(mode, arch) as fixture:
                    base, runtime, _, calls, original = fixture
                    for edge in ("start", "stop"):
                        result = base.accounting.memory_snapshot(runtime, edge)
                        self.assertEqual(result["spc_execution_mode"], mode)
                        self.assertEqual(result["spc_policy"], launch.stage1.spc_policy(runtime))
                        self.assertEqual(result["prefill_graph"]["buckets"], launch.MODES[mode]["buckets"])
                        ar = result["custom_all_reduce_v2"]
                        self.assertEqual(ar["max_pull_size"], launch.MODES[mode]["pull_mib"] * launch.MIB)
                        self.assertTrue(all(ar["config"][context]["two_shot_pull_threshold"] == ar["max_pull_size"]
                                            for context in ("graph", "eager")))
                        json.dumps(result, allow_nan=False)
                    self.assertEqual(len(calls), 2)
                    self.assertNotIn("spc_execution_mode", original)
                    result["prefill_graph"]["buckets"].clear()
                    self.assertEqual(runtime.model_runner.prefill_cuda_graph_runner.capture_num_tokens,
                                     launch.MODES[mode]["buckets"])

    def test_runtime_graph_capacity_threshold_and_policy_mismatches_fail(self):
        mutations = [
            lambda r: r.prefill_cuda_graph_runner.capture_num_tokens.pop(),
            lambda r: r.prefill_cuda_graph_runner.backend._graphs.clear(),
            lambda r: setattr(r.prefill_cuda_graph_runner, "max_num_tokens", 16384),
            lambda r: setattr(r.tp_group.ca_comm, "max_pull_size", 64 * launch.MIB),
            lambda r: setattr(r.tp_group.ca_comm, "max_push_size", 16 * launch.MIB),
            lambda r: setattr(r.tp_group.ca_comm, "disabled", True),
            lambda r: setattr(r.tp_group.ca_comm, "world_size", 2),
            lambda r: setattr(r.tp_group.ca_comm, "config", r.tp_group.ca_comm.config._replace(
                eager=r.tp_group.ca_comm.config.eager._replace(two_shot_pull_threshold=1))),
            lambda r: setattr(r.tp_group.ca_comm, "config", r.tp_group.ca_comm.config._replace(
                graph=r.tp_group.ca_comm.config.graph._replace(one_shot_push_threshold=1))),
        ]
        tuned = tuning()
        for mode in launch.MODES:
            with replay_boot(mode) as (base, _, _, _, _):
                for mutate in mutations:
                    runtime = base.accounting.Runtime(replay_fields(mode, tuned))
                    mutate(runtime.model_runner)
                    with self.subTest(mode=mode, mutate=mutate), self.assertRaises(ValueError):
                        base.accounting.memory_snapshot(runtime)
                runtime = base.accounting.Runtime(replay_fields(mode, tuned))
                runtime._online_planner.refresh_warmup_requests = 8
                with self.assertRaisesRegex(ValueError, "policy mismatch"):
                    base.accounting.memory_snapshot(runtime)

    def test_core_graph_eligibility_keeps_large_legacy_batches_eager(self):
        source = ROOT / "main_lib/sglang/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py"
        tree = ast.parse(source.read_text())
        method = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == "can_replay_locally")
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[]))
        namespace = dict(Backend=SimpleNamespace(BREAKABLE="breakable"),
                         _MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR=2)
        exec(compile(module, str(source), "exec"), namespace)
        for mode, settings in launch.MODES.items():
            runner = SimpleNamespace(
                _is_full_backend=False, prefill_backend_name="breakable",
                has_mha_companion_layers=False, allow_smallest_bucket_padding=False,
                capture_num_tokens=settings["buckets"], max_num_tokens=settings["buckets"][-1],
                _pad_to_bucket=lambda n, buckets: next(b for b in buckets if b >= n),
            )
            for tokens in (4096, 4097, 6144, 8192, 8193):
                eligible = namespace["can_replay_locally"](
                    runner, batch_size=1, num_tokens=tokens, input_embeds=None,
                    replace_embeds=None, prefix_lens=None, is_target_verify=False,
                    capture_hidden_mode=None, return_logprob=False,
                )
                with self.subTest(mode=mode, tokens=tokens):
                    self.assertEqual(eligible, tokens <= settings["buckets"][-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
