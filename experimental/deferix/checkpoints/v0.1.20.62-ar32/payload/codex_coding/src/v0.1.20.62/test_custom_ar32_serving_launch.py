"""CPU-only checks for the regular serving launcher; no SGLang or GPU imports."""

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

from custom_ar32_config import configure_env, describe_communicator
import launch_reclaim_strategy_confirmation as serving


ENABLE = "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2"
CAP = "SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB"
PULL = "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB"
PUSH = "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB"
ALIAS = "SGLANG_USE_JIT_ALL_REDUCE"
V2 = "sglang.srt.distributed.device_communicators.custom_all_reduce_v2"
DEFAULT_BUCKETS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
LAUNCHER = Path(__file__).with_name("launch_reclaim_strategy_confirmation.py")


def frozen_v2(pull=32768, push=None, cap=16 * 1024 * 1024):
    return SimpleNamespace(
        _DEFAULT_MAX_SIZE=cap, _FORCE_PULL_SIZE_KB=pull, _FORCE_PUSH_SIZE_KB=push,
    )


@contextmanager
def boot_context(environment=None, loaded=None):
    class Cache:
        def __init__(self, *args, **kwargs):
            self.options = kwargs

        def clear(self):
            pass

        def reclaim_record(self, record, required_pages):
            pass

        def report(self):
            return {}

    existing = ModuleType("launch_cold_tail_factor")
    accounting = SimpleNamespace(memory_snapshot=lambda runtime: {"original": True})
    existing.base = SimpleNamespace(budget=SimpleNamespace(accounting=accounting))
    existing.cache_class = Cache
    events = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in ("launch_cold_tail_factor", "launch_tail_reclaim_serving"):
            events.append((name, dict(os.environ)))
            if name == "launch_cold_tail_factor":
                # Emulate the first SGLang import freezing its workspace settings.
                sys.modules.setdefault(V2, frozen_v2(
                    pull=int(os.environ[PULL]) if PULL in os.environ else None,
                    push=int(os.environ[PUSH]) if PUSH in os.environ else None,
                    cap=int(os.environ[CAP]) * 1024,
                ))
                return existing
        if (name.split(".")[0] in {"torch", "sglang"}
                or "benchmark" in name or "precision" in name):
            raise AssertionError("Unexpected serving dependency: " + name)
        return original_import(name, *args, **kwargs)

    with patch.dict(os.environ, environment or {}, clear=True), patch.dict(sys.modules):
        sys.modules.pop(V2, None)
        if loaded is not None:
            sys.modules[V2] = loaded
        with patch("builtins.__import__", side_effect=guarded_import):
            yield existing, events


class ArgumentTests(unittest.TestCase):
    def buckets(self, args):
        index = args.index("--cuda-graph-bs-prefill")
        return list(map(int, args[index + 1:]))

    def test_default_8k_and_explicit_4k_buckets(self):
        for cap in (4096, 8192):
            with self.subTest(cap=cap):
                policy, args = serving.parse_experiment([
                    "--prefill-graph-cap", str(cap), "--enable-prefill-gdn-graph",
                ])
                self.assertEqual(policy, "tail8")
                expected = DEFAULT_BUCKETS + ([6144, 8192] if cap == 8192 else [])
                self.assertEqual(self.buckets(args), expected)
                if cap == 8192:
                    self.assertEqual(serving.parse_experiment(args), (policy, args))

    def test_explicit_buckets_only_add_cap(self):
        for cap, values in ((4096, [16, 2048]), (8192, [16, 4096]),
                            (8192, [16, 6144])):
            with self.subTest(cap=cap, values=values):
                _, args = serving.parse_experiment([
                    "--prefill-graph-cap", str(cap), "--enable-prefill-gdn-graph",
                    "--cuda-graph-bs-prefill", *map(str, values),
                ])
                self.assertEqual(self.buckets(args), sorted(set(values) | {cap}))

    def test_explicit_buckets_retain_original_sort_and_dedup(self):
        _, args = serving.parse_experiment([
            "--enable-prefill-gdn-graph", "--cuda-graph-bs-prefill",
            "4096", "16", "16", "8192",
        ])
        self.assertEqual(self.buckets(args), [16, 4096, 8192])

    def test_unknown_engine_arguments_pass_through(self):
        engine = ["--model-path", "/models/test", "--port=31500",
                  "--future-engine-flag", "value", "--custom-ar-pull-mib-extra", "7"]
        self.assertEqual(serving.parse_experiment([
            "--custom-ar-pull-mib=16", "--reclaim-policy", "whole", *engine,
        ]), ("whole", engine))

    def test_non_gdn_bucket_arguments_pass_through(self):
        engine = ["--cuda-graph-bs-prefill", "16", "4096", "--port", "31500"]
        self.assertEqual(serving.parse_experiment(engine), ("tail8", engine))

    def test_cap_conflict(self):
        with self.assertRaisesRegex(ValueError, "exceed"):
            serving.parse_experiment([
                "--prefill-graph-cap", "4096", "--enable-prefill-gdn-graph",
                "--cuda-graph-bs-prefill", "6144",
            ])

    def test_invalid_ar_size_is_rejected_without_import_or_env_changes(self):
        with boot_context({"unrelated": "keep"}) as (_, events):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                serving.bootstrap(["--custom-ar-pull-mib", "24"])
            self.assertEqual(dict(os.environ), {"unrelated": "keep"})
            self.assertEqual(events, [])


class BootstrapTests(unittest.TestCase):
    def test_module_import_and_parse_remain_lightweight(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if (name.startswith("launch_") or name.split(".")[0] in {"torch", "sglang"}
                    or "benchmark" in name or "precision" in name):
                raise AssertionError("Premature import: " + name)
            return original_import(name, *args, **kwargs)

        with patch.dict(os.environ, {ALIAS: "0"}, clear=True):
            with patch("builtins.__import__", side_effect=guarded_import):
                module = runpy.run_path(str(LAUNCHER))
                self.assertEqual(module["parse_experiment"]([]), ("tail8", []))
            self.assertEqual(dict(os.environ), {ALIAS: "0"})

    def test_clean_and_polluted_env_are_applied_before_first_launcher_import(self):
        polluted = {ENABLE: "0", CAP: "65536", PULL: "8192", PUSH: "4096",
                    ALIAS: "0", "CUDA_VISIBLE_DEVICES": "keep"}
        for environment in ({}, polluted):
            for size in (16, 32):
                with self.subTest(environment=environment, size=size):
                    argv = ["--port", "31500"]
                    if size == 16:
                        argv += ["--custom-ar-pull-mib", "16"]
                    with boot_context(environment) as (existing, events):
                        base, args = serving.bootstrap(argv)
                        expected = configure_env(environment, size == 32)
                        self.assertIs(base, existing.base)
                        self.assertEqual(args, ["--port", "31500"])
                        self.assertEqual(events[0][0], "launch_cold_tail_factor")
                        self.assertTrue(all(env == expected for _, env in events))
                        self.assertEqual(dict(os.environ), expected)
                        self.assertEqual(existing.cache_class().options, {
                            "tail_reclaim_headroom_pages": 8,
                            "reclaim_selection": "sequential", "tail_reclaim": True,
                        })

    def test_explicit_32_and_other_policy(self):
        with boot_context() as (existing, _):
            serving.bootstrap(["--custom-ar-pull-mib=32", "--reclaim-policy", "whole"])
            self.assertEqual(os.environ[PULL], "32768")
            options = existing.cache_class().options
            self.assertFalse(options["tail_reclaim"])
            self.assertEqual(options["tail_reclaim_headroom_pages"], 0)

    def test_bootstrap_is_idempotent(self):
        with boot_context() as (existing, _):
            first = serving.bootstrap([])
            initialize = existing.cache_class.__init__
            snapshot = existing.base.budget.accounting.memory_snapshot
            self.assertEqual(serving.bootstrap([]), first)
            self.assertIs(existing.cache_class.__init__, initialize)
            self.assertIs(existing.base.budget.accounting.memory_snapshot, snapshot)

    def test_imported_v2_matching_configuration_is_allowed(self):
        for size in (16, 32):
            with self.subTest(size=size):
                loaded = frozen_v2(pull=32768 if size == 32 else None)
                with boot_context(loaded=loaded) as (_, events):
                    serving.bootstrap(["--custom-ar-pull-mib", str(size)])
                    self.assertTrue(events)

    def test_imported_v2_conflicts_fail_before_mutation_or_launcher_import(self):
        cases = [(32, frozen_v2(pull=None)), (16, frozen_v2()),
                 (32, frozen_v2(push=4096)), (32, frozen_v2(cap=32 * 1024 * 1024)),
                 (32, SimpleNamespace())]
        for size, loaded in cases:
            with self.subTest(size=size, loaded=loaded):
                with boot_context({ALIAS: "0"}, loaded) as (_, events):
                    with self.assertRaisesRegex(RuntimeError, "already imported.*fresh process"):
                        serving.bootstrap(["--custom-ar-pull-mib", str(size)])
                    self.assertEqual(events, [])
                    self.assertEqual(dict(os.environ), {ALIAS: "0"})

    def test_second_bootstrap_cannot_silently_change_frozen_ar(self):
        with boot_context():
            serving.bootstrap([])
            with self.assertRaisesRegex(RuntimeError, "custom-ar-pull-mib 16"):
                serving.bootstrap(["--custom-ar-pull-mib", "16"])
            self.assertEqual(os.environ[PULL], "32768")

    def test_spawn_main_reapplies_cli_without_starting_server(self):
        for size in (16, 32):
            with self.subTest(size=size):
                argv = [str(LAUNCHER), "--custom-ar-pull-mib", str(size),
                        "--prefill-graph-cap", "4096", "--enable-prefill-gdn-graph"]
                with boot_context({ALIAS: "0"}) as (existing, events):
                    with patch.object(sys, "argv", argv):
                        module = runpy.run_path(str(LAUNCHER), run_name="__mp_main__")
                        self.assertEqual(sys.argv, argv)
                    self.assertIs(module["base"], existing.base)
                    self.assertEqual(events[0][1], configure_env({ALIAS: "0"}, size == 32))
                    self.assertEqual(module["serving_argv"], [
                        "--enable-prefill-gdn-graph", "--cuda-graph-bs-prefill",
                        *map(str, DEFAULT_BUCKETS),
                    ])


class RuntimeSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.original_result = {"original": 17, "nested": {"keep": True}}

        def original(runtime, *args, **kwargs):
            self.calls.append((runtime, args, kwargs))
            return self.original_result

        self.accounting = SimpleNamespace(memory_snapshot=original)
        self.base = SimpleNamespace(budget=SimpleNamespace(accounting=self.accounting))

    def test_actual_communicator_and_single_variant_graph_snapshot(self):
        ShapeKey = namedtuple("ShapeKey", "size variant_label")
        comm = SimpleNamespace(
            max_pull_size=32 * 1024 * 1024, max_push_size=2 * 1024 * 1024,
            disabled=False, _graph_counter=123,
            config=SimpleNamespace(graph={"two_shot_pull_threshold": 32 * 1024 * 1024},
                                   eager={"two_shot_pull_threshold": 32 * 1024 * 1024}),
        )
        graph = SimpleNamespace(
            capture_num_tokens=[4096, 6144, 8192], gdn_graph_stats={"replays": 5},
            backend=SimpleNamespace(_graphs={ShapeKey(6144, None): object(),
                                             ShapeKey(8192, None): object()}),
        )
        runtime = SimpleNamespace(model_runner=SimpleNamespace(
            tp_group=SimpleNamespace(ca_comm=comm), prefill_cuda_graph_runner=graph,
        ))
        serving.install_runtime_snapshot(self.base)
        self.assertEqual(self.calls, [])
        result = self.accounting.memory_snapshot(runtime, "control_start", flag=True)
        self.assertEqual(self.calls, [(runtime, ("control_start",), {"flag": True})])
        self.assertEqual(result["original"], 17)
        self.assertIs(result["nested"], self.original_result["nested"])
        self.assertEqual(set(self.original_result), {"original", "nested"})
        self.assertEqual(result["custom_all_reduce_v2"], {
            **describe_communicator(comm), "disabled": False, "graph_inputs_registered": 123,
        })
        self.assertEqual(result["prefill_graph"], {
            "buckets": [4096, 6144, 8192],
            "shapes": [{"size": 6144, "variant_label": None},
                       {"size": 8192, "variant_label": None}],
            "stats": {"replays": 5},
        })
        json.dumps(result, allow_nan=False)
        graph.capture_num_tokens.append(16384)
        graph.gdn_graph_stats["replays"] = 6
        comm._graph_counter = 124
        self.assertEqual(result["prefill_graph"]["buckets"], [4096, 6144, 8192])
        self.assertEqual(result["prefill_graph"]["stats"], {"replays": 5})
        self.assertEqual(self.accounting.memory_snapshot(runtime)["custom_all_reduce_v2"]
                         ["graph_inputs_registered"], 124)

    def test_missing_and_none_runtime_fields(self):
        runtimes = [None, SimpleNamespace(), SimpleNamespace(model_runner=None),
                    SimpleNamespace(model_runner=SimpleNamespace()),
                    SimpleNamespace(model_runner=SimpleNamespace(
                        tp_group=None, prefill_cuda_graph_runner=None)),
                    SimpleNamespace(model_runner=SimpleNamespace(
                        tp_group=SimpleNamespace(ca_comm=None),
                        prefill_cuda_graph_runner=SimpleNamespace(
                            capture_num_tokens=None, backend=None, gdn_graph_stats=None))),
                    SimpleNamespace(model_runner=SimpleNamespace(
                        prefill_cuda_graph_runner=SimpleNamespace(
                            backend=SimpleNamespace(_graphs=None))))]
        serving.install_runtime_snapshot(self.base)
        for runtime in runtimes:
            with self.subTest(runtime=runtime):
                result = self.accounting.memory_snapshot(runtime)
                self.assertEqual(result["prefill_graph"], {"buckets": [], "shapes": [], "stats": {}})
                self.assertTrue(result["custom_all_reduce_v2"]["disabled"])
                self.assertIsNone(result["custom_all_reduce_v2"]["graph_inputs_registered"])
                self.assertEqual(result["original"], 17)

    def test_snapshot_installation_is_idempotent_and_lazy(self):
        serving.install_runtime_snapshot(self.base)
        installed = self.accounting.memory_snapshot
        serving.install_runtime_snapshot(self.base)
        self.assertIs(self.accounting.memory_snapshot, installed)
        self.assertEqual(self.calls, [])
        self.accounting.memory_snapshot(SimpleNamespace(), "control_stop")
        self.assertEqual(len(self.calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
