"""U7: explicit Deferix factory against the native real-CPU fixture.

Run with CUDA_VISIBLE_DEVICES='' python <this file> -v.
No valuation or cost-file IO is needed for this lifecycle.
"""

import inspect
import os
import pickle
import subprocess
from contextlib import redirect_stdout
from collections import OrderedDict
from pathlib import Path
import sys
import tempfile
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v0.1.20.65"))
import benchmark_native_information_reuse as benchmark
from test_lease_factor_differential import snapshot as lease_snapshot
from test_prepare_factor_differential import freeze


def snapshot(fixture):
    cache = fixture.cache
    result = lease_snapshot(cache, cache.runtime)
    result.update(
        nodes=freeze({key: record.group for key, record in cache._node_records.items()}),
        payload=freeze({key: fixture.payload(record.ref)
                        for key, record in cache.records.items()}),
        counters=benchmark.counts(cache),
    )
    return result


def bind_runtime(runtime, cache):
    from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
        ReplaySSMConvReplayRuntimeManager as Runtime,
    )

    runtime._full_factor_store = cache
    runtime._online_planner = None
    runtime._runtime_plan_catalog = SimpleNamespace(plans={})
    runtime._factor_transition = runtime._state_transition = None
    runtime._active_route_leases = {}
    # Replace the fixture's synthetic State transition with the real CPU no-op path.
    for name in (
        "_get_state_transition", "_prepare_state_capture_batch",
        "prepare_state_only_batch", "_register_runtime_tree_spans",
        "register_tree_spans_for_request", "on_full_factor_insert_result",
        "on_full_factor_node_split", "_finish_runtime_state_installs",
        "finish_state_installs",
    ):
        setattr(runtime, name, MethodType(getattr(Runtime, name), runtime))


class DeferixStoreIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=''")
        cls.api = benchmark.backend()

    def test_runtime_initialization_and_failed_store_binding(self):
        from sglang.srt.mem_cache.full_factor import integration
        from sglang.srt.mem_cache.full_factor.config import DeferixConfig
        from sglang.srt.mem_cache.convreplay_unified_value import UnifiedPlannerConfig

        fixture = benchmark.build(128, "cold")
        runtime = fixture.cache.runtime
        runtime._full_factor_token_capacity = fixture.cache.capacity
        runtime._online_planner = SimpleNamespace(enable_factors=False,
            _unified_planner=SimpleNamespace(config=UnifiedPlannerConfig(enable_factors=False)))
        runtime._state_transition = SimpleNamespace(entries={}, desired={})
        runtime.model_runner = SimpleNamespace(tp_rank=0, server_args=SimpleNamespace(
            chunked_prefill_size=8192, max_prefill_tokens=8192, disable_prefill_cuda_graph=True))
        with tempfile.TemporaryDirectory() as output:
            runtime._deferix_config = DeferixConfig("unused-recovery", "unused-prefill",
                                                  "unused-chain", observation_output=output)
            sentinel = object()
            runtime._full_factor_store = sentinel
            with patch.object(integration, "create_store", side_effect=RuntimeError("construct")):
                with self.assertRaisesRegex(RuntimeError, "construct"):
                    integration.initialize_runtime(runtime)
            self.assertIs(runtime._full_factor_store, sentinel)
            integration.initialize_runtime(runtime)
            cache = runtime._full_factor_store
            self.assertIs(cache.trace_restore.__self__, runtime._deferix_observer)
            self.assertIs(runtime._deferix_observer.runtime, runtime)
            self.assertIs(runtime._state_transition._deferix_observer, runtime._deferix_observer)
            self.assertFalse(runtime.group_rows_key_rebind["enabled"])
            self.assertEqual(runtime._online_planner._unified_planner.config.max_local_budget_state_equivalents, 4)
            fixture.cache = cache
            cache.clear()
            fixture.assert_drained()

    def exercise(self, factory, mapping_budget=256):
        from sglang.srt.mem_cache.full_factor import integration
        from sglang.srt.mem_cache.full_factor.cold_tail_value import ColdTailValueAdapter
        from sglang.srt.mem_cache.full_factor.config import DeferixConfig
        from sglang.srt.mem_cache.full_factor.factor_coverage_view import IncrementalCoverageIndex

        fixture = benchmark.build(128, "cold")
        old, runtime = fixture.cache, fixture.cache.runtime
        config = DeferixConfig("unused-recovery", "unused-prefill", "unused-chain")
        runtime._full_factor_token_capacity = old.pool.page_capacity * 16
        runtime.model_runner = SimpleNamespace(server_args=SimpleNamespace(
            chunked_prefill_size=mapping_budget, max_prefill_tokens=mapping_budget,
            disable_prefill_cuda_graph=True,
        ))
        if factory:
            self.assertFalse(old.pending or old.records)
            runtime._deferix_config = config
            fixture.cache = integration.create_store(runtime, config)
        cache = fixture.cache
        self.assertIs(type(cache), benchmark.native_class())
        if factory:
            self.assertIs(cache.runtime, runtime)
            self.assertIs(runtime._deferix_config, config)
            self.assertIs(type(cache.value_adapter), ColdTailValueAdapter)
            self.assertIs(type(cache.coverage_index), IncrementalCoverageIndex)
            self.assertIs(cache.value_adapter.store, cache)
            self.assertIs(cache.coverage_index.store, cache)
            self.assertEqual(cache.capacity, runtime._full_factor_token_capacity)
            self.assertEqual(len(cache.slots), len(old.slots))
            for name in integration.STORE_FLAGS:
                self.assertIs(vars(cache)[name], True, name)
            for name in ("use_reclaim_snapshot_reuse", "group_rows_key_rebind", "use_native_state"):
                self.assertIs(vars(cache)[name], False, name)
            self.assertTrue(cache.value_adapter.use_coverage_summary)
            self.assertEqual(cache.value_adapter.records_check_mode, "off")
        else:
            # Select E2 on this control instance, without changing class defaults.
            for name in integration.STORE_FLAGS:
                setattr(cache, name, True)
            cache.value_adapter = ColdTailValueAdapter(
                cache, cold_enabled=True, cold_strength=1.0,
                demand_config=config.demand_config(), use_reclaim_group_reuse=False)
            cache.coverage_index = IncrementalCoverageIndex(cache)
        benchmark.configure(cache)
        bind_runtime(runtime, cache)
        manager = fixture.req_pool._convreplay_runtime_manager
        manager.on_full_factor_node_split = runtime.on_full_factor_node_split
        manager.has_logical_span = cache.valid
        manager.invalidate_logical_span = cache.invalidate
        receipts = {}

        def save(phase):
            receipts[phase] = snapshot(fixture)

        try:
            benchmark.guard(fixture)
            self.assertTrue(inspect.isbuiltin(self.api.extension.get_hash))
            self.assertIn(type(cache.records), (dict, OrderedDict))
            self.assertIs(type(cache.pending), dict)
            cold = benchmark.request(fixture, fixture.tokens[:112], "cold")
            runtime.prepare_state_only_batch([cold])
            self.assertIn(cold.rid, cache.pending)
            self.api.hooks.support.fill_span(cache, cache.pending[cold.rid].slots, 5)
            save("prepare")
            inserted = benchmark.insert(fixture, cold)
            runtime.register_tree_spans_for_request(fixture.tree, cold, cold.origin_input_ids)
            self.assertIn(cold.rid, cache.pending)
            self.assertFalse(any(record.valid for record in cache.records.values()))
            # This result is from the same synchronous insert, with no lookup substitute.
            runtime.on_full_factor_insert_result(
                fixture.tree, cold, cold.origin_input_ids, inserted)
            self.assertNotIn(cold.rid, cache.pending)
            self.assertTrue(cache.records)
            save("publish")
            fixture.endpoint_node(fixture.tokens[:57])
            self.assertEqual(sorted((r.span_start, r.span_stop)
                                    for r in cache._node_records.values()),
                             [(0, 57), (57, 112)])
            save("split")
            runtime.finish_state_installs(cold.rid)
            save("finish")
            runtime.finish_state_installs(cold.rid)
            self.assertEqual(receipts["finish"], snapshot(fixture))
            aborted = benchmark.request(fixture, tuple(range(1000, 1064)), "unpublished")
            available = cache.pool.available_pages
            runtime.prepare_state_only_batch([aborted])
            self.assertLess(cache.pool.available_pages, available)
            runtime.finish_state_installs(aborted.rid)
            self.assertNotIn(aborted.rid, cache.pending)
            self.assertEqual(cache.pool.available_pages, available)
            save("cancel")
            cache.clear()
            fixture.assert_drained()
            save("clear")
            benchmark.guard(fixture)
            return receipts
        finally:
            for rid in set(cache.pending) | set(cache.leases) | set(cache.continuations):
                runtime.finish_state_installs(rid)
            cache.clear()
            fixture.assert_drained()
            self.api.boundary.cleanup(fixture)

    def test_factory_matches_native_cpu_lifecycle(self):
        from sglang.srt.mem_cache.full_factor import integration
        from sglang.srt.mem_cache.full_factor.cold_tail_value import ColdTailValueAdapter
        from sglang.srt.mem_cache.full_factor.factor_coverage_view import IncrementalCoverageIndex

        classes = (*benchmark.native_class().__mro__, ColdTailValueAdapter, IncrementalCoverageIndex)
        before = [(cls, dict(vars(cls))) for cls in classes]
        def isolated(factory, budget=256):
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                "--factory-side", str(int(factory)), str(budget)],
                capture_output=True, timeout=120, env=dict(os.environ))
            self.assertEqual(child.returncode, 0, child.stderr.decode(errors="replace"))
            return pickle.loads(child.stdout)
        try:
            control = isolated(False)
            actual = isolated(True)
            self.assertEqual(control, actual)
            for budget in (256, 8192):
                with self.subTest(mapping_budget=budget):
                    result = isolated(True, budget)
                    self.assertEqual(result["clear"]["available_pages"],
                                     control["clear"]["available_pages"])
        finally:
            for cls, attributes in before:
                self.assertEqual(dict(vars(cls)), attributes, cls.__name__)
            self.assertEqual(len(integration.STORE_FLAGS), 8)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--factory-side"]:
        with redirect_stdout(sys.stderr):
            DeferixStoreIntegration.setUpClass()
            classes = benchmark.native_class().__mro__
            before = {cls: dict(vars(cls)) for cls in classes}
            receipt = DeferixStoreIntegration().exercise(bool(int(sys.argv[2])), int(sys.argv[3]))
            assert all(dict(vars(cls)) == attrs for cls, attrs in before.items())
        pickle.dump(receipt, sys.stdout.buffer)
    else:
        unittest.main()
