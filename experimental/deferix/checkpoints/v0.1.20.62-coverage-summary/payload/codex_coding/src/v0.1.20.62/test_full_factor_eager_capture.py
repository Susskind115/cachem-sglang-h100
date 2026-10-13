"""CPU simulation of actual launcher patches and Radix forward branches.

AST extraction avoids importing server/GPU dependencies. Kernel execution is
stubbed; these tests cover ordinary eager, not piecewise or GPU equivalence.
"""

import ast
from pathlib import Path
import sys
from types import MethodType, ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "codex_coding/src/v0.1.20.61/launch_full_factor.py"
RADIX = ROOT / "main_lib/sglang/python/sglang/srt/layers/radix_linear_attention.py"
CACHE = Path(__file__).with_name("full_factor_paged_cache.py")


def execute_nodes(nodes, namespace, path):
    future = ast.parse("from __future__ import annotations").body
    module = ast.Module(body=future + nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


class EagerCaptureTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.captures = []
        self.output = object()
        self.pool = NS(
            mamba2_layer_index=Mock(side_effect=self.layer_index),
            mamba2_layer_cache=Mock(return_value=NS(temporal=object(), conv=[object()])),
        )
        backend = NS(
            linear_attn_backend=NS(
                req_to_token_pool=self.pool,
                convreplay_runtime_manager=NS(
                    record_install_layer_weights=Mock(),
                    install_source_conv=Mock(return_value=object()),
                ),
                convreplay_install_graph_states=(object(),),
            ),
            forward=Mock(side_effect=self.backend_forward),
        )
        # Compile the real class, retaining its real forward branch ordering.
        self.radix = ModuleType("sglang.srt.layers.radix_linear_attention")
        self.radix.__dict__.update(torch=torch, nn=torch.nn)
        self.radix.get_attn_backend = Mock(return_value=backend)
        self.radix.get_tc_piecewise_forward_context = Mock(return_value=None)
        self.radix.is_in_breakable_cuda_graph = Mock(return_value=False)
        self.radix.unified_linear_attention_with_output = Mock()
        self.radix.bcg_unified_linear_attention_with_output = Mock()
        radix_class = next(n for n in ast.parse(RADIX.read_text()).body
                           if isinstance(n, ast.ClassDef) and n.name == "RadixLinearAttention")
        execute_nodes([radix_class], self.radix.__dict__, RADIX)
        self.backend = backend
        self.graph_module = ModuleType("sglang.srt.model_executor.gdn_prefill_graph")
        self.graph_module.gdn_prefill_graph_forward = Mock(side_effect=self.graph_forward)
        layers = ModuleType("sglang.srt.layers")
        layers.radix_linear_attention = self.radix
        self.modules = {
            name: ModuleType(name) for name in
            ("sglang", "sglang.srt", "sglang.srt.model_executor")
        }
        self.modules.update({
            "sglang.srt.layers": layers,
            self.radix.__name__: self.radix,
            self.graph_module.__name__: self.graph_module,
        })
        module_patch = patch.dict(sys.modules, self.modules)
        module_patch.start()
        self.addCleanup(module_patch.stop)
        tree = ast.parse(LAUNCHER.read_text())
        start = next(i for i, n in enumerate(tree.body)
                     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                     and n.targets[0].id == "graph_original")
        end = next(i for i, n in enumerate(tree.body)
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id == "prepare_original")
        store_init = next(n for n in tree.body if isinstance(n, ast.Assign)
                          and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "STORE")
        self.launch = dict(gdn=self.graph_module, SKIP_LEGACY_INSTALL=False)
        # Execute the actual initialization and top-level patch assignments too.
        execute_nodes([store_init] + tree.body[start:end], self.launch, LAUNCHER)
        self.assertIs(self.radix.RadixLinearAttention.forward, self.launch["linear"])
        self.assertIs(self.graph_module.gdn_prefill_graph_forward, self.launch["graph"])
        self.assertIsNone(self.launch["STORE"])
        self.store = NS(capture_layer=Mock(side_effect=self.capture))
        self.launch["STORE"] = self.store
        self.layer = self.radix.RadixLinearAttention(
            41, 1, 1, 2, 2, 2, 2, conv_weights=torch.ones(8, 3),
            A_log=torch.tensor([0.25, 0.5]), dt_bias=torch.tensor([0.75, 1.0]),
        )
        self.raw = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        self.a = torch.full((4, 2), 2.0)
        self.b = torch.full((4, 2), 3.0)

    def layer_index(self, layer_id):
        self.events.append("index")
        return {41: 3, 53: 6}[layer_id]

    def capture(self, *args):
        self.events.append("capture")
        self.captures.append((args, args[0].clone()))

    def backend_forward(self, **kwargs):
        self.events.append("backend")
        # Model convolution consuming/mutating its input after capture.
        kwargs["mixed_qkv"].fill_(-99)
        return self.output

    def graph_forward(self, *args, **kwargs):
        self.events.append("graph")
        self.graph_args, self.graph_kwargs = args, kwargs
        args[0].fill_(-99)
        return self.output

    def batch(self, mode="extend", metadata=None, include_metadata=True):
        batch = NS(forward_mode=NS(is_extend=lambda: mode == "extend"))
        if include_metadata:
            batch.gdn_prefill_graph_metadata = metadata
        return batch

    def run_forward(self, batch, kwargs=False):
        if kwargs:
            return self.layer.forward(forward_batch=batch, mixed_qkv=self.raw,
                                      a=self.a, b=self.b)
        return self.layer.forward(batch, self.raw, self.a, self.b)

    def assert_capture(self, expected_raw, index=3):
        self.assertEqual(self.store.capture_layer.call_count, 1)
        args, raw_snapshot = self.captures[0]
        for actual, expected in zip(args[:5],
                                    (self.raw, self.a, self.b, self.layer.A_log, self.layer.dt_bias)):
            self.assertIs(actual, expected)
        self.assertEqual(args[5], index)
        self.assertTrue(torch.equal(raw_snapshot, expected_raw))

    def test_ordinary_eager_positional_capture_precedes_backend(self):
        batch = self.batch()
        expected = self.raw.clone()
        self.assertIs(self.run_forward(batch), self.output)
        self.assert_capture(expected)
        self.assertEqual(self.events, ["index", "capture", "backend"])
        self.backend.forward.assert_called_once_with(
            layer=self.layer, forward_batch=batch, mixed_qkv=self.raw, a=self.a, b=self.b)

    def test_ordinary_eager_kwargs_and_missing_metadata_use_mapped_layer_index(self):
        self.layer.layer_id = 53
        expected = self.raw.clone()
        self.assertIs(self.run_forward(self.batch(include_metadata=False), kwargs=True), self.output)
        self.assert_capture(expected, index=6)
        self.pool.mamba2_layer_index.assert_called_once_with(53)
        self.assertEqual(self.events, ["index", "capture", "backend"])

    def test_decode_and_idle_do_not_capture_or_resolve_index(self):
        for mode in ("decode", "idle"):
            with self.subTest(mode=mode):
                self.assertIs(self.run_forward(self.batch(mode)), self.output)
        self.store.capture_layer.assert_not_called()
        self.pool.mamba2_layer_index.assert_not_called()
        self.assertEqual(self.events, ["backend", "backend"])

    def test_startup_store_none_is_safe_for_eager_and_graph(self):
        self.launch["STORE"] = None
        self.assertIs(self.run_forward(self.batch(), kwargs=True), self.output)
        self.assertIs(self.run_forward(self.batch(metadata={})), self.output)
        self.store.capture_layer.assert_not_called()
        self.assertEqual(self.events, ["backend", "index", "graph"])

    def test_graph_captures_once_and_preserves_skip_legacy_install(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                self.events.clear()
                self.captures.clear()
                self.store.capture_layer.reset_mock()
                self.pool.mamba2_layer_index.reset_mock()
                self.launch["SKIP_LEGACY_INSTALL"] = skip
                self.raw.copy_(torch.arange(32).reshape(4, 8))
                expected = self.raw.clone()
                metadata = {}  # Non-None metadata must select graph even if falsey.
                self.assertIs(self.run_forward(self.batch(metadata=metadata), kwargs=True), self.output)
                self.assert_capture(expected)
                self.assertEqual(self.events, ["index", "capture", "graph"])
                self.backend.forward.assert_not_called()
                self.pool.mamba2_layer_index.assert_called_once_with(41)
                self.assertIs(self.graph_args[10], metadata)
                self.assertEqual(self.graph_kwargs["layer_index"], 3)
                expected_install = () if skip else self.backend.linear_attn_backend.convreplay_install_graph_states
                self.assertEqual(self.graph_kwargs["install_states"], expected_install)

    def test_piecewise_and_breakable_paths_are_not_captured(self):
        self.radix.get_tc_piecewise_forward_context.return_value = object()
        for breakable in (False, True):
            with self.subTest(breakable=breakable):
                self.radix.is_in_breakable_cuda_graph.return_value = breakable
                output = self.run_forward(self.batch())
                self.assertEqual(tuple(output.shape), (1, 4, 2, 2))
                self.assertEqual(output.device.type, "cpu")
        self.radix.unified_linear_attention_with_output.assert_called_once()
        self.radix.bcg_unified_linear_attention_with_output.assert_called_once()
        self.store.capture_layer.assert_not_called()
        self.pool.mamba2_layer_index.assert_not_called()
        self.backend.forward.assert_not_called()

    def capacity_store(self, capacity):
        cache_class = next(n for n in ast.parse(CACHE.read_text()).body
                           if isinstance(n, ast.ClassDef) and n.name == "PagedFullFactorCache")
        method = next(n for n in cache_class.body
                      if isinstance(n, ast.FunctionDef) and n.name == "capture_layer")
        self.capture_kernel = Mock(side_effect=lambda pool, raw, a, b, al, dt, layer, *slots:
                                   self.capture(raw, a, b, al, dt, layer))
        module = ModuleType("sglang.kernels.ops.mamba.convreplay_paged_capture")
        module.capture_paged_layer = self.capture_kernel
        module_patch = patch.dict(sys.modules, {module.__name__: module})
        module_patch.start()
        self.addCleanup(module_patch.stop)
        namespace = {}
        execute_nodes([method], namespace, CACHE)
        store = NS(slots=torch.full((capacity,), -1, dtype=torch.int64),
                   gate_slots=torch.full((capacity,), -1, dtype=torch.int64),pool=object())
        store.capture_layer = MethodType(namespace["capture_layer"], store)
        self.launch["STORE"] = store
        return store

    def test_eager_at_slots_capacity_uses_existing_capture_method(self):
        store = self.capacity_store(4)
        slots_pointer = store.slots.data_ptr()
        expected = self.raw.clone()
        self.assertIs(self.run_forward(self.batch()), self.output)
        self.capture_kernel.assert_called_once_with(store.pool,self.raw,self.a,self.b,
            self.layer.A_log,self.layer.dt_bias,3,store.slots,store.gate_slots)
        self.assertEqual(self.captures[0][0][5], 3)
        self.assertTrue(torch.equal(self.captures[0][1], expected))
        self.assertEqual(self.events, ["index", "capture", "backend"])
        self.assertEqual(store.slots.data_ptr(), slots_pointer)
        self.assertTrue(bool((store.slots == -1).all()))

    def test_eager_slots_overflow_raises_before_kernels_and_backend(self):
        self.capacity_store(3)
        with self.assertRaisesRegex(RuntimeError, "padded capture exceeds metadata capacity"):
            self.run_forward(self.batch(), kwargs=True)
        self.capture_kernel.assert_not_called()
        self.backend.forward.assert_not_called()
        self.assertEqual(self.events, ["index"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
