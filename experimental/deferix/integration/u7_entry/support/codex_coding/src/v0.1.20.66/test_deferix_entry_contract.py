"""CPU entry contracts. Real AST dispatch stops before kernels; GPU is untested.

Run: python -B codex_coding/src/v0.1.20.66/test_deferix_entry_contract.py
Package shells bypass SGLang's GPU-dependent __init__, not the entry/config code.
"""

import __future__
import ast
import builtins
import contextlib
import importlib
import io
import itertools
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[3] / "main_lib/sglang/python"
SRT = ROOT / "sglang/srt"
LAUNCH = ROOT / "sglang/launch_deferix.py"


def method(path, owner, name, namespace, boundary=None):
    tree = ast.parse(path.read_text(), filename=str(path))
    scope = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner) if owner else tree
    node = next(n for n in scope.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    if boundary:
        stop = next(i for i, n in enumerate(node.body) if boundary(n))
        node.body = node.body[:stop] + ast.parse("return boundary(install_states)" if not owner else "return boundary()").body
    code = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(code, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


@contextlib.contextmanager
def cpu_packages():
    modules = {}
    for name in ("sglang", "sglang.srt", "sglang.srt.mem_cache", "sglang.srt.mem_cache.full_factor"):
        module = ModuleType(name)
        module.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        modules[name] = module
    with patch.dict(sys.modules, modules):
        yield


class EntryContracts(unittest.TestCase):
    def test_clean_entry_configure_and_describe_cli(self):
        payload = dict(recovery_cost_path="recovery.json", prefill_cost_path="prefill.json",
                       chain_cost_path="chain.json", state_prior_strength=3.0)
        dirty = {prefix + "POISON": "invalid" for prefix in
                 ("FULL_FACTOR_", "FACTOR_", "DEFERIX_", "RUNTIME_PLAN_", "LONG_RESTORE_")}
        dirty.update(FULL_FACTOR_STATE_PLANNER="ab", DEFERIX_DEMAND_MODE="invalid",
                     SGLANG_CONVREPLAY_IDENTITY_MODE="legacy", SGLANG_USE_JIT_ALL_REDUCE="1",
                     SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB="999",
                     SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB="999",
                     SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB="999", KEEP_ENTRY_TEST="yes")
        real_import = builtins.__import__
        imported = []

        def guarded(name, *args, **kwargs):
            if name.startswith("sglang"):
                imported.append(name)
                self.assertIn(name, ("sglang.srt.mem_cache.full_factor.config",
                                     "sglang.srt.mem_cache.full_factor.custom_ar"))
            self.assertFalse(name.split(".")[0] in ("torch", "triton", "sgl_kernel"), name)
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, cpu_packages():
            profile = Path(directory) / "profile.json"
            profile.write_text(json.dumps(payload))
            with patch.dict(os.environ, dirty, clear=True), patch("builtins.__import__", guarded):
                launch = importlib.import_module("sglang.launch_deferix")
                options, config, argv = launch.configure([
                    "--deferix-config-path", str(profile), "--model-path", "dummy"])
                self.assertFalse(options.describe_deferix)
                self.assertEqual(argv, ["--model-path", "dummy", "--deferix-config-path", str(profile)])
                for key in ("recovery_cost_path", "prefill_cost_path", "chain_cost_path"):
                    self.assertEqual(getattr(config, key), str(Path(directory) / payload[key]))
                self.assertEqual((config.profile, config.state_prior_strength), ("selected-v1", 3.0))
                self.assertEqual(dict(os.environ), dict(KEEP_ENTRY_TEST="yes",
                    SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2="1",
                    SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB="16384",
                    SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB="32768",
                    SGLANG_CONVREPLAY_IDENTITY_MODE="sglang_uint32"))
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    launch.main(["--deferix-config-path", str(profile), "--describe-deferix"])
                self.assertEqual(json.loads(output.getvalue())["profile"]["chain_cost_path"], config.chain_cost_path)
                self.assertFalse(any(name.rsplit(".", 1)[-1].startswith("launch_")
                                     and name != "sglang.launch_deferix" for name in sys.modules))
            self.assertTrue(imported)
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                "--entry-cli", "--deferix-config-path", str(profile), "--describe-deferix"],
                env={**os.environ, **dirty, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""},
                text=True, capture_output=True, timeout=20)
            self.assertEqual(child.returncode, 0, child.stderr)
            described = json.loads(child.stdout)
            self.assertEqual((described["identity"], described["execution"]), ("sglang_uint32", "spawn"))
            self.assertEqual(described["server_argv"], ["--deferix-config-path", str(profile)])

    def test_capture_dispatch_and_pre_kernel_boundary(self):
        events, captures = [], []
        result = object()
        inputs = tuple(object() for _ in range(5))
        def capture(*args):
            captures.append(args)
            events.append("capture")
        store = NS(capture_layer=capture)
        def compute(states=()):
            events.append(("compute_boundary", states))
            return result
        graph = method(SRT / "model_executor/gdn_prefill_graph.py", None,
                       "gdn_prefill_graph_forward", {"boundary": compute},
                       lambda n: isinstance(n, (ast.Import, ast.ImportFrom)))
        module = ModuleType("sglang.srt.model_executor.gdn_prefill_graph")
        forwarded = []
        def graph_dispatch(*args, **kwargs):
            forwarded.append(kwargs)
            return graph(*args, **kwargs)
        module.gdn_prefill_graph_forward = graph_dispatch
        cache = NS(temporal=object(), conv=[object()])
        manager = NS(_full_factor_store=store, record_install_layer_weights=Mock(),
                     install_source_conv=Mock(return_value=object()))
        backend = NS(convreplay_runtime_manager=manager, convreplay_install_graph_states=["old"],
                     req_to_token_pool=NS(mamba2_layer_index=lambda _: 17, mamba2_layer_cache=lambda _: cache))
        layer = NS(A_log=inputs[3], dt_bias=inputs[4], layer_id=2, conv_weights=object(),
                   bias=None, activation="silu", num_q_heads=1, num_k_heads=1, num_v_heads=1,
                   head_q_dim=4, head_k_dim=4, head_v_dim=4)
        namespace = dict(boundary=compute, get_attn_backend=lambda: NS(linear_attn_backend=backend))
        # Keep real eager/graph dispatch; stop before the unrelated piecewise kernels.
        forward = method(SRT / "layers/radix_linear_attention.py", "RadixLinearAttention",
                         "forward", namespace, lambda n: isinstance(n, ast.If) and
                         "torch.empty" in ast.unparse(n))
        with patch.dict(sys.modules, {module.__name__: module}):
            for extend, has_graph, piecewise, configured in itertools.product((False, True), repeat=4):
                with self.subTest(extend=extend, graph=has_graph, piecewise=piecewise, config=configured):
                    events.clear(); captures.clear(); forwarded.clear()
                    if configured:
                        manager._deferix_config = object()
                    elif hasattr(manager, "_deferix_config"):
                        del manager._deferix_config
                    namespace["get_tc_piecewise_forward_context"] = lambda: object() if piecewise else None
                    batch = NS(forward_mode=NS(is_extend=lambda: extend),
                               gdn_prefill_graph_metadata=object() if has_graph else None)
                    self.assertIs(forward(layer, batch, *inputs[:3]), result)
                    expected = int(configured and (has_graph or (extend and not piecewise)))
                    self.assertEqual(captures, [(*inputs, 17)] * expected)
                    states = ("old",) if has_graph and not configured else ()
                    self.assertEqual(events, ["capture"] * expected + [("compute_boundary", states)])
                    if has_graph:
                        self.assertIs(forwarded[0]["full_factor_store"], store if configured else None)
                        self.assertEqual(forwarded[0]["install_states"], ("old",))

    def test_request_and_cache_callback_order(self):
        events = []
        result, req = object(), NS()
        observer = NS(**{name: Mock(side_effect=lambda r, n=name: events.append((n, r)))
                         for name in ("before_request", "after_request", "request_finished", "cache_finished")})
        init = method(SRT / "managers/schedule_batch.py", "Req", "init_next_round_input", {})
        log = method(SRT / "managers/schedule_batch.py", "Req", "log_time_stats", {})
        finish = method(SRT / "mem_cache/unified_radix_cache.py", "UnifiedRadixCache", "cache_finished_req", {})
        lookup = method(SRT / "mem_cache/unified_radix_cache.py", "UnifiedRadixCache", "_deferix_observer", {})
        def runtime(name):
            return Mock(side_effect=lambda *a, **kw: (events.append((name, req)), result)[1])
        req._init_next_round_input_runtime, req._log_time_stats_runtime = runtime("init"), runtime("log")
        for enabled in (True, False):
            with self.subTest(observer=enabled):
                events.clear()
                tree = NS(req_to_token_pool=NS(_convreplay_runtime_manager=NS(_deferix_observer=observer if enabled else None)))
                tree._cache_finished_req_runtime = runtime("cache")
                tree._deferix_observer = lambda: lookup(tree)
                self.assertIs(init(req, tree, True), result)
                self.assertIs(req._deferix_observer, observer if enabled else None)
                self.assertIs(log(req), result)
                self.assertIs(finish(tree, req, False, kv_len_to_handle=7, token="sentinel"), result)
                names = ["before_request", "init", "after_request", "log", "request_finished", "cache", "cache_finished"] if enabled else ["init", "log", "cache"]
                self.assertEqual(events, [(name, req) for name in names])
                req._init_next_round_input_runtime.assert_called_with(tree, True)
                tree._cache_finished_req_runtime.assert_called_once_with(req, False, kv_len_to_handle=7, token="sentinel")
        events.clear()
        self.assertIs(init(req), result)
        self.assertIsNone(req._deferix_observer)
        self.assertEqual(events, [("init", req)])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--entry-cli"]:
        sys.argv = [str(LAUNCH), *sys.argv[2:]]
        with cpu_packages():
            runpy.run_path(str(LAUNCH), run_name="__main__")
    else:
        unittest.main(verbosity=2)
