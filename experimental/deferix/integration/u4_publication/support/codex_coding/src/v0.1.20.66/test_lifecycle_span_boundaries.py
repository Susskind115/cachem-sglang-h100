"""CPU-only historical lifecycle span boundaries; run with python -B FILE -v."""

import ast
import contextlib
from contextvars import ContextVar
import copy
import functools
import itertools
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


ROOT = Path(__file__).resolve().parents[3]
LIFECYCLE = ROOT / "codex_coding/src/v0.1.20.61/launch_online_lifecycle.py"
CORE = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
PAIRS = {
    "prepare_state_only_batch": ("_prepare_state_capture_batch", "install_admission", "prepare"),
    "restore": ("_restore_runtime_batch", "restore", "restore"),
    "register_tree_spans_for_request": ("_register_runtime_tree_spans", "tree_bind", "publish"),
    "finish_state_installs": ("_finish_runtime_state_installs", "finish_installs", "finish"),
    "release_route_lease": ("_release_runtime_lease", "release_lease", "release"),
}
RESULT = object()


def execute(nodes, path, namespace):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


class Harness:
    def __init__(self, annotate, loop, entries, helpers=True, store=True):
        self.rows, self.events = [], []
        self.stack = ContextVar("lifecycle_boundary_stack", default=())
        self.tick = itertools.count().__next__
        self.namespace = dict(
            functools=functools, ENABLED=True, MEASURE=True, SERIAL=0,
            STACK=self.stack, TRACING=False, emit=self.rows.append,
            time=NS(perf_counter_ns=self.tick, thread_time_ns=self.tick),
        )
        execute([annotate], LIFECYCLE, self.namespace)
        self.runtime_type = type("Runtime", (), {})
        for method, _ in ast.literal_eval(loop.iter):
            setattr(self.runtime_type, method, self.recorder("legacy:" + method))
        if helpers:
            for public, (helper, _, _) in PAIRS.items():
                setattr(self.runtime_type, public, entries[public])
                setattr(self.runtime_type, helper, self.recorder("body:" + public))
        self.originals = dict(vars(self.runtime_type))
        self.namespace["Runtime"] = self.runtime_type
        execute([loop], LIFECYCLE, self.namespace)
        self.runtime = self.runtime_type()
        self.runtime._full_factor_store = NS(
            prepare=self.store_call("prepare"), restore=self.restore,
            publish=self.store_call("publish"), finish=self.store_call("finish"),
            release=self.store_call("release"), owns=self.owns,
            requires_native_insert_result=False,
        ) if store else None

    def mark(self, label):
        self.events.append((label, self.tick(), tuple(f["name"] for f in self.stack.get())))
        return RESULT

    def recorder(self, label):
        def recorded(*args, **kwargs):
            return self.mark(label)
        return recorded

    def store_call(self, method):
        return self.recorder("store:" + method)

    def restore(self, batch, readers):
        self.mark("store:restore")
        readers.callback(self.mark, "store:reader_release")

    def owns(self, group):
        self.mark("store:owns")
        return False


class LifecycleSpanBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lifecycle = ast.parse(LIFECYCLE.read_text())
        cls.annotate = next(n for n in lifecycle.body
                            if isinstance(n, ast.FunctionDef) and n.name == "annotate")
        cls.loop = next(n for n in lifecycle.body if isinstance(n, ast.For)
                        and isinstance(n.target, ast.Tuple)
                        and [getattr(v, "id", None) for v in n.target.elts] == ["method", "name"])
        tree = ast.parse(CORE.read_text())
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and any(isinstance(f, ast.FunctionDef) and f.name == "prepare_state_only_batch"
                             for f in n.body))
        nodes = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in PAIRS]
        cls.entries = dict(contextlib=contextlib, copy=copy)
        execute(nodes, CORE, cls.entries)
        assert len(nodes) == len(PAIRS), "Missing real public dispatch method"

    def harness(self, **kwargs):
        return Harness(self.annotate, self.loop, self.entries, **kwargs)

    def check_span(self, harness, label, span):
        self.assertEqual(len(harness.rows), 1)
        row = harness.rows[0]
        self.assertEqual((row["kind"], row["name"], row["parent"]), ("span", span, None))
        bodies = [event for event in harness.events if event[0] == label]
        self.assertEqual(len(bodies), 1)
        _, timestamp, active = bodies[0]
        self.assertEqual(active, (span,))
        self.assertLess(row["start_ns"], timestamp)
        self.assertLess(timestamp, row["end_ns"])
        self.assertEqual(harness.stack.get(), ())

    def test_runtime_body_and_factor_store_boundaries(self):
        for public, (helper, span, store_method) in PAIRS.items():
            for attached in (True, False):
                with self.subTest(public=public, store=attached):
                    h = self.harness(store=attached)
                    self.assertIs(getattr(h.runtime_type, public), h.originals[public])
                    self.assertIs(getattr(h.runtime_type, helper).__wrapped__, h.originals[helper])
                    batch = NS(convreplay_restore_groups=[object()],
                               convreplay_restore_endpoints=[object()], rids=["request"])
                    args = {
                        "prepare_state_only_batch": ([object()],), "restore": (batch,),
                        "register_tree_spans_for_request": (object(), object(), [1]),
                        "finish_state_installs": ("request",), "release_route_lease": ("request",),
                    }
                    result = getattr(h.runtime, public)(*args[public])
                    if public in ("restore", "finish_state_installs", "release_route_lease"):
                        self.assertIs(result, RESULT)
                    self.check_span(h, "body:" + public, span)
                    factor = [event for event in h.events if event[0].startswith("store:")]
                    self.assertEqual(bool(factor), attached)
                    if attached:
                        self.assertIn("store:" + store_method, [event[0] for event in factor])
                    row = h.rows[0]
                    for label, timestamp, active in factor:
                        self.assertEqual(active, (), label)
                        self.assertTrue(timestamp < row["start_ns"] or timestamp > row["end_ns"],
                                        label)

    def test_without_helpers_installs_historical_public_spans(self):
        for public, (helper, span, _) in PAIRS.items():
            with self.subTest(public=public):
                h = self.harness(helpers=False)
                self.assertFalse(hasattr(h.runtime_type, helper))
                self.assertIs(getattr(h.runtime_type, public).__wrapped__, h.originals[public])
                self.assertIs(getattr(h.runtime, public)(object()), RESULT)
                self.check_span(h, "legacy:" + public, span)


if __name__ == "__main__":
    unittest.main()
