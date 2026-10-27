"""CPU contracts using the existing lifecycle span and control implementations.

Run: python -B codex_coding/src/v0.1.20.62/test_deferix_timing_probe.py
No serving, torch import, CUDA device, trace files, or planner probe is required.
"""

import ast
from contextvars import ContextVar
import functools
import os
from pathlib import Path
import runpy
import sys
import time
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "launch_deferix_timing_probe.py"
LIFECYCLE = HERE.parent / "v0.1.20.61" / "launch_online_lifecycle.py"
CLI = [str(SOURCE), "--candidate-maintenance", "lazy", "--linear-state-prior", "tail",
       "--linear-state-prior-strength", "2", "--planner-execution", "async",
       "--convreplay-full-factor-shared-budget", "272", "--convreplay-state-capture",
       "leftsnap", "--factor-tree-facts", "on", "--factor-coverage-summary", "on"]
ENV = dict(FACTOR_MEMORY_METHOD="full_factor", FULL_FACTOR_STATE_PLANNER="linear_hull",
           FULL_FACTOR_RECLAIM_MODE="tree", DEFERIX_TIMING_NSYS="1",
           LIFECYCLE_NSYS="0", LIFECYCLE_INSTRUMENT="0",
           LIFECYCLE_REQUESTS="800", LIFECYCLE_TRACE_CONTINUOUS="0")


def existing_function(name, namespace):
    tree = ast.parse(LIFECYCLE.read_text())
    node = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(LIFECYCLE), "exec"), namespace)
    return namespace[name]


class Harness:
    def __init__(self, nsys="1", rank=0, explicit_prepare=False,
                 explicit_restore=False, **overrides):
        self.rows, self.nvtx, self.cuda, self.calls = [], [], [], []
        self.env = dict(ENV, DEFERIX_TIMING_NSYS=nsys, **overrides)
        hooks = ModuleType("timing_test_hooks")
        hooks.__dict__.update(
            functools=functools, time=time, STACK=ContextVar("test_stack", default=()),
            ENABLED=False, MEASURE=True, NSYS=nsys == "1", CONTINUOUS=True,
            TRACING=False, SERIAL=0, TOTAL=132, WINDOW=32, COMPLETED=0,
            RUNTIME=object(), rank=lambda: rank, emit=self.rows.append,
            flush=lambda: self.calls.append("flush"), snapshot=lambda r: {},
        )
        hooks.torch = NS(cuda=NS(
            synchronize=lambda: self.cuda.append("sync"),
            cudart=lambda: NS(cudaProfilerStart=lambda: self.cuda.append("start"),
                              cudaProfilerStop=lambda: self.cuda.append("stop")),
            nvtx=NS(range_push=lambda label: self.nvtx.append(("push", label)),
                    range_pop=lambda: self.nvtx.append(("pop", None)))))
        hooks.rids_of = existing_function("rids_of", hooks.__dict__)
        hooks.annotate = existing_function("annotate", hooks.__dict__)
        hooks.batch_detail = existing_function("batch_detail", hooks.__dict__)
        hooks.original_prepare = lambda *a, **k: "prepared"
        prepare = existing_function("prepare", hooks.__dict__)

        class Req:
            init_next_round_input = prepare

            def __init__(req, rid, command=None):
                req.rid = rid
                req.sampling_params = NS(custom_params={"lifecycle_control": command})
                req.time_stats = NS(wait_queue_entry_time=1.0, forward_entry_time=1.25,
                                    completion_time=0.0)

            def log_time_stats(req):
                return "logged"

        class Cache:
            def prepare(store, requests):
                self.calls.append("factor_prepare")

            def restore(store, batch, readers=None):
                self.calls.append("factor_restore")

        full = NS(FullFactorCache=Cache,
                  prepare_original=lambda r, requests: self.calls.append("state_prepare"),
                  restore_original=lambda r, batch: self.calls.append("state_restore"))
        store = Cache()

        class Runtime:
            def restore(runtime, forward_batch):
                store.restore(forward_batch)
                full.restore_original(runtime, forward_batch)

        if explicit_restore:
            def state_restore(runtime, batch):
                self.calls.append("state_restore")

            def restore_batch(runtime, forward_batch):
                store.restore(forward_batch)
                runtime._restore_runtime_batch(forward_batch)

            Runtime._restore_runtime_batch = state_restore
            Runtime.restore = restore_batch
            del full.restore_original

        if explicit_prepare:
            def state_prepare(runtime, requests):
                self.calls.append("state_prepare")

            def prepare_batch(runtime, requests):
                runtime._prepare_state_capture_batch(requests)
                store.prepare(requests)

            Runtime._prepare_state_capture_batch = state_prepare
            Runtime.prepare_state_only_batch = prepare_batch
            del full.prepare_original

        runtime = Runtime()

        class ModelRunner:
            prefill_cuda_graph_runner = NS(last_replay_num_tokens=128)

            def forward(runner, forward_batch):
                runtime.restore(forward_batch)
                return NS(can_run_graph=forward_batch.graph)

        runner = ModelRunner()

        class Scheduler:
            waiting_queue = []
            selected = None

            def handle_generate_request(scheduler, req):
                return req

            def get_next_batch_to_run(scheduler):
                return scheduler.selected

            def run_batch(scheduler, batch):
                if explicit_prepare:
                    runtime.prepare_state_only_batch(batch.reqs)
                else:
                    full.prepare_original(runtime, batch.reqs)
                    store.prepare(batch.reqs)
                return runner.forward(NS(**vars(batch)))

            def process_batch_result(scheduler, batch):
                for req in batch.reqs:
                    req.time_stats.completion_time = 1.5
                return "processed"

        hooks.Req, hooks.Scheduler = Req, Scheduler
        hooks.Runtime, hooks.ModelRunner = Runtime, ModelRunner
        for owner, method, name, selector, detail in (
                (Scheduler, "handle_generate_request", "scheduler_receive",
                 lambda a, k: hooks.rids_of(a[1]), None),
                (Scheduler, "get_next_batch_to_run", "scheduler_admit",
                 lambda a, k: [req.rid for req in a[0].waiting_queue], None),
                (Scheduler, "run_batch", "scheduler_run", lambda a, k: hooks.rids_of(a[1]), None),
                (Scheduler, "process_batch_result", "result_process",
                 lambda a, k: hooks.rids_of(a[1]), None),
                (ModelRunner, "forward", "forward", lambda a, k: hooks.rids_of(a[1]),
                 hooks.batch_detail)):
            hooks.annotate(owner, method, name, selector, detail)
        self.hooks, self.full = hooks, full
        self.scheduler = Scheduler()
        self.base = NS(budget=NS(hooks=hooks), full=full)
        self.entry = NS(full=True, linear=True, base=self.base, serving_argv=CLI[1:],
                        options=NS(candidate_maintenance="lazy", planner_execution="async",
                                   linear_state_prior="tail", linear_state_prior_strength=2.0))
        self.probe = NS(install=self.install_worker)
        self.installed = []

    def install_worker(self, entry):
        self.installed.append(entry)
        assert entry is self.entry
        assert entry.linear and entry.options.planner_execution == "async"
        assert entry.base.budget.hooks._deferix_timing_installed
        assert entry.base.full.FullFactorCache.prepare.__wrapped__

    def load(self, argv=None):
        with patch.dict(os.environ, self.env, clear=True), patch.object(sys, "argv", argv or CLI), \
                patch.dict(sys.modules, launch_lazy_candidate_pressure=self.entry,
                           linear_worker_timing_probe=self.probe):
            self.module = runpy.run_path(str(SOURCE), run_name="timing_test_launcher")
            self.normalized = dict(os.environ)
        return self.module

    def control(self, command):
        return self.hooks.Req("control_" + command, command).init_next_round_input()

    def batch(self, index, graph=True):
        req = self.hooks.Req("life_state_" + str(index))
        return NS(reqs=[req], rids=[req.rid], input_ids=NS(numel=lambda: 107), graph=graph)

    def run(self, batch):
        scheduler = self.scheduler
        scheduler.waiting_queue, scheduler.selected = batch.reqs, batch
        scheduler.handle_generate_request(batch.reqs[0])
        self.assert_batch = scheduler.get_next_batch_to_run()
        scheduler.run_batch(batch)
        return scheduler.process_batch_result(batch)


class TimingProbeTests(unittest.TestCase):
    def test_explicit_core_state_boundary_preserves_span_order(self):
        h = Harness(nsys="0", explicit_prepare=True)
        h.load()
        h.control("start")
        h.run(h.batch(107))
        h.control("stop")
        state = [r for r in h.rows if r.get("name") == "state_prepare"]
        factor = [r for r in h.rows if r.get("name") == "factor_capture_prepare"]
        self.assertEqual(len(state), 1)
        self.assertEqual(len(factor), 1)
        self.assertLessEqual(state[0]["end_ns"], factor[0]["start_ns"])
        self.assertEqual(h.calls.count("state_prepare"), 1)
        self.assertEqual(h.calls.count("factor_prepare"), 1)
        self.assertEqual(h.cuda, [])

    def test_env_normalization_and_worker_install(self):
        h = Harness()
        module = h.load()
        for key, expected in dict(LIFECYCLE_INSTRUMENT="1", LIFECYCLE_NSYS="1",
                                  LIFECYCLE_TRACE_CONTINUOUS="1",
                                  LIFECYCLE_REQUESTS="132").items():
            self.assertEqual(h.normalized[key], expected)
        self.assertIs(module["base"], h.base)
        self.assertIs(module["serving_argv"], h.entry.serving_argv)
        self.assertEqual(h.installed, [h.entry])
        source = SOURCE.read_text()
        self.assertLess(source.index("configure()\n# Bootstrap"),
                        source.index("import launch_lazy_candidate_pressure as entry"))
        for old in ("launch_lazy_candidate_nsys", "launch_capacity", "launch_spc_observability"):
            self.assertNotIn(old, source)

    def test_full_132_business_interval_and_nvtx_join(self):
        h = Harness()
        h.load()
        h.run(h.batch(999))
        self.assertEqual(h.rows, [])
        self.assertEqual(h.control("start"), "prepared")
        for i in range(132):
            batch = h.batch(i)
            batch.reqs[0].init_next_round_input()
            self.assertEqual(h.run(batch), "processed")
            self.assertIs(h.assert_batch, batch)
            batch.reqs[0].log_time_stats()
        h.control("stop")
        before = len(h.rows)
        h.run(h.batch(1000))
        self.assertEqual(len(h.rows), before)
        self.assertEqual(h.cuda, ["sync", "start", "sync", "stop"])
        finishes = [r for r in h.rows if r.get("kind") == "timing_request"]
        self.assertEqual(len(finishes), 132)
        self.assertEqual({r["rid"] for r in finishes}, {f"life_state_{i}" for i in range(132)})
        self.assertEqual(finishes[107]["wait_queue_entry_time"], 1.0)
        self.assertEqual(finishes[107]["forward_entry_time_ns"], 1250000000)
        self.assertEqual(finishes[107]["completion_time_ns"], 1500000000)
        receipts = [r for r in h.rows if r["kind"] == "timing_process"]
        self.assertEqual([(r["pid"], r["rank"]) for r in receipts], [(os.getpid(), 0)])
        spans = {r["id"]: r for r in h.rows if r["kind"] == "span"}
        pushes = [label for operation, label in h.nvtx if operation == "push"]
        self.assertEqual(len(pushes), len(spans))
        self.assertEqual(len(pushes), sum(op == "pop" for op, _ in h.nvtx))
        for label in pushes:
            prefix, name, serial = label.split("/")
            self.assertEqual(prefix, "LIFE")
            self.assertEqual(spans[int(serial)]["name"], name)
        selected = [r for r in spans.values() if r["rids"] == ["life_state_107"]]
        names = {r["name"] for r in selected}
        self.assertTrue({"scheduler_receive", "scheduler_admit", "scheduler_run", "forward",
                         "result_process", "state_prepare", "state_restore",
                         "factor_capture_prepare", "factor_restore"}.issubset(names))
        forward = next(r for r in selected if r["name"] == "forward")
        self.assertEqual(forward["raw_tokens"], 107)
        self.assertEqual(forward["detail"]["bucket"], 128)
        self.assertEqual(forward["batch_id"], next(r for r in selected
                         if r["name"] == "scheduler_run")["batch_id"])
        self.assertNotEqual(forward["batch_id"], forward["batch_object_id"])
        state = next(r for r in selected if r["name"] == "state_restore")
        factor = next(r for r in selected if r["name"] == "factor_restore")
        self.assertLessEqual(factor["end_ns"], state["start_ns"])

    def test_host_only_no_cuda_and_stale_bucket_removed(self):
        h = Harness(nsys="0", rank=3)
        h.load()
        h.control("start")
        h.run(h.batch(107, graph=False))
        h.control("stop")
        self.assertEqual(h.cuda, [])
        self.assertEqual(h.nvtx, [])
        forward = next(r for r in h.rows if r.get("name") == "forward")
        self.assertIsNone(forward["detail"]["bucket"])
        receipt = next(r for r in h.rows if r["kind"] == "timing_process")
        self.assertEqual(receipt["rank"], 3)

    def test_explicit_restore_preserves_separate_state_span(self):
        h = Harness(nsys="0", explicit_prepare=True, explicit_restore=True)
        h.load()
        h.control("start")
        h.run(h.batch(107))
        spans = [row for row in h.rows if row.get("kind") == "span"]
        state = [row for row in spans if row["name"] == "state_restore"]
        factor = [row for row in spans if row["name"] == "factor_restore"]
        self.assertEqual(len(state), 1)
        self.assertEqual(len(factor), 1)
        self.assertLessEqual(factor[0]["end_ns"], state[0]["start_ns"])
        self.assertEqual(state[0]["rids"], factor[0]["rids"])
        self.assertEqual(h.cuda, [])

    def test_exception_restores_span_and_context(self):
        h = Harness()
        module = h.load()
        h.control("start")
        batch = h.batch(107)
        def fail(*args):
            raise RuntimeError("state prepare failed")
        h.full.prepare_original = fail
        with self.assertRaisesRegex(RuntimeError, "state prepare failed"):
            h.run(batch)
        self.assertEqual(h.hooks.STACK.get(), ())
        self.assertEqual(sum(op == "push" for op, _ in h.nvtx),
                         sum(op == "pop" for op, _ in h.nvtx))
        h.hooks.emit(dict(kind="span", id=-1, name="standalone"))
        self.assertNotIn("batch_id", h.rows[-1])
        count = len(h.installed)
        module["install"](h.base)
        self.assertEqual(len(h.installed), count)

    def test_rejects_policy_drift_and_invalid_nsys(self):
        for overrides in (dict(FULL_FACTOR_STATE_PLANNER="ab"),
                          dict(FULL_FACTOR_RECLAIM_MODE="whole"),
                          dict(DEFERIX_TIMING_NSYS="yes")):
            h = Harness()
            h.env.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                h.load()
        h = Harness()
        h.entry.options.candidate_maintenance = "eager"
        with self.assertRaisesRegex(ValueError, "lazy linear_hull"):
            h.load()
        argv = CLI[:]
        argv[argv.index("--convreplay-full-factor-shared-budget") + 1] = "0"
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            Harness().load(argv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
