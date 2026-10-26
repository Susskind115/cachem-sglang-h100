"""Real CPU probe differential contracts; run only after main confirms readiness.

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/wuhang/miniconda3/envs/cachem/bin/python -B \
  codex_coding/src/v0.1.20.65/test_source_mapped_management_probe.py

The fixed 128-token cold lifecycle is untimed. Probe clock fields are checked
for accounting closure only; no overhead or performance claim is computed.
"""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_source_mapped_management_bootstrap import ImportGuard, Tee, forbidden


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = ROOT / "codex_coding/results/v0.1.20.65/source_mapped_profile_20261021_support/probe_tests"
MODULES = (
    "full_factor_cache", "full_factor_paged_cache", "tree_factor_cache",
    "factor_reclaim_value", "tree_factor_facts", "reclaim_static_facts", "reclaim_validation",
    "cold_tail_value", "reclaim_candidate_reuse",
    "native_information_identity", "native_information_prepare", "native_information_tree",
    "native_information_full_factor", "sglang.srt.mem_cache.convreplay_identity",
    "sglang.srt.mem_cache.replayssm_convreplay_runtime",
    "sglang.srt.mem_cache.convreplay_online_planner",
)
sys.dont_write_bytecode = True


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def identities():
    result = {}

    def record(owner, name, member):
        function = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
        if inspect.isfunction(function):
            result[owner, name] = (member, function, function.__code__,
                                   function.__defaults__, function.__kwdefaults__)

    for name in MODULES:
        module = importlib.import_module(name)
        for key, member in tuple(vars(module).items()):
            record(module, key, member)
            if inspect.isclass(member) and member.__module__ == name:
                for method, value in tuple(vars(member).items()):
                    record(member, method, value)
    return result


class SourceMappedProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=''")
        # Preserve the same import-only CPU isolation as the bootstrap tests.
        cls.guard = ImportGuard()
        sys.meta_path.insert(0, cls.guard)
        cls.addClassCleanup(sys.meta_path.remove, cls.guard)
        import torch

        cls.torch = torch
        torch.set_num_threads(1)
        cls.safety = ExitStack()
        cls.addClassCleanup(cls.safety.close)
        for name in ("_lazy_init", "init", "set_device"):
            cls.safety.enter_context(patch.object(torch.cuda, name, side_effect=forbidden))
        import benchmark_native_information_reuse as benchmark
        import source_mapped_management_probe as probe

        cls.bench, cls.probe = benchmark, probe
        benchmark.backend()
        benchmark.native_class()
        # Preload the same production targets before taking restoration receipts.
        identities()

    def assert_functions(self, before, *, restored):
        for (owner, name), (member, function, code, defaults, kwdefaults) in before.items():
            with self.subTest(function=f"{owner.__name__}.{name}", restored=restored):
                self.assertIs(vars(owner)[name], member)
                self.assertIs(function.__defaults__, defaults)
                self.assertIs(function.__kwdefaults__, kwdefaults)
                self.assertEqual(function.__code__.co_freevars, code.co_freevars)
                if restored:
                    self.assertIs(function.__code__, code)

    @contextmanager
    def installed(self, directory, enabled):
        from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager

        directory.mkdir(parents=True, exist_ok=False)
        original_flush = lambda: None
        hooks = NS(ENABLED=enabled, OUTPUT=directory, rank=lambda: 0, flush=original_flush)
        full = NS(FullFactorCache=self.bench.native_class(), STORE=None,
                  Runtime=ReplaySSMConvReplayRuntimeManager)
        entry = NS(base=NS(full=full, budget=NS(hooks=hooks,
            accounting=NS(memory_snapshot=lambda runtime: {"cpu_accounting": True}))))
        before = identities()
        original_build = self.bench.build

        def build(*args, **kwargs):
            fixture = original_build(*args, **kwargs)
            full.STORE = fixture.cache
            return fixture

        handle = None
        try:
            with patch.dict(os.environ, LIFECYCLE_OUTPUT=str(directory)), \
                    patch.object(self.bench, "build", side_effect=build):
                handle = self.probe.install(entry)
                self.assertIs(self.probe.install(entry), handle, "Install must be idempotent")
                self.assert_functions(before, restored=False)
                tracked = {function: code for _, function, code, _, _ in before.values()}
                self.assertTrue(handle.codes)
                for function, old, new in handle.codes:
                    self.assertIn(function, tracked, "Installed function missing from identity audit")
                    self.assertIs(old, tracked[function])
                    self.assertIs(function.__code__, new)
                    self.assertIsNot(new, old)
                yield hooks, handle
        finally:
            if handle is not None:
                handle.uninstall()
            self.assert_functions(before, restored=True)
            self.assertIs(hooks.flush, original_flush)
            if handle is not None:
                for function, _, _ in handle.codes:
                    self.assertNotIn(self.probe._HELPER, function.__globals__)
            self.assertFalse(self.torch.cuda.is_initialized())

    def read_rows(self, directory):
        path = directory / "source_mapped_rank0.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def check_sources_and_closure(self, directory, rows):
        roots = [r for r in rows if r["kind"] == "root"]
        summaries = [r for r in rows if r["kind"] == "summary"]
        self.assertTrue(roots, "Enabled real lifecycle emitted no management roots")
        self.assertTrue(summaries, "Missing cumulative summary")
        self.assertEqual(len({r["root_id"] for r in roots}), len(roots))
        manifest = json.loads((directory / "source_mapped_sources_rank0.json").read_text())
        self.assertEqual(manifest["schema_version"], self.probe.SCHEMA_VERSION)
        sources = manifest["sources"]
        self.assertTrue(sources)
        for source_id, source in sources.items():
            with self.subTest(source_id=source_id):
                self.assertTrue(set(self.probe.SOURCE_FIELDS) <= source.keys())
                source_path = Path(source["file"])
                if not source_path.is_absolute():
                    source_path = ROOT / source_path
                data = source_path.read_bytes()
                self.assertEqual(source["file_sha256"], hashlib.sha256(data).hexdigest())
                self.assertGreaterEqual(source["line_start"], 1)
                self.assertGreaterEqual(source["line_end"], source["line_start"])
                self.assertLessEqual(source["line_end"], len(data.splitlines()))
                snippet = "".join(source_path.read_text().splitlines(keepends=True)[
                    source["line_start"] - 1:source["line_end"]])
                self.assertEqual(source["source_sha256"], hashlib.sha256(snippet.encode()).hexdigest())
                self.assertTrue(source["function"])
                self.assertRegex(source["source_sha256"], r"^[0-9a-f]{64}$")
                for callsite in source["callsites"]:
                    self.assertTrue({"file", "line", "function"} <= callsite.keys())
                    self.assertGreaterEqual(callsite["line"], 1)
                    callsite_path = Path(callsite["file"])
                    if not callsite_path.is_absolute():
                        callsite_path = ROOT / callsite_path
                    self.assertLessEqual(callsite["line"], len(callsite_path.read_text().splitlines()))
        self.assertTrue(manifest["contracts"])
        self.assertTrue(all(c["inverse_ast_equal"] is True for c in manifest["contracts"].values()))
        self.assertEqual(manifest["frozen_files"], {s["file"]: s["file_sha256"] for s in sources.values()})
        stages = set()
        for root in roots:
            with self.subTest(root_id=root["root_id"]):
                self.assertTrue(set(self.probe.ROOT_FIELDS) <= root.keys())
                self.assertEqual(root["schema_version"], self.probe.SCHEMA_VERSION)
                self.assertEqual(root["rank"], 0)
                self.assertEqual(root["pid"], os.getpid())
                self.assertIn(root["scope"], ("business", "control", "external"))
                self.assertIs(root["business"], {"business": True, "control": False, "external": None}[root["scope"]])
                nodes = root["nodes"]
                self.assertTrue(nodes)
                indexed = {n["path"]: n for n in nodes}
                self.assertEqual(len(indexed), len(nodes), "Duplicate stage path")
                envelopes = [n for n in nodes if n["parent"] is None]
                self.assertEqual(len(envelopes), 1)
                for node in nodes:
                    self.assertTrue(set(self.probe.NODE_FIELDS) <= node.keys())
                    self.assertIn(node["source_id"], sources)
                    self.assertEqual(node["stage"], sources[node["source_id"]]["stage"])
                    stages.add(node["stage"])
                    self.assertGreater(node["calls"], 0)
                    if node["parent"] is not None:
                        self.assertIn(node["parent"], indexed)
                    seen, current = set(), node
                    while current["parent"] is not None:
                        self.assertNotIn(current["path"], seen, "Stage parent cycle")
                        seen.add(current["path"])
                        current = indexed[current["parent"]]
                    for clock in ("wall_ns", "thread_cpu_ns"):
                        self.assertIs(type(node[clock]), int)
                        self.assertIs(type(node["exclusive_" + clock]), int)
                        self.assertGreaterEqual(node["exclusive_" + clock], 0)
                        self.assertEqual(node[clock], node["exclusive_" + clock] + sum(
                            child[clock] for child in nodes if child["parent"] == node["path"]))
                for clock in ("wall_ns", "thread_cpu_ns"):
                    self.assertEqual(envelopes[0][clock], sum(n["exclusive_" + clock] for n in nodes))
        summary = summaries[-1]
        self.assertIs(summary["cumulative"], True)
        self.assertEqual(summary["roots"], len(roots))
        self.assertEqual(summary["dropped_rows"], 0)
        self.assertEqual(summary["errors"], sum(r["errors"] for r in roots))
        self.assertEqual(summary["by_scope"], {scope: sum(r["scope"] == scope for r in roots)
            for scope in {r["scope"] for r in roots}})
        return roots, stages

    def test_real_cold_lifecycle_original_installed_off_on_and_uninstalled(self):
        def lifecycle_with_candidate():
            api = self.bench.backend()
            transaction = api.prefix.backend()[0]._backend[0]
            original_snapshot = api.prefix.snapshot_receipt
            candidate = []

            def snapshot(fixture):
                cache = fixture.cache
                before_counts = self.bench.counts(cache)
                selected = cache.select_reclaim_record(1)
                self.assertIsNotNone(selected, "Existing cold fixture must select a real candidate")
                self.assertIsNotNone(cache._selected_action)
                candidate.append(dict(required_pages=1, record=transaction.record_key(selected),
                    generation=selected.generation, tokens=list(selected.tokens),
                    span_start=selected.span_start, span_stop=selected.span_stop,
                    action=transaction.action_key(cache, cache._selected_action),
                    counters=self.bench.difference(before_counts, self.bench.counts(cache))))
                return original_snapshot(fixture)

            with patch.object(api.prefix, "snapshot_receipt", side_effect=snapshot):
                row = self.bench.lifecycle(128, "cold", timed=False)
            self.assertEqual(len(candidate), 1)
            return row, candidate[0]

        before = identities()
        plain, plain_candidate = lifecycle_with_candidate()
        save(OUTPUT / "original_receipt.json", plain)
        save(OUTPUT / "original_candidate_receipt.json", plain_candidate)
        for enabled in (False, True):
            directory = OUTPUT / ("installed_on" if enabled else "installed_off")
            with self.installed(directory, enabled) as (hooks, handle):
                result, candidate = lifecycle_with_candidate()
                self.assertEqual(result, plain, "Full lifecycle receipt/counters differ")
                self.assertEqual(candidate, plain_candidate, "Candidate selection/action/native paths differ")
                self.assertTrue(result["drained"])
                self.assertFalse(result["timed"])
                self.assertIsNone(hooks.flush())
                report = handle.report()
                self.assertIsInstance(report, dict)
                rows = self.read_rows(directory)
                if enabled:
                    roots, stages = self.check_sources_and_closure(directory, rows)
                    required = {"prepare", "publish", "publish.insert_path", "publish.new_interval_body",
                        "factor.descriptor_body", "snapshot.records", "snapshot.demand",
                        "snapshot.ready_inventory", "snapshot.ready_positions", "snapshot.group_rows",
                        "tree.build", "ready.identity_hash", "value.cold_refresh",
                        "candidate.maintain", "candidate.proof_body", "candidate.eligible_body",
                        "candidate.selected", "candidate.refresh"}
                    self.assertTrue(required <= stages, f"Missing executed stages: {required - stages}")
                    self.assertTrue(all(r["status"] != "error" for r in roots))
                    self.assertIsNone(hooks.flush())
                    again = [r for r in self.read_rows(directory) if r["kind"] == "root"]
                    self.assertEqual(again, roots, "Flush duplicated business roots")
                else:
                    self.assertEqual([r for r in rows if r["kind"] == "root"], [])
                save(directory / "lifecycle_receipt.json", result)
                save(directory / "candidate_receipt.json", candidate)
                save(directory / "probe_report.json", report)
            self.assert_functions(before, restored=True)
        restored, restored_candidate = lifecycle_with_candidate()
        self.assertEqual(restored, plain)
        self.assertEqual(restored_candidate, plain_candidate)
        save(OUTPUT / "uninstalled_receipt.json", restored)

    def edge_cases(self):
        from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager

        fixture = self.bench.build(128, "cold")
        cache = fixture.cache
        sentinel = RuntimeError("source-mapped-cpu-sentinel")
        try:
            # A real missing-record route is an ordinary synchronous early return.
            early = cache.acquire("probe-missing", "missing-group", 16)
            self.assertIs(early, False)
            selected = cache._reclaim_candidate_reuse.selected(object(), NS(group="missing-group"))
            self.assertIsNone(selected)
            # Exercise the actual Runtime method's transition=None early return
            # on the existing CPU runtime stub, without constructing GPU state.
            with patch.object(fixture.cache.runtime, "_get_state_transition", return_value=None, create=True), \
                    patch.object(fixture.cache.runtime, "_prepare_state_capture_batch",
                                 ReplaySSMConvReplayRuntimeManager._prepare_state_capture_batch.__get__(fixture.cache.runtime),
                                 create=True), \
                    patch.object(fixture.cache.runtime, "_full_factor_store", None, create=True):
                runtime_result = ReplaySSMConvReplayRuntimeManager.prepare_state_only_batch(
                    fixture.cache.runtime, [NS(rid="life_probe_cpu")])
            self.assertIsNone(runtime_result)
            with patch.object(cache, "_drain", side_effect=sentinel):
                try:
                    cache.prepare([])
                except RuntimeError as error:
                    self.assertIs(error, sentinel, "Probe replaced the business exception")
                else:
                    self.fail("Expected the exact injected business exception")
            # A successful call after the error must start with a clean context.
            result = cache.prepare([])
            self.assertIsNone(result)
            cache.clear()
            fixture.assert_drained()
            return dict(early=early, selected_early=selected, runtime_early=runtime_result,
                        exception_type=type(sentinel).__name__,
                        exception_message=str(sentinel), after_error=result, drained=True)
        finally:
            self.bench.backend().boundary.cleanup(fixture)

    def test_real_early_return_exception_identity_and_recovery(self):
        plain = self.edge_cases()
        for enabled in (False, True):
            directory = OUTPUT / ("edges_on" if enabled else "edges_off")
            with self.installed(directory, enabled) as (hooks, _):
                self.assertEqual(self.edge_cases(), plain)
                hooks.flush()
                rows = self.read_rows(directory)
                if enabled:
                    roots, _ = self.check_sources_and_closure(directory, rows)
                    failed = [r for r in roots if r["status"] == "error"]
                    self.assertEqual(len(failed), 1, "Expected one prepare error root")
                    self.assertEqual(failed[0]["operation"], "prepare")
                    self.assertTrue(any(n["errors"] for r in failed for n in r["nodes"]))
                    self.assertTrue(any(r["status"] != "error" for r in roots))
                    early = [r for r in roots if r["operation"] == "candidate.selected"]
                    self.assertEqual(len(early), 1)
                    self.assertEqual(early[0]["status"], "ok")
                    self.assertEqual(early[0]["scope"], "external")
                    self.assertIsNone(early[0]["business"])
                    runtime = [r for r in roots if r["operation"] == "runtime.prepare"]
                    self.assertEqual(len(runtime), 1)
                    self.assertEqual(runtime[0]["scope"], "business")
                    self.assertIs(runtime[0]["business"], True)
                    self.assertEqual(runtime[0]["rids"], ["life_probe_cpu"])
                    self.assertEqual(runtime[0]["status"], "ok")
                    self.assertEqual(runtime[0]["work_counts"]["before"]["records"], 0)
                else:
                    self.assertEqual([r for r in rows if r["kind"] == "root"], [])


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Run with CUDA_VISIBLE_DEVICES=''")
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=True)
    for number in range(1, 10000):
        OUTPUT = base / f"run_{number:04d}"
        try:
            OUTPUT.mkdir()
            break
        except FileExistsError:
            continue
    else:
        parser.error("No unused test output directory")
    print(f"CPU differential logs: {OUTPUT}", flush=True)
    source_paths = (Path(__file__).resolve(), HERE / "source_mapped_management_probe.py",
                    HERE / "benchmark_native_information_reuse.py")
    source_start = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    save(OUTPUT / "source_start.json", source_start)
    (OUTPUT / "probe_source.snapshot.py").write_bytes(source_paths[1].read_bytes())
    with (OUTPUT / "unittest.log").open("x") as log:
        result = unittest.TextTestRunner(stream=Tee(sys.stdout, log), verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(SourceMappedProbeTests))
    save(OUTPUT / "summary.json", dict(tests=result.testsRun, failures=len(result.failures),
        errors=len(result.errors), skipped=[reason for _, reason in result.skipped],
        success=result.wasSuccessful(), gpu=False, service=False, performance_timing=False,
        length=128, stage="cold", python=sys.executable,
        source_start_sha256=source_start,
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}))
    sys.exit(not result.wasSuccessful())


if __name__ == "__main__":
    main()
