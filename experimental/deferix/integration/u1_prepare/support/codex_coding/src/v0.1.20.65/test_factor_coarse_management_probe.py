"""Untimed CPU contracts; no service, GPU work, or performance measurement.

CUDA_VISIBLE_DEVICES='' /home/wuhang/miniconda3/envs/cachem/bin/python -B \
    codex_coding/src/v0.1.20.65/test_factor_coarse_management_probe.py

Temporary flush evidence is removed on completion. Bootstrap workers are normal
CPU test subprocesses, not agents. Each uses the selected complete baseline.
"""

from contextlib import ExitStack, contextmanager
from contextvars import copy_context
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[2]
CONFIG = ROOT / "codex_coding/results/v0.1.20.65/pre_rebind_replay_e2e_20261023_r1/baseline/configuration.json"
for directory in ("v0.1.20.61", "v0.1.20.62", "v0.1.20.65"):
    sys.path.insert(0, str(ROOT / "codex_coding/src" / directory))
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.dont_write_bytecode = True

import factor_coarse_management_probe as coarse


def fixture_function(rid, action):
    return action()


def read_rows(directory, rank=0):
    path = Path(directory) / f"source_mapped_rank{rank}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def check_rows(rows, sources):
    roots = [row for row in rows if row["kind"] == "root"]
    assert roots
    assert len({row["root_id"] for row in roots}) == len(roots)
    for row in roots:
        assert set(coarse.ROOT_FIELDS) <= row.keys(), row
        assert row["end_ns"] >= row["start_ns"]
        assert row["source_id"] in sources
        assert row["file"] == sources[row["source_id"]]["file"]
        nodes = row["nodes"]
        envelopes = [node for node in nodes if node["parent"] is None]
        assert len(envelopes) == 1
        for node in nodes:
            assert set(coarse.NODE_FIELDS) <= node.keys()
            assert node["source_id"] in sources
            assert node["line"] == sources[node["source_id"]]["line_start"]
            for clock in ("wall_ns", "thread_cpu_ns"):
                assert node["exclusive_" + clock] >= 0
                assert node[clock] == node["exclusive_" + clock] + sum(
                    child[clock] for child in nodes if child["parent"] == node["path"])
        for clock in ("wall_ns", "thread_cpu_ns"):
            assert envelopes[0][clock] == sum(node["exclusive_" + clock] for node in nodes)
        assert row["end_ns"] - row["start_ns"] >= envelopes[0]["wall_ns"]
    return roots


class ProbeContracts(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.output = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.stack.enter_context(patch.dict(os.environ, LIFECYCLE_OUTPUT=self.output))
        hooks = NS(ENABLED=True, rank=lambda: 0, flush=lambda: None)
        entry = NS(base=NS(budget=NS(hooks=hooks), full=NS(STORE=None)))
        self.probe = coarse.FactorCoarseProbe(entry)
        self.probe.installed = True
        self.probe.compile(fixture_function, "fixture", calls=False)
        self.sid = next(iter(self.probe.sources))

    def test_nested_exact_clocks_and_exception(self):
        probe = self.probe
        frame = dict(stack=[], nodes={}, thread_id=threading.get_ident())
        token = probe.stack.set(frame)
        self.addCleanup(probe.stack.reset, token)
        error = RuntimeError("exact exception")
        with patch.object(coarse.time, "perf_counter_ns", side_effect=(100, 120, 150, 200)), \
                patch.object(coarse.time, "thread_time_ns", side_effect=(10, 20, 30, 50)):
            with self.assertRaises(RuntimeError) as raised:
                with probe.region(self.sid):
                    with probe.region(self.sid):
                        raise error
        self.assertIs(raised.exception, error)
        outer, inner = frame["nodes"].values()
        self.assertEqual((outer["wall_ns"], outer["exclusive_wall_ns"]), (100, 70))
        self.assertEqual((outer["thread_cpu_ns"], outer["exclusive_thread_cpu_ns"]), (40, 30))
        self.assertEqual((inner["wall_ns"], inner["thread_cpu_ns"]), (30, 10))
        self.assertEqual((outer["errors"], inner["errors"]), (1, 1))

    def test_rids_batch_fallback_strings_and_unknown_owner(self):
        cases = [({"batch": NS(reqs=[NS(rid="life_a")])}, ["life_a"], "business"),
                 ({"requests": NS(reqs=[NS(rid="life_b")])}, ["life_b"], "business"),
                 ({"batch": NS(rids=["life_c"], reqs=[NS(rid="ignored")])}, ["life_c"], "business"),
                 ({"rid": "life_d"}, ["life_d"], "business"),
                 ({"request_id": "control_a"}, ["control_a"], "control"),
                 ({"owner": "life_e"}, ["life_e"], "business"),
                 ({"owner": "warm_cache_owner"}, [], "external"),
                 ({"batch": NS(reqs=[NS(rid="life_f"), NS()])}, ["life_f"], "external"),
                 ({}, [], "external")]
        for values, rids, scope in cases:
            with self.subTest(values=values), self.probe.enter(self.sid, values):
                pass
            self.assertEqual(self.probe.rows[-1]["rids"], rids)
            self.assertEqual(self.probe.rows[-1]["scope"], scope)
        check_rows(self.probe.rows, self.probe.sources)

    def test_metadata_never_scans_records_or_counters(self):
        class LenOnly:
            def __len__(self):
                return 100000

            def __iter__(self):
                raise AssertionError("record traversal")

        class GetOnly:
            def get(self, key, default=None):
                return 7 if key != "refresh_checks" else 1.5

            def items(self):
                raise AssertionError("counter traversal")

            def __iter__(self):
                raise AssertionError("counter traversal")

        store = NS(records=LenOnly(), _node_records=LenOnly(), pending=LenOnly(), leases=LenOnly(),
                   value_adapter=NS(_stats=GetOnly()), tree_stats=GetOnly(), stats=GetOnly())
        result = self.probe.work(store)
        self.assertEqual(result["records"], 100000)
        self.assertNotIn("value.refresh_checks", result)
        for key in ("reclaim_reuse_groups_rebuilt", "reclaim_reuse_group_hits",
                    "records_capture_visits", "identity_hashes"):
            self.assertEqual(result["value." + key], 7)

    def test_copied_context_does_not_charge_another_thread(self):
        failures = []
        with self.probe.enter(self.sid, {"rid": "life_parent"}):
            parent = self.probe.stack.get()
            context = copy_context()

            def child():
                try:
                    self.assertIsNotNone(self.probe.stack.get())
                    with self.probe.enter(self.sid, {"rid": "life_child"}):
                        self.assertIsNot(self.probe.stack.get(), parent)
                except BaseException as error:
                    failures.append(error)

            thread = threading.Thread(target=context.run, args=(child,))
            thread.start()
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(len(self.probe.rows), 2)
        self.assertEqual(len({row["thread_id"] for row in self.probe.rows}), 2)
        self.assertTrue(all(len(row["nodes"]) == 1 for row in self.probe.rows))
        check_rows(self.probe.rows, self.probe.sources)

    def test_buffered_flush_retry_exception_and_no_duplicate(self):
        error = LookupError("business error")
        with self.assertRaises(LookupError) as raised:
            with self.probe.enter(self.sid, {"rid": "life_error"}):
                raise error
        self.assertIs(raised.exception, error)
        self.assertIsNone(self.probe.stack.get())
        with self.probe.enter(self.sid, {"rid": "life_ok"}):
            pass
        self.assertEqual(list(Path(self.output).iterdir()), [])
        real_open = Path.open

        @contextmanager
        def fail_write(path, *args, **kwargs):
            with real_open(path, *args, **kwargs) as stream:
                if path.name == "source_mapped_rank0.jsonl" and args == ("a",):
                    class Broken:
                        def __getattr__(self, key):
                            return getattr(stream, key)

                        def write(self, payload):
                            stream.write(payload[:20])
                            raise OSError("partial write")
                    yield Broken()
                else:
                    yield stream

        with patch.object(Path, "open", fail_write):
            with self.assertRaisesRegex(OSError, "partial write"):
                self.probe.flush()
        self.assertEqual(len(self.probe.rows), 2)
        self.probe.flush()
        rows = read_rows(self.output)
        check_rows(rows, self.probe.sources)
        self.probe.flush()
        self.assertEqual(read_rows(self.output), rows)
        report = rows[-1]
        self.assertEqual(report["profile_kind"], "factor_coarse")
        self.assertEqual(report["roots"], 2)
        self.assertEqual(report["errors"], 1)
        manifest = json.loads((Path(self.output) / "source_mapped_sources_rank0.json").read_text())
        for source in manifest["sources"].values():
            self.assertTrue(set(coarse.SOURCE_FIELDS) <= source.keys())
            self.assertEqual(hashlib.sha256(Path(source["file"]).read_bytes()).hexdigest(), source["file_sha256"])

    def test_real_complete_launcher_on_off_and_inherited_argv_environment(self):
        for enabled in (False, True):
            inherited = None
            for mode in ("explicit", "inherited"):
                result = subprocess.run([sys.executable, "-B", str(Path(__file__).absolute()),
                    "--worker", "on" if enabled else "off", mode], input=json.dumps(inherited),
                    cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
                    capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                receipts = [json.loads(line[len("COARSE_RECEIPT "):]) for line in result.stdout.splitlines()
                            if line.startswith("COARSE_RECEIPT ")]
                self.assertEqual(len(receipts), 1, result.stdout)
                inherited = receipts[0]
                self.assertEqual(inherited["enabled"], enabled)
                self.assertTrue(inherited["group_rows_code_preserved"])
                self.assertTrue(inherited["row_carry_supported"])
                print("CPU bootstrap:", enabled, mode, "targets", inherited["target_count"], flush=True)


def worker(enabled, mode, inherited):
    from test_lightweight_split_publish_bootstrap import CPUImportGuard, forbidden_cuda

    template = json.loads(CONFIG.read_text())["launch_templates"]["full_factor"]
    os.environ.update(template["environment"])
    os.environ.update(CUDA_VISIBLE_DEVICES="", MAX_JOBS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    for name in ("DEFERIX_SOURCE_MAPPED_PROFILE", "DEFERIX_GROUP_CARRY_PROFILE",
                 "DEFERIX_TOPOLOGY_OWNER_PROFILE"):
        os.environ[name] = "off"
    argv = list(template["argv"][2:])
    if mode == "inherited":
        argv = inherited["argv"]
        os.environ.update(inherited["environment"])
    else:
        os.environ["DEFERIX_FACTOR_COARSE_PROFILE"] = "off" if enabled else "on"
        argv.extend(("--factor-coarse-profile", "on" if enabled else "off"))

    import torch
    import launch_records_event_scope as records
    import launch_factor_coarse_profile as launcher
    import benchmark_native_information_reuse as bench
    from test_source_mapped_management_probe import identities
    from reclaim_group_reuse import ReclaimGroupReuse as Groups
    from factor_reclaim_value import FactorReclaimValueAdapter as Value, CostCalibration

    original_bootstrap, original_install = records.bootstrap, coarse.install
    captured = {}

    def accounting(arguments):
        entry = original_bootstrap(arguments)
        entry.base.budget.accounting.memory_snapshot = lambda runtime: {"cpu_accounting": True}
        return entry

    def audit_install(entry):
        bench.backend()
        before = identities()
        protected, protected_code = Groups.group_rows, Groups.group_rows.__code__
        coverage_changed = Value.coverage_changed.__code__
        scalars = (Value._service, CostCalibration.prefill, CostCalibration.restore, CostCalibration._lookup)
        captured.update(before=before, protected=protected, protected_code=protected_code,
                        coverage_changed=coverage_changed, scalars=scalars)
        probe = original_install(entry)
        assert original_install(entry) is probe
        assert probe is captured.setdefault("probe", probe)
        assert probe.contracts and all(c["inverse_ast_equal"] for c in probe.contracts.values())
        assert all(not target["loops"] for target in probe.targets)
        for (owner, name), (member, function, code, defaults, kwdefaults) in before.items():
            assert vars(owner)[name] is member, (owner, name)
            assert function.__defaults__ is defaults and function.__kwdefaults__ is kwdefaults
        assert Groups.group_rows is protected and protected.__code__ is protected_code
        assert Value.coverage_changed.__code__ is coverage_changed
        assert scalars == (Value._service, CostCalibration.prefill, CostCalibration.restore, CostCalibration._lookup)
        for source in probe.sources.values():
            assert "group_rows" not in source["function"] or source["stage"].startswith("scope.")
            assert ".loop." not in source["stage"]
        return probe

    with tempfile.TemporaryDirectory() as output, ExitStack() as stack:
        os.environ["LIFECYCLE_OUTPUT"] = output
        guard = CPUImportGuard()
        sys.meta_path.insert(0, guard)
        stack.callback(sys.meta_path.remove, guard)
        for name in ("_lazy_init", "init", "set_device", "synchronize"):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=forbidden_cuda))
        stack.enter_context(patch.object(records, "bootstrap", side_effect=accounting))
        stack.enter_context(patch.object(coarse, "install", side_effect=audit_install))
        sys.argv = [str(Path(__file__).absolute())]
        with patch.object(coarse.base.SourceMappedProbe, "install", side_effect=AssertionError("base install forbidden")):
            entry = launcher.bootstrap(argv)
        full = entry.base.full
        for name in ("use_cross_transaction_group_rows", "use_withdraw_fact_count_fix",
                     "use_lightweight_split_publish", "use_lightweight_withdraw_delta",
                     "use_native_sequence_identity"):
            assert getattr(full.FullFactorCache, name) is True, name
        assert os.environ["DEFERIX_GROUP_ROWS_KEY_REBIND"] == "off"
        assert os.environ[launcher.ENV] == ("on" if enabled else "off")
        protected, selected_code = Groups.group_rows, Groups.group_rows.__code__
        if not enabled:
            assert not captured and not hasattr(entry.base.budget.hooks, "_source_mapped_probe")
            bench.backend()
        fixture = bench.build(128, "cold")
        full.STORE = fixture.cache
        try:
            assert Groups.row_carry_supported(fixture.cache.value_adapter)
            assert fixture.cache.use_cross_transaction_group_rows
            runtime = NS(_online_planner=NS(use_native_sequence_identity=True, use_ready_prefix_inheritance=True))
            snapshot = entry.base.budget.accounting.memory_snapshot(runtime)
            assert snapshot["group_rows_key_rebind"]["enabled"] is False
            assert ("source_mapped_profile" in snapshot) is enabled
            assert ("factor_coarse_profile" in snapshot) is enabled
            if enabled:
                probe = captured["probe"]
                stack.callback(probe.uninstall)
                assert snapshot["source_mapped_profile"]["report"]["profile_kind"] == "factor_coarse"
                assert snapshot["source_mapped_profile"]["report"]["target_count"] == len(probe.codes)
                original_flush = probe._original_flush
                entry.base.budget.hooks.ENABLED = True
                sentinel = RuntimeError("coarse CPU sentinel")
                with patch.object(fixture.cache, "_drain", side_effect=sentinel):
                    try:
                        fixture.cache.prepare([])
                    except RuntimeError as error:
                        assert error is sentinel
                    else:
                        raise AssertionError("missing business exception")
                fixture.cache.prepare([])
                fixture.cache.finish("life_cpu_finish")
                fixture.cache.release("control_cpu_release")
                with patch.object(fixture.cache.runtime, "_get_state_transition", return_value=None, create=True), \
                        patch.object(fixture.cache.runtime, "_prepare_state_capture_batch",
                                     full.Runtime._prepare_state_capture_batch.__get__(fixture.cache.runtime), create=True), \
                        patch.object(fixture.cache.runtime, "_full_factor_store", fixture.cache, create=True), \
                        patch.object(fixture.cache, "prepare", return_value=None), \
                        patch.object(full, "STORE", fixture.cache):
                    full.Runtime.prepare_state_only_batch(fixture.cache.runtime, NS(reqs=[NS(rid="life_batch")]))
                assert probe.rows and probe.counts["errors"] == 1
                assert Groups.group_rows is protected and protected.__code__ is selected_code
                assert Groups.row_carry_supported(fixture.cache.value_adapter)
                roots = check_rows(probe.rows, probe.sources)
                assert any(row["rids"] == ["life_batch"] for row in roots)
                assert any(row["rids"] == ["life_cpu_finish"] for row in roots)
                probe.flush()
                flushed = read_rows(output, entry.base.budget.hooks.rank())
                check_rows(flushed, probe.sources)
                probe.flush()
                assert read_rows(output, entry.base.budget.hooks.rank()) == flushed
                fixture.cache.release("life_buffered")
                count = len(probe.rows)
                assert count
                probe.uninstall()
                probe.uninstall()
                assert entry.base.budget.hooks.flush is original_flush
                assert len(probe.rows) == count
                for (owner, name), (member, function, code, defaults, kwdefaults) in captured["before"].items():
                    assert vars(owner)[name] is member
                    assert function.__code__ is code
                assert Groups.group_rows is protected and protected.__code__ is selected_code
                assert Groups.row_carry_supported(fixture.cache.value_adapter)
                probe.flush()
                assert not probe.rows
                assert Value.coverage_changed.__code__ is captured["coverage_changed"]
                for namespace in probe.globals:
                    assert coarse.base._HELPER not in namespace
                report = probe.report()
            else:
                report = dict(target_count=0)
            assert not torch.cuda.is_initialized()
        finally:
            fixture.cache.clear()
            bench.backend().boundary.cleanup(fixture)
            full.STORE = None
        assert Groups.group_rows is protected and protected.__code__ is selected_code
        result = dict(enabled=enabled, target_count=report["target_count"],
            group_rows_code_preserved=True, row_carry_supported=True, gpu=False,
            argv=list(sys.argv[1:]), environment={key: value for key, value in os.environ.items()
                if key.startswith("DEFERIX_") or key == "SGLANG_CONVREPLAY_IDENTITY_MODE"})
        return result


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=''")
    if sys.argv[1:2] == ["--worker"]:
        print("COARSE_RECEIPT " + json.dumps(worker(sys.argv[2] == "on", sys.argv[3], json.load(sys.stdin))), flush=True)
    else:
        unittest.main(verbosity=2)
