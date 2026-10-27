"""Five untimed CPU contracts; no serving, GPU queries, or diagnostic probes."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(os.path.abspath(__file__)).parents[3]
HERE = Path(__file__).absolute().parent
OUTPUT = ROOT / "codex_coding/results/v0.1.20.65/group_rows_key_rebind_e2e_support_20261023"
for directory in ("v0.1.20.61", "v0.1.20.62", "v0.1.20.65"):
    sys.path.insert(0, str(ROOT / "codex_coding/src" / directory))
sys.dont_write_bytecode = True
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=''")

import launch_group_rows_key_rebind_e2e as launcher
import reclaim_group_reuse as groups
import test_group_rows_key_rebind as fixtures


class Contracts(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ))
        os.environ.pop(launcher.ENV, None)
        self.codes = {value: value.__code__ for value in vars(groups.ReclaimGroupReuse).values()
                      if hasattr(value, "__code__")}
        self.addCleanup(self.restore_codes)
        self.method = groups.ReclaimGroupReuse.group_rows
        self.original_snapshot = Mock(return_value={"parent": True})
        self.store = type("Store", (), {"use_cross_transaction_group_rows": True})
        self.entry = SimpleNamespace(base=SimpleNamespace(
            full=SimpleNamespace(FullFactorCache=self.store),
            budget=SimpleNamespace(accounting=SimpleNamespace(memory_snapshot=self.original_snapshot))))
        parent = ModuleType("launch_cross_transaction_group_rows")
        parent.bootstrap = Mock(return_value=self.entry)
        self.parent = parent
        self.stack.enter_context(patch.dict(sys.modules, {parent.__name__: parent}))

    def restore_codes(self):
        for method, code in self.codes.items():
            method.__code__ = code

    def test_off_then_on_key_behavior_and_result_identity(self):
        outcomes = []
        for mode in ("off", "on"):
            self.restore_codes()
            launcher.bootstrap([launcher.FLAG, mode, "--cross-transaction-group-rows", "on"])
            fixture = fixtures.GroupRowsKeyRebindTests()
            fixture.setUp()
            result, old = fixture.seed()
            weighted = fixture.fresh_weighted()
            with fixture.adapter.reclaim_reuse_scope(local_coverage=True):
                self.assertIs(fixture.invoke(), result)
                entry = fixture.adapter._reclaim_reuse.groups["g"]
                self.assertIs(entry[0][2], weighted if mode == "on" else fixture.weighted)
                self.assertIs(old[0][2], fixture.weighted)
                change = fixture.coverage.delete({"low"}, track_summary=True)
                fixture.records.pop()
                del fixture.store.records["low"]
                reuse = fixture.adapter._reclaim_reuse
                reuse.local.summary_changes["g"] = change
                before = fixture.adapter._stats["lightweight_withdraw_group_rows_reuses"]
                self.assertIs(fixture.invoke(), result)
                self.assertEqual(fixture.adapter._stats["lightweight_withdraw_group_rows_reuses"] - before,
                                 int(mode == "on"))
            outcomes.append(asdict(result))
        self.assertEqual(*outcomes)

    def test_function_globals_other_methods_and_snapshot_guard(self):
        original_globals = self.method.__globals__
        original_class = groups.GroupRows
        launcher.bootstrap([launcher.FLAG, "off"])
        self.assertIs(groups.ReclaimGroupReuse.group_rows, self.method)
        self.assertIs(self.method.__globals__, original_globals)
        self.assertIs(groups.GroupRows, original_class)
        self.assertIsNot(self.method.__code__, self.codes[self.method])
        for method, code in self.codes.items():
            if method is not self.method:
                self.assertIs(method.__code__, code)
        receipt = self.entry.base.budget.accounting.memory_snapshot(None)["group_rows_key_rebind"]
        self.assertEqual(receipt["effective_source_sha256"], launcher.EXPECTED_BASELINE_SHA)
        self.assertEqual(receipt["current_sha256"], launcher.EXPECTED_CURRENT_SHA)
        self.restore_codes()
        with self.assertRaisesRegex(ValueError, "changed after bootstrap"):
            self.entry.base.budget.accounting.memory_snapshot(None)
        self.entry.base.budget.accounting.memory_snapshot = self.original_snapshot
        os.environ.pop(launcher.ENV, None)
        launcher.bootstrap([])
        self.assertIs(self.method.__code__, self.codes[self.method])
        self.assertTrue(self.entry.base.budget.accounting.memory_snapshot(None)["group_rows_key_rebind"]["enabled"])
        with patch.object(groups.ReclaimGroupReuse, "group_rows", lambda: None):
            with self.assertRaisesRegex(ValueError, "changed after bootstrap"):
                self.entry.base.budget.accounting.memory_snapshot(None)

    def test_argument_controls_and_parent_requirement(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            launcher.bootstrap([launcher.FLAG, "on", launcher.FLAG + "=off"])
        with self.assertRaises(SystemExit):
            launcher.bootstrap([launcher.FLAG, "invalid"])
        self.parent.bootstrap.assert_not_called()
        self.store.use_cross_transaction_group_rows = False
        for mode in ("on", "off"):
            with self.assertRaisesRegex(ValueError, "requires parent cross"):
                launcher.bootstrap([launcher.FLAG, mode])
        self.store.use_cross_transaction_group_rows = True
        os.environ[launcher.ENV] = "off"
        launcher.bootstrap([launcher.FLAG + "=on", "--model-path", "cpu"])
        self.parent.bootstrap.assert_called_with(["--model-path", "cpu"])
        self.assertEqual(os.environ[launcher.ENV], "on")
        self.assertTrue(self.entry.base.budget.accounting.memory_snapshot(None)["group_rows_key_rebind"]["enabled"])

    def test_source_ast_and_live_code_drift_rejected(self):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT) as temp:
            source = Path(temp) / "source.py"
            source.write_bytes(launcher.BASELINE_SOURCE.read_bytes() + b"\n# drift\n")
            with patch.object(launcher, "BASELINE_SOURCE", source):
                with self.assertRaisesRegex(ValueError, "Baseline source SHA256 drift"):
                    launcher.audited_codes()
            changed = launcher.CURRENT_SOURCE.read_bytes().replace(b'"cache_absent"', b'"different_absence"')
            source.write_bytes(changed)
            with patch.object(launcher, "CURRENT_SOURCE", source), patch.object(
                    launcher, "EXPECTED_CURRENT_SHA", hashlib.sha256(changed).hexdigest()):
                with self.assertRaisesRegex(ValueError, "Method AST drift"):
                    launcher.audited_codes()
            with patch.object(launcher, "CURRENT_SOURCE", source):
                with self.assertRaisesRegex(ValueError, "Current source SHA256 drift"):
                    launcher.audited_codes()
        self.method.__code__ = launcher.audited_codes()[0]
        with self.assertRaisesRegex(ValueError, "Live group_rows"):
            launcher.bootstrap([])

    def test_real_parent_bootstrap_cpu_only(self):
        for mode in ("on", "off"):
            completed = subprocess.run([sys.executable, "-B", str(Path(__file__).absolute()), "--worker", mode],
                cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
                text=True, capture_output=True, timeout=100)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            rows = [json.loads(line[len("KEY_REBIND_RECEIPT "):]) for line in completed.stdout.splitlines()
                    if line.startswith("KEY_REBIND_RECEIPT ")]
            self.assertEqual(len(rows), 1, completed.stdout)
            self.assertIs(rows[0]["enabled"], mode == "on")
            print("KEY_REBIND_RECEIPT " + json.dumps(rows[0], sort_keys=True), flush=True)


def worker(mode):
    from test_lightweight_split_publish_bootstrap import CPUImportGuard, forbidden_cuda
    config = ROOT / "codex_coding/results/v0.1.20.65/group_carry_regression_profile_20261023_r1/baseline/configuration.json"
    template = json.loads(config.read_text())["launch_templates"]["full_factor"]
    os.environ.update(template["environment"])
    os.environ.update(CUDA_VISIBLE_DEVICES="", MAX_JOBS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
    argv = list(template["argv"][2:])
    index = argv.index("--group-carry-profile")
    del argv[index:index + 2]
    os.environ.pop("DEFERIX_SOURCE_MAPPED_PROFILE", None)
    os.environ.pop("DEFERIX_GROUP_CARRY_PROFILE", None)
    index = argv.index("--cross-transaction-group-rows")
    argv[index + 1] = "on"
    argv.extend((launcher.FLAG, mode))
    import torch
    import launch_records_event_scope as records
    original = records.bootstrap

    def accounting(arguments):
        entry = original(arguments)
        entry.base.budget.accounting.memory_snapshot = lambda runtime: {"cpu_accounting": True}
        return entry

    class Guard(CPUImportGuard):
        def find_spec(self, fullname, path=None, target=None):
            if "probe" in fullname and fullname.split(".")[0] in (
                    "group_rows_transition_probe", "source_mapped_management_probe", "group_carry_regression_probe"):
                raise AssertionError("No diagnostic probe: " + fullname)
            return super().find_spec(fullname, path, target)

    method, code = groups.ReclaimGroupReuse.group_rows, groups.ReclaimGroupReuse.group_rows.__code__
    with ExitStack() as stack:
        stack.callback(setattr, method, "__code__", code)
        guard = Guard()
        sys.meta_path.insert(0, guard)
        stack.callback(sys.meta_path.remove, guard)
        for name in ("_lazy_init", "init", "set_device"):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=forbidden_cuda))
        stack.enter_context(patch.object(records, "bootstrap", side_effect=accounting))
        entry = launcher.bootstrap(argv)
        assert entry.base.full.FullFactorCache.use_cross_transaction_group_rows is True
        runtime = SimpleNamespace(_online_planner=SimpleNamespace(
            use_native_sequence_identity=True, use_ready_prefix_inheritance=True))
        with patch.object(entry.base.full, "STORE", SimpleNamespace(information_stats={})):
            snapshot = entry.base.budget.accounting.memory_snapshot(runtime)
        assert snapshot["cross_transaction_group_rows"] == {"enabled": True}
        assert not torch.cuda.is_initialized()
        assert not any(arg.split("=", 1)[0] == launcher.FLAG for arg in sys.argv[1:])
        return snapshot["group_rows_key_rebind"]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print("KEY_REBIND_RECEIPT " + json.dumps(worker(sys.argv[2]), sort_keys=True), flush=True)
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with (OUTPUT / "cpu_contracts.log").open("a") as log:
            class Tee:
                def write(self, text):
                    sys.__stdout__.write(text)
                    log.write(text)

                def flush(self):
                    sys.__stdout__.flush()
                    log.flush()

            with redirect_stdout(Tee()), redirect_stderr(Tee()):
                unittest.main(verbosity=2)
