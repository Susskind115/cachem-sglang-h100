"""CPU-only bootstrap and frozen-runner contracts; never launch serving or query GPUs.

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
/home/wuhang/miniconda3/envs/cachem/bin/python -B \
codex_coding/src/v0.1.20.65/test_cross_transaction_group_rows_bootstrap.py
"""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
from test_lightweight_split_publish_bootstrap import CPUImportGuard, ROOT, forbidden_cuda

HERE = Path(__file__).resolve().parent
CONFIG = ROOT / "codex_coding/results/v0.1.20.65/group_rows_transition_profile_20261023_r1/plain/configuration.json"
LOG = ROOT / "codex_coding/results/v0.1.20.65/cross_transaction_group_rows_20261023"
FLAG = "--cross-transaction-group-rows"
ENV = "DEFERIX_CROSS_TRANSACTION_GROUP_ROWS"
RECEIPT = "CROSS_TRANSACTION_BOOTSTRAP_RECEIPT "


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ))
        os.environ.pop(ENV, None)
        self.snapshot = Mock(return_value={"parent_accounting": True})
        self.store = type("CPUStore", (), {"use_withdraw_fact_count_fix": True})
        self.entry = SimpleNamespace(base=SimpleNamespace(
            full=SimpleNamespace(FullFactorCache=self.store),
            budget=SimpleNamespace(accounting=SimpleNamespace(memory_snapshot=self.snapshot))))
        self.parent = ModuleType("launch_withdraw_fact_count_fix")
        self.parent.bootstrap = Mock(return_value=self.entry)
        self.stack.enter_context(patch.dict(sys.modules, {self.parent.__name__: self.parent}))
        spec = importlib.util.spec_from_file_location("cross_rows_launcher_under_test", HERE / "launch_cross_transaction_group_rows.py")
        self.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launcher)

    def check_mode(self, arguments, enabled):
        remaining = ["--model-path", "cpu-model", "--withdraw-fact-count-fix", "on"]
        argv = [*remaining, *arguments]
        before = list(argv)
        self.assertIs(self.launcher.bootstrap(argv), self.entry)
        self.assertEqual(argv, before)
        self.parent.bootstrap.assert_called_once_with(remaining)
        self.assertIs(self.store.use_cross_transaction_group_rows, enabled)
        self.assertEqual(os.environ[ENV], "on" if enabled else "off")
        runtime = object()
        self.assertEqual(self.entry.base.budget.accounting.memory_snapshot(runtime),
                         dict(parent_accounting=True, cross_transaction_group_rows=dict(enabled=enabled)))
        self.snapshot.assert_called_once_with(runtime)

    def test_default_off(self):
        self.assertFalse(hasattr(self.store, "use_cross_transaction_group_rows"))
        self.check_mode([], False)

    def test_explicit_off_overrides_environment(self):
        os.environ[ENV] = "on"
        self.check_mode([FLAG, "off"], False)

    def test_explicit_on_overrides_environment(self):
        os.environ[ENV] = "off"
        self.check_mode([FLAG, "on"], True)

    def test_equals_on(self):
        self.check_mode([FLAG + "=on"], True)

    def test_environment_on(self):
        os.environ[ENV] = "on"
        self.check_mode([], True)

    def test_environment_off(self):
        os.environ[ENV] = "off"
        self.check_mode([], False)

    def test_duplicate_controls_fail_before_parent(self):
        for arguments in ([FLAG, "on", FLAG, "on"], [FLAG, "off", FLAG, "on"],
                          [FLAG + "=off", FLAG + "=on"], [FLAG, "on", FLAG + "=off"],
                          [FLAG + "=on", FLAG, "off"]):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    self.launcher.bootstrap(arguments)
                self.parent.bootstrap.assert_not_called()
                self.assertNotIn(ENV, os.environ)
                self.assertIs(self.entry.base.budget.accounting.memory_snapshot, self.snapshot)

    def test_parent_withdraw_fix_required_for_both_modes(self):
        self.store.use_withdraw_fact_count_fix = False
        for arguments in ([], [FLAG, "off"], [FLAG, "on"]):
            with self.subTest(arguments=arguments):
                with self.assertRaisesRegex(ValueError, "withdraw"):
                    self.launcher.bootstrap(arguments)
                self.assertFalse(hasattr(self.store, "use_cross_transaction_group_rows"))
                self.assertIs(self.entry.base.budget.accounting.memory_snapshot, self.snapshot)

    def test_invalid_control(self):
        with self.assertRaises(SystemExit):
            self.launcher.bootstrap([FLAG, "invalid"])
        self.parent.bootstrap.assert_not_called()


def worker(mode):
    template = json.loads(CONFIG.read_text())["launch_templates"]["full_factor"]
    os.environ.update(template["environment"])
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", MAX_JOBS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ.pop(ENV, None)
    os.environ.pop("DEFERIX_SOURCE_MAPPED_PROFILE", None)
    sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
    import run_cross_transaction_group_rows_e2e as runner
    argv = runner.parent_template(json.loads(CONFIG.read_text()))["argv"][2:]
    if mode in ("env-on", "env-off"):
        os.environ[ENV] = mode[4:]
    elif mode != "default":
        os.environ[ENV] = "off" if mode == "on" else "on"
        argv.extend((FLAG, mode))
    enabled = mode in ("on", "env-on")
    import torch
    import launch_records_event_scope as records
    original_bootstrap = records.bootstrap

    def cpu_accounting(arguments):
        entry = original_bootstrap(arguments)
        entry.base.budget.accounting.memory_snapshot = lambda runtime: dict(cpu_accounting=True)
        return entry

    class NoProbeImport(CPUImportGuard):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in ("group_rows_transition_probe", "source_mapped_management_probe", "snapshot_assembly_probe"):
                raise AssertionError("Production bootstrap attempted to load diagnostic probe: " + fullname)
            return super().find_spec(fullname, path, target)

    with ExitStack() as stack:
        guard = NoProbeImport()
        sys.meta_path.insert(0, guard)
        stack.callback(sys.meta_path.remove, guard)
        for name in ("_lazy_init", "init", "set_device"):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=forbidden_cuda))
        stack.enter_context(patch.object(records, "bootstrap", side_effect=cpu_accounting))
        from launch_cross_transaction_group_rows import bootstrap
        entry = bootstrap(argv)
        store = entry.base.full.FullFactorCache
        assert store.use_cross_transaction_group_rows is enabled
        for control in ("use_withdraw_fact_count_fix", "use_native_sequence_identity", "use_ready_prefix_inheritance",
                        "use_lightweight_withdraw_delta", "use_lightweight_split_publish"):
            assert getattr(store, control) is True, control
        runtime = SimpleNamespace(_online_planner=SimpleNamespace(
            use_native_sequence_identity=True, use_ready_prefix_inheritance=True))
        with patch.object(entry.base.full, "STORE", SimpleNamespace(information_stats={})):
            snapshot = entry.base.budget.accounting.memory_snapshot(runtime)
        assert snapshot["cross_transaction_group_rows"] == dict(enabled=enabled)
        assert "source_mapped_profile" not in snapshot
        assert not any(arg.split("=", 1)[0] in (FLAG, "--withdraw-fact-count-fix", "--source-mapped-profile")
                       for arg in sys.argv[1:])
        assert not torch.cuda.is_initialized()
        assert os.environ[ENV] == ("on" if enabled else "off")
    return dict(mode=mode, enabled=enabled, gpu=False, server=False, probe=False,
                parent_controls_preserved=True, server_arguments=sys.argv[1:])


class FreshBootstrapTests(unittest.TestCase):
    def test_real_parent_in_fresh_cpu_processes(self):
        baseline = None
        for mode in ("default", "off", "on", "env-off", "env-on"):
            with self.subTest(mode=mode):
                completed = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", mode], cwd=ROOT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
                    text=True, capture_output=True, timeout=120)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                receipts = [json.loads(line[len(RECEIPT):]) for line in completed.stdout.splitlines()
                            if line.startswith(RECEIPT)]
                self.assertEqual(len(receipts), 1, completed.stdout)
                receipt = receipts[0]
                arguments = receipt.pop("server_arguments")
                if baseline is None:
                    baseline = arguments
                self.assertEqual(arguments, baseline)
                print(RECEIPT + json.dumps(receipt, sort_keys=True), flush=True)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        import run_cross_transaction_group_rows_e2e as runner
        LOG.mkdir(parents=True, exist_ok=True)
        self.runner = runner
        self.config = json.loads(CONFIG.read_text())

    def test_current_parent_manifest_and_only_reviewed_production_drift(self):
        hashes, drift = self.runner.audit_sources(self.config)
        self.assertEqual(len(hashes), len(self.config["source_hashes"]) + 3)
        self.assertTrue({Path(row["path"]) for row in drift} <= self.runner.CHANGED)
        print("SOURCE_AUDIT_RECEIPT " + json.dumps(dict(parent_sources=len(self.config["source_hashes"]),
              current_sources=len(hashes), reviewed_drift=drift), sort_keys=True), flush=True)

    def test_parent_profile_removed_and_all_other_parameters_preserved(self):
        self.runner.validate_load(self.config)
        original = deepcopy(self.config)
        template = self.runner.parent_template(self.config)
        expected = deepcopy(self.config["launch_templates"]["full_factor"])
        expected["argv"][1] = str(self.runner.LAUNCHER)
        self.assertEqual(expected["argv"][-2:], ["--source-mapped-profile", "off"])
        del expected["argv"][-2:]
        expected["environment"].pop("DEFERIX_SOURCE_MAPPED_PROFILE")
        self.assertEqual(template, expected)
        self.assertEqual(self.config, original)
        baseline, candidate = (deepcopy(self.config) for _ in range(2))
        for config, arm, enabled in ((baseline, "baseline", False), (candidate, "candidate", True)):
            config.update(name=arm, cross_transaction_group_rows=enabled)
            config["launch_templates"]["full_factor"] = deepcopy(template)
            launch = config["launch_templates"]["full_factor"]
            launch["argv"].extend((FLAG, "on" if enabled else "off"))
            launch["environment"][ENV] = "on" if enabled else "off"
        self.assertEqual(self.runner.business_configuration(baseline), self.runner.business_configuration(candidate))
        candidate["arrival_seed"] += 1
        self.assertNotEqual(self.runner.business_configuration(baseline), self.runner.business_configuration(candidate))

    def test_old_profile_on_and_duplicate_rejected(self):
        self.config["launch_templates"]["full_factor"]["argv"][-1] = "on"
        with self.assertRaisesRegex(Exception, "source-mapped-profile"):
            self.runner.parent_template(self.config)
        with self.assertRaisesRegex(Exception, "exactly one"):
            self.runner.strip_control([FLAG, "on", FLAG + "=off"], FLAG, "on")

    def test_freeze_pair_and_drift_guards_without_gpu_or_model(self):
        runner = self.runner
        with tempfile.TemporaryDirectory(prefix="runner_fixture_", dir=LOG) as directory, ExitStack() as stack:
            root = Path(directory)
            parent = root / "parent"
            parent.mkdir()
            changed = root / "production/reclaim_group_reuse.py"
            unchanged = root / "production/unchanged.py"
            extra = root / "harness.py"
            for source, content in ((changed, "before\n"), (unchanged, "fixed\n"), (extra, "harness\n")):
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text(content)
            config = deepcopy(self.config)
            config["source_hashes"] = {str(source): runner.base.guard.sha(source) for source in (changed, unchanged)}
            for source in (changed, unchanged):
                frozen = parent / "sources" / source.relative_to(root)
                frozen.parent.mkdir(parents=True, exist_ok=True)
                frozen.write_bytes(source.read_bytes())
            patch_bytes = (CONFIG.parent / "engine.patch").read_bytes()
            runner.base.driver.save(parent / "configuration.json", config)
            (parent / "arrival_contract.json").write_bytes((CONFIG.parent / "arrival_contract.json").read_bytes())
            changed.write_text("candidate\n")
            stack.enter_context(patch.object(runner.base, "ROOT", root))
            stack.enter_context(patch.object(runner, "PARENT", parent))
            stack.enter_context(patch.object(runner, "CHANGED", frozenset((changed,))))
            stack.enter_context(patch.object(runner, "NEW_SOURCES", (extra,)))
            stack.enter_context(patch.object(runner, "ORIGINAL_VERIFY", side_effect=lambda path: runner.base.driver.read(path / "configuration.json")))
            stack.enter_context(patch.object(runner.base, "model_receipt", return_value=dict(cpu_fixture=True)))
            stack.enter_context(patch.object(runner.subprocess, "check_output", return_value=patch_bytes))
            stack.enter_context(patch.object(runner.base.guard, "resource_snapshot", side_effect=AssertionError("No GPU query")))
            stack.enter_context(patch.object(runner.base.guard, "run_owned_child", side_effect=AssertionError("No serving")))
            output = root / "pair"
            runner.prepare_only(output)
            configs = [runner.verify(output / arm) for arm in runner.ARMS]
            self.assertEqual(runner.business_configuration(configs[0]), runner.business_configuration(configs[1]))
            for arm in runner.ARMS:
                path = output / arm
                self.assertEqual((path / "engine.patch").read_bytes(), patch_bytes)
                self.assertEqual((path / "sources" / changed.relative_to(root)).read_text(), "candidate\n")
                drift = runner.base.driver.read(path / "reviewed_source_drift.json")
                self.assertEqual([row["path"] for row in drift], [str(changed)])
            with self.assertRaisesRegex(Exception, "Preserve"):
                runner.prepare_only(output)
            unchanged.write_text("unreviewed\n")
            with self.assertRaisesRegex(Exception, "Unreviewed source drift"):
                runner.audit_sources(config)
            unchanged.write_text("fixed\n")
            frozen = parent / "sources" / changed.relative_to(root)
            frozen.write_text("corrupt original\n")
            with self.assertRaisesRegex(Exception, "original parent frozen"):
                runner.audit_sources(config)

    def test_runtime_probe_artifacts_and_snapshot_data_rejected(self):
        runner = self.runner
        with tempfile.TemporaryDirectory(prefix="runtime_fixture_", dir=LOG) as directory:
            path = Path(directory)
            lane = path / "rate8/full_factor_r1/state_plain"
            lane.mkdir(parents=True)
            snapshot = dict(cross_transaction_group_rows=dict(enabled=True))
            for name in ("withdraw_fact_count_fix", "ready_prefix_inheritance", "native_sequence_identity",
                         "lightweight_split_publish", "lightweight_withdraw_delta", "native_information_reuse"):
                snapshot[name] = dict(enabled=True)
            for rank in range(4):
                for edge in ("start", "stop"):
                    runner.base.driver.save(lane / f"memory_rank{rank}_{edge}.json", snapshot)
            runner.verify_no_profile(path, dict(cross_transaction_group_rows=True))
            artifact = lane / "source_mapped_rank0.jsonl"
            artifact.touch()
            with self.assertRaisesRegex(Exception, "artifacts"):
                runner.verify_no_profile(path, dict(cross_transaction_group_rows=True))
            artifact.unlink()
            snapshot["source_mapped_profile"] = dict(enabled=False)
            runner.base.driver.save(lane / "memory_rank0_start.json", snapshot)
            with self.assertRaisesRegex(Exception, "profile data"):
                runner.verify_no_profile(path, dict(cross_transaction_group_rows=True))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(RECEIPT + json.dumps(worker(sys.argv[2]), sort_keys=True), flush=True)
    else:
        LOG.mkdir(parents=True, exist_ok=True)
        with (LOG / "bootstrap_test.log").open("a") as log:
            tee = Tee(sys.stdout, log)
            with redirect_stdout(tee), redirect_stderr(tee):
                unittest.main(verbosity=2)
