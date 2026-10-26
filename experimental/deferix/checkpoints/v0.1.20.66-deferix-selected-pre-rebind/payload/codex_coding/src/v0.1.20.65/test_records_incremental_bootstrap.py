"""CPU bootstrap, spawn and synthetic E2E contracts; no GPU queries or services."""

import asyncio
from contextlib import ExitStack, contextmanager, redirect_stdout
from copy import deepcopy
import io
import multiprocessing
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import launch_records_incremental as launcher
import run_records_incremental_e2e as target
import test_run_boundary_identity_e2e as boundary_fixtures


@contextmanager
def serving_stubs(missing_flag=False):
    """Use the real two launcher bootstraps with only serving dependencies replaced."""
    class Adapter:
        use_incremental_records = False

    if missing_flag:
        del Adapter.use_incremental_records

    class Full:
        use_restore_identity_reuse = False

    class Tree:
        use_boundary_identity_reuse = False

    class Store(Full, Tree):
        value_adapter = Adapter()

    class Runtime:
        use_plan_identity_reuse = False

    entry = ModuleType("launch_lazy_candidate_pressure")
    counters = dict(full_factor=dict(reclaim_value=dict(records_detailed_checks=17)), native_counter=23)
    entry.base = SimpleNamespace(
        full=SimpleNamespace(STORE=Store()),
        budget=SimpleNamespace(accounting=SimpleNamespace(memory_snapshot=lambda runtime: deepcopy(counters))))
    entry.serving_argv = []
    modules = {"launch_lazy_candidate_pressure": entry}
    for name, attrs in {
        "factor_reclaim_value": dict(FactorReclaimValueAdapter=Adapter),
        "full_factor_cache": dict(FullFactorCache=Full),
        "tree_factor_cache": dict(TreeFullFactorCache=Tree),
        "sglang.srt.mem_cache.replayssm_convreplay_runtime": dict(ReplaySSMConvReplayRuntimeManager=Runtime),
        "sglang.srt.mem_cache.convreplay_identity": dict(prefix_identity_mode=lambda: "sglang_uint32"),
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        modules[name] = module
    with patch.dict(sys.modules, modules), patch.object(sys, "argv", ["launcher"]), \
            patch.object(sys, "path", list(sys.path)):
        yield entry, Runtime, Adapter, counters


def spawned_bootstrap(connection, source):
    try:
        with serving_stubs() as (entry, Runtime, _, _):
            # Spawn re-entry has no records flag; only the inherited environment.
            sys.argv[1:] = ["--candidate-maintenance", "lazy"]
            runpy.run_path(source, run_name="__mp_main__")
            connection.send(entry.base.budget.accounting.memory_snapshot(Runtime()))
    except BaseException as error:
        connection.send(dict(error=repr(error)))
    finally:
        connection.close()


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "",
            "SGLANG_CONVREPLAY_IDENTITY_MODE": "sglang_uint32", "PYTHONDONTWRITEBYTECODE": "1"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_cli_overrides_environment_and_preserves_actual_receipts(self):
        for mode, inherited in (("off", "on"), ("on", "off"), ("on", "invalid")):
            with self.subTest(mode=mode, inherited=inherited), serving_stubs() as (entry, Runtime, Adapter, counters):
                os.environ[launcher.MODE_ENV] = inherited
                result = launcher.bootstrap(["--records-incremental", mode, "--candidate-maintenance", "lazy"])
                self.assertIs(result, entry)
                self.assertIs(Adapter.use_incremental_records, mode == "on")
                self.assertEqual(os.environ[launcher.MODE_ENV], mode)
                self.assertNotIn("--records-incremental", sys.argv)
                snapshot = entry.base.budget.accounting.memory_snapshot(Runtime())
                self.assertIs(snapshot["records_incremental"], mode == "on")
                self.assertEqual(snapshot["boundary_identity_reuse"], dict(plan=True, restore=True, tree=True))
                self.assertEqual(snapshot["boundary_identity_contract"], target.boundary.FEATURES)
                for key, value in counters.items():
                    self.assertEqual(snapshot[key], value)
                # The receipt must observe the instance, rather than echo parsed options.
                entry.base.full.STORE.value_adapter.use_incremental_records = mode != "on"
                self.assertIs(entry.base.budget.accounting.memory_snapshot(Runtime())["records_incremental"],
                              mode != "on")

    def test_default_off_and_invalid_or_incompatible_controls(self):
        with serving_stubs() as (_, _, Adapter, _):
            os.environ.pop(launcher.MODE_ENV, None)
            launcher.bootstrap(["--candidate-maintenance", "lazy"])
            self.assertFalse(Adapter.use_incremental_records)
        cases = [("invalid", [], "Invalid inherited"),
                 ("off", ["--boundary-identity-reuse", "off"], "boundary identity"),
                 ("on", ["--candidate-maintenance", "spc"], "SPC baseline")]
        for mode, argv, message in cases:
            with self.subTest(mode=mode, argv=argv), serving_stubs():
                os.environ[launcher.MODE_ENV] = mode
                with self.assertRaisesRegex(ValueError, message):
                    launcher.bootstrap(argv)
        with serving_stubs(missing_flag=True), self.assertRaisesRegex(ValueError, "is missing"):
            launcher.bootstrap(["--records-incremental", "on"])
        with serving_stubs(), patch.dict(os.environ, SGLANG_CONVREPLAY_IDENTITY_MODE="uint64"), \
                self.assertRaisesRegex(ValueError, "native sglang_uint32"):
            launcher.bootstrap(["--records-incremental", "on"])

    def test_spawn_reentry_inherits_consumed_cli_flag_for_both_arms(self):
        context = multiprocessing.get_context("spawn")
        for mode in ("off", "on"):
            with self.subTest(mode=mode), serving_stubs():
                os.environ[launcher.MODE_ENV] = "off" if mode == "on" else "on"
                launcher.bootstrap(["--records-incremental", mode, "--candidate-maintenance", "lazy"])
                parent, worker = context.Pipe(duplex=False)
                process = context.Process(target=spawned_bootstrap, args=(worker, str(Path(launcher.__file__))))
                try:
                    process.start()
                    worker.close()
                    self.assertTrue(parent.poll(30), "Spawned bootstrap did not return")
                    receipt = parent.recv()
                    process.join(30)
                    self.assertEqual(process.exitcode, 0)
                    self.assertNotIn("error", receipt)
                    self.assertIs(receipt["records_incremental"], mode == "on")
                    self.assertEqual(receipt["boundary_identity_reuse"], dict(plan=True, restore=True, tree=True))
                    self.assertEqual(receipt["full_factor"]["reclaim_value"]["records_detailed_checks"], 17)
                finally:
                    if process.is_alive():
                        process.terminate()
                        process.join(5)
                    parent.close()
                    worker.close()


class RecordsRunnerTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(subprocess, "Popen", side_effect=AssertionError("No services")))
        self.stack.enter_context(patch.object(target.guard, "resource_snapshot", side_effect=AssertionError("No GPU queries")))
        self.stack.enter_context(patch.object(target.guard, "run_owned_child", side_effect=AssertionError("No real E2E child")))
        self.stack.enter_context(patch.object(target.shared.lazy, "child", new=AsyncMock(side_effect=AssertionError("No serving"))))
        self.stack.enter_context(patch.object(target, "port_idle", side_effect=AssertionError("No real port access")))
        self.stack.enter_context(patch.object(signal, "signal"))
        self.stack.enter_context(redirect_stdout(io.StringIO()))

    @contextmanager
    def fixture(self):
        with boundary_fixtures.BoundaryIdentityE2E().fixture() as (root, here, output), ExitStack() as stack:
            template_path = target.shared.lazy.current.REFERENCE
            reference = target.driver.read(template_path)
            reference["template"]["environment"]["PYTHONDONTWRITEBYTECODE"] = "1"
            target.driver.save(template_path, reference)
            for name in target.NEW_SOURCES:
                (here / name).write_text("# Synthetic stage2 source.\n")
            # This filename is not registered with either wrapper: legacy prepare
            # must discover newly integrated .62 runtime helpers automatically.
            (here.parent / "v0.1.20.62/reclaim_records_incremental.py").write_text("# Synthetic records helper.\n")
            for key, value in dict(ROOT=root, HERE=here, BASE=output.parent,
                                   REFERENCE=target.boundary.REFERENCE).items():
                stack.enter_context(patch.object(target, key, value))
            yield root, here, output

    def receipts(self, path, config):
        folder, lane = boundary_fixtures.BoundaryIdentityE2E().receipts(path, config)
        for rank in range(4):
            for edge in ("start", "stop"):
                file = lane / f"memory_rank{rank}_{edge}.json"
                receipt = target.driver.read(file)
                receipt["records_incremental"] = config["records_incremental_mode"] == "on"
                target.driver.save(file, receipt)
        return folder, lane

    def test_prepare_verify_cli_exact_two_arms_and_unchanged_base_checkers(self):
        with self.fixture() as (root, here, output):
            base_checker, boundary_checker = target.shared.check_config, target.boundary.check_config
            target.main(["--tag", output.name, "--prepare"])
            target.main(["--tag", output.name, "--verify"])
            matrix = target.verify_matrix(output)
            self.assertEqual([r["arm"] for r in matrix["trials"]], ["reference", "candidate"])
            self.assertEqual(matrix["development"], "v0.1.20.65")
            self.assertEqual(matrix["spc_this_run"], "missing")
            self.assertIs(target.shared.check_config, base_checker)
            self.assertIs(target.boundary.check_config, boundary_checker)
            configs = [target.verify_trial(Path(run["path"])) for run in matrix["trials"]]
            self.assertEqual(target.control_contract(configs[0]), target.control_contract(configs[1]))
            for config in configs:
                before = deepcopy(config)
                normalized = target.normalized(config)
                parent = target.driver.read(output / config["name"] / "shared_configuration.json")
                self.assertEqual(normalized["launch_templates"]["full_factor"]["environment"][
                    "PYTHONDONTWRITEBYTECODE"], "1")
                self.assertEqual(target.boundary.normalized(normalized)["launch_templates"],
                                 parent["launch_templates"])
                self.assertEqual(config, before)
                self.assertTrue(target.source_paths() <= set(map(Path, config["source_hashes"])))
                helper = here.parent / "v0.1.20.62/reclaim_records_incremental.py"
                self.assertIn(str(helper), config["source_hashes"])
                for run in matrix["trials"]:
                    frozen = Path(run["path"]) / "sources" / helper.relative_to(root)
                    self.assertEqual(target.guard.sha(frozen), config["source_hashes"][str(helper)])
                    self.assertFalse(helper.samefile(frozen))
                self.assertEqual(config["boundary_identity_mode"], "on")
            with self.assertRaisesRegex(ValueError, "Existing A/B"):
                target.prepare(output)

    def test_controls_reject_tampering_without_mutating_base_contract(self):
        with self.fixture() as (_, _, output):
            path = output / "candidate"
            original = target.prepare_trial(path, "candidate")
            parent = target.driver.read(path / "shared_configuration.json")
            for kind in ("mode", "env", "bytecode", "duplicate", "boundary", "identity", "budget", "launcher", "probe"):
                with self.subTest(kind=kind):
                    config = deepcopy(original)
                    template = config["launch_templates"]["full_factor"]
                    if kind == "mode": config["records_incremental_mode"] = "off"
                    elif kind == "env": template["environment"][launcher.MODE_ENV] = "off"
                    elif kind == "bytecode": template["environment"]["PYTHONDONTWRITEBYTECODE"] = "0"
                    elif kind == "duplicate": template["argv"].extend(["--records-incremental", "on"])
                    elif kind == "boundary": config["boundary_identity_mode"] = "off"
                    elif kind == "identity": template["environment"]["SGLANG_CONVREPLAY_IDENTITY_MODE"] = "uint64"
                    elif kind == "budget": config["state_planner_budget"] = 16
                    elif kind == "launcher": template["argv"][1] = "wrong"
                    elif kind == "probe": template["environment"]["FULL_FACTOR_PROFILE"] = "1"
                    with self.assertRaises(ValueError):
                        target.check_config(config, parent)

    def test_drift_rejected_and_prepare_does_not_write_live_sources(self):
        for kind in ("live", "archive", "configuration", "arrival", "receipt", "matrix"):
            with self.subTest(kind=kind), self.fixture() as (root, here, output):
                sources = {p: p.read_bytes() for p in (root / "codex_coding/src").rglob("*.py")}
                target.prepare(output)
                self.assertEqual(sources, {p: p.read_bytes() for p in sources})
                path = output / "candidate_r1"
                source = here / "launch_records_incremental.py"
                if kind == "live": source.write_text("# Drift.\n")
                elif kind == "archive": (path / "sources" / source.relative_to(root)).write_text("# Drift.\n")
                elif kind == "configuration":
                    value = target.driver.read(path / "configuration.json")
                    value["rate"] = 9
                    target.driver.save(path / "configuration.json", value)
                elif kind == "arrival": target.driver.save(path / "arrival_contract.json", {})
                elif kind == "receipt": target.driver.save(path / "online_contract.json", {})
                else:
                    value = target.driver.read(output / "comparison_configuration.json")
                    value["trials"].reverse()
                    target.driver.save(output / "comparison_configuration.json", value)
                    receipt = target.driver.read(output / "matrix_contract.json")
                    receipt["configuration"] = target.guard.sha(output / "comparison_configuration.json")
                    target.driver.save(output / "matrix_contract.json", receipt)
                with self.assertRaises(ValueError):
                    target.verify_matrix(output)

    def test_actual_records_flags_checked_for_all_ranks_edges_and_probes_rejected(self):
        with self.fixture() as (_, _, output):
            for arm in target.ARMS:
                path = output / arm
                config = target.prepare_trial(path, arm)
                _, lane = self.receipts(path, config)
                self.assertEqual(len(target.verify_outputs(path, config)[0]), 4)
                for rank in range(4):
                    for edge in ("start", "stop"):
                        file = lane / f"memory_rank{rank}_{edge}.json"
                        original = target.driver.read(file)
                        for wrong in (None, not original["records_incremental"], int(original["records_incremental"])):
                            target.driver.save(file, dict(original, records_incremental=wrong))
                            with self.assertRaisesRegex(ValueError, "Runtime records flag"):
                                target.verify_outputs(path, config)
                        target.driver.save(file, original)
                probe = lane / "management_detail_rank0.jsonl"
                probe.write_text("{}\n")
                with self.assertRaisesRegex(ValueError, "probe present"):
                    target.verify_outputs(path, config)

    def test_run_uses_two_serial_trials_verifies_receipts_and_stops_on_failure(self):
        for code in (0, 7):
            with self.subTest(code=code), self.fixture() as (root, _, output):
                target.prepare(output)
                before = {p: p.read_bytes() for p in (root / "codex_coding/src").rglob("*.py")}
                commands = []

                def run(command, stream):
                    commands.append(command)
                    path = output / command[-1]

                    async def serving(actual, method, repeat):
                        self.assertEqual((actual, method, repeat), (path, "full_factor", 1))
                        self.receipts(path, target.verify_trial(path))

                    if not code:
                        with patch.object(target.shared.lazy, "child", new=AsyncMock(side_effect=serving)):
                            asyncio.run(target.child(path))
                    return code

                with patch.object(target.guard, "resource_snapshot", return_value={}), \
                        patch.object(target.guard, "require_idle"), patch.object(target, "port_idle"), \
                        patch.object(target.guard, "run_owned_child", side_effect=run):
                    if code:
                        with self.assertRaisesRegex(ValueError, "failed"):
                            target.main(["--tag", output.name, "--run"])
                    else:
                        target.main(["--tag", output.name, "--run"])
                        target.main(["--tag", output.name, "--verify"])
                self.assertEqual([c[-1] for c in commands], ["reference_r1"] if code else ["reference_r1", "candidate_r1"])
                self.assertTrue(all(c[2] == str(target.HERE / target.NEW_SOURCES[0]) for c in commands))
                self.assertEqual(before, {p: p.read_bytes() for p in before})
                self.assertEqual(target.driver.read(output / "status.json")["status"], "failed" if code else "complete")
                if not code:
                    with self.assertRaisesRegex(ValueError, "already executed"):
                        target.execute(output)
                    path = output / "candidate_r1/rate8/full_factor_r1/state_plain/memory_rank3_stop.json"
                    receipt = target.driver.read(path)
                    target.driver.save(path, dict(receipt, records_incremental=False))
                    with self.assertRaisesRegex(ValueError, "Runtime records flag"):
                        target.verify(output)

    def test_resource_failure_stops_before_child(self):
        with self.fixture() as (_, _, output):
            target.prepare(output)
            with patch.object(target.guard, "resource_snapshot", return_value={}), \
                    patch.object(target.guard, "require_idle", side_effect=RuntimeError("busy")), \
                    patch.object(target.guard, "run_owned_child") as run:
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    target.execute(output)
                run.assert_not_called()
            self.assertEqual(target.driver.read(output / "status.json")["status"], "failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
