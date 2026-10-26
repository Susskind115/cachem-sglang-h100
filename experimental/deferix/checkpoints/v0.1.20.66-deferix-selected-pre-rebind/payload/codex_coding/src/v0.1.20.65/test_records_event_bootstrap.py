"""Focused CPU launcher/spawn/config/receipt checks; no GPUs or services."""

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
import unittest
from unittest.mock import AsyncMock, patch

sys.dont_write_bytecode = True
import launch_records_event_scope as launcher
import run_records_event_e2e as target
import test_records_incremental_bootstrap as fixtures


@contextmanager
def serving_stubs(missing_flag=False):
    with fixtures.serving_stubs() as (entry, runtime, adapter, counters):
        if not missing_flag:
            adapter.use_record_events = True
        counters["full_factor"]["reclaim_value"].update(records_witness_failures=[dict(
            group=7, failed=["namespace"], valid=False, frozen_present=False, pending_missing_namespace=True)])
        yield entry, runtime, adapter, counters


def spawned_bootstrap(connection, source):
    try:
        with serving_stubs() as (entry, runtime, _, _):
            sys.argv[1:] = ["--candidate-maintenance", "lazy"]
            runpy.run_path(source, run_name="__mp_main__")
            connection.send(dict(snapshot=entry.base.budget.accounting.memory_snapshot(runtime()),
                                 argv=sys.argv[1:], mode=os.environ[launcher.MODE_ENV]))
    except BaseException as error:
        connection.send(dict(error=repr(error)))
    finally:
        connection.close()


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, dict(CUDA_VISIBLE_DEVICES="",
            SGLANG_CONVREPLAY_IDENTITY_MODE="sglang_uint32", PYTHONDONTWRITEBYTECODE="1"))
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_three_modes_override_environment_and_observe_actual_adapter(self):
        for mode, (incremental, events) in launcher.MODES.items():
            with self.subTest(mode=mode), serving_stubs() as (entry, runtime, adapter, counters):
                os.environ[launcher.MODE_ENV] = "invalid"
                os.environ[fixtures.launcher.MODE_ENV] = "off" if incremental else "on"
                self.assertIs(launcher.bootstrap(["--records-check-mode", mode,
                                                 "--candidate-maintenance", "lazy"]), entry)
                self.assertIs(adapter.use_incremental_records, incremental)
                self.assertIs(adapter.use_record_events, events)
                self.assertEqual(os.environ[launcher.MODE_ENV], mode)
                self.assertEqual(os.environ[fixtures.launcher.MODE_ENV], "on" if incremental else "off")
                self.assertEqual(sys.argv[1:], ["--candidate-maintenance", "lazy"])
                snapshot = entry.base.budget.accounting.memory_snapshot(runtime())
                self.assertIs(snapshot["records_incremental"], incremental)
                self.assertIs(snapshot["records_event_scope"], events)
                self.assertEqual(snapshot["records_check_mode"], mode)
                self.assertEqual(snapshot["boundary_identity_reuse"], dict(plan=True, restore=True, tree=True))
                self.assertEqual(snapshot["boundary_identity_contract"], target.base.boundary.FEATURES)
                for key, value in counters.items():
                    self.assertEqual(snapshot[key], value)
                entry.base.full.STORE.value_adapter.use_record_events = not events
                self.assertIs(entry.base.budget.accounting.memory_snapshot(runtime())["records_event_scope"],
                              not events)

    def test_default_off_and_invalid_or_conflicting_controls(self):
        with serving_stubs() as (_, _, adapter, _):
            os.environ.pop(launcher.MODE_ENV, None)
            launcher.bootstrap(["--candidate-maintenance", "lazy"])
            self.assertFalse(adapter.use_record_events)
            self.assertFalse(adapter.use_incremental_records)
        with serving_stubs(), patch.dict(os.environ, {launcher.MODE_ENV: "bad"}), \
                self.assertRaisesRegex(ValueError, "Invalid inherited"):
            launcher.bootstrap([])
        with serving_stubs(missing_flag=True), self.assertRaisesRegex(ValueError, "is missing"):
            launcher.bootstrap(["--records-check-mode", "events"])
        for argv in (["--records-check-mode", "off", "--records-check-mode=events"],
                     ["--records-incremental=on"], ["--boundary-identity-reuse", "off"],
                     ["--candidate-maintenance", "spc"]):
            with self.subTest(argv=argv), serving_stubs(), self.assertRaises(ValueError):
                launcher.bootstrap(["--records-check-mode", "events", *argv])
        with serving_stubs(), patch.dict(os.environ, SGLANG_CONVREPLAY_IDENTITY_MODE="uint64"), \
                self.assertRaisesRegex(ValueError, "native sglang_uint32"):
            launcher.bootstrap(["--records-check-mode", "events"])

    def test_spawn_reentry_after_consuming_cli_for_all_three_modes(self):
        context = multiprocessing.get_context("spawn")
        for mode, (incremental, events) in launcher.MODES.items():
            with self.subTest(mode=mode), serving_stubs():
                launcher.bootstrap(["--records-check-mode", mode, "--candidate-maintenance", "lazy"])
                parent, worker = context.Pipe(duplex=False)
                process = context.Process(target=spawned_bootstrap, args=(worker, str(Path(launcher.__file__))))
                try:
                    process.start()
                    worker.close()
                    self.assertTrue(parent.poll(30), "Spawn bootstrap did not return")
                    result = parent.recv()
                    process.join(30)
                    self.assertEqual(process.exitcode, 0)
                    self.assertNotIn("error", result)
                    self.assertEqual(result["argv"], ["--candidate-maintenance", "lazy"])
                    self.assertEqual(result["mode"], mode)
                    self.assertIs(result["snapshot"]["records_incremental"], incremental)
                    self.assertIs(result["snapshot"]["records_event_scope"], events)
                    self.assertEqual(result["snapshot"]["records_check_mode"], mode)
                    self.assertEqual(result["snapshot"]["native_counter"], 23)
                finally:
                    if process.is_alive():
                        process.terminate()
                        process.join(5)
                    parent.close()
                    worker.close()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(subprocess, "Popen", side_effect=AssertionError("No services")))
        self.stack.enter_context(patch.object(target.guard, "resource_snapshot", side_effect=AssertionError("No GPUs")))
        self.stack.enter_context(patch.object(target.guard, "run_owned_child", side_effect=AssertionError("No E2E child")))
        self.stack.enter_context(patch.object(target.shared.lazy, "child", new=AsyncMock(side_effect=AssertionError("No serving"))))
        self.stack.enter_context(patch.object(target, "port_idle", side_effect=AssertionError("No port access")))
        self.stack.enter_context(patch.object(signal, "signal"))
        self.stack.enter_context(redirect_stdout(io.StringIO()))

    @contextmanager
    def fixture(self):
        with fixtures.RecordsRunnerTests().fixture() as (root, here, output), ExitStack() as stack:
            for name in target.NEW_SOURCES:
                (here / name).write_text("# Synthetic event source.\n")
            (here.parent / "v0.1.20.62/reclaim_record_events.py").write_text("# Discovered event helper.\n")
            for key, value in dict(ROOT=root, HERE=here, BASE=output.parent, REFERENCE=target.base.REFERENCE).items():
                stack.enter_context(patch.object(target, key, value))
            yield root, here, output

    def receipts(self, path, config):
        folder, lane = fixtures.RecordsRunnerTests().receipts(path, config)
        for rank in range(4):
            for edge in ("start", "stop"):
                file = lane / f"memory_rank{rank}_{edge}.json"
                snapshot = target.driver.read(file)
                snapshot.update(records_event_scope=config["records_event_scope"],
                                records_check_mode=config["records_check_mode"])
                snapshot["full_factor"]["reclaim_value"] = dict(records_witness_failures=[dict(
                    group=3, failed=["namespace"], valid=False, frozen_present=False,
                    pending_missing_namespace=True)])
                target.driver.save(file, snapshot)
        return folder, lane

    def test_prepare_verify_three_arms_preserves_receipts_checkers_and_discovers_helpers(self):
        with self.fixture() as (root, here, output):
            checkers = (target.base.check_config, target.base.boundary.check_config, target.shared.check_config)
            target.main(["--tag", output.name, "--prepare"])
            target.main(["--tag", output.name, "--verify"])
            matrix = target.verify_matrix(output)
            self.assertEqual([Path(r["path"]).name for r in matrix["trials"]],
                             ["reference_r1", "witness_r1", "candidate_r1"])
            self.assertEqual(matrix["gpus"], [0, 1, 2, 3])
            self.assertEqual(matrix["spc_this_run"], "missing")
            self.assertEqual(checkers, (target.base.check_config, target.base.boundary.check_config, target.shared.check_config))
            contracts = []
            for run in matrix["trials"]:
                path = Path(run["path"])
                config = target.verify_trial(path)
                before = deepcopy(config)
                contracts.append(target.control_contract(config))
                parent = target.driver.read(path / "records_configuration.json")
                self.assertEqual(target.driver.read(path / "records_contract.json")["configuration"],
                                 target.guard.sha(path / "records_configuration.json"))
                projected = target.normalized(config)
                self.assertEqual(projected["launch_templates"], parent["launch_templates"])
                self.assertEqual(config, before)
                helper = here.parent / "v0.1.20.62/reclaim_record_events.py"
                self.assertIn(str(helper), config["source_hashes"])
                frozen = path / "sources" / helper.relative_to(root)
                self.assertEqual(target.guard.sha(frozen), config["source_hashes"][str(helper)])
                self.assertFalse(frozen.samefile(helper))
            self.assertTrue(all(c == contracts[0] for c in contracts))
            with self.assertRaisesRegex(ValueError, "Existing screen"):
                target.prepare(output)

    def test_config_rejects_mode_hardware_business_and_probe_drift(self):
        with self.fixture() as (_, _, output):
            path = output / "candidate_r1"
            original = target.prepare_trial(path, "candidate")
            parent = target.driver.read(path / "records_configuration.json")
            shared = target.driver.read(path / "shared_configuration.json")
            for kind in ("mode", "event", "duplicate", "oldflag", "env", "gpus", "launcher", "identity", "budget", "probe", "source", "extra"):
                with self.subTest(kind=kind):
                    value = deepcopy(original)
                    template = value["launch_templates"]["full_factor"]
                    if kind == "mode": value["records_check_mode"] = "witness"
                    elif kind == "event": value["records_event_scope"] = 1
                    elif kind == "duplicate": template["argv"].append("--records-check-mode=off")
                    elif kind == "oldflag": template["argv"].extend(["--records-incremental", "off"])
                    elif kind == "env": template["environment"][launcher.MODE_ENV] = "off"
                    elif kind == "gpus": value["gpus"] = [4, 5, 6, 7]
                    elif kind == "launcher": template["argv"][1] = "wrong"
                    elif kind == "identity": template["environment"]["SGLANG_CONVREPLAY_IDENTITY_MODE"] = "uint64"
                    elif kind == "budget": value["state_planner_budget"] = 16
                    elif kind == "probe": template["environment"]["FULL_FACTOR_PROFILE"] = "1"
                    elif kind == "source": value["source_hashes"][next(iter(parent["source_hashes"]))] = "wrong"
                    else: template["environment"]["UNAPPROVED_CONTROL"] = "1"
                    with self.assertRaises(ValueError):
                        target.check_config(value, parent, shared)

    def test_actual_event_flag_mode_and_unprojected_launch_checked_on_every_rank_edge(self):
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
                        for wrong in (None, not config["records_event_scope"], int(config["records_event_scope"])):
                            target.driver.save(file, dict(original, records_event_scope=wrong))
                            with self.assertRaisesRegex(ValueError, "Runtime event flag"):
                                target.verify_outputs(path, config)
                        target.driver.save(file, dict(original, records_check_mode="invalid"))
                        with self.assertRaisesRegex(ValueError, "Runtime records check mode"):
                            target.verify_outputs(path, config)
                        target.driver.save(file, original)
                launch = lane / "server/launch.json"
                value = target.driver.read(launch)
                value["argv"][1] = str(target.base.HERE / "launch_records_incremental.py")
                target.driver.save(launch, value)
                with self.assertRaisesRegex(ValueError, "Actual launch controls"):
                    target.verify_outputs(path, config)

    def test_source_receipt_matrix_drift_and_witness_sample_contract(self):
        for kind in ("live", "archive", "newhelper", "parent", "receipt", "matrix"):
            with self.subTest(kind=kind), self.fixture() as (root, here, output):
                target.prepare(output)
                path = output / "witness_r1"
                if kind == "live":
                    (here / "launch_records_event_scope.py").write_text("# Drift.\n")
                elif kind == "archive":
                    (path / "sources" / (here / "launch_records_event_scope.py").relative_to(root)).write_text("# Drift.\n")
                elif kind == "newhelper":
                    (here.parent / "v0.1.20.62/reclaim_new_helper.py").write_text("# New helper.\n")
                elif kind in ("parent", "receipt"):
                    filename = "records_configuration.json" if kind == "parent" else "records_contract.json"
                    target.driver.save(path / filename, {})
                else:
                    value = target.driver.read(output / "comparison_configuration.json")
                    value["trials"].reverse()
                    target.driver.save(output / "comparison_configuration.json", value)
                    receipt = target.driver.read(output / "matrix_contract.json")
                    receipt["configuration"] = target.guard.sha(output / "comparison_configuration.json")
                    target.driver.save(output / "matrix_contract.json", receipt)
                with self.assertRaises((ValueError, KeyError)):
                    target.verify_matrix(output)
        with self.fixture() as (_, _, output):
            path = output / "witness_r1"
            config = target.prepare_trial(path, "witness")
            _, lane = self.receipts(path, config)
            file = lane / "memory_rank3_stop.json"
            original = target.driver.read(file)
            sample = original["full_factor"]["reclaim_value"]["records_witness_failures"][0]
            for samples in (None, [sample] * 17, [dict(group=3)]):
                value = deepcopy(original)
                value["full_factor"]["reclaim_value"]["records_witness_failures"] = samples
                target.driver.save(file, value)
                with self.assertRaisesRegex(ValueError, "bounded witness failure fields"):
                    target.verify_outputs(path, config)
            target.driver.save(file, original)
            probe = lane / "management_detail_rank0.jsonl"
            probe.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "probe present"):
                target.verify_outputs(path, config)

    def test_serial_execution_no_repeats_and_first_failure_stops_screen(self):
        for failure in (None, "resource", "reference_r1", "witness_r1"):
            with self.subTest(failure=failure), self.fixture() as (_, _, output):
                target.prepare(output)
                commands = []

                def run(command, stream):
                    commands.append(command)
                    path = output / command[-1]
                    if path.name == failure:
                        return 7

                    async def serving(actual, method, repeat):
                        self.assertEqual((actual, method, repeat), (path, "full_factor", 1))
                        self.receipts(path, target.verify_trial(path))

                    with patch.object(target.shared.lazy, "child", new=AsyncMock(side_effect=serving)):
                        asyncio.run(target.child(path))
                    return 0

                with patch.object(target.guard, "resource_snapshot", return_value=dict(gpu="0,0,0\n1,0,0\n2,0,0\n3,0,0")), \
                        patch.object(target, "port_idle"), patch.object(target.guard, "run_owned_child", side_effect=run), \
                        patch.object(target.base, "require_selected_idle", side_effect=RuntimeError("busy") if failure == "resource" else None):
                    if failure:
                        with self.assertRaises((ValueError, RuntimeError)):
                            target.main(["--tag", output.name, "--run"])
                    else:
                        target.main(["--tag", output.name, "--run"])
                        target.main(["--tag", output.name, "--verify"])
                        before = (output / "status.json").read_bytes()
                        with self.assertRaisesRegex(ValueError, "already executed"):
                            target.execute(output)
                        self.assertEqual((output / "status.json").read_bytes(), before)
                count = {None: 3, "resource": 0, "reference_r1": 1, "witness_r1": 2}[failure]
                self.assertEqual([c[-1] for c in commands], ["reference_r1", "witness_r1", "candidate_r1"][:count])
                self.assertTrue(all(c[2] == str(target.HERE / target.NEW_SOURCES[0]) for c in commands))
                self.assertEqual(target.driver.read(output / "status.json")["status"], "failed" if failure else "complete")


if __name__ == "__main__":
    unittest.main(verbosity=2)
