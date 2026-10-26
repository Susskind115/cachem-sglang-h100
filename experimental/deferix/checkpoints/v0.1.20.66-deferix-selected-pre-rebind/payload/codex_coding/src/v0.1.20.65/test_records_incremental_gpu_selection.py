"""CPU GPU-selection contracts using frozen fixtures and fake subprocess output."""

import asyncio
from contextlib import redirect_stderr
from copy import deepcopy
import io
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

import run_records_incremental_e2e as target
import test_records_incremental_bootstrap as fixtures


SELECTED = (0, 1, 2, 3)
HISTORICAL = (4, 5, 6, 7)


def gpu_rows(busy=None):
    return [(gpu, 4096 if gpu == busy else 512, 80 if gpu == busy else 0)
            for gpu in range(8)]


def resource_snapshot(rows):
    return {"gpu": "\n".join(f"{gpu}, {memory}, {util}" for gpu, memory, util in rows)}


def serving_output(rows):
    return "\n".join(f"{gpu}, {memory}, 81920, {util}" for gpu, memory, util in rows)


class GPUSelectionTests(unittest.TestCase):
    setUp = fixtures.RecordsRunnerTests.setUp
    fixture = fixtures.RecordsRunnerTests.fixture
    receipts = fixtures.RecordsRunnerTests.receipts

    def test_selected_frozen_trials_use_real_historical_business_checker(self):
        with self.fixture() as (_, _, output):
            checker = target.boundary.check_config
            with patch.object(target.boundary, "check_config", wraps=checker) as checked:
                target.prepare(output, gpus=SELECTED)
                matrix = target.verify_matrix(output)
            self.assertTrue(checked.called)
            self.assertEqual(matrix["gpus"], list(SELECTED))
            controls = []
            for run in matrix["trials"]:
                path = Path(run["path"])
                config = target.verify_trial(path)
                before = deepcopy(config)
                parent = target.driver.read(path / "shared_configuration.json")
                projected = target.normalized(config)
                self.assertEqual(config["gpus"], list(SELECTED))
                self.assertEqual(config["launch_templates"]["full_factor"]["environment"][
                    "CUDA_VISIBLE_DEVICES"], "0,1,2,3")
                self.assertEqual(parent["gpus"], list(HISTORICAL))
                self.assertEqual(projected["gpus"], list(HISTORICAL))
                self.assertEqual(projected["launch_templates"]["full_factor"]["environment"][
                    "CUDA_VISIBLE_DEVICES"], "4,5,6,7")
                checker(projected, parent)
                business = target.boundary.normalized(projected)
                self.assertEqual({k: business[k] for k in parent if k != "source_hashes"},
                                 {k: v for k, v in parent.items() if k != "source_hashes"})
                self.assertEqual(config, before)
                controls.append(target.control_contract(config))
                self.assertEqual(controls[-1]["gpus"], list(SELECTED))
            self.assertEqual(controls[0], controls[1])

    def test_actual_gpu_and_cuda_environment_cannot_be_normalized_away(self):
        with self.fixture() as (_, _, output):
            path = output / "candidate"
            original = target.prepare_trial(path, "candidate", gpus=SELECTED)
            parent = target.driver.read(path / "shared_configuration.json")
            for gpus in ([0, 1, 2, 4], [0, 0, 2, 3], [3, 2, 1, 0],
                         [0, 1, 2], ["0", "1", "2", "3"], [False, 1, 2, 3]):
                with self.subTest(gpus=gpus):
                    changed = deepcopy(original)
                    changed["gpus"] = gpus
                    with self.assertRaisesRegex(ValueError, "Unsupported GPU selection"):
                        target.check_config(changed, parent)
            for environment in ("4,5,6,7", "3,2,1,0", "0,1,2", ""):
                with self.subTest(environment=environment):
                    changed = deepcopy(original)
                    changed["launch_templates"]["full_factor"]["environment"][
                        "CUDA_VISIBLE_DEVICES"] = environment
                    with self.assertRaisesRegex(ValueError, "GPU mapping"):
                        target.check_config(changed, parent)

    def test_matrix_binds_each_trial_even_with_refreshed_hash_receipts(self):
        for arm in target.ARMS:
            with self.subTest(arm=arm), self.fixture() as (_, _, output):
                target.prepare(output, gpus=SELECTED)
                path = output / f"{arm}_r1"
                config = target.driver.read(path / "configuration.json")
                config["gpus"] = list(HISTORICAL)
                config["launch_templates"]["full_factor"]["environment"][
                    "CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
                target.driver.save(path / "configuration.json", config)
                receipt = target.driver.read(path / "records_contract.json")
                receipt["configuration"] = target.guard.sha(path / "configuration.json")
                target.driver.save(path / "records_contract.json", receipt)
                matrix_receipt = target.driver.read(output / "matrix_contract.json")
                matrix_receipt["trials"][str(path)] = target.guard.sha(path / "records_contract.json")
                target.driver.save(output / "matrix_contract.json", matrix_receipt)
                target.verify_trial(path)
                with self.assertRaisesRegex(ValueError, "GPU selection differs from matrix"):
                    target.verify_matrix(output)

    def test_selected_idle_ignores_busy_gpu4_but_rejects_busy_gpu0(self):
        with patch.object(target.guard, "require_idle") as inherited:
            target.require_selected_idle(resource_snapshot(gpu_rows(busy=4)), SELECTED)
            inherited.assert_not_called()
            for memory, utilization in ((513, 0), (512, 1), (4096, 80)):
                with self.subTest(memory=memory, utilization=utilization):
                    rows = gpu_rows(busy=4)
                    rows[0] = (0, memory, utilization)
                    with self.assertRaisesRegex(RuntimeError, "not idle"):
                        target.require_selected_idle(resource_snapshot(rows), SELECTED)

    def test_selected_guards_reject_missing_and_duplicate_rows(self):
        rows = gpu_rows(busy=4)
        cases = (rows[1:], rows + [rows[0]], [rows[0], rows[0], *rows[2:]])
        for malformed in cases:
            with self.subTest(rows=malformed):
                with self.assertRaisesRegex(RuntimeError, "not idle"):
                    target.require_selected_idle(resource_snapshot(malformed), SELECTED)
                with patch.object(target.subprocess, "check_output", return_value=serving_output(malformed)), \
                        target.serving_gpu_scope(SELECTED):
                    with self.assertRaisesRegex(RuntimeError, "not idle"):
                        target.driver.trial.serving.check_free()

    def test_serving_scope_selects_actual_ids_and_restores_after_all_exits(self):
        serving = target.driver.trial.serving
        original = (serving.gpu_snapshot, serving.check_free)
        for fail in (False, True):
            with self.subTest(fail=fail):
                try:
                    with patch.object(target.subprocess, "check_output", return_value=serving_output(
                            gpu_rows(busy=4))) as query, target.serving_gpu_scope(SELECTED):
                        self.assertIsNot(serving.gpu_snapshot, original[0])
                        self.assertIsNot(serving.check_free, original[1])
                        rows = serving.gpu_snapshot()
                        self.assertEqual([row["index"] for row in rows], list(SELECTED))
                        self.assertTrue(all(row["memory_total_mib"] == 81920 for row in rows))
                        self.assertEqual(serving.check_free(), rows)
                        self.assertEqual(query.call_args.args[0], ["nvidia-smi",
                            "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"])
                        self.assertEqual(query.call_args.kwargs, {"text": True})
                        if fail:
                            raise LookupError("synthetic child failure")
                except LookupError:
                    if not fail:
                        raise
                self.assertIs(serving.gpu_snapshot, original[0])
                self.assertIs(serving.check_free, original[1])
        for memory, utilization in ((513, 0), (512, 1)):
            rows = gpu_rows(busy=4)
            rows[0] = (0, memory, utilization)
            with self.subTest(memory=memory, utilization=utilization), \
                    patch.object(target.subprocess, "check_output", return_value=serving_output(rows)):
                with self.assertRaisesRegex(RuntimeError, "not idle"), target.serving_gpu_scope(SELECTED):
                    serving.check_free()
                self.assertIs(serving.gpu_snapshot, original[0])
                self.assertIs(serving.check_free, original[1])

    def test_default_prepare_and_historical_guards_are_unchanged(self):
        with self.fixture() as (_, _, output):
            target.prepare(output)
            self.assertEqual(target.verify_matrix(output)["gpus"], list(HISTORICAL))
            for run in target.trials(output):
                config = target.verify_trial(Path(run["path"]))
                self.assertEqual(config["gpus"], list(HISTORICAL))
                self.assertEqual(config["launch_templates"]["full_factor"]["environment"][
                    "CUDA_VISIBLE_DEVICES"], "4,5,6,7")
        snapshot = resource_snapshot(gpu_rows(busy=0))
        with patch.object(target.guard, "require_idle", return_value="delegated") as inherited:
            self.assertEqual(target.require_selected_idle(snapshot, HISTORICAL), "delegated")
            inherited.assert_called_once_with(snapshot)
        serving = target.driver.trial.serving
        original = (serving.gpu_snapshot, serving.check_free)
        with patch.object(target.subprocess, "check_output") as query, target.serving_gpu_scope(HISTORICAL):
            self.assertIs(serving.gpu_snapshot, original[0])
            self.assertIs(serving.check_free, original[1])
            query.assert_not_called()

    def test_actual_launch_receipt_cuda_drift_is_rejected_for_both_arms(self):
        with self.fixture() as (_, _, output):
            for arm in target.ARMS:
                with self.subTest(arm=arm):
                    path = output / arm
                    config = target.prepare_trial(path, arm, gpus=SELECTED)
                    _, lane = self.receipts(path, config)
                    self.assertEqual(len(target.verify_outputs(path, config)[0]), 4)
                    file = lane / "server/launch.json"
                    original = target.driver.read(file)
                    for devices in ("4,5,6,7", "3,2,1,0", "0,1,2", ""):
                        with self.subTest(devices=devices):
                            receipt = deepcopy(original)
                            receipt["environment"]["CUDA_VISIBLE_DEVICES"] = devices
                            target.driver.save(file, receipt)
                            with self.assertRaises(ValueError):
                                target.verify_outputs(path, config)
                    target.driver.save(file, original)
                    target.verify_outputs(path, config)

    def test_cli_uses_frozen_selection_and_rejects_explicit_override(self):
        with self.fixture() as (_, _, output):
            target.main(["--tag", output.name, "--prepare", "--gpus", "0,1,2,3"])
            target.main(["--tag", output.name, "--verify"])
            target.main(["--tag", output.name, "--verify", "--gpus", "0,1,2,3"])
            for mode in ("--run", "--verify"):
                with self.subTest(mode=mode), patch.object(target, "execute") as execute, \
                        patch.object(target, "verify") as verify:
                    with self.assertRaisesRegex(ValueError, "GPU override differs from frozen matrix"):
                        target.main(["--tag", output.name, mode, "--gpus", "4,5,6,7"])
                    execute.assert_not_called()
                    verify.assert_not_called()
            self.assertFalse((output / "execution_claim.json").exists())
            for value in ("0,1,2,4", "0,0,2,3", "3,2,1,0"):
                with self.subTest(value=value), redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as error:
                    target.main(["--tag", output.name, "--prepare", "--gpus", value])
                self.assertEqual(error.exception.code, 2)

    def test_selected_serial_run_scopes_only_child_and_verifies_frozen_receipts(self):
        with self.fixture() as (_, _, output):
            target.prepare(output, gpus=SELECTED)
            serving = target.driver.trial.serving
            original = (serving.gpu_snapshot, serving.check_free)
            commands = []

            def owned(command, stream):
                self.assertIs(serving.gpu_snapshot, original[0])
                self.assertIs(serving.check_free, original[1])
                commands.append(command)
                path = output / command[-1]

                async def fake_serving(actual, method, repeat):
                    self.assertEqual((actual, method, repeat), (path, "full_factor", 1))
                    with patch.object(target.subprocess, "check_output", return_value=serving_output(
                            gpu_rows(busy=4))):
                        self.assertEqual([row["index"] for row in serving.check_free()], list(SELECTED))
                    self.receipts(path, target.verify_trial(path))

                with patch.object(target.shared.lazy, "child", new=AsyncMock(side_effect=fake_serving)):
                    asyncio.run(target.child(path))
                self.assertIs(serving.gpu_snapshot, original[0])
                self.assertIs(serving.check_free, original[1])
                return 0

            with patch.object(target.guard, "resource_snapshot", return_value=resource_snapshot(
                    gpu_rows(busy=4))), patch.object(target, "port_idle"), \
                    patch.object(target.guard, "run_owned_child", side_effect=owned), \
                    patch.object(target.guard, "require_idle", side_effect=AssertionError("Historical guard used")):
                target.main(["--tag", output.name, "--run"])
            self.assertEqual([command[-1] for command in commands], ["reference_r1", "candidate_r1"])
            self.assertEqual(target.driver.read(output / "status.json")["status"], "complete")
            self.assertEqual(target.verify(output)["gpus"], list(SELECTED))

    def test_busy_selected_gpu_stops_before_owned_child(self):
        with self.fixture() as (_, _, output):
            target.prepare(output, gpus=SELECTED)
            with patch.object(target.guard, "resource_snapshot", return_value=resource_snapshot(
                    gpu_rows(busy=0))), patch.object(target.guard, "run_owned_child") as owned:
                with self.assertRaisesRegex(RuntimeError, "not idle"):
                    target.execute(output)
                owned.assert_not_called()
            self.assertEqual(target.driver.read(output / "status.json")["status"], "failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
