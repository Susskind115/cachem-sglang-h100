"""CPU validation of pairing, immutable controls and real historical receipts."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_whole_tail_stability as trial


class StabilityContractTests(unittest.TestCase):
    def test_only_policy_and_port_differ(self):
        old = trial.read(trial.HISTORY / "configuration.json")
        expected = ["whole", "tail8", "tail8", "whole"]
        self.assertEqual([l["policy"] for l in trial.lanes()], expected)
        self.assertEqual([l["round"] for l in trial.lanes()], [1,1,2,2])
        normalized = []
        for lane in trial.lanes():
            receipt = trial.template(old, {}, lane)
            argv = receipt["argv"]
            self.assertEqual(argv[argv.index("--random-seed")+1], "42")
            self.assertEqual(receipt["environment"]["CUDA_VISIBLE_DEVICES"], "4,5,6,7")
            self.assertEqual(receipt["environment"]["LIFECYCLE_INSTRUMENT"], "0")
            argv[argv.index("--port")+1] = "PORT"
            argv[argv.index("--reclaim-policy")+1] = "POLICY"
            normalized.append(receipt)
        self.assertTrue(all(r == normalized[0] for r in normalized))

    def test_freeze_rejects_drift_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "frozen"
            trial.prepare(base)
            config, jobs, offsets = trial.verify(base)
            self.assertEqual(len(jobs), len(offsets))
            original = trial.read
            for key, value in (("rate", 32), ("serial_order", []), ("engine_head", "invalid")):
                changed = deepcopy(config)
                changed[key] = value
                with patch.object(trial, "read", side_effect=lambda p: changed if p == base/"configuration.json" else original(p)):
                    with self.assertRaises(AssertionError):
                        trial.verify(base)
            with self.assertRaises(FileExistsError):
                trial.prepare(base)

    def test_real_whole_and_tail_receipts_validate(self):
        base = trial.RESULTS / "reclaim_strategy_confirmation_r1"
        config = trial.read(base / "configuration.json")
        jobs = trial.read(Path(config["input"]))["jobs"]
        offsets = trial.read(base / "arrival_contract.json")["offsets"]
        for policy in ("whole", "tail8"):
            lane = dict(arm=f"full_factor_{policy}_round1", policy=policy, round=1)
            result = trial.validate_lane(base, config, lane, jobs, offsets)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["run"]["metrics"]["requests"], 132)

    def test_wrong_policy_cannot_pass_on_completed_data(self):
        base = trial.RESULTS / "reclaim_strategy_confirmation_r1"
        config = trial.read(base / "configuration.json")
        jobs = trial.read(Path(config["input"]))["jobs"]
        offsets = trial.read(base / "arrival_contract.json")["offsets"]
        lane = dict(arm="full_factor_whole_round1", policy="tail8", round=1)
        with self.assertRaises((AssertionError, ValueError)):
            trial.validate_lane(base, config, lane, jobs, offsets)


if __name__ == "__main__":
    unittest.main()
