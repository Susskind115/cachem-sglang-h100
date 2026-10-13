"""CPU checks of frozen controls, pooled metrics and request identity."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_whole_common_serving as analysis
import run_whole_common_serving as runner


class ServingContractTests(unittest.TestCase):
    def test_completed_profile_lane_uses_existing_server_log_classification(self):
        base = runner.RESULTS / "whole_common_profile_r1"
        if not (base / "rate8/full_factor_common_0_baseline_r1/state_plain/requests.json").exists():
            self.skipTest("Recorded profiling sample not present")
        config = runner.read(base / "configuration.json")
        jobs = runner.read(Path(config["input"]))["jobs"]
        offsets = runner.read(base / "arrival_contract.json")["offsets"]
        result, rows = analysis.analyze_lane(base, config, config["lanes"][0], jobs, offsets)
        self.assertEqual(len(rows), 132)
        self.assertEqual(result["status"], "passed")
        self.assertGreater(result["profiles"]["0"]["stages"]["tail_trace"]["calls"], 0)

    def test_reversed_order_and_launch_only_changes_experiment_flags(self):
        lanes = runner.lanes("plain")
        self.assertEqual([l["mode"] for l in lanes], list(runner.MODES + runner.MODES[::-1]))
        self.assertEqual(len({l["port"] for l in lanes}), 6)
        old = runner.read(runner.HISTORY / "configuration.json")
        values = []
        for lane in lanes:
            receipt = runner.template(old, {}, lane, "plain")
            argv = receipt["argv"]
            argv[argv.index("--port")+1] = "PORT"
            argv[argv.index("--whole-common-mode")+1] = "MODE"
            self.assertNotIn("--whole-common-profile", argv)
            values.append(receipt)
        self.assertTrue(all(v == values[0] for v in values))

    def test_freeze_rejects_contract_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "frozen"
            runner.prepare(base, "profile")
            config, _, _ = runner.verify(base)
            original_read = runner.read
            for field, value in (("rate", 16), ("lanes", []), ("engine_head", "wrong")):
                changed = deepcopy(config)
                changed[field] = value
                with patch.object(runner, "read", side_effect=lambda p: changed if p == base/"configuration.json" else original_read(p)):
                    with self.assertRaises(AssertionError):
                        runner.verify(base)
            with self.assertRaises(FileExistsError):
                runner.prepare(base, "profile")

    def test_output_comparison_joins_request_identity(self):
        a = [dict(original_index=i, output_token_ids=[i]) for i in range(132)]
        b = deepcopy(a[::-1])
        self.assertEqual(analysis.mismatches(a, b)["count"], 0)
        b[0]["output_token_ids"] = [-1]
        self.assertEqual(analysis.mismatches(a, b)["indices"], [131])

    def test_pool_excludes_service_startup_gaps(self):
        pairs = [(dict(metrics=dict(completion_window_s=10, ttft_ms=dict(mean=x))),
                  [dict(ttft_ms=x, prompt_tokens=100, cached_tokens=80)]) for x in (1,1000)]
        p = analysis.pooled(pairs)
        self.assertEqual(p["ttft_ms"]["mean"], 500.5)
        self.assertEqual(p["slo_goodput_rps"], 1/20)
        self.assertEqual(p["active_token_total"], 40)


if __name__ == "__main__":
    unittest.main()
