"""CPU configuration/parent-planner contracts for the explicit Deferix path."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_explicit_planner_worker import ExplicitPlannerWorkerTests
from sglang.srt.mem_cache.full_factor.config import DeferixConfig
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner


class DeferixConfigTests(unittest.TestCase):
    def setUp(self):
        self.fixture = ExplicitPlannerWorkerTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        settings = self.fixture.settings
        self.config = DeferixConfig(settings.recovery_cost_path, settings.prefill_cost_path,
                                    self.fixture.chain_path)

    def test_explicit_parent_and_worker_ignore_conflicting_demand_environment(self):
        with patch.dict(os.environ, DEFERIX_DEMAND_MODE="invalid",
                        DEFERIX_DEMAND_PRIOR_STRENGTH="bad", FULL_FACTOR_STATE_PLANNER="ab"):
            planner = ConvReplayOnlinePlanner(
                policy="unified", enable_factors=False,
                ab_cost_path=self.fixture.cost_path, runtime_plan_reuse=True,
                demand_config=self.config.demand_config())
            self.assertEqual(planner._ab_planner.demand_posterior_config,
                             self.config.demand_config())
            settings = self.config.planner_settings()
            self.assertEqual(pickle.loads(pickle.dumps(settings)), settings)
            solver = self.fixture.new_solver(settings)
            self.assertEqual(solver.demand_posterior_config, self.config.demand_config())

    def test_path_resolution_and_schema_rejection(self):
        path = Path(self.fixture.cost_path).with_name("deferix.json")
        payload = asdict(self.config)
        payload["prefill_cost_path"] = Path(self.config.prefill_cost_path).name
        path.write_text(json.dumps(payload))
        self.assertEqual(DeferixConfig.load(path), self.config)
        for changes in (dict(profile="other"), dict(local_state_cap=0),
                        dict(state_prior_strength=float("nan")), dict(reclaim_context="events")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)
        path.write_text(json.dumps(dict(payload, unknown_option=True)))
        with self.assertRaises(TypeError):
            DeferixConfig.load(path)

    def test_server_contract_and_cli_field(self):
        args = SimpleNamespace(enable_convreplay_online_planner=True,
            convreplay_online_async_planner=True, convreplay_online_state_only=True,
            convreplay_online_planner_policy="unified", convreplay_online_global_allocator="dp",
            convreplay_state_capture="leftsnap", disable_overlap_schedule=True,
            convreplay_online_ab_cost_path=self.fixture.cost_path)
        self.config.validate_server(args)
        args.convreplay_online_async_planner = False
        with self.assertRaises(ValueError):
            self.config.validate_server(args)
        from sglang.srt.server_args import ServerArgs
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        parsed = parser.parse_args(["--model-path", "dummy", "--deferix-config-path", "config.json"])
        self.assertEqual(parsed.deferix_config_path, "config.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
