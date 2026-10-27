"""CPU contract checks for the explicit linear-hull worker; run directly."""

from dataclasses import FrozenInstanceError, asdict, replace
import json
import multiprocessing
import os
from pathlib import Path
from queue import Queue
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))

from sglang.srt.mem_cache.convreplay_unified_value import (
    FamilyPlanInput, UnifiedFamilyStats, UnifiedPlannerConfig, UnifiedRuntimeFamily,
)
from sglang.srt.mem_cache.full_factor import linear_planner_job as legacy
from sglang.srt.mem_cache.full_factor import planner_worker as explicit
from sglang.srt.mem_cache.full_factor.chunk_prefill_cost import (
    EAGER_POINTS, GRAPH_BUCKETS, PREFIX_LENGTHS,
)
from sglang.srt.mem_cache.full_factor.factor_aware_value import RESTORE_BUCKETS
from sglang.srt.mem_cache.full_factor.linear_state_prior import LinearStatePriorConfig


def stable(result):
    return {key: value for key, value in result.items()
            if key not in ("solve_ms", "cpu_ms")}


class ExplicitPlannerWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory = Path(tmp.name)
        paths = {key: str(directory / (key + ".json"))
                 for key in ("ab", "recovery", "prefill", "chain")}
        payloads = {
            "ab": {"costs": {
                "monotonic_buckets": {str(k): 1 + k / 30 for k in
                                      (16, 32, 64, 128, 256, 512, 1024,
                                       2048, 4096, 8192, 16384)},
                "restore_increment": {"16": 0.5, "64": 1.0, "256": 2.0}}},
            "recovery": {
                "restore_ms": {str(k): 2 + k / 100 for k in RESTORE_BUCKETS},
                "physical_state_ms": 0.4,
                "provenance": {"run": "explicit-worker-cpu-fixture"}},
            "prefill": {
                "schema_version": 1, "chunk_tokens": 8192,
                "max_context_tokens": 16384,
                "graph_buckets": list(GRAPH_BUCKETS),
                "graph_token_points": list(GRAPH_BUCKETS),
                "eager_token_points": list(EAGER_POINTS),
                "prefix_lengths": list(PREFIX_LENGTHS),
                "execution": {"provenance": "explicit-worker-cpu-fixture"},
                "points": [dict(prefix_tokens=p, active_tokens=a,
                                bucket=a if mode == "graph" else 0, mode=mode,
                                cost_ms=1 + a / 100 + p / 1000)
                           for p in PREFIX_LENGTHS
                           for mode, tokens in (("graph", GRAPH_BUCKETS),
                                                ("eager", EAGER_POINTS))
                           for a in tokens]},
            "chain": {
                "schema_version": 1, "segment_tokens": 8192,
                "max_restore_tokens": 16384, "restore_buckets": list(RESTORE_BUCKETS),
                "physical_state_ms": 0.25,
                "chain_ms": {key: index + 1 for index, key in enumerate(
                    [str(b) for b in RESTORE_BUCKETS]
                    + [f"8192,{b}" for b in RESTORE_BUCKETS])},
                "provenance": {"source": "explicit-worker-cpu-fixture"}},
        }
        for key, payload in payloads.items():
            Path(paths[key]).write_text(json.dumps(payload))
        self.cost_path = paths["ab"]
        self.chain_path = paths["chain"]
        self.settings = explicit.PlannerSettings(paths["recovery"], paths["prefill"], None)
        self.config = UnifiedPlannerConfig(
            enable_factors=False, state_capture_cost_ms=0.7,
            max_local_budget_state_equivalents=2,
        )
        data = FamilyPlanInput(
            family=UnifiedFamilyStats("family-a", 1, {(64, 16): 4, (192, 32): 2}),
            current_prefix_limit=224, native_history=(0,),
            effective_sample_size=3.0, exploration_score=0.0,
            capture_row_available=True,
        )
        self.job = dict(
            epoch=3, revision=7, budget=2, observed={"family-a": 6},
            prefixes={"family-a": 224}, layouts={},
            inputs={"family-a": (data, UnifiedRuntimeFamily("family-a"))},
            factor_coverage={"family-a": 128}, coverage_witnesses={"family-a": (128,)},
        )

    def new_solver(self, settings=None):
        return explicit.create_solver(self.config, self.cost_path, settings or self.settings)

    def test_settings_defaults_and_frozen(self):
        self.assertEqual(asdict(self.settings), dict(
            recovery_cost_path=self.settings.recovery_cost_path,
            prefill_cost_path=self.settings.prefill_cost_path, chain_cost_path=None,
            state_prior_mode="tail", state_prior_strength=2.0,
            demand_mode="frequency", demand_strength=4.0, position_bins=16, length_bins=4,
        ))
        with self.assertRaises(FrozenInstanceError):
            self.settings.demand_strength = 9.0

    def test_actual_menus_and_results_match_legacy(self):
        for chain in (None, self.chain_path):
            for mode in ("tail", "none"):
                with self.subTest(chain=chain, mode=mode):
                    settings = replace(self.settings, chain_cost_path=chain,
                                       state_prior_mode=mode)
                    env = dict(DEFERIX_DEMAND_MODE="frequency",
                               DEFERIX_DEMAND_PRIOR_STRENGTH="4",
                               DEFERIX_DEMAND_POSITION_BINS="16",
                               DEFERIX_DEMAND_LENGTH_BINS="4", FACTOR_AWARE_MODE="factor")
                    with patch.dict(os.environ, env):
                        os.environ.pop("FACTOR_CHAIN_COST", None)
                        old = legacy.create_solver(
                            self.config, self.cost_path,
                            recovery_cost_path=settings.recovery_cost_path,
                            prefill_cost_path=settings.prefill_cost_path,
                            chain_cost_path=chain,
                            state_prior_config=LinearStatePriorConfig(mode=mode),
                        )
                        new = self.new_solver(settings)
                        self.assertIs(type(old), type(new))
                        for solver in (old, new):
                            solver.set_coverage(self.job["factor_coverage"])
                        kwargs = dict(budget=self.job["budget"], current_layouts={})
                        self.assertEqual(old.build_menus(self.job["inputs"], **kwargs),
                                         new.build_menus(self.job["inputs"], **kwargs))
                        self.assertEqual(stable(legacy.solve_job(old, self.job)),
                                         stable(explicit.solve_job(new, self.job)))

    def test_polluted_environment_cannot_override_settings(self):
        settings = replace(self.settings, state_prior_strength=3.0,
                           demand_strength=9.0, position_bins=8, length_bins=2)
        clean = stable(explicit.solve_job(self.new_solver(settings), self.job))
        env = {key: "invalid" for key in (
            "FACTOR_AWARE_RECOVERY_COST", "PREFILL_CHUNK_COST", "FACTOR_CHAIN_COST",
            "DEFERIX_DEMAND_MODE", "DEFERIX_DEMAND_PRIOR_STRENGTH",
            "DEFERIX_DEMAND_POSITION_BINS", "DEFERIX_DEMAND_LENGTH_BINS",
            "FULL_FACTOR_STATE_PLANNER", "FACTOR_AWARE_MODE")}
        with patch.dict(os.environ, env), patch(
            "sglang.srt.mem_cache.convreplay_demand_posterior.DemandPosteriorConfig.from_env",
            side_effect=AssertionError("environment access"),
        ):
            solver = self.new_solver(settings)
            self.assertEqual(asdict(solver.demand_posterior_config), dict(
                mode="frequency", strength=9.0, position_bins=8, length_bins=2))
            self.assertEqual(asdict(solver.state_prior_config), dict(
                mode="tail", strength=3.0, lattice_sigma=0.1, support_lattices=16))
            self.assertIsNone(solver.chain_restore)
            self.assertEqual(clean, stable(explicit.solve_job(solver, self.job)))

    def test_factor_enabled_config_rejected(self):
        with self.assertRaisesRegex(ValueError, "online_state_only"):
            explicit.create_solver(replace(self.config, enable_factors=True),
                                   self.cost_path, self.settings)

    def test_worker_persists_solver_and_stops(self):
        requests, results = Queue(), Queue()
        for job in (self.job, {**self.job, "revision": 8}, None):
            requests.put(job)
        with patch.object(explicit, "create_solver", wraps=explicit.create_solver) as create:
            with patch("torch.set_num_threads") as threads:
                explicit.worker(requests, results, self.config, self.cost_path,
                                settings=self.settings)
        create.assert_called_once_with(self.config, self.cost_path, self.settings)
        threads.assert_called_once_with(1)
        self.assertEqual([results.get_nowait()["revision"] for _ in range(2)], [7, 8])
        self.assertTrue(results.empty())

    def test_worker_reports_initialization_and_job_errors(self):
        for config, job, expected in (
            (replace(self.config, enable_factors=True), None, "online_state_only"),
            (self.config, {}, "factor_coverage"),
        ):
            with self.subTest(expected=expected):
                requests, results = Queue(), Queue()
                requests.put(job)
                explicit.worker(requests, results, config, self.cost_path,
                                settings=self.settings)
                result = results.get_nowait()
                self.assertEqual(set(result), {"error"})
                self.assertIn(expected, result["error"])

    def test_spawn_round_trip(self):
        context = multiprocessing.get_context("spawn")
        requests, results = context.Queue(), context.Queue()
        process = context.Process(target=explicit.worker, args=(
            requests, results, self.config, self.cost_path), kwargs={"settings": self.settings})
        process.start()
        try:
            for job in (self.job, {**self.job, "revision": 8}, None):
                requests.put(job)
            for revision in (7, 8):
                actual = results.get(timeout=30)
                expected = explicit.solve_job(self.new_solver(), {**self.job, "revision": revision})
                self.assertEqual(stable(actual), stable(expected))
            process.join(timeout=10)
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
            for queue in (requests, results):
                queue.close()
                queue.join_thread()
            process.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
