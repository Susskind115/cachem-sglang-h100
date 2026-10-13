"""CPU controls for six distinct, counterbalanced same-source lanes."""

from copy import deepcopy
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import analyze_reclaim_strategy_confirmation as a
import launch_reclaim_strategy_confirmation as launcher
import run_reclaim_strategy_confirmation as runner
from test_tail_headroom_serving import fake_cache


class ConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.jobs, cls.offsets = a.baseline_contract()

    def test_history_and_default_are_current(self):
        a.runtime_interface()
        history = a.analyze_history(self.old, self.jobs, self.offsets)
        self.assertEqual([round(run["metrics"]["ttft_ms"]["mean"], 3) for run, _ in history],
                         [197.607, 176.358, 126.061])
        a.historical_evidence(self.old, history)
        self.assertFalse(any(n == "torch" or n.startswith("sglang") for n in sys.modules))

    def test_six_unique_lanes_reverse_order_same_launch(self):
        self.assertEqual(len(set(a.ARMS)), 6)
        self.assertEqual(len(set(a.PORTS.values())), 6)
        self.assertTrue(all(p < 32768 for p in a.PORTS.values()))
        self.assertEqual([p for r, p in a.LANES if r == 1], ["whole", "tail0", "tail8"])
        self.assertEqual([p for r, p in a.LANES if r == 2], ["tail8", "tail0", "whole"])
        normalized = []
        for arm in a.ARMS:
            template = a.expected_template(self.old, self.old["source_hashes"], arm)
            policy, remaining = launcher.parse_experiment(template["argv"][2:])
            self.assertEqual(policy, a.ROUND_POLICY[arm][1])
            self.assertNotIn("--reclaim-policy", remaining)
            template["argv"][template["argv"].index("--port")+1] = "PORT"
            template["argv"][template["argv"].index("--reclaim-policy")+1] = "POLICY"
            normalized.append(template)
        self.assertTrue(all(t == normalized[0] for t in normalized))

    def test_constructor_overrides_and_spawn(self):
        for policy, (tail, headroom) in launcher.POLICIES.items():
            Cache = fake_cache()
            launcher.install(Cache, policy)
            first = Cache.reclaim_record
            launcher.install(Cache, policy)
            self.assertIs(Cache.reclaim_record, first)
            self.assertEqual(Cache(tail_reclaim=not tail, tail_reclaim_headroom_pages=99).kwargs,
                             dict(reclaim_selection="sequential", tail_reclaim=tail, tail_reclaim_headroom_pages=headroom))
            existing = ModuleType("launch_cold_tail_factor")
            existing.cache_class, existing.base = fake_cache(), object()
            argv = [str(a.LAUNCHER), "--reclaim-policy", policy, "--port", "31100"]
            with patch.dict(sys.modules, launch_cold_tail_factor=existing), patch.object(sys, "argv", argv):
                loaded = runpy.run_path(str(a.LAUNCHER), run_name="__mp_main__")
                self.assertEqual(loaded["serving_argv"], ["--port", "31100"])
                self.assertEqual(sys.argv, argv)
                self.assertEqual(existing.cache_class().kwargs["tail_reclaim"], tail)

    def test_percentiles_and_goodput_use_raw_samples_and_windows(self):
        pairs = []
        for xs, window in (([10.0]*131+[1000.0], 20), ([100.0]*130+[900.0]*2, 40)):
            rows = [dict(ttft_ms=x) for x in xs]
            pairs.append((dict(metrics=dict(completion_window_s=window,
                active_token_total=100, ttft_ms=dict(mean=sum(xs)/132))), rows))
        p = a.pooled(pairs)
        self.assertEqual(p["requests"], 264)
        # The contract's index 260 is still 100; averaging round P99s gives 455.
        self.assertEqual(p["ttft_ms"]["p99"], 100.0)
        self.assertEqual(p["slo_goodput_rps"], 261/60)
        self.assertEqual(p["active_token_total"], 200)

    def test_freeze_rejects_runtime_and_order_drift(self):
        with tempfile.TemporaryDirectory(prefix="reclaim_confirmation_") as tmp:
            base = Path(tmp) / "run"
            args = SimpleNamespace(tag=base.name, run_prepared=False)
            with patch.object(a, "BASE", base):
                _, config, jobs, offsets = runner.prepare(args, write=True)
                a.contract(base, self.old, jobs, offsets, live=True)
                original = a.read
                for field, value in (("rate", 16), ("serial_order", list(reversed(a.ARMS))),
                                     ("decision_contract", {})):
                    altered = deepcopy(config)
                    altered[field] = value
                    with patch.object(a, "read", side_effect=lambda p: altered if p == base/"configuration.json" else original(p)):
                        with self.assertRaises(ValueError):
                            a.contract(base, self.old, jobs, offsets)
                with self.assertRaises(ValueError):
                    runner.prepare(args, write=True)
        sources = dict(self.old["source_hashes"])
        sources[str(a.HERE/"tree_factor_cache.py")] = "0"*64
        with self.assertRaises(ValueError):
            a.source_changes(self.old, sources)


if __name__ == "__main__":
    unittest.main()
