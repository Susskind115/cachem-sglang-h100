"""CPU-only source guards and preparation checks; no service or result writes."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import analyze_sequential_reclaim_serving as analysis
import run_sequential_reclaim_serving as runner


class CpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.jobs, cls.offsets = analysis.baseline_contract()
        cls.base = analysis.BASE.parent / "_sequential_cpu_fixture"
        cls.config = runner.build_config(cls.base, cls.old, cls.jobs, cls.offsets)

    def test_actual_history_and_runtime_interface(self):
        analysis.runtime_interface()
        pairs = analysis.analyze_history(self.old, self.jobs, self.offsets)
        self.assertEqual(len(pairs), 2)
        self.assertTrue(all(rows is not None and len(rows) == 132 for _, rows in pairs))
        self.assertEqual(analysis.historical_evidence(self.old, pairs), self.config["historical_evidence_sha256"])
        self.assertFalse(any(n == "torch" or n.startswith("sglang") for n in sys.modules))

    def test_only_selection_and_port_differ(self):
        left, right = [deepcopy(self.config["launch_templates"][a]) for a in analysis.ARMS]
        self.assertEqual(left["environment"]["DEFERIX_FACTOR_RECLAIM_SELECTION"], "satisfying")
        self.assertEqual(right["environment"]["DEFERIX_FACTOR_RECLAIM_SELECTION"], "sequential")
        for receipt in (left, right):
            self.assertEqual(receipt["environment"]["DEFERIX_COLD_TAIL_MODE"], "on")
            self.assertEqual(receipt["environment"]["DEFERIX_COLD_TAIL_STRENGTH"], "1")
            self.assertEqual(receipt["environment"]["DEFERIX_DEMAND_MODE"], "frequency")
            receipt["argv"][receipt["argv"].index("--port") + 1] = "PORT"
            receipt["environment"].pop("DEFERIX_FACTOR_RECLAIM_SELECTION")
        self.assertEqual(left, right)
        self.assertIn(str(analysis.HERE / "test_sequential_tree_reclaim.py"), self.config["source_hashes"])

    def verify_config(self, config):
        original = analysis.read
        original_bytes = Path.read_bytes
        arrival = (analysis.HISTORICAL / "arrival_contract.json").read_bytes()
        with patch.object(analysis, "read", side_effect=lambda p: config if p == self.base / "configuration.json" else original(p)), \
             patch.object(Path, "read_bytes", new=lambda p: arrival if p == self.base / "arrival_contract.json" else original_bytes(p)), \
             patch.object(analysis, "source_integrity", return_value={}), \
             patch.object(analysis.tree, "engine_record", return_value={k: config[k] for k in analysis.tree.engine_record_keys()}):
            return analysis.contract(self.base, self.old, self.jobs, self.offsets, live=True)

    def test_contract_rejects_control_drift(self):
        self.verify_config(self.config)
        mutations = (
            lambda c: c.update(rate=16),
            lambda c: c["serial_order"].reverse(),
            lambda c: c["methods"][analysis.ARMS[1]].update(state_budget=32),
            lambda c: c["launch_templates"][analysis.ARMS[1]]["environment"].update(DEFERIX_COLD_TAIL_STRENGTH="2"),
            lambda c: c["source_exceptions"].append("scheduler.py"),
            lambda c: c["source_hashes"].update({str(analysis.LAUNCHER): "0" * 64}),
            lambda c: c["source_hashes"].pop(analysis.REQUIRED[-1]),
            lambda c: c["historical_evidence_sha256"].pop(next(iter(c["historical_evidence_sha256"]))),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                changed = deepcopy(self.config)
                mutation(changed)
                with self.assertRaises(ValueError):
                    self.verify_config(changed)

    def test_snapshots_and_helpers_stay_frozen(self):
        manifest = analysis.snapshot_manifest(self.config["source_hashes"])
        digests = {self.base / row["snapshot"]: row["sha256"] for row in manifest.values()}
        digests.update({Path(p): h for p, h in self.config["source_hashes"].items()})
        with patch.object(analysis, "read", return_value=manifest), \
             patch.object(analysis, "sha", side_effect=lambda p: digests[Path(p)]):
            analysis.source_integrity(self.base, self.config, live=True)
            runtime = Path(analysis.EXCEPTIONS[0])
            digests[runtime] = "0" * 64
            analysis.source_integrity(self.base, self.config, live=False)
            with self.assertRaisesRegex(ValueError, "after preparation"):
                analysis.source_integrity(self.base, self.config, live=True)
            digests[runtime] = self.config["source_hashes"][str(runtime)]
            helper = Path(analysis.REQUIRED[0])
            digests[helper] = "0" * 64
            with self.assertRaisesRegex(ValueError, "after preparation"):
                analysis.source_integrity(self.base, self.config, live=False)
            digests[helper] = self.config["source_hashes"][str(helper)]
            digests[self.base / manifest[str(runtime)]["snapshot"]] = "0" * 64
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                analysis.source_integrity(self.base, self.config)

    def test_no_overwrite_and_dry_prepare(self):
        args = SimpleNamespace(tag=self.base.name, run_prepared=False)
        with patch.object(Path, "mkdir", side_effect=AssertionError("CPU check wrote results")):
            base, config, jobs, offsets = runner.prepare(args, write=False)
        self.assertEqual(base, self.base)
        self.assertEqual(config, self.config)
        self.assertEqual(len(jobs), len(offsets))
        with self.assertRaisesRegex(ValueError, "Existing result directory"):
            runner.prepare(SimpleNamespace(tag=analysis.HISTORICAL.name, run_prepared=False), write=False)
        with patch.object(Path, "exists", return_value=True):
            with self.assertRaisesRegex(ValueError, "already attempted"):
                runner.fresh_run(analysis.BASE)

    def test_actual_mode_and_sequential_branch(self):
        path = analysis.HISTORICAL / "rate8/full_factor_cold_on_r1/state_plain/memory_rank0_stop.json"
        factor = analysis.read(path)["full_factor"]
        for mode in ("satisfying", "sequential"):
            current = deepcopy(factor)
            current["reclaim_selection"] = mode
            if mode == "sequential":
                current["candidate_table"]["satisfying_selections"] = 0
            analysis.selection_audit(current, mode, stopped=True)
            current["reclaim_selection"] = "wrong"
            with self.assertRaisesRegex(ValueError, "reclaim_selection"):
                analysis.selection_audit(current, mode)
        current["reclaim_selection"] = "sequential"
        current["candidate_table"]["satisfying_selections"] = 1
        with self.assertRaisesRegex(ValueError, "satisfying branch"):
            analysis.selection_audit(current, "sequential")

    def test_bounded_shortage_chain(self):
        def evidence(rows, dropped=0):
            return analysis.reclaim_evidence(dict(cold_tail_reclaims=dict(rows=rows, dropped=dropped), tree_intervals={}))
        rows = [dict(required_pages=249, freed_pages=200), dict(required_pages=49, freed_pages=60)]
        result = evidence(rows)
        self.assertEqual(result["first_249_episode"]["total_freed_pages"], 260)
        self.assertEqual(result["first_249_episode"]["excess_pages"], 11)
        self.assertIsNone(result["total_excess_pages"])
        result = evidence([rows[0]], dropped=1)
        self.assertEqual(result["first_249_episode"]["status"], "uncertain")
        self.assertIsNone(result["total_selected_freed_pages"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
