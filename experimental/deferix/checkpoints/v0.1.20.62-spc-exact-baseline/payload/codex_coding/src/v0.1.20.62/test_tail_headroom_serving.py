"""CPU guards for the fixed serving pair; no serving/GPU imports or launches."""

from copy import deepcopy
import hashlib
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import analyze_tail_headroom_serving as analysis
import launch_tail_headroom_serving as launcher
import run_tail_headroom_serving as runner
import test_tail_reclaim_serving as tail_fixtures


def fake_cache():
    class Cache:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.pool = SimpleNamespace(available_pages=0)
            self._selected_action = SimpleNamespace(keep_tokens=16, expected_pages=9, loss_ms=1.0)
        def clear(self): pass
        def reclaim_record(self, record, required_pages): self.pool.available_pages += 9
        def report(self): return {}
    return Cache


class CpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.jobs, cls.offsets = analysis.baseline_contract()

    def test_history_raw_and_snapshots_without_gpu_imports(self):
        pairs = analysis.analyze_history(self.old, self.jobs, self.offsets)
        for (run, rows), expected in zip(pairs, (197.6068, 207.1101, 126.0608)):
            self.assertEqual(len(rows), 132)
            self.assertAlmostEqual(run["metrics"]["ttft_ms"]["mean"], expected, places=4)
        analysis.historical_evidence(self.old, pairs)
        self.assertFalse(any(n == "torch" or n.startswith("sglang") for n in sys.modules))
        entry = next(iter(analysis.snapshot_manifest(self.old["source_hashes"]).values()))
        path = analysis.HISTORICAL / entry["snapshot"]
        real_sha = analysis.tail.sha
        with patch.object(analysis.tail, "sha", side_effect=lambda p: "0" * 64 if p == path else real_sha(p)):
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                analysis.frozen_sources(analysis.HISTORICAL, self.old)

    def test_pair_changes_only_headroom_and_port(self):
        left, right = [analysis.expected_template(self.old, self.old["source_hashes"], a) for a in analysis.ARMS]
        for receipt, headroom in zip((left, right), (0, 8)):
            value, remaining = launcher.parse_experiment(receipt["argv"][2:])
            self.assertEqual(value, headroom)
            self.assertNotIn("--factor-tail-headroom", remaining)
            self.assertNotIn("--factor-tail-reclaim", remaining)
            self.assertEqual(receipt["environment"], self.old["launch_templates"][analysis.tail.ARMS[1]]["environment"])
            self.assertEqual(receipt["environment"]["CUDA_VISIBLE_DEVICES"], "4,5,6,7")
            self.assertEqual(receipt["environment"]["DEFERIX_COLD_TAIL_MODE"], "on")
            self.assertEqual(receipt["environment"]["DEFERIX_COLD_TAIL_STRENGTH"], "1")
            argv = receipt["argv"]
            argv[argv.index("--factor-tail-headroom") + 1] = "HEADROOM"
            argv[argv.index("--port") + 1] = "PORT"
        self.assertEqual(left, right)
        methods = [dict(analysis.methods(self.old)[a]) for a in analysis.ARMS]
        for method in methods:
            self.assertIs(method["tail_reclaim_enabled"], True)
            method.pop("tail_reclaim_headroom_pages")
        self.assertEqual(*methods)
        with self.assertRaises(SystemExit):
            launcher.parse_experiment(["--factor-tail-headroom", "9"])

    def test_constructor_injection_and_single_trace_wrapper(self):
        for headroom in (0, 8):
            Cache = fake_cache()
            launcher.install(Cache, headroom)
            reclaim = Cache.reclaim_record
            launcher.install(Cache, headroom)
            self.assertIs(Cache.reclaim_record, reclaim)
            cache = Cache(tail_reclaim=False, reclaim_selection="satisfying", tail_reclaim_headroom_pages=99)
            self.assertEqual(cache.kwargs, dict(tail_reclaim=True, reclaim_selection="sequential", tail_reclaim_headroom_pages=headroom))
            record = SimpleNamespace(group="g", node_id=2, span_start=0, span_stop=160,
                ref=SimpleNamespace(stop=SimpleNamespace(prefix_hash="hash")),
                node=SimpleNamespace(parent=SimpleNamespace(id=1)))
            for _ in range(257):
                cache.reclaim_record(record, 1)
            trace = cache.report()["tail_reclaim_trace"]
            self.assertEqual((len(trace["rows"]), trace["dropped"]), (256, 1))
            self.assertEqual(cache.pool.available_pages, 257 * 9)
            cache.clear()
            self.assertEqual(cache.report()["tail_reclaim_trace"], dict(rows=[], dropped=0))
            with self.assertRaisesRegex(ValueError, "installed lane"):
                launcher.install(Cache, 8 - headroom)

    def test_spawn_entry_preserves_cli_and_injects_each_lane(self):
        for headroom in (0, 8):
            existing = ModuleType("launch_cold_tail_factor")
            existing.cache_class, existing.base = fake_cache(), object()
            argv = [str(analysis.LAUNCHER), "--factor-tail-headroom", str(headroom), "--port", "33080"]
            with patch.dict(sys.modules, launch_cold_tail_factor=existing), patch.object(sys, "argv", argv):
                result = runpy.run_path(str(analysis.LAUNCHER), run_name="__mp_main__")
                self.assertEqual(sys.argv, argv)
                self.assertEqual(result["serving_argv"], ["--port", "33080"])
                self.assertEqual(existing.cache_class().kwargs["tail_reclaim_headroom_pages"], headroom)

    def test_source_engine_and_historical_test_guards(self):
        sources = dict(self.old["source_hashes"])
        sources[analysis.EXCEPTIONS[0]] = "0" * 64
        for p in analysis.HISTORICAL_TESTS:
            sources[p] = "1" * 64
        self.assertEqual(set(analysis.source_changes(self.old, sources)), set(analysis.EXCEPTIONS))
        sources[str(analysis.HERE / "factor_reclaim_candidates.py")] = "0" * 64
        with self.assertRaisesRegex(ValueError, "approved scope"):
            analysis.source_changes(self.old, sources)
        engine = {k: self.old[k] for k in analysis.tree.engine_record_keys()}
        analysis.engine_guard(self.old, engine)
        engine["engine_tracked_diff"] += "\n+ unauthorized\n"
        engine["engine_tracked_diff_sha256"] = hashlib.sha256(engine["engine_tracked_diff"].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "exactly match"):
            analysis.engine_guard(self.old, engine)

    def test_readonly_check_freeze_no_overwrite_and_contract_drift(self):
        with tempfile.TemporaryDirectory(prefix="tail_headroom_cpu_") as folder:
            base = Path(folder) / "pair"
            args = SimpleNamespace(tag=base.name, run_prepared=False)
            with patch.object(analysis, "BASE", base):
                with patch.object(Path, "mkdir", side_effect=AssertionError("check wrote")):
                    checked = runner.prepare(args, write=False)
                self.assertIn(str(analysis.HERE / "test_headroom_allocation_sequence.py"), checked[1]["source_hashes"])
                prepared = runner.prepare(args, write=True)
                self.assertEqual(prepared[1], checked[1])
                self.assertEqual(analysis.summarize(base, live=True)["status"], "structure_passed_pair_unmeasured")
                with self.assertRaisesRegex(ValueError, "Existing result directory"):
                    runner.prepare(args, write=True)
                config = prepared[1]
                for field, value in (("rate", 9), ("serial_order", list(reversed(analysis.ARMS))),
                                     ("required_sources", []), ("engine_exceptions", ["anything"])):
                    changed = deepcopy(config)
                    changed[field] = value
                    real_read = analysis.tail.read
                    with patch.object(analysis.tail, "read", side_effect=lambda p: changed if p == base / "configuration.json" else real_read(p)):
                        with self.assertRaises(ValueError):
                            analysis.contract(base, self.old, self.jobs, self.offsets)
                snapshot = next(iter(analysis.snapshot_manifest(config["source_hashes"]).values()))
                real_sha = analysis.tail.sha
                with patch.object(analysis.tail, "sha", side_effect=lambda p: "0" * 64 if p == base / snapshot["snapshot"] else real_sha(p)):
                    with self.assertRaisesRegex(ValueError, "snapshot changed"):
                        analysis.source_integrity(base, config, live=False)
        with patch.object(Path, "exists", return_value=True):
            with self.assertRaisesRegex(ValueError, "already attempted"):
                runner.fresh_run(base)

    def test_receipt_soft_target_and_raw_inferred_chains(self):
        for headroom, whole, actual in ((0, 814, 249), (8, 814, 257), (8, 253, 253)):
            factor = tail_fixtures.CpuTests(methodName="runTest").factor(True, trim=True)
            factor["tail_reclaim_headroom_pages"] = headroom
            row = factor["tail_reclaim_trace"]["rows"][0]
            for trace_row in (row, factor["cold_tail_reclaims"]["rows"][0], factor["demand_reclaims"][0]):
                trace_row.update(freed_pages=actual, expected_pages=actual)
            receipt = factor["tail_reclaim_last_trim"]
            receipt.update(expected_pages=actual, freed_pages=actual, whole_expected_pages=whole,
                original_required_pages=249, target_pages=min(249+headroom, whole), actual_pages=actual,
                requested_spare_pages=headroom, actual_spare_pages=actual-249)
            row["trim_receipt"] = deepcopy(receipt)
            analysis.headroom_audit(factor, stopped=True)
            evidence = analysis.reclaim_evidence(factor)
            self.assertEqual(evidence["raw_trace_rows"], factor["tail_reclaim_trace"]["rows"])
            self.assertEqual(evidence["pressure_episodes_inferred"][0]["status"], "inferred_complete")
            row["trim_receipt"]["target_pages"] += 1
            factor["tail_reclaim_last_trim"] = deepcopy(row["trim_receipt"])
            with self.assertRaisesRegex(ValueError, "target differs"):
                analysis.headroom_audit(factor)
        rows = [dict(required_pages=1, freed_pages=1, expected_pages=1, action="trim", group="a", node_id=1,
                     prefix_identity="p", before_start=0, before_stop=48, keep_tokens=32,
                     trim_receipt=dict(retained_group="b")),
                dict(required_pages=1, freed_pages=9, expected_pages=9, action="trim", group="b", node_id=2,
                     prefix_identity="q", before_start=0, before_stop=32, keep_tokens=16,
                     trim_receipt=dict(retained_group="c"))]
        self.assertEqual(analysis.granularity.repeats(rows)["lineage_chains"][0]["indices"], [0, 1])
        rows[0].update(freed_pages=0, expected_pages=0)
        self.assertTrue(all(e["status"] == "uncertain" for e in analysis.granularity.infer_episodes(rows)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
