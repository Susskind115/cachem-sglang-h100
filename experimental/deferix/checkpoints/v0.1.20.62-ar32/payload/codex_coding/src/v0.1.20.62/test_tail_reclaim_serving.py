"""CPU-only contract, constructor injection, bounded trace and raw-history tests."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import analyze_tail_reclaim_serving as analysis
import launch_tail_reclaim_serving as launcher
import run_tail_reclaim_serving as runner


class CpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.jobs, cls.offsets = analysis.baseline_contract()

    def test_historical_raw_and_frozen_sources(self):
        pairs = analysis.analyze_history(self.old, self.jobs, self.offsets)
        self.assertTrue(all(rows is not None and len(rows) == 132 for _, rows in pairs))
        self.assertAlmostEqual(pairs[1][0]["metrics"]["ttft_ms"]["mean"], 126.0608, places=4)
        analysis.historical_evidence(self.old, pairs)
        self.assertFalse(any(n == "torch" or n.startswith("sglang") for n in sys.modules))
        real_sha = analysis.sha
        snapshot = next(iter(analysis.snapshot_manifest(self.old["source_hashes"]).values()))["snapshot"]
        path = analysis.HISTORICAL / snapshot
        with patch.object(analysis, "sha", side_effect=lambda p: "0" * 64 if p == path else real_sha(p)):
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                analysis.frozen_sources(analysis.HISTORICAL, self.old)

    def test_only_tail_flag_and_port_differ(self):
        sources = self.old["source_hashes"]
        left, right = [analysis.expected_template(self.old, sources, a) for a in analysis.ARMS]
        for receipt, enabled in zip((left, right), (False, True)):
            self.assertEqual(receipt["argv"][1], str(analysis.LAUNCHER))
            actual, argv = launcher.parse_experiment(receipt["argv"][2:])
            self.assertEqual(actual, enabled)
            self.assertNotIn("--factor-tail-reclaim", argv)
            env = receipt["environment"]
            self.assertNotIn("DEFERIX_FACTOR_RECLAIM_SELECTION", env)
            self.assertEqual(env["DEFERIX_COLD_TAIL_MODE"], "on")
            self.assertEqual(env["DEFERIX_COLD_TAIL_STRENGTH"], "1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5,6,7")
            receipt["argv"][-1] = "TAIL"
            receipt["argv"][receipt["argv"].index("--port") + 1] = "PORT"
        self.assertEqual(left, right)

    def test_source_and_engine_drift_rejected(self):
        sources = dict(self.old["source_hashes"])
        for p in analysis.EXCEPTIONS:
            sources[p] = "0" * 64
        self.assertEqual(set(analysis.source_changes(self.old, sources)), set(analysis.EXCEPTIONS))
        sources[str(analysis.HERE / "factor_reclaim_candidates.py")] = "0" * 64
        with self.assertRaisesRegex(ValueError, "approved scope"):
            analysis.source_changes(self.old, sources)
        engine = {k: self.old[k] for k in analysis.tree.engine_record_keys()}
        analysis.engine_guard(self.old, engine)
        engine["engine_head"] = "wrong"
        with self.assertRaisesRegex(ValueError, "HEAD"):
            analysis.engine_guard(self.old, engine)

    def test_cpu_config_and_no_overwrite(self):
        base = analysis.BASE.with_name("_tail_cpu_fixture")
        config = runner.build_config(base, self.old, self.jobs, self.offsets, verify_runtime=False)
        self.assertIn(str(analysis.LAUNCHER), config["source_hashes"])
        self.assertIn(str(analysis.HERE / "test_tail_value_integration.py"), config["source_hashes"])
        with patch.object(analysis, "runtime_interface"), patch.object(Path, "mkdir", side_effect=AssertionError("check wrote")):
            result = runner.prepare(SimpleNamespace(tag=base.name, run_prepared=False), write=False)
        self.assertEqual(result[1], config)
        with self.assertRaisesRegex(ValueError, "Existing result directory"):
            runner.prepare(SimpleNamespace(tag=analysis.HISTORICAL.name, run_prepared=False), write=False)
        with patch.object(Path, "exists", return_value=True):
            with self.assertRaisesRegex(ValueError, "already attempted"):
                runner.fresh_run(base)

    def test_engine_increment_preserves_original_dirty_lines(self):
        sections = analysis.previous.diff_sections(self.old["engine_tracked_diff"])
        target = str(Path(analysis.ENGINE_FILES[-1]).relative_to(analysis.tree.ENGINE))
        self.assertIn(target, sections)
        def record(parts):
            diff = "".join(parts.values())
            return dict(engine_head=self.old["engine_head"], engine_tracked_diff=diff,
                        engine_tracked_diff_sha256=hashlib.sha256(diff.encode()).hexdigest())
        changed = dict(sections)
        changed[target] += "+    maintenance_check = True\n"
        self.assertEqual(analysis.engine_guard(self.old, record(changed)), [target])
        old_dirty_line = next(line for line in sections[target].splitlines(keepends=True)
                              if line.startswith("+") and not line.startswith("+++"))
        changed[target] = changed[target].replace(old_dirty_line, "", 1)
        with self.assertRaisesRegex(ValueError, "dirty edits removed"):
            analysis.engine_guard(self.old, record(changed))
        changed = dict(sections)
        outside = next(p for p in changed if p not in {str(Path(p).relative_to(analysis.tree.ENGINE)) for p in analysis.ENGINE_FILES})
        changed[outside] += "+    unauthorized_change = True\n"
        with self.assertRaisesRegex(ValueError, "outside approved files"):
            analysis.engine_guard(self.old, record(changed))

    def test_snapshot_and_live_hashes_are_separate(self):
        base = analysis.BASE.with_name("_tail_cpu_fixture")
        config = dict(source_hashes={analysis.EXCEPTIONS[0]: "a" * 64, str(analysis.LAUNCHER): "b" * 64})
        manifest = analysis.snapshot_manifest(config["source_hashes"])
        hashes = {base / r["snapshot"]: r["sha256"] for r in manifest.values()}
        hashes.update({Path(p): h for p, h in config["source_hashes"].items()})
        with patch.object(analysis, "read", return_value=manifest), patch.object(analysis, "sha", side_effect=lambda p: hashes[p]):
            analysis.source_integrity(base, config, live=True)
            hashes[Path(analysis.EXCEPTIONS[0])] = "0" * 64
            analysis.source_integrity(base, config, live=False)
            with self.assertRaisesRegex(ValueError, "after preparation"):
                analysis.source_integrity(base, config, live=True)
            hashes[analysis.LAUNCHER] = "0" * 64
            with self.assertRaisesRegex(ValueError, "after preparation"):
                analysis.source_integrity(base, config, live=False)

    def test_keyword_report_interface(self):
        source = '''class TreeFullFactorCache:
    def __init__(self, *args, reclaim_selection="sequential", tail_reclaim=False, **kwargs): pass
    def report(self):
        return dict(tail_reclaim_enabled=False, tail_reclaim_stats={},
                    tail_reclaim_reason=None, tail_reclaim_last_trim=None)
'''
        with patch.object(Path, "read_text", return_value=source):
            analysis.runtime_interface()

    def test_contract_rejects_control_and_manifest_drift(self):
        base = analysis.BASE.with_name("_tail_cpu_fixture")
        config = runner.build_config(base, self.old, self.jobs, self.offsets, verify_runtime=False)
        real_read, real_bytes = analysis.read, Path.read_bytes
        arrival = (analysis.HISTORICAL / "arrival_contract.json").read_bytes()
        def verify(candidate):
            with patch.object(analysis, "read", side_effect=lambda p: candidate if p == base / "configuration.json" else real_read(p)), \
                 patch.object(Path, "read_bytes", new=lambda p: arrival if p == base / "arrival_contract.json" else real_bytes(p)), \
                 patch.object(analysis, "source_integrity"):
                analysis.contract(base, self.old, self.jobs, self.offsets)
        verify(config)
        mutations = (
            lambda c: c.update(rate=16),
            lambda c: c["serial_order"].reverse(),
            lambda c: c["methods"][analysis.ARMS[1]].update(state_budget=32),
            lambda c: c["launch_templates"][analysis.ARMS[1]]["environment"].update(DEFERIX_FACTOR_RECLAIM_SELECTION="sequential"),
            lambda c: c["launch_templates"][analysis.ARMS[1]]["argv"].__setitem__(-1, "off"),
            lambda c: c["source_hashes"].pop(str(analysis.LAUNCHER)),
            lambda c: c["engine_exceptions"].append("scheduler.py"),
            lambda c: c["historical_evidence_sha256"].pop(next(iter(c["historical_evidence_sha256"]))),
        )
        for mutation in mutations:
            candidate = deepcopy(config)
            mutation(candidate)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                verify(candidate)

    def factor(self, enabled, trim=False):
        factor = deepcopy(analysis.read(analysis.HISTORICAL / "rate8/full_factor_sequential_r1/state_plain/memory_rank0_stop.json")["full_factor"])
        factor.update(tail_reclaim_enabled=enabled, tail_reclaim_stats={}, tail_reclaim_reason=None,
                      tail_reclaim_last_trim=None, tail_reclaim_trace=dict(rows=[], dropped=0),
                      demand_reclaims=[], demand_reclaims_dropped=0, cold_tail_reclaims=dict(rows=[], dropped=0))
        if trim:
            row = dict(group="g", required_pages=249, freed_pages=249, expected_pages=249, loss_ms=1.0,
                       before_start=0, before_stop=13024, keep_tokens=9040, action="trim", trim_start=9040, trim_stop=13024,
                       tree_parent_id=1, node_id=2, prefix_identity="hash")
            factor["tail_reclaim_trace"]["rows"] = [row]
            inherited = {k: row[k] for k in ("group", "required_pages", "freed_pages", "expected_pages", "loss_ms")}
            inherited.update(start=0, stop=13024)
            inherited.update(prefix_identity="hash", empirical_ms=0.5, cold_ms=0.5, witnesses=[])
            factor["cold_tail_reclaims"]["rows"] = [inherited]
            factor["demand_reclaims"] = [dict(inherited, mode="frequency")]
            factor["tail_reclaim_last_trim"] = dict(start=0, stop=13024, keep_tokens=9040, trim_start=9040,
                trim_stop=13024, expected_pages=249, freed_pages=249, loss_ms=1.0, whole_expected_pages=814,
                whole_loss_ms=2.0, retained_group="retained", retained_generation=3)
            row["trim_receipt"] = dict(factor["tail_reclaim_last_trim"])
        return factor

    def test_actual_empty_reports_and_trim_receipt(self):
        for enabled in (False, True):
            factor = self.factor(enabled)
            analysis.tail_audit(factor, enabled, stopped=True)
            result = analysis.reclaim_evidence(factor)
            self.assertIsNone(result["tail_reclaim_reason"])
            self.assertIsNone(result["tail_reclaim_last_trim"])
        factor = self.factor(True, trim=True)
        analysis.tail_audit(factor, True, stopped=True)
        result = analysis.reclaim_evidence(factor)
        self.assertEqual(result["first_shortage"]["rows"][0]["keep_tokens"], 9040)
        self.assertEqual(result["first_shortage"]["total_freed_pages"], 249)
        self.assertEqual(result["whole_rows"], 0)
        factor["tail_reclaim_last_trim"] = None
        with self.assertRaisesRegex(ValueError, "producer receipt"):
            analysis.tail_audit(factor, True)

    def test_constructor_trace_reset_and_bound(self):
        class Cache:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.pool = SimpleNamespace(available_pages=0)
                self._selected_action = SimpleNamespace(keep_tokens=9040, expected_pages=249, loss_ms=1.0)
            def clear(self): pass
            def reclaim_record(self, record, required_pages): self.pool.available_pages += required_pages
            def report(self): return {}
        launcher.install(Cache, True)
        cache = Cache(tail_reclaim=False, reclaim_selection="satisfying")
        self.assertEqual(cache.kwargs, dict(tail_reclaim=True, reclaim_selection="sequential"))
        record = SimpleNamespace(group="g", node_id=2, span_start=0, span_stop=13024,
                                 ref=SimpleNamespace(stop=SimpleNamespace(prefix_hash="hash")),
                                 node=SimpleNamespace(parent=SimpleNamespace(id=1)))
        for _ in range(257):
            cache.reclaim_record(record, 249)
        trace = cache.report()["tail_reclaim_trace"]
        self.assertEqual((len(trace["rows"]), trace["dropped"]), (256, 1))
        self.assertEqual(trace["rows"][0]["freed_pages"], 249)
        self.assertEqual(trace["rows"][0]["keep_tokens"], 9040)
        self.assertEqual(trace["rows"][0]["tree_parent_id"], 1)
        cache.clear()
        self.assertEqual(cache.report()["tail_reclaim_trace"], dict(rows=[], dropped=0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
