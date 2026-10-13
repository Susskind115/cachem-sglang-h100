"""CPU-only guards and in-memory serving regressions; no result files or GPU."""

import asyncio
from contextlib import ExitStack
from copy import deepcopy
import fnmatch
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.dont_write_bytecode = True
import analyze_cold_tail_serving as analysis
import run_cold_tail_serving as runner


class CpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.jobs, cls.offsets = analysis.baseline_contract()
        cls.base = analysis.BASE.parent / "_cold_tail_cpu_fixture"
        cls.config = runner.build_config(cls.base, cls.old, cls.jobs, cls.offsets)
        cls.lane = analysis.HISTORICAL / "rate8/full_factor_frequency_r1/state_plain"
        cls.stop = analysis.read(cls.lane / "memory_rank0_stop.json")

    def verify_config(self, config):
        original = analysis.read
        original_bytes = Path.read_bytes
        arrivals = (analysis.HISTORICAL / "arrival_contract.json").read_bytes()
        with patch.object(analysis, "read", side_effect=lambda p: config if p == self.base / "configuration.json" else original(p)), \
             patch.object(Path, "read_bytes", new=lambda p: arrivals if p == self.base / "arrival_contract.json" else original_bytes(p)), \
             patch.object(analysis, "source_integrity", return_value={}), \
             patch.object(analysis, "default_switch_proof", return_value=config["default_switch_proof"]), \
             patch.object(analysis.tree, "engine_record", return_value={k: config[k] for k in analysis.tree.engine_record_keys()}):
            return analysis.contract(self.base, self.old, self.jobs, self.offsets, live=True)

    def test_contract_guards(self):
        # Keep historical digests real while replacing only arrival byte comparison.
        original_sha = analysis.sha
        with patch.object(analysis, "sha", side_effect=original_sha):
            self.verify_config(self.config)
            mutations = (
                lambda c: c.update(rate=16),
                lambda c: c["methods"][analysis.ARMS[0]].update(state_budget=32),
                lambda c: c["serial_order"].reverse(),
                lambda c: c["launch_templates"][analysis.ARMS[1]]["environment"].update(DEFERIX_DEMAND_MODE="posterior"),
                lambda c: c["launch_templates"][analysis.ARMS[1]]["environment"].update(DEFERIX_COLD_TAIL_STRENGTH="2"),
                lambda c: c["source_exceptions"].append("scheduler.py"),
                lambda c: c["source_hashes"].update({str(analysis.HERE / "launch_posterior_factor.py"): "0" * 64}),
                lambda c: c["source_hashes"].pop(str(analysis.LAUNCHER)),
            )
            for mutation in mutations:
                changed = deepcopy(self.config)
                mutation(changed)
                with self.assertRaises(ValueError):
                    self.verify_config(changed)

    def test_real_history_and_default_switch(self):
        for run, rows in analysis.analyze_history(self.old, self.jobs, self.offsets):
            self.assertIsNotNone(rows, run["issues"])
            self.assertEqual(len(rows), 132)
            self.assertEqual(run["measurement"], "historical_single_trial")
            if run["arm"] == analysis.PREVIOUS_ARM:
                self.assertAlmostEqual(run["metrics"]["ttft_ms"]["mean"], 164.038, places=3)
        sources = dict(self.config["source_hashes"])
        proof = analysis.default_switch_proof(self.old, sources, Path(analysis.DEFAULT_SOURCE).read_bytes())
        self.assertEqual(proof["changed_lines"], 2)
        self.assertEqual(proof["historical_sha256"], self.old["source_hashes"][analysis.DEFAULT_SOURCE])
        sources[analysis.DEFAULT_SOURCE] = "0" * 64
        with self.assertRaisesRegex(ValueError, "beyond approved two-line"):
            analysis.default_switch_proof(self.old, sources)
        engine = {k: self.config[k] for k in analysis.tree.engine_record_keys()}
        engine["engine_tracked_diff"] += "diff --git a/scheduler.py b/scheduler.py\n-old\n+new\n"
        engine["engine_tracked_diff_sha256"] = analysis.hashlib.sha256(engine["engine_tracked_diff"].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "tracked diff changed"):
            analysis.engine_guard(self.old, engine)

    def test_source_snapshot_live_and_helper_drift(self):
        manifest = analysis.snapshot_manifest(self.config["source_hashes"])
        digests = {self.base / row["snapshot"]: row["sha256"] for row in manifest.values()}
        digests.update({Path(p): h for p, h in self.config["source_hashes"].items()})
        with patch.object(analysis.previous, "read", return_value=manifest), \
             patch.object(analysis.previous, "sha", side_effect=lambda p: digests[Path(p)]), \
             patch.object(analysis, "sha", side_effect=lambda p: digests[Path(p)]):
            analysis.source_integrity(self.base, self.config, live=True)
            runtime = analysis.HERE / "tree_factor_cache.py"
            digests[runtime] = "0" * 64
            analysis.source_integrity(self.base, self.config, live=False)
            with self.assertRaisesRegex(ValueError, "Source changed after"):
                analysis.source_integrity(self.base, self.config, live=True)
            digests[runtime] = self.config["source_hashes"][str(runtime)]
            helper = Path(analysis.previous.__file__).resolve()
            digests[helper] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Inherited analyzer changed"):
                analysis.source_integrity(self.base, self.config, live=False)
            digests[helper] = self.config["source_hashes"][str(helper)]
            digests[self.base / manifest[str(runtime)]["snapshot"]] = "0" * 64
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                analysis.source_integrity(self.base, self.config)

    def cold_factor(self, original, mode):
        factor = deepcopy(original)
        factor["cold_tail_values"] = dict(enabled=mode == "on", strength=1.0,
                                        stats=dict(prepare_ms=0.1, loss_ms=0.2))
        factor["cold_tail_reclaims"] = dict(rows=[dict(e, empirical_ms=e["loss_ms"],
            cold_ms=0.0 if e["loss_ms"] is not None else None, witnesses=[], prefix_identity="fixture-" + str(e["stop"]))
            for e in factor["demand_reclaims"]], dropped=factor["demand_reclaims_dropped"])
        return factor

    def test_cold_worker_trace_and_reader_guards(self):
        for mode in ("off", "on"):
            factor = self.cold_factor(self.stop["full_factor"], mode)
            analysis.cold_audit(factor, mode, stopped=True)
            mutations = (
                lambda f: f["cold_tail_values"].update(enabled=mode != "on"),
                lambda f: f["cold_tail_values"].update(strength=2),
                lambda f: f["cold_tail_reclaims"]["rows"][0].update(cold_ms=float("nan")),
                lambda f: f["cold_tail_reclaims"].update(rows=f["cold_tail_reclaims"]["rows"] * 257),
                lambda f: f["cold_tail_reclaims"]["rows"][0].update(empirical_ms=99),
                lambda f: f["demand_worker_report"]["groups"].clear(),
                lambda f: next(iter(f["demand_worker_report"]["groups"].values())).update(mode="posterior"),
            )
            for mutation in mutations:
                changed = deepcopy(factor)
                mutation(changed)
                with self.assertRaises(ValueError):
                    analysis.cold_audit(changed, mode, stopped=True)
        snap = deepcopy(self.stop)
        snap["shared_storage"]["ownership"]["reader_refs"] = 1
        with self.assertRaisesRegex(ValueError, "Outstanding pool readers"):
            analysis.tree.storage_audit(snap)

    def artifacts(self, arm):
        lane = self.base / f"rate8/{arm}_r1/state_plain"
        data = {lane / p.name: p.read_text() for p in self.lane.iterdir() if p.is_file()}
        for p in ("server/server.log", "server/launch.json"):
            data[lane / p] = (self.lane / p).read_text()
        for p in ("execution_warmup.json", "validation.json"):
            data[lane.parent / p] = (self.lane.parent / p).read_text()
        launch = deepcopy(self.config["launch_templates"][arm])
        launch["environment"]["LIFECYCLE_OUTPUT"] = str(lane)
        data[lane / "server/launch.json"] = json.dumps(launch)
        for rank in range(4):
            for edge in ("start", "stop"):
                path = lane / f"memory_rank{rank}_{edge}.json"
                snap = json.loads(data[path])
                snap["full_factor"] = self.cold_factor(snap["full_factor"], analysis.MODES[arm])
                data[path] = json.dumps(snap)
        return lane, data

    def analyze_fixture(self, arm, data):
        text_read, byte_read, exists, is_file, glob = Path.read_text, Path.read_bytes, Path.exists, Path.is_file, Path.glob
        with ExitStack() as stack:
            stack.enter_context(patch.object(Path, "read_text", new=lambda p, *a, **k: data[p] if p in data else text_read(p, *a, **k)))
            stack.enter_context(patch.object(Path, "read_bytes", new=lambda p: data[p].encode() if p in data else byte_read(p)))
            stack.enter_context(patch.object(Path, "exists", new=lambda p: p in data or exists(p)))
            stack.enter_context(patch.object(Path, "is_file", new=lambda p: p in data or is_file(p)))
            stack.enter_context(patch.object(Path, "glob", new=lambda p, pattern: iter(q for q in data if q.parent == p and fnmatch.fnmatch(q.name, pattern)) if self.base in p.parents else glob(p, pattern)))
            return analysis.analyze_current(self.base, self.config, arm, self.jobs, self.offsets)

    def test_raw_validation_and_serial_summary(self):
        pairs = []
        for arm in analysis.ARMS:
            lane, data = self.artifacts(arm)
            run, rows = self.analyze_fixture(arm, data)
            self.assertIsNotNone(rows, run["issues"])
            self.assertEqual(len(rows), 132)
            self.assertGreater(run["accepted_plans_by_rank"]["0"], 0)
            self.assertTrue(all(v == 0 for v in run["borrowed_refs"].values()))
            pairs.append((run, rows))
            for path, transform in (
                (lane / "requests.jsonl", lambda s: s.replace('"ttft_ms":', '"ttft_ms": 0, "ignored_ttft_ms":', 1)),
                (lane / "server/server.log", lambda s: s + "\nRuntimeError: allocator failed\n"),
                (lane / "memory_rank0_stop.json", lambda s: s.replace('"mode": "frequency"', '"mode": "posterior"')),
            ):
                changed = dict(data)
                changed[path] = transform(changed[path])
                failed, invalid_rows = self.analyze_fixture(arm, changed)
                self.assertIsNone(invalid_rows)
                self.assertIsNone(failed["metrics"])
        with patch.object(analysis, "contract", return_value=self.config), \
             patch.object(analysis, "source_integrity", return_value={}), \
             patch.object(analysis, "analyze_current", side_effect=pairs):
            self.assertEqual(analysis.summarize(self.base)["status"], "invalid_comparison")
        shifted = deepcopy(pairs[1])
        for key in ("first_send_s", "last_finish_s"):
            shifted[0]["timing"][key] += 1000
        for key in ("lifecycle_start_ns", "lifecycle_stop_ns"):
            shifted[0]["timing"][key] += 1000 * 10**9
        with patch.object(analysis, "contract", return_value=self.config), \
             patch.object(analysis, "source_integrity", return_value={}), \
             patch.object(analysis, "analyze_current", side_effect=[pairs[0], shifted]):
            summary = analysis.summarize(self.base)
        self.assertEqual(summary["status"], "complete", summary["issues"])
        self.assertIsNotNone(summary["improvement_vs_spc"])
        self.assertIsNotNone(summary["improvement_vs_previous"])
        self.assertIsNotNone(summary["improvement_vs_cold_off"])
        self.assertIn("164.038", analysis.render(summary))
        json.dumps(summary, allow_nan=False)

    def test_no_overwrite_or_gpu_import(self):
        with self.assertRaisesRegex(ValueError, "Existing result"):
            runner.prepare(SimpleNamespace(tag=analysis.HISTORICAL.name, run_prepared=False), write=False)
        with patch.object(Path, "exists", return_value=True):
            with self.assertRaisesRegex(ValueError, "already attempted"):
                runner.fresh_run(analysis.BASE)
        self.assertFalse(any(n == "torch" or n.startswith("sglang") for n in sys.modules))

    def test_anchor_uses_prefix_endpoint_not_node_ids_or_stop_inventory(self):
        anchor = dict(group="old-node", start=33, stop=5981, prefix_identity="stable-prefix")
        same = dict(anchor, group="new-node")

        def run(rows, dropped=0):
            return dict(mode_provenance={"rank0_stop": dict(cold_tail_reclaims=dict(rows=rows, dropped=dropped))})

        historical = dict(mode_provenance={"rank0_stop": dict(demand_reclaims=[anchor])})
        report = analysis.anchor_comparison(run([anchor]), run([same]), historical)
        self.assertFalse(report["first_choice_changed"])
        self.assertTrue(report["historical_frequency_first_is_33_to_5981"])
        split = dict(same, start=4000)
        report = analysis.anchor_comparison(run([anchor]), run([split]), historical)
        self.assertTrue(report["first_choice_changed"])
        self.assertEqual(report["target_endpoint_retirement"][analysis.ARMS[1]]["status"], "seen")
        other = dict(same, prefix_identity="another-prefix")
        report = analysis.anchor_comparison(run([anchor]), run([other], dropped=5), historical)
        target = report["target_endpoint_retirement"][analysis.ARMS[1]]
        self.assertEqual(target["status"], "not_seen")
        self.assertFalse(target["trace_complete"])
        self.assertNotIn("retained", target)


class SerialTests(unittest.IsolatedAsyncioTestCase):
    async def test_serial_success_and_failure_stop(self):
        for fail_first in (False, True):
            events = []
            legacy = SimpleNamespace(launch=Mock(), OUT=None, h=SimpleNamespace(runner=SimpleNamespace(send=AsyncMock())))
            serving = SimpleNamespace(runner=legacy, TEMPLATES={}, template=Mock(), ACTIVE_METHOD=None,
                launch=Mock(), gpu_snapshot=lambda: [], baseline=SimpleNamespace(control_job=Mock()),
                warm=SimpleNamespace(prime=AsyncMock()))

            async def run(*args):
                events.append("run:" + serving.ACTIVE_METHOD)
                await asyncio.sleep(0)
                if fail_first:
                    raise RuntimeError("synthetic lane failure")

            legacy.run = run
            driver = SimpleNamespace(serving=serving, idle=AsyncMock(return_value=[]),
                validate=lambda folder, jobs, offsets, arm: events.append("validate:" + arm))
            config = dict(prefill_cost="prefill.json", restore_cost="restore.json", source_hashes={},
                lane_timeout_seconds=1800, launch_templates={a: {} for a in analysis.ARMS})
            with ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, {"run_factor_reclaim_minimal": driver}))
                stack.enter_context(patch.object(runner, "fresh_run"))
                stack.enter_context(patch.object(analysis, "save_new"))
                stack.enter_context(patch.object(analysis, "sha", return_value="a" * 64))
                stack.enter_context(patch.object(analysis, "contract"))
                stack.enter_context(patch.object(analysis, "baseline_contract", return_value=({}, [], [])))
                stack.enter_context(patch.object(analysis, "analyze_current", return_value=({"evidence_sha256": {}, "issues": []}, [{}])))
                stack.enter_context(patch.object(analysis, "summarize", return_value={"status": "complete", "issues": []}))
                stack.enter_context(patch.object(analysis, "write_comparison", return_value="memory-only"))
                stack.enter_context(patch.object(Path, "mkdir"))
                stack.enter_context(patch.object(runner.socket, "socket"))
                if fail_first:
                    with self.assertRaises(RuntimeError):
                        await runner.run_pair(analysis.BASE, config, [], [])
                else:
                    await runner.run_pair(analysis.BASE, config, [], [])
            expected = ["run:" + analysis.ARMS[0]] if fail_first else [v for a in analysis.ARMS for v in ("run:" + a, "validate:" + a)]
            self.assertEqual(events, expected)
            self.assertIsNone(serving.ACTIVE_METHOD)
            self.assertIsNone(legacy.OUT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
