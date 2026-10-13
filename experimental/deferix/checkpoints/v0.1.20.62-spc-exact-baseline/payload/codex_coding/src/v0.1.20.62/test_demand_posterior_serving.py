"""Read-only CPU tests; synthetic artifacts stay in memory, never measurements."""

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
import analyze_demand_posterior_serving as analysis
import run_demand_posterior_serving as runner


def group_report(mode):
    return dict(mode=mode, prior_strength=4.0, position_bins=16, length_bins=4,
                empirical_mass=20.0, forecast_mass=20.0, prior_fraction=0.1)


def mode_factor(factor, mode):
    factor = deepcopy(factor)
    factor["reclaim_value"].update(demand_mode=mode, demand_posterior=dict(
        config=dict(mode=mode, strength=4.0, position_bins=16, length_bins=4), groups={"g": group_report(mode)}))
    factor["demand_reclaims"] = [dict(group="g", start=32, stop=64, mode=mode,
        loss_ms=0.2, expected_pages=2, required_pages=1, freed_pages=2)] if factor["reclaim_calls"] else []
    factor["demand_reclaims_dropped"] = 0
    factor["demand_worker_report"] = dict(revision=1, accepted=True, groups={"g": group_report(mode)})
    return factor


class CpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.jobs, cls.offsets = analysis.baseline_contract()
        cls.hist_lane = analysis.HISTORICAL / "rate8/full_factor_tree_r1/state_plain"
        cls.stop = analysis.read(cls.hist_lane / "memory_rank0_stop.json")

    def synthetic_config(self):
        sources = dict(self.old["source_hashes"])
        sources.update({p: "a" * 64 for p in analysis.REQUIRED})
        for p in analysis.EXCEPTIONS:
            if p in sources:
                sources[p] = "b" * 64
        return dict({k: deepcopy(self.old[k]) for k in analysis.tree.MATCHED_KEYS},
            **{k: self.old[k] for k in analysis.tree.engine_record_keys()},
            name="_demand_cpu_fixture", ports=analysis.PORTS, methods=analysis.methods(self.old),
            selected_arms=list(analysis.ARMS), serial_order=list(analysis.ARMS),
            launch_templates={a: analysis.expected_template(self.old, sources, a) for a in analysis.ARMS},
            lane_timeout_seconds=analysis.LANE_TIMEOUT_SECONDS,
            source_hashes=sources, source_exceptions=list(analysis.EXCEPTIONS), required_sources=list(analysis.REQUIRED),
            historical_sources_changed={p: dict(historical=h, current=sources[p]) for p, h in
                self.old["source_hashes"].items() if sources[p] != h}, engine_files_changed=[],
            analysis_only_exception=None,
            historical_reference=str(analysis.HISTORICAL),
            historical_contract_sha256=analysis.sha(analysis.HISTORICAL / "configuration.json"),
            historical_arrival_sha256=analysis.sha(analysis.HISTORICAL / "arrival_contract.json"),
            prefill_cost=self.old["prefill_cost"], restore_cost=self.old["restore_cost"])

    def verify_config(self, config):
        base = analysis.BASE.parent / config["name"]
        original = analysis.read
        digests = {analysis.HISTORICAL / p: analysis.sha(analysis.HISTORICAL / p)
                   for p in ("configuration.json", "arrival_contract.json")}
        with patch.object(analysis, "read", side_effect=lambda p: config if p == base / "configuration.json" else original(p)), \
             patch.object(Path, "read_bytes", autospec=True, return_value=b"same-arrivals"), \
             patch.object(analysis, "sha", side_effect=lambda p: digests[p]), \
             patch.object(analysis, "source_integrity", return_value={}), \
             patch.object(analysis.tree, "engine_record", return_value={k: self.old[k] for k in analysis.tree.engine_record_keys()}):
            return analysis.contract(base, self.old, self.jobs, self.offsets, live=True)

    def test_policy_pair_and_negative_contracts(self):
        config = self.synthetic_config()
        self.verify_config(config)
        mutations = {
            "rate": lambda c: c.update(rate=16),
            "budget": lambda c: c["methods"][analysis.ARMS[0]].update(state_budget=32),
            "order": lambda c: c["serial_order"].reverse(),
            "prior": lambda c: c["launch_templates"][analysis.ARMS[1]]["environment"].update(DEFERIX_DEMAND_PRIOR_STRENGTH="8"),
            "port": lambda c: c.update(ports={a: 12345 for a in analysis.ARMS}),
            "engine_async_exception": lambda c: c["source_exceptions"].append("convreplay_async_planner.py"),
            "outside_source": lambda c: c["source_hashes"].update({str(analysis.HERE / "tree_factor_cache.py"): "0" * 64}),
            "missing_source": lambda c: c["source_hashes"].pop(str(analysis.ENGINE_NEW)),
        }
        for name, change in mutations.items():
            with self.subTest(name=name):
                candidate = deepcopy(config)
                change(candidate)
                with self.assertRaises(ValueError):
                    self.verify_config(candidate)

    def test_manifest_guard(self):
        sources = dict(self.old["source_hashes"])
        sources.update({p: "a" * 64 for p in analysis.REQUIRED})
        with patch.object(Path, "is_file", return_value=True), patch.object(analysis, "sha", side_effect=lambda p: sources.get(str(p), "c" * 64)):
            actual, changes = analysis.source_manifest(self.old)
            self.assertFalse(changes)
            self.assertIn(str(analysis.ENGINE_NEW), actual)
            sources[str(analysis.HERE / "tree_factor_cache.py")] = "d" * 64
            with self.assertRaisesRegex(ValueError, "outside approved scope"):
                analysis.source_manifest(self.old)
        with patch.object(Path, "is_file", side_effect=lambda: False):
            with self.assertRaisesRegex(ValueError, "Required source"):
                analysis.source_manifest(self.old)

    def test_engine_diff_guard(self):
        engine = {k: self.old[k] for k in analysis.tree.engine_record_keys()}
        for name, allowed in (("convreplay_demand_profile.py", True), ("convreplay_async_planner.py", False)):
            candidate = deepcopy(engine)
            relative = "python/sglang/srt/mem_cache/" + name
            candidate["engine_tracked_diff"] += f"diff --git a/{relative} b/{relative}\n--- a/{relative}\n+++ b/{relative}\n@@ -1 +1 @@\n-old\n+new\n"
            candidate["engine_tracked_diff_sha256"] = analysis.hashlib.sha256(candidate["engine_tracked_diff"].encode()).hexdigest()
            if allowed:
                self.assertIn(relative, analysis.engine_guard(self.old, candidate))
            else:
                with self.assertRaises(ValueError):
                    analysis.engine_guard(self.old, candidate)

    def test_exact_posthoc_analysis_exception(self):
        sources = dict(self.old["source_hashes"])
        sources[analysis.ANALYSIS_ONLY_PATH] = analysis.ANALYSIS_ACCEPTED_SHA
        receipt = analysis.analysis_only_exception(self.old, sources)
        self.assertEqual(receipt["captured_sha"], analysis.ANALYSIS_CAPTURED_SHA)
        self.assertEqual(len(analysis.EXCEPTIONS), 5)
        sources[analysis.ANALYSIS_ONLY_PATH] = "c" * 64
        with self.assertRaisesRegex(ValueError, "exact proven"):
            analysis.analysis_only_exception(self.old, sources)
        sources[analysis.ANALYSIS_ONLY_PATH] = analysis.ANALYSIS_ACCEPTED_SHA
        wrong = deepcopy(analysis.read(analysis.ANALYSIS_PROOF))
        wrong["analysis_provenance"]["allowed_analysis_exception"] = "scheduler.py"
        with patch.object(analysis, "read", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                analysis.analysis_only_exception(self.old, sources)

    def test_source_snapshot_and_live_drift(self):
        config = self.synthetic_config()
        sources = config["source_hashes"]
        base = analysis.BASE.parent / config["name"]
        manifest = analysis.snapshot_manifest(sources)
        for module in ("analyze_tree_factor_serving", "analyze_factor_cost_reclaim", "analyze_factor_reclaim_minimal",
                       "analyze_toolmind_four_family", "analyze_toolmind_branch_serving", "analyze_prefill_admission"):
            path = str(Path(sys.modules[module].__file__).resolve())
            sources[path] = analysis.sha(Path(path))
        manifest = analysis.snapshot_manifest(sources)
        digests = {base / entry["snapshot"]: entry["sha256"] for entry in manifest.values()}
        digests.update({Path(p): h for p, h in sources.items()})
        with patch.object(analysis, "read", return_value=manifest), \
             patch.object(analysis, "sha", side_effect=lambda p: digests[p]):
            analysis.source_integrity(base, config, live=True)
            runtime = Path(analysis.EXCEPTIONS[1])
            digests[runtime] = "0" * 64
            # Offline raw analysis remains tied to the snapshot, independently of live runtime edits.
            analysis.source_integrity(base, config, live=False)
            with self.assertRaisesRegex(ValueError, "Source changed after"):
                analysis.source_integrity(base, config, live=True)
            digests[runtime] = sources[str(runtime)]
            digests[base / manifest[str(runtime)]["snapshot"]] = "1" * 64
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                analysis.source_integrity(base, config)

    def test_demand_trace_and_worker_provenance(self):
        for mode in analysis.MODES.values():
            factor = mode_factor(self.stop["full_factor"], mode)
            analysis.demand_audit(factor, mode, stopped=True)
            mutations = (
                lambda f: f["reclaim_value"].update(demand_mode="wrong"),
                lambda f: f["demand_worker_report"]["groups"]["g"].update(mode="wrong"),
                lambda f: f["demand_worker_report"].update(groups={}),
                lambda f: f.update(demand_reclaims=f["demand_reclaims"] * 257),
                lambda f: f["demand_reclaims"][0].update(loss_ms=float("nan")),
                lambda f: f["demand_reclaims"][0].update(freed_pages=-1),
            )
            for mutation in mutations:
                changed = deepcopy(factor)
                mutation(changed)
                with self.assertRaises(ValueError):
                    analysis.demand_audit(changed, mode, stopped=True)
        snap = deepcopy(self.stop)
        snap["shared_storage"]["ownership"]["reader_refs"] = 1
        with self.assertRaises(ValueError):
            analysis.tree.storage_audit(snap)

    def artifact_fixture(self, config, arm):
        base = analysis.BASE.parent / config["name"]
        lane = base / f"rate8/{arm}_r1/state_plain"
        data = {lane / p.name: p.read_text() for p in self.hist_lane.iterdir() if p.is_file()}
        for p in ("server/server.log", "server/launch.json"):
            data[lane / p] = (self.hist_lane / p).read_text()
        data[lane.parent / "execution_warmup.json"] = (self.hist_lane.parent / "execution_warmup.json").read_text()
        data[lane.parent / "validation.json"] = (self.hist_lane.parent / "validation.json").read_text()
        launch = deepcopy(config["launch_templates"][arm])
        launch["environment"]["LIFECYCLE_OUTPUT"] = str(lane)
        data[lane / "server/launch.json"] = json.dumps(launch)
        for rank in range(4):
            for edge in ("start", "stop"):
                path = lane / f"memory_rank{rank}_{edge}.json"
                snap = json.loads(data[path])
                snap["full_factor"] = mode_factor(snap["full_factor"], analysis.MODES[arm])
                data[path] = json.dumps(snap)
        return base, lane, data

    def analyze_fixture(self, config, arm, data):
        base = analysis.BASE.parent / config["name"]
        text_read, byte_read, exists, is_file, glob = Path.read_text, Path.read_bytes, Path.exists, Path.is_file, Path.glob
        with ExitStack() as stack:
            stack.enter_context(patch.object(Path, "read_text", new=lambda p, *a, **k: data[p] if p in data else text_read(p, *a, **k)))
            stack.enter_context(patch.object(Path, "read_bytes", new=lambda p: data[p].encode() if p in data else byte_read(p)))
            stack.enter_context(patch.object(Path, "exists", new=lambda p: p in data or exists(p)))
            stack.enter_context(patch.object(Path, "is_file", new=lambda p: p in data or is_file(p)))
            stack.enter_context(patch.object(Path, "glob", new=lambda p, pattern: iter(q for q in data if q.parent == p and fnmatch.fnmatch(q.name, pattern)) if base in p.parents else glob(p, pattern)))
            return analysis.analyze_current(base, config, arm, self.jobs, self.offsets)

    def test_raw_journals_logs_and_mode_fail_closed(self):
        config = self.synthetic_config()
        for arm in analysis.ARMS:
            base, lane, data = self.artifact_fixture(config, arm)
            run, rows = self.analyze_fixture(config, arm, data)
            self.assertIsNotNone(rows, run["issues"])
            self.assertEqual(len(rows), 132)
            self.assertGreater(run["restore_tokens"], 0)
            self.assertEqual(run["metrics"]["ttft_ms"]["mean"], analysis.tree.previous.metrics(rows)["ttft_ms"]["mean"])
            for label, path, transform in (
                ("journal_disagreement", lane / "requests.jsonl", lambda text: text.replace('"ttft_ms":', '"ttft_ms": 0, "ignored_ttft_ms":', 1)),
                ("runtime_error", lane / "server/server.log", lambda text: text + "\nRuntimeError: allocator failed\n"),
                ("worker_mode", lane / "memory_rank0_stop.json", lambda text: text.replace('"mode": "' + analysis.MODES[arm] + '"', '"mode": "wrong"')),
            ):
                with self.subTest(arm=arm, failure=label):
                    changed = dict(data)
                    changed[path] = transform(changed[path])
                    failed, rows = self.analyze_fixture(config, arm, changed)
                    self.assertIsNone(rows)
                    self.assertEqual(failed["status"], "invalid")
                    self.assertIsNone(failed["metrics"])

    def test_historical_artifacts_and_output_token_limit(self):
        pairs = analysis.analyze_history(self.old, self.jobs, self.offsets)
        for run, rows in pairs:
            self.assertIsNotNone(rows, run["issues"])
            self.assertEqual(run["measurement"], "historical_single_trial")
        change, mismatches = analysis.paired_comparison(pairs[0][0], pairs[1][0], pairs[0][1], pairs[1][1])
        self.assertIn("ttft_mean_reduction_pct", change)
        self.assertFalse(mismatches["precision_certified"])

    def test_complete_summary_and_serial_overlap(self):
        config = self.synthetic_config()
        pairs = analysis.analyze_history(self.old, self.jobs, self.offsets)
        config["historical_evidence_sha256"] = {str(Path(run["path"]).parents[2] / p) if not Path(p).is_absolute() else p: h
            for run, _ in pairs for p, h in run["evidence_sha256"].items()}
        current = [self.analyze_fixture(config, arm, self.artifact_fixture(config, arm)[2]) for arm in analysis.ARMS]
        shifted = deepcopy(current[1])
        timing = shifted[0]["timing"]
        for key in ("first_send_s", "last_finish_s"):
            timing[key] += 1000
        for key in ("lifecycle_start_ns", "lifecycle_stop_ns"):
            timing[key] += 1000 * 10**9
        base = analysis.BASE.parent / config["name"]
        with patch.object(analysis, "contract", return_value=config), \
             patch.object(analysis, "source_integrity", return_value={}), \
             patch.object(analysis, "analyze_current", side_effect=[current[0], shifted]):
            summary = analysis.summarize(base)
        self.assertEqual(summary["status"], "complete", summary["issues"])
        self.assertEqual(len(summary["runs"]), 4)
        self.assertIsNotNone(summary["improvement_vs_frequency"])
        self.assertIsNotNone(summary["improvement_vs_previous"])
        self.assertIn("cost quadrature", analysis.render(summary))
        json.dumps(summary, allow_nan=False)
        with patch.object(analysis, "contract", return_value=config), \
             patch.object(analysis, "source_integrity", return_value={}), \
             patch.object(analysis, "analyze_current", side_effect=current):
            summary = analysis.summarize(base)
        self.assertEqual(summary["status"], "invalid_comparison")
        self.assertFalse(summary["comparisons"])

    def test_no_overwrite_or_implicit_gpu_run(self):
        with self.assertRaisesRegex(ValueError, "Existing result"):
            runner.prepare(SimpleNamespace(tag=analysis.HISTORICAL.name, run_prepared=False), write=False)
        with patch.object(Path, "exists", return_value=True):
            with self.assertRaisesRegex(ValueError, "already attempted"):
                runner.fresh_run(analysis.BASE)
        self.assertFalse(any(n == "torch" or n.startswith("sglang") for n in sys.modules))


class SerialTests(unittest.IsolatedAsyncioTestCase):
    async def test_serial_success_and_failure_stop(self):
        for fail_first in (False, True):
            with self.subTest(fail_first=fail_first):
                events = []
                legacy = SimpleNamespace(launch=Mock(), OUT=None, h=SimpleNamespace(runner=SimpleNamespace(send=AsyncMock())))
                serving = SimpleNamespace(runner=legacy, TEMPLATES={}, template=Mock(), ACTIVE_METHOD=None,
                    launch=Mock(), gpu_snapshot=lambda: [], baseline=SimpleNamespace(control_job=Mock()),
                    warm=SimpleNamespace(prime=AsyncMock()))

                async def run(*args):
                    arm = serving.ACTIVE_METHOD
                    events.append("run:" + arm)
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
                expected = ["run:" + analysis.ARMS[0]] if fail_first else [item for a in analysis.ARMS for item in ("run:" + a, "validate:" + a)]
                self.assertEqual(events, expected)
                self.assertIsNone(serving.ACTIVE_METHOD)
                self.assertIsNone(legacy.OUT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
