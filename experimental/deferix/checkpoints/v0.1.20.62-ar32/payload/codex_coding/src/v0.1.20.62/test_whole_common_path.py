"""CPU-only launcher/phase/trace contracts; no model or serving imports.

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -B \
    codex_coding/src/v0.1.20.62/test_whole_common_path.py
"""

import importlib.util
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import launch_reclaim_strategy_confirmation as confirmation
import launch_whole_common_path as launcher
from factor_reclaim_candidates import CandidateTable, ReclaimAction

HERE = Path(__file__).resolve().parent
TAIL_FIELDS = dict(tail_reclaim_enabled=False, tail_reclaim_headroom_pages=0,
                   tail_reclaim_stats={}, tail_reclaim_reason=None,
                   tail_reclaim_last_trim=None)


class ManualClock:
    def __init__(self):
        self.wall = self.cpu = 0

    def advance(self, amount):
        self.wall += amount
        self.cpu += amount // 2


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(clock=None):
    advance = clock.advance if clock else lambda amount: None

    class Adapter:
        demand_config = SimpleNamespace(mode="frequency")

        def __init__(self):
            self.coverage_calls = 0
            self.loss_calls = 0

        def refresh(self):
            advance(4)
            return False

        def loss(self, record, keep):
            self.loss_calls += 1
            advance(6)
            return record.loss_ms

        def coverage_changed(self):
            self.coverage_calls += 1

        def cached_loss_details(self, record, keep):
            advance(8)
            return dict(empirical_ms=record.loss_ms, cold_ms=0, witnesses=[])

        def cold_report(self):
            return dict(stats={"loss_calls": self.loss_calls}, enabled=True)

    class Cache:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.tail_reclaim_enabled = kwargs.get("tail_reclaim", False)
            self.tail_reclaim_headroom_pages = kwargs.get("tail_reclaim_headroom_pages", 0)
            self.pool = SimpleNamespace(available_pages=0)
            self.runtime = SimpleNamespace(_online_planner=SimpleNamespace())
            self.value_adapter = Adapter()
            self.candidates = CandidateTable(selection_mode=kwargs.get("reclaim_selection", "sequential"))
            original_discard = self.candidates.discard
            def discard(group):
                advance(2)
                return original_discard(group)
            self.candidates.discard = discard
            self._selected_action = None
            self._dirty = True
            self._ownership_version = 0
            self.records = {}

        def _changed(self):
            self._ownership_version += 1
            self._dirty = True
            self.value_adapter.coverage_changed()

        def on_node_split(self, parent, record):
            self.candidates.discard(record.group)
            self._changed()

        def _maintain_candidates(self):
            self.value_adapter.refresh()
            self.candidates.discard("obsolete")
            if self._dirty:
                for record in self.records.values():
                    self.candidates.replace(record.group, (ReclaimAction(
                        record.group, 1, 0, record.pages,
                        self.value_adapter.loss(record, 0), recency=record.node_id),))
                self._dirty = False

        def select_reclaim_record(self, pages):
            self._maintain_candidates()
            self._selected_action = self.candidates.select(pages, lambda action: action.group in self.records)
            return self.records.get(self._selected_action.group) if self._selected_action else None

        def _withdraw(self, record):
            self.candidates.discard(record.group)
            self.records.pop(record.group)
            self._changed()

        def reclaim_record(self, record, required_pages):
            advance(20)
            self.pool.available_pages += record.pages
            self._withdraw(record)
            return record.group

        def clear(self):
            self.records.clear()
            self.candidates.clear()
            self._selected_action = None

        def report(self):
            return dict(TAIL_FIELDS, candidate_table=self.candidates.report(),
                        live_records=len(self.records))

    full = SimpleNamespace(FullFactorCache=Cache)
    tree = ModuleType("launch_tree_factor")
    tree.base = SimpleNamespace(full=full)
    planner = SimpleNamespace(accept_async=lambda *a: None)
    with patch.dict(sys.modules, {
        "launch_tree_factor": tree,
        "sglang.srt.mem_cache.convreplay_online_planner": SimpleNamespace(ConvReplayOnlinePlanner=planner),
    }):
        posterior = load_module("launch_posterior_factor")
    with patch.dict(sys.modules, {
        "launch_posterior_factor": posterior,
        "tree_factor_cache": SimpleNamespace(),
        "cold_tail_value": SimpleNamespace(ColdTailValueAdapter=Adapter),
    }):
        cold = load_module("launch_cold_tail_factor")
    return Cache, cold


def record(group="a", loss=1.0, pages=9, node_id=1):
    return SimpleNamespace(group=group, loss_ms=loss, pages=pages,
                           node_id=node_id, span_start=0, span_stop=144,
                           node=SimpleNamespace(parent=SimpleNamespace(id=0)),
                           ref=SimpleNamespace(stop=SimpleNamespace(prefix_hash=group)))


def fake_report_base(cache, output):
    hooks = SimpleNamespace(ROWS=[], ENABLED=False, rank=lambda: 0)
    accounting, aware = ModuleType("accounting"), ModuleType("aware")
    for module in (accounting, aware):
        module.Path, module.json = Path, json
    hooks.snapshot = Mock(side_effect=lambda runtime: {"full_factor": cache.report()})
    hooks.emit = lambda row: hooks.ROWS.append(row)
    accounting.memory_snapshot = Mock(side_effect=lambda runtime: {"full_factor": cache.report()})

    def flush():
        if hooks.ROWS:
            with (output / "events_rank0.jsonl").open("a") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in hooks.ROWS)
            hooks.ROWS.clear()

    hooks.flush = flush

    def save():
        (aware.Path(output) / "factor_aware_rank0.json").write_text(aware.json.dumps({"legacy": True}))

    aware.save = save

    class Req:
        def __init__(self, command=None):
            self.sampling_params = SimpleNamespace(custom_params={"lifecycle_control": command})

        def init_next_round_input(self):
            command = self.sampling_params.custom_params["lifecycle_control"]
            if command in ("start", "stop"):
                payload = accounting.memory_snapshot(None)
                (accounting.Path(output) / f"memory_rank0_{command}.json").write_text(
                    accounting.json.dumps(payload))
                hooks.emit(dict(kind=command, snapshot=hooks.snapshot(None)))
                hooks.ENABLED = command == "start"
                if command == "stop":
                    hooks.flush()
                    aware.save()
            return command

    hooks.Req = Req
    return SimpleNamespace(budget=SimpleNamespace(hooks=hooks, accounting=accounting),
                           configured=SimpleNamespace(reuse=SimpleNamespace(base=aware)))


class LauncherTests(unittest.TestCase):
    def test_cli_is_explicit_and_spawn_preserves_original_argv(self):
        for mode in launcher.MODES:
            Cache, cold = fixture()
            fastpath = SimpleNamespace(install=Mock())
            argv = [str(HERE / "launch_whole_common_path.py"),
                    "--whole-common-mode", mode, "--port", "31100"]
            if mode == "report_io_off":
                with tempfile.TemporaryDirectory() as tmp:
                    cold.base = fake_report_base(Cache(), Path(tmp))
            with patch.dict(sys.modules, launch_cold_tail_factor=cold, whole_common_fastpath=fastpath), \
                 patch.object(sys, "argv", argv):
                result = runpy.run_path(argv[0], run_name="__mp_main__")
                self.assertEqual(sys.argv, argv)
            self.assertEqual(result["serving_argv"], ["--port", "31100"])
            self.assertEqual(Cache(tail_reclaim=True, tail_reclaim_headroom_pages=99,
                                   reclaim_selection="satisfying").kwargs,
                             dict(tail_reclaim=False, tail_reclaim_headroom_pages=0,
                                  reclaim_selection="sequential"))
            self.assertEqual(fastpath.install.call_count, int(mode == "common_off"))
        args, remaining = launcher.parse_experiment([
            "--whole-common-mode", "baseline", "--whole-common-profile", "--port", "42"])
        self.assertTrue(args.whole_common_profile)
        self.assertEqual(remaining, ["--port", "42"])
        with self.assertRaises(SystemExit):
            launcher.parse_experiment([])

    def test_baseline_matches_current_whole_reclaim_and_reports(self):
        Expected, _ = fixture()
        Actual, _ = fixture()
        confirmation.install(Expected, "whole")
        launcher.install(Actual, "baseline")
        for Cache in (Expected, Actual):
            cache = Cache()
            cache.records = {"a": record()}
            selected = cache.select_reclaim_record(3)
            self.assertEqual(cache.reclaim_record(selected, 3), "a")
            Cache.result = cache.report()
        self.assertEqual(Expected.result, Actual.result)
        for method in ("__init__", "clear", "reclaim_record", "report"):
            self.assertEqual(getattr(Expected, method).__code__, getattr(Actual, method).__code__)

    def test_diagnostics_only_skips_tail_keeps_old_cold_and_five_fields(self):
        for mode in ("baseline", "diagnostics_off", "report_io_off"):
            Cache, _ = fixture()
            launcher.install(Cache, mode)
            cache = Cache()
            cache.records = {"a": record()}
            for _ in range(257):
                cache.records = {"a": record()}
                cache.reclaim_record(cache.select_reclaim_record(3), 3)
            report = cache.report()
            self.assertEqual(report["cold_tail_reclaims"]["dropped"], 1)
            self.assertEqual(report["demand_reclaims_dropped"], 1)
            self.assertEqual(len(report["cold_tail_reclaims"]["rows"]), 256)
            self.assertEqual(report["cold_tail_values"]["stats"]["loss_calls"], 257)
            for key, value in TAIL_FIELDS.items():
                self.assertEqual(report[key], value)
            self.assertEqual("tail_reclaim_trace" in report, mode != "diagnostics_off")
            if mode != "diagnostics_off":
                self.assertEqual(report["tail_reclaim_trace"]["dropped"], 1)
            cache.clear()
            cleared = cache.report()
            self.assertEqual(cleared["cold_tail_reclaims"], dict(rows=[], dropped=0))
            self.assertEqual(cleared["demand_reclaims"], [])
            original = Cache.reclaim_record
            launcher.install(Cache, mode)
            self.assertIs(original, Cache.reclaim_record)
            with self.assertRaises(ValueError):
                launcher.install(Cache, "common_off" if mode != "common_off" else "baseline")

    def test_real_wraps_chain_trace_exclusive_and_discard_parent_attribution(self):
        for mode in ("baseline", "diagnostics_off"):
            clock = ManualClock()
            Cache, cold = fixture(clock)
            self.assertEqual(Cache.reclaim_record.__module__, __name__)
            profile = launcher.WholeCommonProfile(mode, lambda: clock.wall, lambda: clock.cpu)
            real_dict = dict
            def trace_dict(*args, **kwargs):
                clock.advance(6)
                return real_dict(*args, **kwargs)
            # Charge only the real tail launcher's row construction. Cold and
            # posterior use their own original globals. @wraps erased module
            # identity, so this also catches regression to module-based routing.
            launcher.install(Cache, mode, profile)
            cache = Cache()
            cache.records = {"a": record()}
            cache.select_reclaim_record(3)  # warmup excluded
            profile.reset()
            cache.on_node_split(None, cache.records["a"])
            selected = cache.select_reclaim_record(3)
            with patch.dict(confirmation.tail.__dict__, dict=trace_dict):
                self.assertEqual(cache.reclaim_record(selected, 3), "a")
            stages = profile.stages
            self.assertEqual(stages["tail_trace"]["calls"], int(mode == "baseline"))
            self.assertEqual(stages["tail_trace"]["exclusive_wall_ns"], 6 if mode == "baseline" else 0)
            self.assertEqual(stages["cold_trace"]["inclusive_wall_ns"], 30)
            self.assertEqual(stages["cold_trace"]["exclusive_wall_ns"], 8)
            self.assertEqual(stages["posterior_trace"]["inclusive_wall_ns"], 22)
            self.assertEqual(stages["posterior_trace"]["exclusive_wall_ns"], 0)
            self.assertEqual(stages["reclaim_execution"]["inclusive_wall_ns"], 22)
            self.assertEqual(stages["reclaim_execution"]["exclusive_wall_ns"], 20)
            self.assertEqual(stages["candidate_maintenance"]["inclusive_wall_ns"], 12)
            self.assertEqual(stages["candidate_maintenance"]["exclusive_wall_ns"], 0)
            for kind in ("split", "maintenance", "withdraw"):
                self.assertEqual(stages[f"{kind}_candidate_discard"]["calls"], 1)
                self.assertEqual(stages[f"{kind}_candidate_discard"]["exclusive_wall_ns"], 2)
            self.assertEqual(stages["reclaim_execution"]["max_wall_ns"], 22)
            self.assertEqual(stages["reclaim_execution"]["max_cpu_ns"], 11)
            self.assertEqual(profile.payload(0, False)["totals"]["exclusive_wall_ns"],
                             50 if mode == "baseline" else 44)
            self.assertEqual(cache.report()["cold_tail_reclaims"]["rows"][0]["freed_pages"], 9)

    def test_timer_exceptions_nested_maxima_and_phase_partition(self):
        clock = ManualClock()
        profile = launcher.WholeCommonProfile("baseline", lambda: clock.wall, lambda: clock.cpu)
        def child():
            clock.advance(10)
            raise ValueError("expected")
        child = profile.wrap(child, "valuation_loss")
        def parent():
            clock.advance(2)
            child()
        parent = profile.wrap(parent, "candidate_maintenance")
        profile.reset()
        with self.assertRaisesRegex(ValueError, "expected"):
            parent()
        self.assertEqual(profile.stack.get(), ())
        token = profile.boundary.set("stop")
        try:
            with self.assertRaises(ValueError):
                parent()
        finally:
            profile.boundary.reset(token)
        metrics = profile.stages["candidate_maintenance"]
        self.assertEqual(metrics["exclusive_wall_ns"], 4)
        self.assertEqual(metrics["inclusive_wall_ns"], 24)
        self.assertEqual(metrics["max_wall_ns"], 12)
        for name in ("during_requests", "control"):
            self.assertEqual(metrics["by_phase"][name]["exclusive_wall_ns"], 2)

    def test_control_window_dump_and_periodic_io_independent(self):
        for mode in ("baseline", "diagnostics_off", "report_io_off"):
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                Cache, _ = fixture()
                profile = launcher.WholeCommonProfile(mode)
                launcher.install(Cache, mode, profile)
                cache = Cache()
                base = fake_report_base(cache, output)
                hooks = base.budget.hooks
                original_snapshot = hooks.snapshot
                with patch.dict("os.environ", LIFECYCLE_OUTPUT=tmp), patch.object(launcher.atexit, "register"):
                    launcher.install_report_hooks(base, mode, profile)
                    cache.report()  # outside the control window
                    self.assertFalse(list(output.iterdir()))
                    hooks.Req("start").init_next_round_input()
                    for completed in (64, 128):
                        hooks.emit(dict(kind="span", completed=completed))
                        hooks.emit(dict(kind="inventory", snapshot=hooks.snapshot(None)))
                        hooks.flush()
                    self.assertFalse((output / "whole_common_profile_rank0.json").exists())
                    hooks.Req("stop").init_next_round_input()
                    profile_path = output / "whole_common_profile_rank0.json"
                    data = json.loads(profile_path.read_text())
                    self.assertTrue(data["interval"]["complete"])
                    self.assertEqual(data["policy"]["reclaim_policy"], "whole")
                    self.assertEqual(data["stages"]["report_sync_write"]["calls"], 3)
                    self.assertEqual(data["stages"]["report_sync_write"]["by_phase"]["during_requests"]["calls"], 0)
                    self.assertEqual(original_snapshot.call_count, 2 if mode == "report_io_off" else 4)
                    for command in ("start", "stop"):
                        payload = json.loads((output / f"memory_rank0_{command}.json").read_text())
                        self.assertEqual(payload["full_factor"]["tail_reclaim_stats"], {})
                    rows = [json.loads(line) for line in (output / "events_rank0.jsonl").read_text().splitlines()]
                    self.assertEqual(sum(row["kind"] == "inventory" for row in rows), 0 if mode == "report_io_off" else 2)
                    self.assertEqual(sum(row["kind"] == "span" for row in rows), 2)
                    for stage in data["stages"].values():
                        for field in ("calls", *launcher.METRICS):
                            self.assertEqual(stage[field], sum(stage["by_phase"][phase][field]
                                for phase in ("during_requests", "control")))
                    self.assertEqual(data["totals"]["exclusive_wall_ns"], sum(
                        stage["exclusive_wall_ns"] for stage in data["stages"].values()))
                    cache.report()
                    self.assertIsNone(profile.dump(output, 0))
                    self.assertEqual(json.loads(profile_path.read_text()), data)
                    hooks.Req("start").init_next_round_input()
                    self.assertEqual(profile.window, 2)
                    self.assertEqual(profile.stages["reclaim_execution"]["calls"], 0)
                    profile.dump(output, 0, complete=False)
                    self.assertFalse(json.loads(profile_path.read_text())["interval"]["complete"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
