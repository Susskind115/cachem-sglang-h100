"""CPU-only U6 parity checks for explicit planner control-flow boundaries."""

import ast
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
from pathlib import Path
import queue
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT / "main_lib/sglang"
SOURCE = REPO / "python/sglang/srt/mem_cache/convreplay_async_planner.py"
LEGACY = ROOT / "codex_coding/src/v0.1.20.62/launch_factor_aware_planner.py"
sys.path.insert(0, str(REPO / "python"))

from sglang.srt.mem_cache import convreplay_async_planner as worker_module
from sglang.srt.mem_cache.convreplay_online_planner import (
    ConvReplayOnlinePlanner, _OnlineFamily,
)
from sglang.srt.mem_cache.convreplay_unified_value import FactorCandidate, LayoutOption
from sglang.srt.mem_cache.full_factor import planner_runtime, runtime_plan_reuse


def legacy_boundaries(store, coverage, valid):
    """Load only reference functions, without launcher imports or monkeypatches."""
    names = {"prepare_snapshot", "validate_result", "accept"}
    functions = [node for node in ast.parse(LEGACY.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    for node in functions:
        node.decorator_list = []
    namespace = dict(
        time=time, MODE="factor", full=SimpleNamespace(STORE=store),
        hooks=SimpleNamespace(ENABLED=False), build_coverage=coverage,
        coverage_still_valid=valid, original_accept=Mock(),
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(LEGACY), "exec"), namespace)
    return namespace


def test_busy_pending_methods_match_git_baseline():
    baseline = subprocess.check_output(
        ["git", "-C", str(REPO), "show",
         "3bbf45a78:python/sglang/srt/mem_cache/convreplay_async_planner.py"],
        text=True,
    )

    def methods(source):
        cls = next(node for node in ast.parse(source).body
                   if isinstance(node, ast.ClassDef) and node.name == "AsyncABWorker")
        return {node.name: ast.dump(node, include_attributes=False) for node in cls.body
                if isinstance(node, ast.FunctionDef)}

    old, new = methods(baseline), methods(SOURCE.read_text())
    for name in ("submit", "_dispatch", "advance"):
        assert new[name] == old[name], name


@pytest.mark.parametrize("explicit", [False, True])
def test_spawn_target_and_busy_pending_contract(explicit):
    process = Mock()
    process.is_alive.return_value = True
    context = SimpleNamespace(Queue=queue.Queue, Process=Mock(return_value=process))
    target, config, cost_path = Mock(), object(), object()
    kwargs = {"worker_target": target} if explicit else {}
    with patch.object(worker_module.mp, "get_context", return_value=context) as spawn, \
            patch.object(worker_module.atexit, "register"):
        worker = worker_module.AsyncABWorker(config, cost_path, **kwargs)
    spawn.assert_called_once_with("spawn")
    context.Process.assert_called_once_with(
        target=target if explicit else worker_module._worker,
        args=(worker.requests, worker.results, config, cost_path),
        name="convreplay-ab-planner", daemon=True,
    )
    process.start.assert_called_once_with()
    assert (worker.busy, worker.pending, worker.submitted, worker.replaced) == (
        False, None, 0, 0)
    worker.submit("running")
    worker.submit("superseded")
    worker.submit("latest")
    assert worker.requests.get_nowait() == "running"
    assert worker.advance() is None
    assert (worker.busy, worker.pending, worker.submitted, worker.replaced) == (
        True, "latest", 1, 1)
    worker.results.put_nowait({"revision": 1})
    assert worker.advance() == {"revision": 1}
    assert worker.requests.get_nowait() == "latest"
    assert (worker.busy, worker.pending, worker.submitted, worker.replaced) == (
        True, None, 2, 1)
    worker.clear_pending()
    worker.results.put_nowait({"revision": 2})
    assert worker.advance() == {"revision": 2}
    assert (worker.busy, worker.pending) == (False, None)


def test_prepare_snapshot_matches_wrapper():
    store = object()
    prefixes = {"g": [1, 2, 3], "h": [4, 5]}
    job = dict(inputs={"g": (SimpleNamespace(current_prefix_limit=3), None),
                       "h": (SimpleNamespace(current_prefix_limit=1), None)},
               prefixes=prefixes, layouts={"g": (1,)}, epoch=2, revision=3,
               observed=5, budget=7)
    before = deepcopy(job)
    depths = {"g": 2}
    witnesses = {"g": dict(record_group="record", generation=4, depth=2)}
    coverage = Mock(side_effect=lambda *args: deepcopy((depths, witnesses)))
    legacy = legacy_boundaries(store, coverage, Mock())
    observer, worker = Mock(), object()
    runtime = SimpleNamespace(_full_factor_store=store, _async_worker=worker,
                              _deferix_observer=observer)
    with patch.object(planner_runtime, "build_coverage", coverage):
        expected = legacy["prepare_snapshot"](worker, job)
        actual = planner_runtime.prepare_snapshot(runtime, job)
    assert actual == expected and actual is not job
    assert job == before
    assert actual["prefixes"] is prefixes
    assert actual["factor_coverage"] == depths
    assert coverage.call_count == 2
    for call in coverage.call_args_list:
        assert call.args == (store, prefixes, {"g": 3, "h": 1})
    observer.planner_submit.assert_called_once()
    assert observer.planner_submit.call_args.args[:2] == (worker, actual)
    runtime._deferix_observer = None
    with patch.object(planner_runtime, "build_coverage", coverage):
        assert planner_runtime.prepare_snapshot(runtime, job) == expected


@pytest.mark.parametrize("result,valid", [
    (None, True), ({"error": "worker failed"}, False),
    ({"prefixes": {"g": [1]}, "coverage_witnesses": {"g": {}}}, True),
    ({"prefixes": {"g": [1]}, "coverage_witnesses": {"g": {}}}, False),
])
def test_validate_result_mutation_matches_wrapper(result, valid):
    store = object()
    check = Mock(return_value=valid)
    legacy = legacy_boundaries(store, Mock(), check)
    runtime = SimpleNamespace(_full_factor_store=store)
    old_result, new_result = deepcopy(result), deepcopy(result)
    expected = legacy["validate_result"](old_result)
    with patch.object(planner_runtime, "coverage_still_valid", check):
        actual = planner_runtime.validate_result(runtime, new_result)
    assert expected is old_result and actual is new_result
    assert actual == expected
    if result is None or "error" in result:
        check.assert_not_called()
    else:
        assert actual["coverage_stale"] is (not valid)
        assert check.call_count == 2
        for call in check.call_args_list:
            assert call.args == (store, result["coverage_witnesses"], result["prefixes"])


def test_stale_rejection_precedes_original_accept():
    legacy = legacy_boundaries(object(), Mock(), Mock())
    result = dict(coverage_stale=True, observed=4, revision=3)
    old = SimpleNamespace(async_stats=Counter(discarded=2), _async_observed=5)
    observer = Mock()
    observer.measure.side_effect = lambda name, callback, *args: callback(*args)
    new = SimpleNamespace(
        async_stats=Counter(discarded=2), _accept_async_runtime=Mock(),
        _deferix_runtime=SimpleNamespace(_deferix_observer=observer),
    )
    for _ in range(2):
        assert legacy["accept"](old, result) is None
        assert ConvReplayOnlinePlanner.accept_async(new, result) is None
        assert new.async_stats == old.async_stats
    assert new.async_stats["discarded"] == 4
    legacy["original_accept"].assert_not_called()
    new._accept_async_runtime.assert_not_called()
    assert observer.planner_accept.call_count == 2
    observer.planner_accept.assert_called_with(new, result, None)
    result["coverage_stale"] = False
    envelope = new._accept_async_runtime.return_value
    assert ConvReplayOnlinePlanner.accept_async(new, result) is envelope
    new._accept_async_runtime.assert_called_once_with(result)
    assert new.async_stats["discarded"] == 4


def test_explicit_reuse_matches_local_install_builds_and_invalidation(monkeypatch):
    # Identity hashing is outside this control-flow test; avoid native JIT loading.
    monkeypatch.setattr(
        "sglang.srt.mem_cache.convreplay_online_planner._prefix_hash",
        lambda tokens, length: hashlib.sha256(
            repr(tuple(tokens[:length])).encode("ascii")).hexdigest(),
    )
    class LegacyPlanner(ConvReplayOnlinePlanner):
        pass

    original_build = ConvReplayOnlinePlanner._build_unified_plan
    runtime_plan_reuse.install(LegacyPlanner)
    old = LegacyPlanner(policy="unified", enable_factors=True)
    new = ConvReplayOnlinePlanner(policy="unified", enable_factors=True,
                                 runtime_plan_reuse=True)
    plain = ConvReplayOnlinePlanner(policy="unified", enable_factors=True)
    group = _OnlineFamily(
        family_id="g", join_key="g", common_prefix=list(range(256)),
        endpoint_suffix_counts={(160, 16): 2, (192, 32): 3, (128, 64): 1},
    )
    selected = LayoutOption(
        states=(64, 128), factors=(FactorCandidate(128, 192, 4, (160, 192)),),
        resource_state_equivalents=2.5, score_ms=-4.25, baseline_active_tokens=500,
        layout_active_tokens=91.25, restore_ms=1.125, action_cost_ms=2.0,
        exploration_bonus_ms=0.0,
    )
    for planner in (old, new, plain):
        planner.families["g"] = deepcopy(group)
    for step in range(6):
        if step == 2:
            selected.score_ms, selected.layout_active_tokens = -1.7, 33
        if step == 3:
            old.invalidate_async()
            new.invalidate_async()
            assert not old._runtime_plan_reuse["groups"]
            assert not new._runtime_plan_reuse["groups"]
        if step == 5:
            selected.states = (64, 128, 192)
            selected.resource_state_equivalents = 3.5
        plans = []
        for planner in (old, new, plain):
            planner.generation = step
            plan = planner._build_unified_plan(planner.families["g"], deepcopy(selected))
            plan.validate()
            plans.append(asdict(plan))
        assert plans[0] == plans[1] == plans[2]
        assert runtime_plan_reuse.get_report(new) == runtime_plan_reuse.get_report(old)
    assert runtime_plan_reuse.get_report(new) == dict(
        hits=3, misses=3, builds=3, calls=6, cachedgroups=1)
    assert ConvReplayOnlinePlanner._build_unified_plan is original_build
