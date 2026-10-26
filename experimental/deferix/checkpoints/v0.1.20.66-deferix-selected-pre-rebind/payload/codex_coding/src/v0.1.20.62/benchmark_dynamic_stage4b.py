"""Stage4b fixed CPU S/C pairs; formal timing belongs to the coordinator.

P is static-stage4 plus freshness; C changes only reclaim_group_reuse.py.
The independent support module freezes the complete parent group helper.
No GPU, restore-B timing, E2E, L, capacity sweep, or automatic rerun.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from types import FunctionType

import benchmark_static_stage4 as static
import dynamic_stage4b_support as support

transaction = support.transaction
ROOT, SOURCE_DIR = static.ROOT, support.SOURCE_DIR
DEFAULT_PARENT = support.DEFAULT_PARENT
Config, ROUNDS, SCENARIOS = static.Config, static.ROUNDS, static.SCENARIOS
difference, paired_metric, write_json = static.difference, static.paired_metric, static.write_json
statistics_support = static.statistics_support
PHYSICAL_PREFIX = static.PHYSICAL_PREFIX
IMPLEMENTATION_PATHS = (SOURCE_DIR / "reclaim_group_reuse.py",)
SHARED_PATHS = (*static.SHARED_PATHS, SOURCE_DIR / "tree_factor_cache.py",
                SOURCE_DIR / "reclaim_static_facts.py", *IMPLEMENTATION_PATHS)
NEW_SOURCES = ("dynamic_stage4b_support.py", "test_dynamic_stage4b.py",
               "benchmark_dynamic_stage4b.py", "test_benchmark_dynamic_stage4b.py")
DYNAMIC_COUNTERS = static.DYNAMIC_COUNTERS
jsonable, digest = static.jsonable, static.digest
native_counts = static.native_counts
assert_seed_empty = static.assert_seed_empty
execute, receipt, freshness_trace = static.execute, static.receipt, static.freshness_trace


def assert_scope_empty(cache):
    static.assert_scope_empty(cache)
    reuse = cache.value_adapter._reclaim_reuse
    if reuse is not None:
        assert not reuse.groups and not reuse.validation_memo and reuse.sources is None
        memo = getattr(reuse, "service_memo", None)
        if memo is not None:
            assert memo.owner is None and memo.fields is None and not memo.entries
            assert memo.limit == 0 and memo.stats is None, "service memo leaked"


def _reuse(function):
    """Reuse stage4 runners with this module's fixture and validation bindings."""
    defaults = tuple(DEFAULT_PARENT if isinstance(v, Path) and v == static.support.DEFAULT_PARENT
                     else v for v in (function.__defaults__ or ()))
    result = FunctionType(function.__code__, globals(), function.__name__,
                          defaults or None, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


_build_sample = _reuse(static.build_sample)


def build_sample(arm, scenario, config, parent_dir=DEFAULT_PARENT):
    fixture = _build_sample(arm, scenario, config, parent_dir)
    try:
        assert fixture.cache.value_adapter._reclaim_reuse is None, "group initialization prepaid"
        assert fixture.stage4b_arm == arm, "wrong parent fixture"
        return fixture
    except BaseException:
        support.cleanup(fixture)
        raise


def validate_sample(cache, scenario, arm, delta):
    # Both arms have the same native static seed and freshness implementation.
    physical = static.validate_sample(cache, scenario, "C", delta)
    if scenario == "S":
        for name in ("reclaim_reuse_group_hits", "reclaim_reuse_group_misses",
                     "reclaim_reuse_groups_rebuilt"):
            assert delta.get("value." + name, 0) > 0, f"{arm}: group reuse missing: {name}"
        memo = {name: delta.get("value.reclaim_reuse_service_" + name, 0)
                for name in ("queries", "hits", "misses", "scans")}
        if arm == "C":
            assert all(value > 0 for value in memo.values()), "service memo not exercised"
            assert memo["queries"] == memo["hits"] + memo["misses"]
        else:
            assert not any(memo.values()), "parent entered candidate memo"
    return physical


def assert_dynamic_work_equal(parent, candidate):
    """Every native check/capture stays present, including newly added checks."""
    names = set(DYNAMIC_COUNTERS)
    names.update(k for k in parent.keys() | candidate.keys()
                 if not k.startswith("value.reclaim_reuse_service_")
                 and any(word in k for word in ("check", "capture", "validation")))
    for name in sorted(names):
        assert parent.get(name, 0) == candidate.get(name, 0), f"dynamic work differs: {name}"


_verify_scenario = _reuse(static.verify_scenario)


def verify_scenario(scenario, config, parent_dir=DEFAULT_PARENT, *, evidence=None):
    result = _verify_scenario(scenario, config, parent_dir, evidence=evidence)
    p, c = (result["arms"][arm] for arm in ("P", "C"))
    try:
        assert_dynamic_work_equal(p["native"], c["native"])
        assert len(p["scopes"]) == len(c["scopes"])
        for left, right in zip(p["scopes"], c["scopes"]):
            assert_dynamic_work_equal(left, right)
    except BaseException:
        result["semantic_parity"] = False
        raise
    return result


@contextmanager
def service_calls(cache):
    """Count actual native calls without replacing _service or its identity."""
    adapter = cache.value_adapter
    original, previous = adapter._service, sys.getprofile()
    counts = dict(calls=0, group_rows_calls=0)

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is original.__code__:
            counts["calls"] += 1
            caller = frame.f_back
            while caller is not None:
                if (caller.f_code.co_name == "calculate_group_rows"
                        and Path(caller.f_code.co_filename).name == "reclaim_group_reuse.py"):
                    counts["group_rows_calls"] += 1
                    break
                caller = caller.f_back
        if previous is not None:
            previous(frame, event, arg)

    sys.setprofile(profile)
    try:
        yield counts
    finally:
        sys.setprofile(previous)
        assert adapter._service is original, "service function identity changed"


def observe_work(scenario, config, parent_dir=DEFAULT_PARENT, expected=None):
    result = {}
    for arm in ("P", "C"):
        fixture = build_sample(arm, scenario, config, parent_dir)
        try:
            if expected is not None:
                assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
            before = native_counts(fixture.cache)
            with service_calls(fixture.cache) as calls:
                geometry = execute(fixture, scenario, config)
            delta = difference(before, native_counts(fixture.cache))
            physical = validate_sample(fixture.cache, scenario, arm, delta)
            if expected is not None:
                assert digest(receipt(fixture, geometry, scenario)) == expected["receipt_sha256"]
                assert_dynamic_work_equal(expected["arms"][arm]["native"], delta)
            result[arm] = dict(native=delta, physical_cache=physical, original_service=calls)
        finally:
            support.cleanup(fixture)
            assert_scope_empty(fixture.cache)
            assert_seed_empty(fixture.cache)
    assert_dynamic_work_equal(result["P"]["native"], result["C"]["native"])
    if scenario == "S":
        p, c = result["P"]["original_service"], result["C"]["original_service"]
        n = result["C"]["native"]
        assert p["group_rows_calls"] == n["value.reclaim_reuse_service_queries"]
        assert c["group_rows_calls"] == n["value.reclaim_reuse_service_misses"]
        assert p["calls"] - c["calls"] == n["value.reclaim_reuse_service_hits"]
    return result


validate_source_hashes = _reuse(static.validate_source_hashes)
source_manifest = _reuse(static.source_manifest)
_measure_sample = _reuse(static.measure_sample)


def assert_sources_unchanged(before, after, *, allow_loaded_additions=False):
    """Preflight may import hash-matched code, but cannot change earlier code."""
    for key in ("candidate_sources_sha256", "frozen_parent_sources_sha256"):
        old, new = before[key], after[key]
        if not allow_loaded_additions:
            assert old.keys() == new.keys(), "loaded source set changed during timing"
        for path, value in old.items():
            assert new.get(path) == value, f"source changed: {path}"
    assert before["parent_manifest_sha256"] == after["parent_manifest_sha256"]
    if not allow_loaded_additions:
        assert before == after, "sources/provenance changed during timing"


def measure_sample(arm, scenario, config, expected, parent_dir=DEFAULT_PARENT):
    result = _measure_sample(arm, scenario, config, expected, parent_dir)
    assert_dynamic_work_equal(expected["arms"][arm]["native"], result["native_counts"])
    return result


def measurement_contract(config):
    contract = static.measurement_contract(config)
    contract["gate"].update(
        comparison="frozen static-stage4+freshness P versus exact service-number memo C",
        mechanism="fewer original _service calls in calculate_group_rows; identical dynamic checks, native tree/physical/static/group reuse in both arms")
    contract.update(runtime_allowlist=[str(p) for p in IMPLEMENTATION_PATHS],
                    parent_mode="independent P/C native fixtures; only complete parent group helper frozen",
                    diagnostic="untimed sys.setprofile on original _service code; no function replacement")
    return contract


def summarize(samples, semantics, counts):
    paired = {s: {m: paired_metric(samples, s, m) for m in (
        "wall_ns", "thread_cpu_ns", "clear_wall_ns", "clear_thread_cpu_ns",
        "inclusive_wall_ns", "inclusive_thread_cpu_ns")} for s in SCENARIOS}
    p, c = (counts["S"][arm] for arm in ("P", "C"))
    mechanism = (0 < c["original_service"]["group_rows_calls"]
                 < p["original_service"]["group_rows_calls"]
                 and c["original_service"]["calls"] < p["original_service"]["calls"]
                 and (p["original_service"]["calls"] - p["original_service"]["group_rows_calls"]
                      == c["original_service"]["calls"] - c["original_service"]["group_rows_calls"]))
    for arm in ("P", "C"):
        n, physical = counts["S"][arm]["native"], counts["S"][arm]["physical_cache"]
        mechanism = (mechanism and n.get("static.seeded_scopes", 0) == 1
                     and n.get("static.hits", 0) == 1
                     and n.get("static.drop_benchmark_terminal", 0) == 1
                     and physical.get("hits", 0) > 0 and physical.get("fallbacks", 0) == 0
                     and n.get("reclaim_fact_stats.reclaim_tree_reuse_captures", 0) > 0
                     and n.get("value.reclaim_reuse_group_hits", 0) > 0)
    try:
        assert_dynamic_work_equal(p["native"], c["native"])
    except AssertionError:
        mechanism = False
    semantic_pass = all(semantics[s]["semantic_parity"] for s in SCENARIOS)
    screen = all(paired["S"][m]["screen_pass"] for m in ("wall_ns", "thread_cpu_ns"))
    control = all(not paired["C"][m]["regression_exceeds_range"]
                  for m in ("wall_ns", "thread_cpu_ns"))
    inclusive = all(not paired[s][m]["regression_exceeds_range"] for s in SCENARIOS
                    for m in ("inclusive_wall_ns", "inclusive_thread_cpu_ns"))
    return dict(paired=paired, semantic_pass=semantic_pass, mechanism_pass=bool(mechanism),
                s_screen_pass=screen, control_no_observed_regression=control,
                inclusive_no_observed_regression=inclusive,
                sc_screen_pass=semantic_pass and mechanism and screen and control and inclusive,
                B=dict(status="timing_missing", complete_restore_coverage=False),
                four_steps_complete=False, recommend_e2e_trigger=False, automatic_e2e=False,
                ttft_claim=False, baseline="P: static-stage4 plus freshness; C: exact service memo only",
                spc_state_only="matching CPU baseline missing; not substituted",
                B0="cumulative B0/C not measured", previous_deferix="P remeasured in each pair",
                reason="Stage4b S/C only; complete restore B remains missing.",
                screening_limit="Three fixed pairs; range is a screening proxy, not statistical significance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent-dir", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--writers-closed", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU only: set CUDA_VISIBLE_DEVICES=''")
    if not args.writers_closed or threading.current_thread() is not threading.main_thread():
        parser.error("formal timing requires closed writers and the coordinator main thread")
    transaction.fixtures.torch.set_num_threads(1)
    config = Config()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw = dict(measurement_contract(config), status="preflight", samples=[], verification={}, counts={})
    write_json(args.output_dir / "raw.json", raw)
    try:
        support.load_parent_group(args.parent_dir)
        initial = source_manifest(args.parent_dir)
        write_json(args.output_dir / "source_manifest_preflight.json", initial)
        for scenario in SCENARIOS:
            verify_scenario(scenario, config, args.parent_dir, evidence=raw["verification"])
            raw["counts"][scenario] = observe_work(scenario, config, args.parent_dir,
                                                   raw["verification"][scenario])
            write_json(args.output_dir / "raw.json", raw)
        # Imports can be lazy; helper construction still occurs in every scope.
        before = source_manifest(args.parent_dir)
        assert_sources_unchanged(initial, before, allow_loaded_additions=True)
        write_json(args.output_dir / "source_manifest.json", before)
        for label, key in (("frozen_parent_code", "frozen_parent_sources_sha256"),
                           ("candidate_code", "candidate_sources_sha256")):
            for filename in before[key]:
                relative = Path(filename).relative_to(ROOT)
                src = args.parent_dir / "sources" / relative if label == "frozen_parent_code" else Path(filename)
                dst = args.output_dir / label / relative
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        raw["status"] = "timing"
        for index, arms in enumerate(ROUNDS):
            for scenario in SCENARIOS:
                for arm in arms:
                    sample = measure_sample(arm, scenario, config, raw["verification"][scenario], args.parent_dir)
                    raw["samples"].append(dict(sample, round=index))
                    write_json(args.output_dir / "raw.json", raw)
        after = source_manifest(args.parent_dir)
        write_json(args.output_dir / "source_manifest_after.json", after)
        assert_sources_unchanged(before, after)
        summary = summarize(raw["samples"], raw["verification"], raw["counts"])
        write_json(args.output_dir / "summary.json", summary)
        raw["status"] = "complete_dynamic_stage4b_sc_only_B_missing"
        write_json(args.output_dir / "raw.json", raw)
        print(json.dumps(summary, indent=2))
    except BaseException as exc:
        raw.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(args.output_dir / "raw.json", raw)
        raise


if __name__ == "__main__":
    main()
