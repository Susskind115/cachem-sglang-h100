"""Stage4 static-only CPU S/C benchmark; main-agent serial timing only.

S is two complete pressure prepares, each followed by cancellation. C is one
no-pressure prepare. Both start with empty static seeds. Full restore B is
missing. This script never launches GPUs, E2E, or an automatic rerun.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from unittest.mock import patch

import benchmark_leaf_first_stage1 as statistics_support
import benchmark_physical_stage3 as diagnostics
import static_stage4_support as support

transaction = support.transaction
ROOT, SOURCE_DIR = transaction.ROOT, support.SOURCE_DIR
Config, ROUNDS = statistics_support.Config, statistics_support.ROUNDS
SCENARIOS = ("S", "C")
difference = statistics_support.difference
paired_metric = statistics_support.paired_metric
write_json = statistics_support.write_json
PHYSICAL_PREFIX = diagnostics.PHYSICAL_PREFIX
# Explicit implementation list from static_stage4_support; no stage3 runtime
# exception is inherited. All shared production dependencies must hash-match.
IMPLEMENTATION_PATHS = (SOURCE_DIR / "tree_factor_cache.py",
                        SOURCE_DIR / "reclaim_static_facts.py")
SHARED_PATHS = (support.CORE_PATH, *(SOURCE_DIR / name for name in (
    "reclaim_candidate_reuse.py", "reclaim_tree_facts.py", "tree_factor_facts.py",
    "factor_physical_eligibility.py", "factor_reclaim_value.py")))
NEW_SOURCES = ("reclaim_static_facts.py", "static_stage4_support.py",
               "test_static_stage4.py", "benchmark_static_stage4.py",
               "test_benchmark_static_stage4.py")
DYNAMIC_COUNTERS = ("value.snapshot_captures", "reclaim_fact_stats.reclaim_tree_captures",
                    "tree_stats.reclaim_candidate_dependency_checks",
                    "value.reclaim_shared_producer_captures",
                    "value.reclaim_shared_producer_record_checks")


def native_counts(cache):
    counts = statistics_support.native_counts(cache)
    manager = getattr(cache, "_reclaim_static_facts", None)
    if manager is not None:
        counts.update({"static." + key: value for key, value in manager.report().items()})
    return counts


def jsonable(value):
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if type(value) in (str, int, float, bool, type(None)):
        return value
    raise TypeError(f"non-scalar receipt: {type(value).__name__}")


def digest(value):
    return statistics_support.digest(jsonable(value))


def assert_scope_empty(cache):
    diagnostics.assert_scope_empty(cache)
    adapter = cache.value_adapter
    assert adapter._reclaim_record_cache is None, "scope-local record memo leaked"
    reuse = adapter._reclaim_reuse
    if reuse is not None:
        assert not reuse.active and reuse.validation is None, "dynamic proof leaked"


def assert_seed_empty(cache):
    manager = getattr(cache, "_reclaim_static_facts", None)
    if manager is not None:
        assert manager._seed is None, "static seed was prepaid or leaked"
        assert manager._depth == 0, "static scope leaked"
        assert manager._adapter_ref is None and manager._snapshot_ref is None


def build_sample(arm, scenario, config, parent_dir=support.DEFAULT_PARENT):
    if scenario not in SCENARIOS:
        raise ValueError("only fixed S/C scenarios are supported")
    fixture = support.build_fixture(
        arm, parent_dir, tail=True, groups=config.groups, rows=config.rows,
        seed=config.seed, pages=config.pages,
        tail_reclaim_headroom_pages=config.tail_reclaim_headroom_pages)
    try:
        cache = fixture.cache
        assert_scope_empty(cache)
        assert_seed_empty(cache)
        assert not cache.pending and not cache.leases and not cache.continuations
        assert cache.tail_reclaim_headroom_pages == 8
        assert cache.value_adapter.snapshot is None, "fixture prepaid dynamic capture"
        assert not cache.reclaim_fact_stats.get("reclaim_tree_captures", 0)
        assert not cache.tree_stats.get("reclaim_candidate_physical_cache_scans", 0)
        return fixture
    except BaseException:
        support.cleanup(fixture)
        raise


def execute(fixture, scenario, config, *, after_prepare=None, after_finish=None):
    """The entire call is timed, including state-dependent request metadata.

    Observation hooks are used only by untimed preflight. No seed preparation,
    explicit GC, randomized traversal, or scope warming occurs in this runner.
    """
    if scenario not in SCENARIOS:
        raise ValueError("only S/C")
    cache, geometry = fixture.cache, []
    for index in range(2 if scenario == "S" else 1):
        available = cache._available_capture_pages()
        pages = available + config.shortage if scenario == "S" else 1
        origin = 900000 + index * (config.pages * 16 + 1)
        request = transaction.fixtures.request(
            f"stage4-{scenario}-cold-{index}", pages * 16,
            origin=range(origin, origin + pages * 16))
        assert pages * 16 <= cache.slots.numel()
        cache.prepare([request])
        pending = cache.pending.get(request.rid)
        assert pending is not None, "prepare failed to reserve cold capture"
        assert len(pending.ref.pages) == pages and cache.pool.is_live(pending.ref)
        prepared_available = cache._available_capture_pages()
        row = dict(index=index, rid=request.rid, origin=origin,
                   available_before=available, requested_pages=pages,
                   available_after_prepare=prepared_available)
        if after_prepare is not None:
            after_prepare(index, request)
        # A receipt must never retain pending/ref objects across cancellation:
        # their release and any native seed pruning belong to this transaction.
        del pending
        if scenario == "S":
            cache.finish(request.rid)
            row["available_after_finish"] = cache._available_capture_pages()
            assert row["available_after_finish"] == prepared_available + pages
            assert request.rid not in cache.pending
            if after_finish is not None:
                after_finish(index)
        geometry.append(row)
        del request
    if scenario == "S":
        manager = getattr(cache, "_reclaim_static_facts", None)
        if manager is not None:
            manager.clear("benchmark_terminal")
    return geometry


def receipt(fixture, geometry, scenario):
    cache = fixture.cache
    assert_scope_empty(cache)
    assert not cache.leases and not cache.continuations
    if scenario == "S":
        assert not cache.pending
        pending = None
    else:
        item = cache.pending[geometry[0]["rid"]]
        pending = dict(tokens=item.tokens, generation=item.generation,
                       pages=len(item.ref.pages), readers=item.readers,
                       live=cache.pool.is_live(item.ref))
    return dict(state=transaction.state_signature(fixture), geometry=geometry,
                pending=pending, raw_slots=cache.slots.tolist(),
                gate_slots=cache.gate_slots.tolist(), cost_version=cache._cost_version)


def validate_sample(cache, scenario, arm, delta):
    assert_scope_empty(cache)
    # Reject degradation in either arm, including exact-type pool guard failure.
    for key, value in delta.items():
        if "unsupported" in key or "fallback_missing_proof" in key:
            assert value == 0, f"{arm}/{scenario}: {key}={value}"
    physical = {k.removeprefix(PHYSICAL_PREFIX): v for k, v in delta.items()
                if k.startswith(PHYSICAL_PREFIX)}
    if scenario == "S":
        assert delta.get("reclaim_fact_stats.reclaim_tree_captures", 0) >= 2
        assert delta.get("reclaim_fact_stats.reclaim_tree_reuse_captures", 0) > 0
        assert delta.get("value.snapshot_captures", 0) >= 2
        assert delta.get("tree_stats.reclaim_candidate_dependency_checks", 0) > 0
        for name in ("reclaim_shared_producer_captures", "reclaim_shared_local_reuses",
                     "reclaim_shared_cold_reuses"):
            assert delta.get("value." + name, 0) > 0, f"{arm}: native {name} missing"
        assert physical.get("subscriptions", 0) == physical.get("unsubscriptions", 0) == 2
        for name in ("hits", "scans", "events", "invalidated"):
            assert physical.get(name, 0) > 0, f"{arm}: physical cache {name} missing"
        assert physical.get("fallbacks", 0) == 0
        if arm == "C":
            assert delta.get("static.scopes", 0) == 2
            assert delta.get("static.seeded_scopes", 0) == 1
            assert delta.get("static.seeded_records", 0) > 0
            assert delta.get("static.hits", 0) == 1
            assert delta.get("static.topology_misses", 0) == 0
            assert delta.get("static.drop_benchmark_terminal", 0) == 1
            for key in ("seeds", "records", "owners", "edges", "tokens"):
                assert delta.get("static.retained_" + key, 0) == 0
        else:
            assert getattr(cache, "_reclaim_static_facts", None) is None
        assert_seed_empty(cache)
    else:
        assert delta.get("stats.reclaim_calls", 0) == 0
        assert delta.get("value.snapshot_captures", 0) == 0
        assert not any(physical.values()), "no-pressure control entered physical cache"
        assert_seed_empty(cache)
    return physical


@contextmanager
def freshness_trace(cache):
    """Observe native refresh/proof before score probes; never retain live seeds.

    Snapshot.token contains process-local identity() fields. Compare all frozen
    dynamic contents by semantic record keys instead, preserving row/order,
    READY data, semantic path evidence, and native fresh/reused sequencing.
    """
    adapter = cache.value_adapter
    original = adapter.refresh
    trace, previous = [], [None, None]

    def refresh():
        changed = original()
        snapshot = adapter.snapshot
        proof = adapter._reclaim_reuse.validation
        assert snapshot is not None and snapshot.reason is None
        assert proof is not None and proof.snapshot is snapshot
        if changed:
            assert snapshot is not previous[0] and proof is not previous[1]
            previous[:] = snapshot, proof
        record_rows = []
        for group, item in proof.records.items():
            record, frozen, start, stop, tree, node, edge = item
            assert tree is record.tree and node is record.node
            # An old static partition may retain withdrawn sibling edges.
            # Normalize its internal edge indices to the exact live path,
            # just as transaction receipts normalize allocator/node IDs.
            path = []
            while edge >= 0:
                value = proof.topology.edges[edge]
                path.append((value.start, value.stop, value.tokens))
                edge = value.parent
            record_rows.append((transaction.record_key(record), frozen.generation,
                                frozen.tokens, frozen.namespace, frozen.binding[1:],
                                start, stop, tuple(reversed(path))))
        trace.append(jsonable(dict(
            changed=changed, snapshot=dict(
                reason=snapshot.reason, demand_mass=snapshot.demand_mass,
                demand_rows=snapshot.demand_rows, ready_states=snapshot.ready_states,
                unavailable=snapshot.unavailable, costs=snapshot.costs,
                records=sorted([
                    (transaction.record_key(cache.records[r.group]), r.generation,
                     r.tokens, r.namespace, r.binding[1:], snapshot.rows_by_record[i])
                    for i, r in enumerate(snapshot.records)], key=repr)),
            proof=dict(local_checked=proof.local_checked, stable=proof.stable,
                       records=sorted(record_rows, key=repr)))))
        return changed

    with patch.object(adapter, "refresh", refresh):
        yield trace


def verify_scenario(scenario, config, parent_dir=support.DEFAULT_PARENT, *, evidence=None):
    """Fail before timing if freshness fix changes S snapshots/proofs/witnesses."""
    result = dict(semantic_parity=False, arms={})
    if evidence is not None:
        evidence[scenario] = result
    for arm in ("P", "C"):
        fixture = build_sample(arm, scenario, config, parent_dir)
        try:
            initial = transaction.state_signature(fixture)
            before = native_counts(fixture.cache)
            captures, steps, per_scope = [], [], []

            def after_prepare(index, request):
                captures.append(statistics_support.receipt(fixture, request))
                current = native_counts(fixture.cache)
                delta = difference(before if not per_scope else per_scope[-1]["cumulative"], current)
                per_scope.append(dict(index=index, cumulative=current, delta=delta))

            # Probes include cold witnesses and full loss details; native count
            # and timing runs below contain no probes or freshness wrappers.
            with freshness_trace(fixture.cache) as dynamic, \
                 support.stage8.traced(fixture, probes=True, oracle=False) as trace:
                geometry = execute(fixture, scenario, config, after_prepare=after_prepare,
                                   after_finish=lambda i: steps.append(transaction.state_signature(fixture)))
            delta = difference(before, native_counts(fixture.cache))
            validate_sample(fixture.cache, scenario, arm, delta)
            if scenario == "S":
                assert len(per_scope) == 2
                for row in per_scope:
                    assert row["delta"].get("value.snapshot_captures", 0) > 0
                    assert row["delta"].get(PHYSICAL_PREFIX + "hits", 0) > 0
            row = jsonable(dict(initial=initial, geometry=geometry, captures=captures,
                               finishes=steps, trace=support.stage8.semantic_trace(trace),
                               dynamic=dynamic, receipt=receipt(fixture, geometry, scenario),
                               native=delta, scopes=[r["delta"] for r in per_scope]))
            result["arms"][arm] = row
        finally:
            support.cleanup(fixture)
            assert_scope_empty(fixture.cache)
            assert_seed_empty(fixture.cache)
    p, c = result["arms"]["P"], result["arms"]["C"]
    for name in ("initial", "geometry", "captures", "finishes", "trace", "dynamic", "receipt"):
        support.stage8.equal(p[name], c[name], f"{scenario}: P/C {name}; stop before timing (no P-prime)")
    for name in DYNAMIC_COUNTERS:
        assert p["native"].get(name, 0) == c["native"].get(name, 0), f"dynamic work differs: {name}"
    result.update(semantic_parity=True, initial_sha256=digest(p["initial"]),
                  receipt_sha256=digest(p["receipt"]))
    return result


def observe_work(scenario, config, parent_dir=support.DEFAULT_PARENT, expected=None):
    result = {}
    for arm in ("P", "C"):
        fixture = build_sample(arm, scenario, config, parent_dir)
        try:
            if expected is not None:
                assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
            before = native_counts(fixture.cache)
            with diagnostics.diagnostic_work(fixture.cache) as counts:
                geometry = execute(fixture, scenario, config)
            delta = difference(before, native_counts(fixture.cache))
            counts.update(native=delta, physical_cache=validate_sample(fixture.cache, scenario, arm, delta))
            if expected is not None:
                assert digest(receipt(fixture, geometry, scenario)) == expected["receipt_sha256"]
                for name in DYNAMIC_COUNTERS:
                    assert delta.get(name, 0) == expected["arms"][arm]["native"].get(name, 0), name
            result[arm] = counts
        finally:
            support.cleanup(fixture)
            assert_seed_empty(fixture.cache)
    return result


def validate_source_hashes(live, frozen, *, generated_metadata=()):
    allowed = {str(ROOT / p): "implementation" for p in IMPLEMENTATION_PATHS}
    allowed.update({str(ROOT / SOURCE_DIR / n): "new" for n in NEW_SOURCES})
    changed = {}
    for path, actual in live.items():
        expected = frozen.get(path)
        if actual == expected:
            continue
        category = "generated_metadata" if path in generated_metadata else allowed.get(path)
        if category is None or (expected is None and category not in ("new", "generated_metadata")):
            raise ValueError(f"live dependency differs from frozen parent: {path}")
        changed[path] = dict(category=category, parent_sha256=expected, current_sha256=actual)
    return changed


def source_manifest(parent_dir=support.DEFAULT_PARENT):
    parent_dir = Path(parent_dir).resolve()
    manifest_path = parent_dir / "manifest.json"
    frozen = json.loads(manifest_path.read_text())["sources"]
    provenance = transaction.provenance()
    sources = {ROOT / relative for relative in provenance["sources_sha256"]}
    sources.update(ROOT / p for p in (*IMPLEMENTATION_PATHS, *SHARED_PATHS))
    sources.update(ROOT / SOURCE_DIR / n for n in NEW_SOURCES if (ROOT / SOURCE_DIR / n).is_file())
    live, parent, generated = {}, {}, []
    for path in sorted(sources):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.is_relative_to(parent_dir / "sources"):
            canonical = ROOT / path.relative_to(parent_dir / "sources")
            assert actual == frozen[str(canonical)], f"frozen parent drift: {path}"
            parent[str(canonical)] = actual
        else:
            live[str(path)] = actual
            if (str(path) not in frozen and path == ROOT / "main_lib/sglang/python/sglang/_version.py"
                    and path.read_text().startswith("# file generated by vcs-versioning")):
                generated.append(str(path))
    for relative in (SOURCE_DIR / "tree_factor_cache.py", *SHARED_PATHS):
        canonical = ROOT / relative
        saved = parent_dir / "sources" / relative
        actual = hashlib.sha256(saved.read_bytes()).hexdigest()
        assert actual == frozen[str(canonical)], f"frozen parent drift: {saved}"
        parent[str(canonical)] = actual
    return dict(native_provenance=provenance, parent_dir=str(parent_dir),
                parent_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                frozen_parent_sources_sha256=parent, candidate_sources_sha256=live,
                reviewed_changes=validate_source_hashes(live, frozen, generated_metadata=generated),
                parent_mode="frozen Tree only; hash-matched shared native pool/reuse/facts/value",
                type_gate="shared exact native pool type; only tree-facts local Tree lookup expanded")


def measurement_contract(config):
    return dict(config=dict(asdict(config), rounds=3, torch_threads=1, tail=True,
                            reclaim_context="reuse_candidates_eligible", control_request_pages=1),
                scenarios=SCENARIOS, round_order=ROUNDS, primary="S two complete scopes",
                transactions_per_sample=dict(S=2, C=1),
                timed_boundary="S: available+shortage request/metadata construction, prepare and finish twice, then terminal static seed discard; C: one request construction and prepare",
                clear_boundary="separate full cache.clear (plus pending cancellation for C); S seed was already discarded inside request block; not request latency",
                inclusive_boundary="request block plus final drain/clear; reported and screened for regression",
                fixture_build_timed=False, timed_instrumentation=False, timed_oracle=False,
                terminal_seed_discard="manager.clear('benchmark_terminal') inside S timer after second finish",
                warmup="none; empty static seed and no dynamic snapshot in every fresh fixture",
                workload="synthetic CPU mechanism fixture; not exact request replay", model=None,
                request_rate=None, automatic_reruns=False,
                gate=dict(comparison="stage3 frozen Tree P versus static-only stage4 C", primary="S",
                          metrics=("wall_ns", "thread_cpu_ns"), median_reduction_pct=10,
                          all_three_savings_positive=True, median_saving_gt="max(P range, C range)",
                          mechanism="two scopes; fewer topology and RecordSnapshot builds; fresh snapshot/proof/physical checks preserved",
                          controls="C and inclusive S/C cost: no regression beyond max arm range",
                          freshness="identical dynamic snapshot/proof/cost_version/witness sequence or stop",
                          B_missing_veto=True, automatic_e2e=False),
                B="complete restore timing missing; no A/C/L rerun", four_steps_complete=False)


def summarize(samples, semantics, counts):
    paired = {s: {m: paired_metric(samples, s, m) for m in (
        "wall_ns", "thread_cpu_ns", "clear_wall_ns", "clear_thread_cpu_ns",
        "inclusive_wall_ns", "inclusive_thread_cpu_ns")} for s in SCENARIOS}
    p, c = (counts["S"][arm]["native"] for arm in ("P", "C"))
    mechanism = (c.get("reclaim_fact_stats.reclaim_tree_full_builds", 0)
                 < p.get("reclaim_fact_stats.reclaim_tree_full_builds", 0)
                 and c.get("value.reclaim_record_snapshot_builds", 0)
                 < p.get("value.reclaim_record_snapshot_builds", 0))
    mechanism = (mechanism and c.get("static.seeded_scopes", 0) == 1
                 and c.get("static.hits", 0) == 1
                 and all(p.get(name, 0) == c.get(name, 0) > 0 for name in DYNAMIC_COUNTERS)
                 and all(counts["S"][arm]["physical_cache"].get("hits", 0) > 0
                         and counts["S"][arm]["physical_cache"].get("fallbacks", 0) == 0
                         for arm in ("P", "C")))
    semantic_pass = all(semantics[s]["semantic_parity"] for s in SCENARIOS)
    s_screen = all(paired["S"][m]["screen_pass"] for m in ("wall_ns", "thread_cpu_ns"))
    control = all(not paired["C"][m]["regression_exceeds_range"] for m in ("wall_ns", "thread_cpu_ns"))
    inclusive = all(not paired[s][m]["regression_exceeds_range"] for s in SCENARIOS
                    for m in ("inclusive_wall_ns", "inclusive_thread_cpu_ns"))
    return dict(paired=paired, semantic_pass=semantic_pass, mechanism_pass=mechanism,
                s_screen_pass=s_screen, control_no_observed_regression=control,
                inclusive_no_observed_regression=inclusive,
                sc_screen_pass=semantic_pass and mechanism and s_screen and control and inclusive,
                B=dict(status="timing_missing", complete_restore_coverage=False),
                four_steps_complete=False, recommend_e2e_trigger=False, automatic_e2e=False,
                ttft_claim=False, baseline="P: stage3 Tree; C: static seed only plus scope freshness guard",
                spc_state_only="matching CPU baseline missing; not substituted",
                B0="cumulative B0/C not measured", previous_deferix="P remeasured in each pair",
                reason="Static stage4 first version only; full restore B remains missing.",
                screening_limit="Three fixed pairs; range is a screening proxy, not statistical significance.")


def measure_sample(arm, scenario, config, expected, parent_dir=support.DEFAULT_PARENT):
    fixture = build_sample(arm, scenario, config, parent_dir)
    try:
        assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
        before = native_counts(fixture.cache)
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        geometry = execute(fixture, scenario, config)
        elapsed_cpu, elapsed_wall = time.thread_time_ns() - cpu, time.perf_counter_ns() - wall
        delta = difference(before, native_counts(fixture.cache))
        validate_sample(fixture.cache, scenario, arm, delta)
        assert digest(receipt(fixture, geometry, scenario)) == expected["receipt_sha256"]
        for name in DYNAMIC_COUNTERS:
            assert delta.get(name, 0) == expected["arms"][arm]["native"].get(name, 0), name
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        if scenario == "C":
            fixture.cache.finish(geometry[0]["rid"])
        fixture.cache.clear()
        clear_cpu, clear_wall = time.thread_time_ns() - cpu, time.perf_counter_ns() - wall
        fixture.assert_drained()
        assert_scope_empty(fixture.cache)
        assert_seed_empty(fixture.cache)
        return dict(arm=arm, scenario=scenario, wall_ns=elapsed_wall, thread_cpu_ns=elapsed_cpu,
                    clear_wall_ns=clear_wall, clear_thread_cpu_ns=clear_cpu,
                    inclusive_wall_ns=elapsed_wall + clear_wall,
                    inclusive_thread_cpu_ns=elapsed_cpu + clear_cpu,
                    geometry=geometry, native_counts=delta)
    finally:
        support.cleanup(fixture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent-dir", type=Path, default=support.DEFAULT_PARENT)
    parser.add_argument("--writers-closed", action="store_true",
                        help="main coordinator confirms all source writers are closed")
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
        for scenario in SCENARIOS:
            verify_scenario(scenario, config, args.parent_dir, evidence=raw["verification"])
            raw["counts"][scenario] = observe_work(scenario, config, args.parent_dir,
                                                   raw["verification"][scenario])
            write_json(args.output_dir / "raw.json", raw)
        before = source_manifest(args.parent_dir)
        write_json(args.output_dir / "source_manifest.json", before)
        # Preserve actual loaded parent code as well as the original snapshot.
        for label, key in (("frozen_parent_code", "frozen_parent_sources_sha256"),
                           ("candidate_code", "candidate_sources_sha256")):
            for filename in before[key]:
                relative = Path(filename).relative_to(ROOT)
                src = (args.parent_dir / "sources" / relative if label == "frozen_parent_code"
                       else Path(filename))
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
        if before != after:
            raise RuntimeError("sources/provenance changed during timing")
        summary = summarize(raw["samples"], raw["verification"], raw["counts"])
        write_json(args.output_dir / "summary.json", summary)
        raw["status"] = "complete_static_first_version_sc_only_B_missing"
        write_json(args.output_dir / "raw.json", raw)
        print(json.dumps(summary, indent=2))
    except BaseException as exc:
        raw.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(args.output_dir / "raw.json", raw)
        raise


if __name__ == "__main__":
    main()
