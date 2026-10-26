"""Fixed serial stage3 CPU A/C/L pairs; only the main agent runs main().

A/C use complete prepare. L is one fixed scope-local lifecycle transaction,
not restore B. Fixture construction, oracles and diagnostics are untimed.
No GPU, E2E launch, automatic reruns, or TTFT inference.
"""

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import benchmark_leaf_first_stage1 as statistics_support
import physical_stage3_support as support

transaction = support.transaction
ROOT = transaction.ROOT
SOURCE_DIR = Path("codex_coding/src/v0.1.20.62")
Config = statistics_support.Config
ROUNDS = statistics_support.ROUNDS
SCENARIOS = ("A", "C", "L")
paired_metric = statistics_support.paired_metric
native_counts = statistics_support.native_counts
difference = statistics_support.difference
digest = statistics_support.digest
write_json = statistics_support.write_json
PHYSICAL_PREFIX = "tree_stats.reclaim_candidate_physical_cache_"
RUNTIME_PATHS = (SOURCE_DIR / "tree_factor_cache.py",
                 SOURCE_DIR / "reclaim_candidate_reuse.py", support.CORE_PATH)
NEW_SOURCES = ("factor_physical_eligibility.py", "physical_stage3_support.py",
               "test_physical_stage3.py", "test_factor_pool_events.py",
               "benchmark_physical_stage3.py",
               "test_benchmark_physical_stage3.py")
REVIEWED_INSTRUMENTATION = ("test_reclaim_candidate_eligibility.py",
                            "leaf_first_stage1_support.py")


def assert_scope_empty(cache):
    reuse = cache._reclaim_candidate_reuse
    assert not reuse.active, "candidate scope prepaid or leaked"
    assert not reuse.records and reuse.partition is None
    frontier = reuse.frontier
    if frontier is not None:
        assert not frontier._built and not frontier._members and not frontier._leaves
        assert not frontier._children and not frontier._order
    physical = getattr(reuse, "physical", None)
    if physical is not None:
        assert physical._depth == 0 and physical._pool is None
        assert not physical._entries and not physical._pages and not physical._refs
        assert not physical._dirty and not physical._all_dirty
    assert not getattr(cache.pool, "_mutation_observers", ()), "observer leaked"
    assert cache._reclaim_tree_facts is None
    assert not cache.value_adapter.use_reclaim_group_reuse


def build_sample(arm, scenario, config, parent_dir=support.DEFAULT_PARENT):
    if scenario not in SCENARIOS:
        raise ValueError("only fixed A/C/L transactions are supported")
    fixture = support.build_fixture(
        arm, parent_dir, tail=True, groups=config.groups, rows=config.rows,
        seed=config.seed, pages=config.pages,
        tail_reclaim_headroom_pages=config.tail_reclaim_headroom_pages)
    try:
        cache = fixture.cache
        assert_scope_empty(cache)
        assert cache.tail_reclaim_headroom_pages == 8
        assert not cache.tree_stats.get("reclaim_candidate_frontier_builds", 0)
        assert not cache.tree_stats.get("reclaim_candidate_physical_cache_scans", 0)
        available = cache._available_capture_pages()
        if scenario == "L":
            # Choose one stable canonical leaf before timing, without building
            # eligibility or reverse indexes. Alias publication remains timed.
            record = next(r for r in cache._node_records.values() if cache._factor_leaf(r))
            return fixture, record, dict(initial_available_pages=available,
                                         record=transaction.record_key(record),
                                         alias_pages=len(record.ref.pages))
        pages = available + config.shortage if scenario == "A" else 1
        request = transaction.fixtures.request(
            "stage3-new-cold", pages * 16,
            origin=range(900000, 900000 + pages * 16))
        assert pages * 16 <= cache.slots.numel()
        assert request.rid not in cache.pending
        return fixture, request, dict(initial_available_pages=available, requested_pages=pages)
    except BaseException:
        support.cleanup(fixture)
        raise


def execute(fixture, subject, scenario):
    cache = fixture.cache
    if scenario in ("A", "C"):
        cache.prepare([subject])
    elif scenario == "L":
        with cache.reclaim_scope():
            cache._maintain_candidates()
            ref = subject.ref
            alias = cache.pool.publish_page_view(cache._descriptor(
                subject.tokens, ref.source.token_length, ref.stop.token_length,
                "stage3-alias"), ref.pages)
            acquired = False
            try:
                cache.pool.acquire(alias)
                acquired = True
                cache.pool.release_reader(alias)
                acquired = False
            finally:
                try:
                    if acquired:
                        cache.pool.release_reader(alias)
                finally:
                    cache.pool.retire_shared(alias)
            # Include a native valuation recapture in both arms, so L also
            # verifies the genuine tree-fact reuse path on its second pass.
            cache.value_adapter.coverage_changed()
            cache._maintain_candidates()
    else:
        raise ValueError("unknown scenario")


def receipt(fixture, subject, scenario):
    assert_scope_empty(fixture.cache)
    if scenario != "L":
        return statistics_support.receipt(fixture, subject)
    cache = fixture.cache
    assert not cache.pending and not cache.leases and not cache.continuations
    return dict(state=transaction.state_signature(fixture),
                candidates=support.stage8.ranked(cache))


def assert_lifecycle_cleanup(before, after):
    expected = deepcopy(before)
    # This cumulative native counter records the one alias that was retired;
    # all live ownership, payload, capacity and reader fields must match.
    expected["memory"]["retired_chains"] += 1
    assert expected == after, "L leaked alias ownership/readers or changed live state"


def validate_sample(cache, scenario, arm, delta):
    """Run outside timing on every sample, including the no-pressure control."""
    assert_scope_empty(cache)
    assert delta.get("reclaim_fact_stats.reclaim_tree_unsupported_captures", 0) == 0
    assert delta.get("tree_stats.reclaim_candidate_full_fallback_unsupported_adapter", 0) == 0
    physical = {key.removeprefix(PHYSICAL_PREFIX): value for key, value in delta.items()
                if key.startswith(PHYSICAL_PREFIX)}
    if scenario in ("A", "L"):
        assert delta.get("reclaim_fact_stats.reclaim_tree_reuse_captures", 0) > 0
        assert delta.get("tree_stats.reclaim_candidate_dependency_checks", 0) > 0
        if arm == "C":
            assert cache._reclaim_candidate_reuse.physical is not None
            assert physical.get("subscriptions", 0) == physical.get("unsubscriptions", 0) == 1
            assert physical.get("scans", 0) > 0 and physical.get("events", 0) > 0
            assert physical.get("invalidated", 0) > 0
            assert physical.get("fallbacks", 0) == 0
        else:
            assert getattr(cache._reclaim_candidate_reuse, "physical", None) is None
            assert not physical
    else:
        assert delta.get("stats.reclaim_calls", 0) == 0
        assert delta.get("reclaim_fact_stats.reclaim_tree_reuse_captures", 0) == 0
        assert not any(physical.values()), "control unexpectedly activated physical cache"
    return physical


@contextmanager
def lifecycle_trace(fixture):
    trace = []
    original = fixture.cache._maintain_candidates

    def maintain():
        original()
        trace.append(dict(candidates=support.stage8.ranked(fixture.cache),
                          state=transaction.state_signature(fixture)))

    with patch.object(fixture.cache, "_maintain_candidates", maintain):
        yield trace


def verify_scenario(scenario, config, parent_dir=support.DEFAULT_PARENT):
    initial, traces, receipts, geometries = [], [], [], []
    with ExitStack() as stack:
        for arm in ("P", "C"):
            fixture, subject, geometry = build_sample(arm, scenario, config, parent_dir)
            stack.callback(support.cleanup, fixture)
            initial.append(transaction.state_signature(fixture))
            geometries.append(geometry)
            before = native_counts(fixture.cache)
            context = (lifecycle_trace(fixture) if scenario == "L" else
                       support.stage8.traced(fixture, probes=False, oracle=False))
            with context as trace:
                execute(fixture, subject, scenario)
            delta = difference(before, native_counts(fixture.cache))
            validate_sample(fixture.cache, scenario, arm, delta)
            traces.append(trace if scenario == "L" else support.stage8.semantic_trace(trace))
            receipts.append(receipt(fixture, subject, scenario))
            if scenario == "A":
                assert len(trace) >= 2 and delta["stats.reclaim_calls"] >= 2
            elif scenario == "C":
                assert not trace
            else:
                assert len(trace) == 2
                assert_lifecycle_cleanup(initial[-1], receipts[-1]["state"])
        assert initial[0] == initial[1], "P/C initial state mismatch"
        assert geometries[0] == geometries[1], "P/C geometry mismatch"
        assert traces[0] == traces[1], "P/C scores/order/lifecycle mismatch"
        assert receipts[0] == receipts[1], "P/C final state mismatch"
    return dict(semantic_parity=True, geometry=geometries[0],
                initial_sha256=digest(initial[0]), trace_sha256=digest(traces[0]),
                semantic_trace=traces[0], receipt_sha256=digest(receipts[0]))


def _codes(obj, names=None):
    values = vars(type(obj)).values() if names is None else (getattr(type(obj), n, None) for n in names)
    return {value.__code__ for value in values if hasattr(value, "__code__")}


@contextmanager
def diagnostic_work(cache):
    """Observe actual reads; stack ancestry covers P._eligible and C helpers.

    Dictionary proxies exist only inside synchronous read-only calls. The
    mandatory execution recheck (_check_retire_shared) is counted with Python
    call events, including retire_shared's internal call. Its page reads are
    uninstrumented. Pool write methods and support-gate identities stay native.
    """
    reuse = cache._reclaim_candidate_reuse
    entry_codes = _codes(reuse, ("maintain", "_eligible", "_scan_physical"))
    physical = getattr(reuse, "physical", None)
    if physical is not None:
        entry_codes |= _codes(physical)
    proof_codes = _codes(reuse, ("_proof",))
    execution_codes = _codes(cache, ("reclaim_record", "select_reclaim_record", "_select_tail"))
    buckets = ("maintenance_entry", "execution_recheck", "proof", "other")
    counts = dict(pages={name: dict(calls=0, page_visits=0, cache_ref_reads=0,
                                   reader_ref_reads=0) for name in buckets},
                  can_retire={name: dict(calls=0, cache_ref_reads=0, reader_ref_reads=0)
                              for name in buckets},
                  retire_checks={name: dict(calls=0) for name in buckets},
                  proof=dict(calls=0, input_records=0))

    def origin(frame=None):
        if frame is None:
            frame = sys._getframe(2)
        while frame is not None:
            if frame.f_code in proof_codes:
                return "proof"
            if frame.f_code in entry_codes:
                return "maintenance_entry"
            if frame.f_code in execution_codes:
                return "execution_recheck"
            frame = frame.f_back
        return "other"

    def observed(original, family, *, page_count=False):
        def wrapper(*args, **kwargs):
            bucket = counts[family][origin()]
            bucket["calls"] += 1

            class Reads(dict):
                def __init__(self, source, name):
                    super().__init__(source)
                    self.name = name

                def __getitem__(self, key):
                    bucket[self.name] += 1
                    return super().__getitem__(key)

            before = bucket["cache_ref_reads"]
            with patch.object(cache.pool, "_cache_refs", Reads(cache.pool._cache_refs, "cache_ref_reads")), \
                 patch.object(cache.pool, "_reader_refs", Reads(cache.pool._reader_refs, "reader_ref_reads")):
                try:
                    return original(*args, **kwargs)
                finally:
                    if page_count:
                        bucket["page_visits"] += bucket["cache_ref_reads"] - before
        return wrapper

    original_proof = reuse._proof

    def proof(records, *args, **kwargs):
        counts["proof"]["calls"] += 1
        counts["proof"]["input_records"] += len(records)
        return original_proof(records, *args, **kwargs)

    retire_codes = _codes(cache.pool, ("_check_retire_shared",))
    previous_profile = sys.getprofile()

    def profile(frame, event, arg):
        if event == "call" and frame.f_code in retire_codes:
            counts["retire_checks"][origin(frame.f_back)]["calls"] += 1
        if previous_profile is not None:
            previous_profile(frame, event, arg)

    with patch.object(cache, "_reclaim_pages", observed(cache._reclaim_pages, "pages", page_count=True)), \
         patch.object(cache.pool, "can_retire_shared", observed(cache.pool.can_retire_shared, "can_retire")), \
         patch.object(reuse, "_proof", proof):
        sys.setprofile(profile)
        try:
            yield counts
        finally:
            sys.setprofile(previous_profile)


def observe_work(scenario, config, parent_dir=support.DEFAULT_PARENT, expected=None):
    result = {}
    for arm in ("P", "C"):
        fixture, subject, _ = build_sample(arm, scenario, config, parent_dir)
        try:
            if expected is not None:
                assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
            before = native_counts(fixture.cache)
            with diagnostic_work(fixture.cache) as counts:
                execute(fixture, subject, scenario)
            delta = difference(before, native_counts(fixture.cache))
            counts["physical_cache"] = validate_sample(fixture.cache, scenario, arm, delta)
            counts["native"] = delta
            counts["proof"]["record_visits"] = delta.get("tree_stats.reclaim_candidate_dependency_checks", 0)
            if expected is not None:
                assert digest(receipt(fixture, subject, scenario)) == expected["receipt_sha256"]
            result[arm] = counts
        finally:
            support.cleanup(fixture)
    if scenario in ("A", "L"):
        for arm in ("P", "C"):
            assert result[arm]["pages"]["maintenance_entry"]["calls"] > 0, "missed maintenance helper"
        c = result["C"]
        assert c["pages"]["maintenance_entry"]["calls"] == c["physical_cache"]["scans"]
        assert c["pages"]["maintenance_entry"]["page_visits"] == c["physical_cache"]["page_visits"]
        assert c["can_retire"]["maintenance_entry"]["calls"] == c["physical_cache"]["can_retire_calls"]
    return result


def validate_source_hashes(live, frozen, *, generated_metadata=()):
    allowed = {str(ROOT / path): "runtime" for path in RUNTIME_PATHS}
    allowed.update({str(ROOT / SOURCE_DIR / name): "new" for name in NEW_SOURCES})
    allowed.update({str(ROOT / SOURCE_DIR / name): "reviewed_instrumentation"
                    for name in REVIEWED_INSTRUMENTATION})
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
    sources.update(ROOT / path for path in RUNTIME_PATHS)
    sources.update(ROOT / SOURCE_DIR / name for name in
                   ("factor_physical_eligibility.py", "physical_stage3_support.py",
                    "benchmark_physical_stage3.py", "test_benchmark_physical_stage3.py"))
    live, parent, generated_metadata = {}, {}, []
    for path in sorted(sources):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.is_relative_to(parent_dir / "sources"):
            canonical = ROOT / path.relative_to(parent_dir / "sources")
            if actual != frozen.get(str(canonical)):
                raise ValueError(f"loaded frozen parent hash mismatch: {path}")
            parent[str(canonical)] = actual
        else:
            live[str(path)] = actual
            if (str(path) not in frozen
                    and path == ROOT / "main_lib/sglang/python/sglang/_version.py"
                    and path.read_text().startswith("# file generated by vcs-versioning")):
                generated_metadata.append(str(path))
    for relative in RUNTIME_PATHS:
        canonical = ROOT / relative
        copy = parent_dir / "sources" / relative
        actual = hashlib.sha256(copy.read_bytes()).hexdigest()
        if actual != frozen.get(str(canonical)):
            raise ValueError(f"frozen parent hash mismatch: {copy}")
        parent[str(canonical)] = actual
    return dict(native_provenance=provenance, parent_dir=str(parent_dir),
                parent_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                frozen_parent_sources_sha256=parent, candidate_sources_sha256=live,
                reviewed_changes=validate_source_hashes(live, frozen, generated_metadata=generated_metadata),
                parent_mode="independently frozen tree/reuse/base and physical core pools; shared data types",
                type_gate="tree_factor_facts module-local lookup accepts both genuine tree classes")


def measurement_contract(config):
    return dict(config=dict(asdict(config), tail=True, reclaim_context="reuse_candidates_eligible",
                            control_request_pages=1, rounds=3, torch_threads=1,
                            transactions_per_sample=1),
                scenarios=SCENARIOS, round_order=ROUNDS, primary="A full prepare",
                lifecycle_steps=("scope enter/subscribe", "first candidate maintenance/index build",
                                 "alias publish_page_view", "acquire", "release_reader", "retire_shared",
                                 "coverage_changed and next candidate maintenance/dirty processing",
                                 "scope cleanup/unsubscribe"),
                workload="synthetic CPU mechanism fixture; not request replay", model=None,
                request_rate=None, fixture_build_timed=False, timed_instrumentation=False,
                timed_oracle=False, warmup="none; fresh fixture and empty indexes each sample",
                timed_boundary="A/C complete prepare entry through scope cleanup; L complete listed steps",
                B="complete restore timing missing; L is not B", automatic_reruns=False,
                gate=dict(comparison="stage2 frozen P versus stage3 C", primary="A",
                          metrics=("wall_ns", "thread_cpu_ns"), median_reduction_pct=10,
                          all_three_savings_positive=True,
                          median_saving_gt="max(P range, C range)",
                          mechanism="A maintenance page visits decrease including initial scan/index; C active, events, hits, balanced subscriptions and no fallback",
                          controls="C and fixed lifecycle L: no regression beyond max arm range",
                          B_missing_veto=True, automatic_e2e=False))


def summarize(samples, semantics, counts):
    paired = {scenario: {metric: paired_metric(samples, scenario, metric)
                         for metric in ("wall_ns", "thread_cpu_ns")} for scenario in SCENARIOS}
    semantic_pass = all(semantics.get(s, {}).get("semantic_parity", False) for s in SCENARIOS)
    p, c = counts["A"]["P"], counts["A"]["C"]
    physical = c["physical_cache"]
    mechanism = (c["pages"]["maintenance_entry"]["page_visits"] < p["pages"]["maintenance_entry"]["page_visits"]
                 and physical.get("hits", 0) > 0 and physical.get("events", 0) > 0
                 and physical.get("invalidated", 0) > 0 and physical.get("scans", 0) > 0
                 and physical.get("subscriptions", 0) == physical.get("unsubscriptions", 0) == 1
                 and physical.get("fallbacks", 0) == 0)
    a_screen = all(value["screen_pass"] for value in paired["A"].values())
    controls = {s: all(not value["regression_exceeds_range"] for value in paired[s].values())
                for s in ("C", "L")}
    return dict(paired=paired, semantic_pass=semantic_pass, mechanism_pass=mechanism,
                a_screen_pass=a_screen, controls_no_observed_regression=controls,
                acl_screen_pass=semantic_pass and mechanism and a_screen and all(controls.values()),
                B=dict(status="timing_missing", complete_restore_coverage=False),
                recommend_e2e_trigger=False, automatic_e2e=False, ttft_claim=False,
                reason="Complete restore B remains missing; report before any E2E.",
                baseline="P: frozen stage2 Deferix; C: scope-local physical eligibility",
                spc_state_only="matching CPU transaction baseline missing; not substituted",
                B0="cumulative B0/C not measured in this stage-local comparison",
                lifecycle_limit="L includes one alias lifecycle plus both maintenance passes; not complete restore or GPU in-flight validation",
                mechanism_boundary="Reverse-index construction, event dirty work and unsubscribe are timed; proof/snapshot and mandatory execution rechecks remain unoptimized and separately counted",
                screening_limit="Three fixed pairs; range is a screening proxy, not statistical significance or proof of no write-path overhead.")


def measure_sample(arm, scenario, config, expected, parent_dir=support.DEFAULT_PARENT):
    fixture, subject, geometry = build_sample(arm, scenario, config, parent_dir)
    try:
        assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
        before = native_counts(fixture.cache)
        wall = time.perf_counter_ns()
        cpu = time.thread_time_ns()
        execute(fixture, subject, scenario)
        elapsed_cpu = time.thread_time_ns() - cpu
        elapsed_wall = time.perf_counter_ns() - wall
        delta = difference(before, native_counts(fixture.cache))
        validate_sample(fixture.cache, scenario, arm, delta)
        assert digest(receipt(fixture, subject, scenario)) == expected["receipt_sha256"]
        return dict(arm=arm, scenario=scenario, wall_ns=elapsed_wall,
                    thread_cpu_ns=elapsed_cpu, geometry=geometry, native_counts=delta)
    finally:
        support.cleanup(fixture)
        assert_scope_empty(fixture.cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent-dir", type=Path, default=support.DEFAULT_PARENT)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU only: set CUDA_VISIBLE_DEVICES=''")
    transaction.fixtures.torch.set_num_threads(1)
    config = Config()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw = dict(measurement_contract(config), status="preflight", samples=[], verification={}, counts={})
    write_json(args.output_dir / "raw.json", raw)
    try:
        for scenario in SCENARIOS:
            verification = verify_scenario(scenario, config, args.parent_dir)
            raw["verification"][scenario] = verification
            raw["counts"][scenario] = observe_work(scenario, config, args.parent_dir, verification)
            write_json(args.output_dir / "raw.json", raw)
        # All lazy runtime imports and frozen classes are now loaded. Hash
        # the full dependency set before the first pure timing sample.
        before_sources = source_manifest(args.parent_dir)
        write_json(args.output_dir / "source_manifest.json", before_sources)
        raw["status"] = "timing"
        write_json(args.output_dir / "raw.json", raw)
        for index, arms in enumerate(ROUNDS):
            for scenario in SCENARIOS:
                for arm in arms:
                    sample = measure_sample(arm, scenario, config, raw["verification"][scenario], args.parent_dir)
                    raw["samples"].append(dict(sample, round=index))
                    write_json(args.output_dir / "raw.json", raw)
        after_sources = source_manifest(args.parent_dir)
        write_json(args.output_dir / "source_manifest_after.json", after_sources)
        if after_sources != before_sources:
            raise RuntimeError("sources or execution provenance changed during timing")
        summary = summarize(raw["samples"], raw["verification"], raw["counts"])
        write_json(args.output_dir / "summary.json", summary)
        raw["status"] = "complete_acl_B_timing_missing"
        write_json(args.output_dir / "raw.json", raw)
        print(json.dumps(summary, indent=2))
    except BaseException as exc:
        raw.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(args.output_dir / "raw.json", raw)
        raise


if __name__ == "__main__":
    main()
