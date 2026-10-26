"""Fixed stage2 CPU prepare pairs; only the main agent runs main().

Synthetic host transactions, not request replay or TTFT. Scope-local frontier
construction, events and cleanup are inside prepare timing. Diagnostics use
separate fresh fixtures. B complete restore remains unmeasured; no E2E launch.
"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import benchmark_leaf_first_stage1 as stage1
import frontier_stage2_support as support

transaction = support.transaction
ROOT = transaction.ROOT
SOURCE_DIR = Path("codex_coding/src/v0.1.20.62")
Config = stage1.Config
SCENARIOS = stage1.SCENARIOS
ROUNDS = stage1.ROUNDS
paired_metric = stage1.paired_metric
native_counts = stage1.native_counts
difference = stage1.difference
digest = stage1.digest
write_json = stage1.write_json
RUNTIME_CHANGES = ("tree_factor_cache.py", "reclaim_candidate_reuse.py")
NEW_SOURCES = ("factor_leaf_frontier.py", "frontier_stage2_support.py",
               "benchmark_frontier_stage2.py", "test_benchmark_frontier_stage2.py",
               "test_frontier_stage2.py")
REVIEWED_INSTRUMENTATION = ("test_reclaim_candidate_eligibility.py",
                            "leaf_first_stage1_support.py")
COMPATIBILITY_CHANGES = ("whole_common_fastpath.py",)
FRONTIER_PREFIX = "tree_stats.reclaim_candidate_frontier_"


def assert_scope_empty(cache):
    reuse = cache._reclaim_candidate_reuse
    assert not reuse.active, "candidate scope leaked or prepaid"
    frontier = getattr(reuse, "frontier", None)
    if frontier is not None:
        assert not frontier._built, "frontier construction prepaid or leaked"
        assert not frontier._members and not frontier._leaves and not frontier._children
        assert not frontier._order and frontier._version is None and frontier._next_order == 0
    assert cache._reclaim_tree_facts is None, "tree facts scope leaked"
    assert not cache.value_adapter.use_reclaim_group_reuse, "adapter scope leaked"


def build_sample(arm, scenario, config, parent_dir=support.DEFAULT_PARENT):
    if scenario not in SCENARIOS:
        raise ValueError("only full prepare scenarios A/C are measured")
    fixture = support.build_fixture(
        arm, parent_dir, tail=True, groups=config.groups, rows=config.rows,
        seed=config.seed, pages=config.pages,
        tail_reclaim_headroom_pages=config.tail_reclaim_headroom_pages)
    try:
        cache = fixture.cache
        assert_scope_empty(cache)
        assert cache.tail_reclaim_headroom_pages == 8
        assert not cache.tree_stats.get("reclaim_candidate_frontier_builds", 0)
        available = cache._available_capture_pages()
        pages = available + config.shortage if scenario == "A" else 1
        request = transaction.fixtures.request(
            "stage2-new-cold", pages * 16,
            origin=range(900000, 900000 + pages * 16))
        assert request.rid not in cache.pending
        assert pages * 16 <= cache.slots.numel()
        return fixture, request, dict(initial_available_pages=available,
                                      requested_pages=pages)
    except BaseException:
        support.cleanup(fixture)
        raise


def execute(fixture, request):
    fixture.cache.prepare([request])


def receipt(fixture, request):
    assert_scope_empty(fixture.cache)
    return stage1.receipt(fixture, request)


def verify_scenario(scenario, config, parent_dir=support.DEFAULT_PARENT):
    """Untimed initial states and full score/action/ownership receipts."""
    initial, traces, receipts, geometries = [], [], [], []
    with ExitStack() as stack:
        for arm in ("P", "C"):
            fixture, request, geometry = build_sample(arm, scenario, config, parent_dir)
            stack.callback(support.cleanup, fixture)
            initial.append(transaction.state_signature(fixture))
            geometries.append(geometry)
            with support.stage8.traced(fixture, probes=False, oracle=False) as trace:
                execute(fixture, request)
            traces.append(support.stage8.semantic_trace(trace))
            receipts.append(receipt(fixture, request))
            if scenario == "A":
                assert len(trace) >= 2 and fixture.cache.stats["reclaim_calls"] >= 2
                assert fixture.cache.tree_stats["reclaim_candidate_dependency_checks"] > 0, (
                    arm, fixture.cache.tree_stats,
                    getattr(fixture.cache.value_adapter.snapshot, "reason", None))
                assert not fixture.cache.reclaim_fact_stats["reclaim_tree_unsupported_captures"]
                assert fixture.cache.reclaim_fact_stats["reclaim_tree_reuse_captures"] > 0
                assert not fixture.cache.tree_stats.get(
                    "reclaim_candidate_full_fallback_unsupported_adapter", 0)
            else:
                assert not trace and fixture.cache.stats["reclaim_calls"] == 0
        assert geometries[0] == geometries[1], "P/C request geometry differs"
        assert initial[0] == initial[1], "P/C initial states differ"
        assert traces[0] == traces[1], "P/C scores, candidates or actions differ"
        assert receipts[0] == receipts[1], "P/C final ownership/tree/mapping differs"
        return dict(semantic_parity=True, geometry=geometries[0],
                    initial_sha256=digest(initial[0]),
                    trace_sha256=digest(traces[0]), semantic_trace=traces[0],
                    receipt_sha256=digest(receipts[0]),
                    actions=[{key: step[key] for key in
                              ("required", "selected", "action", "expected", "actual")}
                             for step in traces[0]])


@contextmanager
def diagnostic_work(cache):
    """Count actual calls/iterations; never wrap a timed transaction.

    Leaf totals include the first frontier build and execution-time checks.
    Page-entry detection covers frozen P.maintain and current C._eligible.
    The children proxy exists only during the read-only native leaf predicate.
    """
    helper = cache._reclaim_candidate_reuse
    maintain_code = type(helper).maintain.__code__
    eligible = getattr(type(helper), "_eligible", None)
    page_codes = {maintain_code}
    if eligible is not None:
        page_codes.add(eligible.__code__)
    frontier = getattr(helper, "frontier", None)
    frontier_codes = ({value.__code__ for value in vars(type(frontier)).values()
                       if hasattr(value, "__code__")} if frontier is not None else set())
    counts = dict(leaf=dict(calls=0, child_visits=0, by_origin={}),
                  pages={name: dict(calls=0, page_visits=0, cache_ref_reads=0,
                                   reader_ref_reads=0)
                         for name in ("maintenance_entry", "other")},
                  proof=dict(calls=0, input_records=0))
    original_leaf, original_pages, original_proof = cache._factor_leaf, cache._reclaim_pages, helper._proof

    def leaf(record):
        caller = sys._getframe(1)
        origin = "other"
        while caller is not None:
            if caller.f_code in frontier_codes:
                origin = "frontier_build"
                break
            if caller.f_code is maintain_code:
                origin = "maintenance"
                break
            caller = caller.f_back
        bucket = counts["leaf"]["by_origin"].setdefault(origin, dict(calls=0, child_visits=0))
        counts["leaf"]["calls"] += 1
        bucket["calls"] += 1

        class Children(dict):
            def values(self):
                for child in super().values():
                    counts["leaf"]["child_visits"] += 1
                    bucket["child_visits"] += 1
                    yield child

        with patch.object(record.node, "children", Children(record.node.children)):
            return original_leaf(record)

    def pages(record, keep_tokens=0):
        name = "maintenance_entry" if sys._getframe(1).f_code in page_codes else "other"
        bucket = counts["pages"][name]
        bucket["calls"] += 1

        class Reads(dict):
            def __init__(self, source, counter):
                super().__init__(source)
                self.counter = counter

            def __getitem__(self, key):
                bucket[self.counter] += 1
                return super().__getitem__(key)

        before = bucket["cache_ref_reads"]
        try:
            with patch.object(cache.pool, "_cache_refs", Reads(cache.pool._cache_refs, "cache_ref_reads")), \
                 patch.object(cache.pool, "_reader_refs", Reads(cache.pool._reader_refs, "reader_ref_reads")):
                return original_pages(record, keep_tokens)
        finally:
            bucket["page_visits"] += bucket["cache_ref_reads"] - before

    def proof(records, *args, **kwargs):
        counts["proof"]["calls"] += 1
        counts["proof"]["input_records"] += len(records)
        return original_proof(records, *args, **kwargs)

    with patch.object(cache, "_factor_leaf", leaf), \
         patch.object(cache, "_reclaim_pages", pages), patch.object(helper, "_proof", proof):
        yield counts


def observe_work(scenario, config, parent_dir=support.DEFAULT_PARENT, expected=None):
    observed = {}
    for arm in ("P", "C"):
        fixture, request, _ = build_sample(arm, scenario, config, parent_dir)
        try:
            if expected is not None:
                assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
            before = native_counts(fixture.cache)
            with diagnostic_work(fixture.cache) as counts:
                execute(fixture, request)
            delta = difference(before, native_counts(fixture.cache))
            counts["proof"]["record_visits"] = delta.get(
                "tree_stats.reclaim_candidate_dependency_checks", 0)
            counts["snapshot"] = dict(
                captures=delta.get("value.snapshot_captures", 0),
                tree_record_validations=delta.get("value.tree_fact_validations", 0),
                validation_fallbacks=delta.get("value.tree_fact_validation_fallbacks", 0))
            if expected is not None:
                assert digest(receipt(fixture, request)) == expected["receipt_sha256"]
            counts["frontier"] = {name.removeprefix(FRONTIER_PREFIX): value
                                  for name, value in delta.items() if name.startswith(FRONTIER_PREFIX)}
            counts["remaining_native_work"] = {name: value for name, value in delta.items()
                                                if not name.startswith(FRONTIER_PREFIX)}
            observed[arm] = counts
        finally:
            support.cleanup(fixture)
    if scenario == "A":
        assert observed["P"]["pages"]["maintenance_entry"]["calls"] > 0
        assert observed["C"]["pages"]["maintenance_entry"]["calls"] > 0, "candidate page observation missed _eligible"
        assert observed["C"]["frontier"].get("builds", 0) > 0, "frontier was not exercised"
        assert observed["C"]["frontier"].get("events", 0) > 0, "event update was not exercised"
    return observed


def validate_source_hashes(live, frozen, *, generated_metadata=()):
    """Check canonical absolute source hashes, with explicit change classes."""
    allowed = {str(ROOT / SOURCE_DIR / name): category
               for category, names in (("runtime", RUNTIME_CHANGES), ("new", NEW_SOURCES),
                                       ("reviewed_instrumentation", REVIEWED_INSTRUMENTATION),
                                       ("compatibility", COMPATIBILITY_CHANGES))
               for name in names}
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
    """Hash loaded dependencies, both frozen runtime copies and new tooling."""
    parent_dir = Path(parent_dir).resolve()
    manifest_path = parent_dir / "manifest.json"
    frozen = json.loads(manifest_path.read_text())["sources"]
    provenance = transaction.provenance()
    live, parent, generated_metadata = {}, {}, []
    sources = {ROOT / relative for relative in provenance["sources_sha256"]}
    sources.update(ROOT / SOURCE_DIR / name for name in
                   (*RUNTIME_CHANGES, "factor_leaf_frontier.py", "frontier_stage2_support.py",
                    "benchmark_frontier_stage2.py", "benchmark_leaf_first_stage1.py"))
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
    for name in RUNTIME_CHANGES:
        canonical = ROOT / SOURCE_DIR / name
        copy = parent_dir / "sources" / SOURCE_DIR / name
        actual = hashlib.sha256(copy.read_bytes()).hexdigest()
        if actual != frozen.get(str(canonical)):
            raise ValueError(f"frozen parent hash mismatch: {copy}")
        parent[str(canonical)] = actual
    changes = validate_source_hashes(live, frozen, generated_metadata=generated_metadata)
    return dict(native_provenance=provenance, parent_dir=str(parent_dir),
                parent_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                frozen_parent_sources_sha256=parent, candidate_sources_sha256=live,
                reviewed_changes=changes,
                parent_mode="independently frozen tree and reuse; shared dependencies hash checked",
                type_gate_adapter="module-local tree_factor_facts lookup accepts the real live/frozen runtime classes; identical builder and proofs for P/C",
                compatibility_policy="whole_common_fastpath.py recorded only if loaded")


def summarize(samples, semantics, counts):
    paired = {scenario: {metric: paired_metric(samples, scenario, metric)
                         for metric in ("wall_ns", "thread_cpu_ns")} for scenario in SCENARIOS}
    p, c = counts["A"]["P"], counts["A"]["C"]
    mechanism = (c["leaf"]["calls"] < p["leaf"]["calls"]
                 and c["leaf"]["child_visits"] < p["leaf"]["child_visits"]
                 and c["frontier"].get("builds", 0) > 0
                 and c["frontier"].get("events", 0) > 0
                 and c["frontier"].get("fallbacks", 0) == 0
                 and c["proof"]["record_visits"] > 0
                 and c["pages"]["maintenance_entry"]["calls"] > 0)
    semantic_pass = all(semantics.get(s, {}).get("semantic_parity", False) for s in SCENARIOS)
    a_screen = all(row["screen_pass"] for row in paired["A"].values())
    control_pass = all(not row["regression_exceeds_range"] for row in paired["C"].values())
    return dict(paired=paired, semantic_pass=semantic_pass, mechanism_pass=mechanism,
                a_screen_pass=a_screen, c_no_observed_regression=control_pass,
                ac_screen_pass=semantic_pass and mechanism and a_screen and control_pass,
                B=dict(status="timing_missing", complete_restore_coverage=False),
                recommend_e2e_trigger=False, automatic_e2e=False, ttft_claim=False,
                reason="B complete restore/promotion impact is unknown; report before any E2E.",
                baseline="P: frozen stage1 Deferix; C: scope-local structural frontier",
                spc_state_only="matching CPU transaction baseline missing; not substituted",
                B0="cumulative B0/C not measured in this stage-local P/C matrix",
                mechanism_boundary="Total native leaf calls and actual child visits include frontier initial build; page work may be unchanged. Full proof/snapshot work remains separate.",
                screening_limit="Three pairs are a scheduling screen, not statistical significance or TTFT evidence.")


def measurement_contract(config):
    """Persist this fixed contract before diagnostics or timing."""
    return dict(config=dict(asdict(config), tail=True, reclaim_context="reuse_candidates_eligible",
                            control_request_pages=1, transactions_per_sample=1,
                            rounds=3, torch_threads=1),
                round_order=ROUNDS, scenarios=SCENARIOS, primary="A full prepare",
                workload="synthetic CPU mechanism fixture; not request replay", model=None,
                request_rate=None, B="complete restore timing missing",
                timed_boundary="prepare([request]) entry through return, including scope-local frontier build, event updates and cleanup",
                fixture_build_timed=False, timed_instrumentation=False, timed_oracle=False,
                warmup="none; fresh fixture and empty scopes for every sample",
                gate=dict(comparison="stage1 P versus stage2 C", primary="A",
                          metrics=["wall_ns", "thread_cpu_ns"], median_reduction_pct=10,
                          all_three_savings_positive=True,
                          median_saving_gt="max(P range, C range)",
                          mechanism="total leaf calls and child visits decrease including initial build; frontier events observed; no fallback; page decrease not required",
                          control="C no regression beyond max arm range",
                          B_missing_veto=True, automatic_e2e=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent-dir", type=Path, default=support.DEFAULT_PARENT)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU only: set CUDA_VISIBLE_DEVICES=''")
    transaction.fixtures.torch.set_num_threads(1)
    config = Config()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    raw = dict(measurement_contract(config), status="preflight", samples=[], verification={}, counts={})
    write_json(output / "raw.json", raw)
    try:
        for scenario in SCENARIOS:
            verification = verify_scenario(scenario, config, args.parent_dir)
            raw["verification"][scenario] = verification
            raw["counts"][scenario] = observe_work(scenario, config, args.parent_dir, verification)
        before_sources = source_manifest(args.parent_dir)
        write_json(output / "source_manifest.json", before_sources)
        raw["status"] = "timing"
        write_json(output / "raw.json", raw)
        for index, arms in enumerate(ROUNDS):
            for scenario in SCENARIOS:
                expected = raw["verification"][scenario]
                for arm in arms:
                    fixture, request, geometry = build_sample(arm, scenario, config, args.parent_dir)
                    try:
                        assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
                        before = native_counts(fixture.cache)
                        wall = time.perf_counter_ns()
                        cpu = time.thread_time_ns()
                        execute(fixture, request)
                        elapsed_cpu = time.thread_time_ns() - cpu
                        elapsed_wall = time.perf_counter_ns() - wall
                        delta = difference(before, native_counts(fixture.cache))
                        if scenario == "A":
                            assert delta.get("reclaim_fact_stats.reclaim_tree_unsupported_captures", 0) == 0
                            assert delta.get("reclaim_fact_stats.reclaim_tree_reuse_captures", 0) > 0
                            assert delta.get("tree_stats.reclaim_candidate_dependency_checks", 0) > 0
                        assert digest(receipt(fixture, request)) == expected["receipt_sha256"]
                        raw["samples"].append(dict(round=index, scenario=scenario, arm=arm,
                                                   wall_ns=elapsed_wall, thread_cpu_ns=elapsed_cpu,
                                                   geometry=geometry, native_counts=delta))
                    finally:
                        support.cleanup(fixture)
                    write_json(output / "raw.json", raw)
        after_sources = source_manifest(args.parent_dir)
        write_json(output / "source_manifest_after.json", after_sources)
        if after_sources != before_sources:
            raise RuntimeError("sources or execution provenance changed during timing")
        summary = summarize(raw["samples"], raw["verification"], raw["counts"])
        write_json(output / "summary.json", summary)
        raw["status"] = "complete_ac_B_timing_missing"
        write_json(output / "raw.json", raw)
        print(json.dumps(summary, indent=2))
    except BaseException as exc:
        raw.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "raw.json", raw)
        raise


if __name__ == "__main__":
    main()
