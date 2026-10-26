"""Fixed serial P/C prepare benchmark. Only the main thread runs main().

Synthetic CPU host transactions, not request replay or TTFT. B restore timing
is missing in this minimal stage1 matrix, so A alone cannot recommend E2E.
Fixture construction and diagnostics never enter the transaction timer.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import leaf_first_stage1_support as support

transaction = support.transaction
ROOT = transaction.ROOT
SCENARIOS = ("A", "C")
ROUNDS = (("P", "C"), ("C", "P"), ("P", "C"))


@dataclass(frozen=True)
class Config:
    seed: int = 20261016
    groups: int = 6
    rows: int = 4
    pages: int = 128
    shortage: int = 19
    tail_reclaim_headroom_pages: int = 8


def build_sample(arm, scenario, config, parent_dir=support.DEFAULT_PARENT):
    if scenario not in SCENARIOS:
        raise ValueError("only full prepare scenarios A/C are measured")
    fixture = support.build_fixture(
        arm, parent_dir, tail=True, groups=config.groups, rows=config.rows,
        seed=config.seed, pages=config.pages,
        tail_reclaim_headroom_pages=config.tail_reclaim_headroom_pages)
    try:
        cache = fixture.cache
        available = cache._available_capture_pages()
        pages = available + config.shortage if scenario == "A" else 1
        request = transaction.fixtures.request(
            "stage1-new-cold", pages * 16,
            origin=range(900000, 900000 + pages * 16))
        assert request.rid not in cache.pending
        assert pages * 16 <= cache.slots.numel()
        assert cache.tail_reclaim_headroom_pages == 8
        return fixture, request, dict(initial_available_pages=available,
                                      requested_pages=pages)
    except BaseException:
        support.cleanup(fixture)
        raise


def execute(fixture, request):
    # The public prepare entry owns its complete scope setup and cleanup.
    fixture.cache.prepare([request])


def native_counts(cache):
    """Read native numeric counters outside the timed region."""
    result = {}

    def collect(prefix, values):
        for name, value in values.items():
            key = prefix + str(name)
            if type(value) in (int, float):
                result[key] = value
            elif isinstance(value, dict):
                collect(key + ".", value)

    for name in ("stats", "tree_stats", "tail_stats", "reclaim_fact_stats"):
        collect(name + ".", getattr(cache, name, {}))
    collect("value.", cache.value_adapter.report())
    collect("table.", cache.candidates.report())
    result["available_pages"] = cache.pool.available_pages
    return result


def difference(before, after):
    return {key: after.get(key, 0) - before.get(key, 0)
            for key in before.keys() | after.keys()}


def receipt(fixture, request):
    cache = fixture.cache
    pending = cache.pending.get(request.rid)
    assert pending is not None, "prepare did not capture the new cold request"
    assert not cache.leases and not cache.continuations
    assert cache._reclaim_tree_facts is None, "scope leaked facts"
    assert not cache._reclaim_candidate_reuse.active, "candidate scope leaked"
    assert not cache.value_adapter.use_reclaim_group_reuse, "adapter scope leaked"
    return dict(state=transaction.state_signature(fixture),
                pending=dict(tokens=pending.tokens, generation=pending.generation,
                             pages=len(pending.ref.pages),
                             readers=pending.readers,
                             live=cache.pool.is_live(pending.ref)),
                raw_slots=cache.slots[:request.extend_range.length].tolist(),
                gate_slots=cache.gate_slots[:request.extend_range.length].tolist())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_scenario(scenario, config, parent_dir=support.DEFAULT_PARENT):
    """Untimed paired transaction receipts, including scores and action order."""
    receipts, traces, initial = [], [], []
    with ExitStack() as stack:
        for arm in ("P", "C"):
            fixture, request, geometry = build_sample(arm, scenario, config, parent_dir)
            stack.callback(support.cleanup, fixture)
            initial.append(transaction.state_signature(fixture))
            # This existing tracer does not replace native loss or service.
            with support.stage8.traced(fixture, probes=False, oracle=False) as trace:
                execute(fixture, request)
            traces.append(support.stage8.semantic_trace(trace))
            receipts.append(receipt(fixture, request))
            calls = fixture.cache.stats["reclaim_calls"]
            if scenario == "A":
                assert len(trace) >= 2 and calls >= 2, "not continuous reclaim"
                assert fixture.cache.tree_stats["reclaim_candidate_dependency_checks"] > 0
                assert not fixture.cache.tree_stats.get(
                    "reclaim_candidate_full_fallback_unsupported_adapter", 0)
            else:
                assert not trace and calls == 0, "control unexpectedly reclaimed"
        assert initial[0] == initial[1], "P/C fixture initial states differ"
        assert traces[0] == traces[1], "P/C scores, order or reclaim outcomes differ"
        assert receipts[0] == receipts[1], "P/C final ownership/tree/mapping differ"
        return dict(semantic_parity=True, geometry=geometry,
                    initial_sha256=digest(initial[0]),
                    receipt_sha256=digest(receipts[0]),
                    actions=[{key: step[key] for key in
                              ("required", "selected", "action", "expected", "actual")}
                             for step in traces[0]])


def observe_pages(scenario, config, parent_dir=support.DEFAULT_PARENT):
    """Separate fresh fixtures; never reported as timed native counters."""
    observed = {}
    for arm in ("P", "C"):
        fixture, request, _ = build_sample(arm, scenario, config, parent_dir)
        try:
            with support.maintenance_work(fixture.cache) as counts:
                execute(fixture, request)
            observed[arm] = dict(counts)
        finally:
            support.cleanup(fixture)
    if scenario == "A":
        assert observed["C"]["calls"] < observed["P"]["calls"]
        assert observed["C"]["page_visits"] < observed["P"]["page_visits"]
    return observed


def source_manifest(parent_dir):
    parent_dir = Path(parent_dir).resolve()
    manifest_path = parent_dir / "manifest.json"
    frozen = json.loads(manifest_path.read_text())
    provenance = transaction.provenance()
    current = ROOT / "codex_coding/src/v0.1.20.62/reclaim_candidate_reuse.py"
    # Stage1 updates stage9's old page-count assertions. The benchmark uses
    # only its unchanged module aliases/constants, never its test methods.
    counter_tests = current.with_name("test_reclaim_candidate_eligibility.py")
    reviewed_test_changes = []
    mismatches = []
    for relative, actual in provenance["sources_sha256"].items():
        path = ROOT / relative
        expected = frozen["sources"].get(str(path))
        if expected is not None and actual != expected and path != current:
            if path == counter_tests:
                reviewed_test_changes.append(relative)
            else:
                mismatches.append(relative)
    if mismatches:
        raise ValueError(f"live dependencies differ from frozen parent: {mismatches}")
    return dict(native_provenance=provenance,
                parent_dir=str(parent_dir),
                parent_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                parent_reuse_sha256=frozen["sources"][str(current)],
                allowed_changed_source=str(current),
                reviewed_test_counter_updates=reviewed_test_changes,
                parent_mode="frozen ReclaimCandidateReuse; runtime dependencies hash-matched; test assertion updates recorded")


def paired_metric(samples, scenario, metric):
    arms = {arm: [next(row[metric] for row in samples if row["scenario"] == scenario
                      and row["arm"] == arm and row["round"] == index)
                  for index in range(3)] for arm in ("P", "C")}
    if any(value <= 0 for value in arms["P"]):
        raise ValueError("nonpositive parent timing")
    saving = [p - c for p, c in zip(arms["P"], arms["C"])]
    reduction = [100 * value / p for value, p in zip(saving, arms["P"])]
    noise = max(max(values) - min(values) for values in arms.values())
    return dict(samples_ns=arms,
                median_ns={arm: statistics.median(values) for arm, values in arms.items()},
                paired_saving_ns=saving, paired_reduction_pct=reduction,
                median_saving_ns=statistics.median(saving),
                median_reduction_pct=statistics.median(reduction),
                max_arm_range_ns=noise,
                screen_pass=(all(value > 0 for value in saving)
                             and statistics.median(reduction) >= 10
                             and statistics.median(saving) > noise),
                regression_exceeds_range=statistics.median(saving) < -noise)


def summarize(samples, semantics, counts):
    paired = {scenario: {metric: paired_metric(samples, scenario, metric)
                         for metric in ("wall_ns", "thread_cpu_ns")}
              for scenario in SCENARIOS}
    semantic_pass = all(semantics.get(s, {}).get("semantic_parity", False) for s in SCENARIOS)
    mechanism = (counts["A"]["C"]["page_visits"] < counts["A"]["P"]["page_visits"])
    a_screen = all(row["screen_pass"] for row in paired["A"].values())
    control_pass = all(not row["regression_exceeds_range"] for row in paired["C"].values())
    return dict(paired=paired, semantic_pass=semantic_pass,
                mechanism_pass=mechanism, a_screen_pass=a_screen,
                c_no_observed_regression=control_pass,
                B=dict(status="timing_missing", complete_restore_coverage=False),
                recommend_e2e_trigger=False,
                reason="B complete restore/promotion impact is unknown; A alone cannot trigger E2E.",
                ttft_claim=False, automatic_e2e=False,
                baseline="P: frozen previous Deferix; current C differs only in eligible predicate order",
                spc_state_only="matching CPU transaction baseline missing; not substituted",
                screening_limit="Three pairs are a scheduling screen, not statistical significance or a TTFT promise.")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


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
    raw = dict(status="preflight", config=dict(asdict(config), tail=True,
                   reclaim_context="reuse_candidates_eligible", control_request_pages=1,
                   transactions_per_sample=1, rounds=3, torch_threads=1,
                   scoring="unchanged transaction fixture linear_costs and seeded demand"),
               samples=[], verification={}, counts={},
               round_order=ROUNDS, primary="A full prepare", scenarios=SCENARIOS,
               B="timing missing; existing shared regressions are separate coverage only",
               workload="synthetic CPU mechanism fixture, not exact request replay",
               model=None, request_rate=None, fixture_build_timed=False,
               timed_instrumentation=False, timed_oracle=False, warmup="none; fresh fixtures",
               gate=dict(primary="A", metrics=["wall_ns", "thread_cpu_ns"],
                         median_reduction_pct=10, all_three_savings_positive=True,
                         median_saving_gt="max(P range, C range)",
                         other_transactions="no regression beyond max arm range",
                         B_missing_veto=True, report_before_any_e2e=True))
    write_json(output / "raw.json", raw)
    try:
        for scenario in SCENARIOS:
            raw["verification"][scenario] = verify_scenario(scenario, config, args.parent_dir)
            raw["counts"][scenario] = observe_pages(scenario, config, args.parent_dir)
        source_before = source_manifest(args.parent_dir)
        write_json(output / "source_manifest.json", source_before)
        raw["status"] = "timing"
        write_json(output / "raw.json", raw)
        for index, arms in enumerate(ROUNDS):
            for scenario in SCENARIOS:
                for arm in arms:
                    fixture, request, geometry = build_sample(arm, scenario, config, args.parent_dir)
                    try:
                        before = native_counts(fixture.cache)
                        wall = time.perf_counter_ns()
                        cpu = time.thread_time_ns()
                        execute(fixture, request)
                        elapsed_cpu = time.thread_time_ns() - cpu
                        elapsed_wall = time.perf_counter_ns() - wall
                        after = native_counts(fixture.cache)
                        actual = receipt(fixture, request)
                        assert digest(actual) == raw["verification"][scenario]["receipt_sha256"]
                        raw["samples"].append(dict(round=index, scenario=scenario, arm=arm,
                                                   wall_ns=elapsed_wall, thread_cpu_ns=elapsed_cpu,
                                                   geometry=geometry,
                                                   native_counts=difference(before, after)))
                    finally:
                        support.cleanup(fixture)
                    write_json(output / "raw.json", raw)
        source_after = source_manifest(args.parent_dir)
        write_json(output / "source_manifest_after.json", source_after)
        if source_after != source_before:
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
