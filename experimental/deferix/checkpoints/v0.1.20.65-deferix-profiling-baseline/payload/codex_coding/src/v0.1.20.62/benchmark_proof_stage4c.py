"""Stage4c fixed CPU microbenchmark; formal timing is coordinator-only.

P includes static/freshness and stage4b numeric memo. Only candidate proof
consumption changes in C. Restore B and matching SPC CPU are missing.
No GPU, E2E, TTFT claim, extra matrix points, or automatic reruns.
"""

import argparse
import ast
from contextlib import contextmanager
import dis
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import textwrap
import threading
import time
from types import FunctionType

import benchmark_static_stage4 as static
import benchmark_dynamic_stage4b as dynamic
import proof_stage4c_support as support

transaction = support.transaction
ROOT, SOURCE_DIR = transaction.ROOT, support.SOURCE_DIR
DEFAULT_PARENT = support.DEFAULT_PARENT
Config, ROUNDS, SCENARIOS = static.Config, static.ROUNDS, static.SCENARIOS
difference, paired_metric, write_json = static.difference, static.paired_metric, static.write_json
statistics_support = static.statistics_support
PHYSICAL_PREFIX = static.PHYSICAL_PREFIX
DYNAMIC_COUNTERS = static.DYNAMIC_COUNTERS
jsonable, digest = static.jsonable, static.digest
assert_seed_empty, receipt, execute = static.assert_seed_empty, static.receipt, static.execute
freshness_trace = static.freshness_trace
IMPLEMENTATION_PATHS = tuple(sorted(support.PRODUCTION_ALLOWLIST))
NEW_SOURCES = tuple(p.name for p in sorted(support.HELPER_ALLOWLIST))
SHARED_PATHS = tuple(p for p in (*static.SHARED_PATHS, SOURCE_DIR / "tree_factor_cache.py",
                SOURCE_DIR / "reclaim_static_facts.py", SOURCE_DIR / "reclaim_group_reuse.py")
                     if p not in support.PRODUCTION_ALLOWLIST)
# These four counters are introduced by stage4c; no general counter is exempt.
PROOF_WORK_COUNTERS = frozenset("tree_stats.reclaim_candidate_" + name for name in (
    "proof_full_record_checks", "proof_signatures_built", "proof_record_reuses",
    "proof_mutable_checks"))
ELAPSED_COUNTERS = frozenset({
    "stats.prepare_ms", "stats.restore_ms", "stats.publish_ms", "stats.direct_warm_ms",
    "stats.reclaim_ms", "tree_stats.candidate_maintenance_ms", "value.snapshot_ms",
    "value.last_snapshot_ms", "value.refresh_ms", "value.cold_tail.stats.prepare_ms",
    "value.cold_tail.stats.loss_ms"})


def work_counts(counts):
    # Explicit elapsed fields only: semantic tail_stats.*_loss_ms stay checked.
    return {key: value for key, value in counts.items() if key not in ELAPSED_COUNTERS}


def native_counts(cache):
    return work_counts(static.native_counts(cache))


def assert_scope_empty(cache):
    dynamic.assert_scope_empty(cache)
    reuse = cache._reclaim_candidate_reuse
    assert not reuse.structure and not reuse._retained_actions
    assert getattr(reuse, "_validation_token", None) is None, "validation token leaked"


def _reuse(function):
    """Keep the existing transaction code with stage4c-only fixture bindings."""
    defaults = tuple(DEFAULT_PARENT if isinstance(v, Path) and v == static.support.DEFAULT_PARENT
                     else v for v in (function.__defaults__ or ()))
    result = FunctionType(function.__code__, globals(), function.__name__, defaults or None,
                          function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


_build_sample = _reuse(static.build_sample)
_measure_sample = _reuse(static.measure_sample)


def build_sample(arm, scenario, config, parent_dir=DEFAULT_PARENT):
    fixture = _build_sample(arm, scenario, config, parent_dir)
    try:
        assert fixture.stage4c_arm == arm, "wrong stage4c fixture"
        assert fixture.cache.value_adapter._reclaim_reuse is None, "group initialization prepaid"
        return fixture
    except BaseException:
        support.cleanup(fixture)
        raise


def validate_sample(cache, scenario, arm, delta):
    assert_scope_empty(cache)
    physical = static.validate_sample(cache, scenario, "C", delta)
    if scenario == "S":
        for name in ("reclaim_reuse_group_hits", "reclaim_reuse_group_misses",
                     "reclaim_reuse_groups_rebuilt", "reclaim_reuse_service_queries",
                     "reclaim_reuse_service_hits", "reclaim_reuse_service_misses"):
            assert delta.get("value." + name, 0) > 0, f"{arm}: missing existing {name}"
    return physical


def assert_dynamic_work_equal(parent, candidate):
    """Only explicitly reviewed candidate-proof work counters may differ."""
    parent, candidate = work_counts(parent), work_counts(candidate)
    for name in sorted(parent.keys() | candidate.keys()):
        if name not in PROOF_WORK_COUNTERS:
            assert parent.get(name, 0) == candidate.get(name, 0), f"native work differs: {name}"


def verify_scenario(scenario, config, parent_dir=DEFAULT_PARENT, *, evidence=None):
    """Native action/snapshot receipts without extra score-evaluation probes."""
    result = dict(semantic_parity=False, arms={})
    if evidence is not None:
        evidence[scenario] = result
    try:
        for arm in ("P", "C"):
            fixture = build_sample(arm, scenario, config, parent_dir)
            try:
                initial = transaction.state_signature(fixture)
                before = native_counts(fixture.cache)
                captures, steps, scopes = [], [], []
                previous = before

                def after_prepare(index, request):
                    nonlocal previous
                    captures.append(statistics_support.receipt(fixture, request))
                    current = native_counts(fixture.cache)
                    scopes.append(difference(previous, current))
                    previous = current

                with freshness_trace(fixture.cache) as snapshots, \
                     support.stage8.traced(fixture, probes=False, oracle=False) as trace:
                    geometry = execute(fixture, scenario, config, after_prepare=after_prepare,
                                       after_finish=lambda i: steps.append(transaction.state_signature(fixture)))
                delta = difference(before, native_counts(fixture.cache))
                validate_sample(fixture.cache, scenario, arm, delta)
                if scenario == "S":
                    assert len(scopes) == 2
                    for row in scopes:
                        assert row.get("value.snapshot_captures", 0) > 0
                        assert row.get(PHYSICAL_PREFIX + "hits", 0) > 0
                result["arms"][arm] = jsonable(dict(
                    initial=initial, geometry=geometry, captures=captures, finishes=steps,
                    trace=support.stage8.semantic_trace(trace), dynamic=snapshots,
                    receipt=receipt(fixture, geometry, scenario), native=delta, scopes=scopes))
            finally:
                support.cleanup(fixture)
                assert_scope_empty(fixture.cache)
                assert_seed_empty(fixture.cache)
        p, c = (result["arms"][arm] for arm in ("P", "C"))
        for name in ("initial", "geometry", "captures", "finishes", "trace", "dynamic", "receipt"):
            support.stage8.equal(p[name], c[name], f"stage4c {scenario}: P/C {name}")
        assert_dynamic_work_equal(p["native"], c["native"])
        for left, right in zip(p["scopes"], c["scopes"]):
            assert_dynamic_work_equal(left, right)
    except BaseException:
        result["semantic_parity"] = False
        raise
    result.update(semantic_parity=True, initial_sha256=digest(p["initial"]),
                  receipt_sha256=digest(p["receipt"]))
    return result


@contextmanager
def proof_work(cache):
    """Untimed observation of actual signature tuple builds, no wrappers.

    The native method identity and all producer/consumer objects stay intact.
    Bytecode offsets bind observation to this arm's frozen/current code.
    """
    method = cache._reclaim_candidate_reuse._proof
    lines, start = inspect.getsourcelines(method)
    syntax = ast.parse(textwrap.dedent("".join(lines)))
    assignments = [node for node in ast.walk(syntax) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "signature"
                           for target in node.targets)
                   and isinstance(node.value, ast.Tuple)]
    assert len(assignments) == 1 and len(assignments[0].value.elts) == 9, "structural signature AST changed"
    instructions = list(dis.get_instructions(method))
    signature_offsets = {left.offset for left, right in zip(instructions, instructions[1:])
                         if left.opname == "BUILD_TUPLE" and right.opname == "STORE_FAST"
                         and right.argval == "signature"}
    assert signature_offsets, "cannot locate native structural signature construction"
    assert len(signature_offsets) == len(assignments), "signature AST/bytecode disagree"
    for instruction in instructions:
        if instruction.offset in signature_offsets:
            assert (start + assignments[0].lineno - 1 <= instruction.positions.lineno
                    <= start + assignments[0].end_lineno - 1), "signature source/bytecode location differs"
    counts = dict(calls=0, signature_builds=0)
    previous = sys.gettrace()
    if previous is not None:
        raise RuntimeError("proof diagnostic requires no existing trace hook")

    def trace(frame, event, arg):
        if frame.f_code is method.__code__:
            if event == "call":
                counts["calls"] += 1
                frame.f_trace_opcodes = True
                frame.f_trace_lines = False
            elif event == "opcode" and frame.f_lasti in signature_offsets:
                counts["signature_builds"] += 1
            return trace
        return None

    # Python 3.12 enables opcode events only if a frame has requested them
    # before settrace(). Restore this diagnostic frame as well as the hook.
    diagnostic_frame = sys._getframe()
    previous_opcodes = diagnostic_frame.f_trace_opcodes
    diagnostic_frame.f_trace_opcodes = True
    sys.settrace(trace)
    try:
        yield counts
    finally:
        sys.settrace(previous)
        diagnostic_frame.f_trace_opcodes = previous_opcodes
        assert cache._reclaim_candidate_reuse._proof == method, "proof method was replaced"


def observe_work(scenario, config, parent_dir=DEFAULT_PARENT, expected=None):
    """Compare plain, diagnostic and semantic-tracer work before timing."""
    result = {}
    for arm in ("P", "C"):
        observations = []
        for diagnostic in (False, True):
            fixture = build_sample(arm, scenario, config, parent_dir)
            try:
                if expected is not None:
                    assert digest(transaction.state_signature(fixture)) == expected["initial_sha256"]
                before = native_counts(fixture.cache)
                if diagnostic:
                    with proof_work(fixture.cache) as proof, dynamic.service_calls(fixture.cache) as service:
                        geometry = execute(fixture, scenario, config)
                else:
                    geometry = execute(fixture, scenario, config)
                    proof, service = None, None
                delta = difference(before, native_counts(fixture.cache))
                physical = validate_sample(fixture.cache, scenario, arm, delta)
                current_receipt = digest(receipt(fixture, geometry, scenario))
                if expected is not None:
                    assert current_receipt == expected["receipt_sha256"]
                    traced_counts = expected["arms"][arm]["native"]
                    changed = {key: (traced_counts.get(key, 0), delta.get(key, 0))
                               for key in traced_counts.keys() | delta.keys()
                               if traced_counts.get(key, 0) != delta.get(key, 0)}
                    assert not changed, f"semantic tracer changed native work: {changed}"
                observations.append(dict(native=delta, physical_cache=physical,
                                         proof=proof, original_service=service,
                                         receipt_sha256=current_receipt))
            finally:
                support.cleanup(fixture)
                assert_scope_empty(fixture.cache)
                assert_seed_empty(fixture.cache)
        plain, diagnostic = observations
        assert plain["native"] == diagnostic["native"], "diagnostic changed native work"
        assert plain["receipt_sha256"] == diagnostic["receipt_sha256"]
        result[arm] = dict(diagnostic, plain_native=plain["native"],
                           diagnostic_timed=False, observer_work_parity=True)
    assert_dynamic_work_equal(result["P"]["native"], result["C"]["native"])
    assert result["P"]["original_service"] == result["C"]["original_service"]
    if scenario == "S":
        p, c = (result[arm] for arm in ("P", "C"))
        n = c["native"]
        prefix = "tree_stats.reclaim_candidate_"
        assert c["proof"]["signature_builds"] == n[prefix + "proof_signatures_built"], "native signature counter disagrees with opcode observation"
        assert p["proof"]["signature_builds"] == n[prefix + "dependency_checks"], "parent signature observation disagrees with record checks"
        assert (n[prefix + "proof_full_record_checks"] + n[prefix + "proof_record_reuses"]
                == n[prefix + "dependency_checks"])
        assert n[prefix + "proof_mutable_checks"] == n[prefix + "proof_record_reuses"] > 0
        assert c["proof"]["signature_builds"] < p["proof"]["signature_builds"]
        if config == Config():
            assert c["original_service"]["calls"] == 70, "stage4b service workload changed"
            assert n["value.reclaim_shared_producer_record_checks"] == 135, "producer workload changed"
    return result


def measure_sample(arm, scenario, config, expected, parent_dir=DEFAULT_PARENT):
    assert sys.gettrace() is None and sys.getprofile() is None, "timing under diagnostic hook"
    result = _measure_sample(arm, scenario, config, expected, parent_dir)
    assert result["native_counts"] == expected["arms"][arm]["native"], "timed work differs from preflight"
    return result


def validate_source_hashes(live, frozen, *, generated_metadata=()):
    return _reuse(static.validate_source_hashes)(live, frozen, generated_metadata=generated_metadata)


def source_manifest(parent_dir=DEFAULT_PARENT):
    """Pin the complete stage4c parent plus every loaded live source."""
    parent_dir = Path(parent_dir).resolve()
    verified = support.verify_shared_dependencies(parent_dir)
    manifest_path = parent_dir / "manifest.json"
    frozen = json.loads(manifest_path.read_text())["sources"]
    parent, live = {}, {}
    for filename, expected in sorted(frozen.items()):
        relative = Path(filename).relative_to(ROOT)
        saved = parent_dir / "sources" / relative
        actual = hashlib.sha256(saved.read_bytes()).hexdigest()
        assert actual == expected, f"frozen parent drift: {saved}"
        parent[filename] = actual
    paths = {ROOT / relative for relative in verified}
    paths.update(ROOT / p for p in (*IMPLEMENTATION_PATHS, *SHARED_PATHS))
    paths.update(ROOT / SOURCE_DIR / name for name in NEW_SOURCES
                 if (ROOT / SOURCE_DIR / name).is_file())
    for path in sorted(paths):
        if not path.is_relative_to(parent_dir / "sources"):
            live[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    generated = (str(ROOT / support.GENERATED_VERSION),)
    return dict(parent_dir=str(parent_dir),
                parent_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                frozen_parent_sources_sha256=parent, candidate_sources_sha256=live,
                reviewed_changes=validate_source_hashes(live, frozen, generated_metadata=generated),
                native_provenance=transaction.provenance(),
                parent_mode="complete stage4c parent snapshot; only parent candidate module is loaded frozen",
                type_gate="native shared classes; unsupported/fallback counters must remain zero")


assert_sources_unchanged = dynamic.assert_sources_unchanged


def freeze_sources(manifest, output_dir, parent_dir=DEFAULT_PARENT):
    """Freeze the entire parent and overlay candidate sources, including helpers."""
    output_dir, parent_dir = Path(output_dir), Path(parent_dir)
    for label in ("frozen_parent_code", "candidate_code"):
        for filename, expected in manifest["frozen_parent_sources_sha256"].items():
            relative = Path(filename).relative_to(ROOT)
            src = parent_dir / "sources" / relative
            assert hashlib.sha256(src.read_bytes()).hexdigest() == expected
            dst = output_dir / label / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    for filename, expected in manifest["candidate_sources_sha256"].items():
        src = Path(filename)
        assert hashlib.sha256(src.read_bytes()).hexdigest() == expected
        dst = output_dir / "candidate_code" / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    shutil.copyfile(parent_dir / "manifest.json", output_dir / "parent_manifest.json")


def measurement_contract(config):
    contract = static.measurement_contract(config)
    contract["gate"].update(
        comparison="stage4c frozen P versus candidate producer/local stable-proof consumption C",
        mechanism="fewer candidate structural signature builds; all producer/capture/score/physical/group work unchanged")
    contract.update(runtime_allowlist=[str(p) for p in IMPLEMENTATION_PATHS],
                    parent_mode="only complete parent candidate module frozen; native pool/tree/value/group shared",
                    diagnostic="untimed native proof tuple-build opcode trace and service profile; no _proof replacement",
                    baseline="CPU microbenchmark; both P/C include stage4b numeric memo",
                    spc_state_only="matching CPU baseline missing", ttft_claim=False,
                    automatic_e2e=False, recommend_e2e_trigger=False,
                    native_elapsed_fields_excluded_from_work_comparison=sorted(ELAPSED_COUNTERS))
    return contract


def mechanism_pass(counts):
    p, c = (counts["S"][arm] for arm in ("P", "C"))
    try:
        assert_dynamic_work_equal(p["native"], c["native"])
        return (0 < c["proof"]["signature_builds"] < p["proof"]["signature_builds"]
                and p["proof"]["calls"] == c["proof"]["calls"] > 0
                and p["original_service"] == c["original_service"]
                and all(counts[s][a]["observer_work_parity"] for s in SCENARIOS for a in ("P", "C")))
    except (AssertionError, KeyError):
        return False


def summarize(samples, semantics, counts):
    # Reuse only the fixed statistical rules, never the stage4b mechanism gate.
    paired = {s: {m: paired_metric(samples, s, m) for m in (
        "wall_ns", "thread_cpu_ns", "clear_wall_ns", "clear_thread_cpu_ns",
        "inclusive_wall_ns", "inclusive_thread_cpu_ns")} for s in SCENARIOS}
    semantic_pass = all(semantics[s]["semantic_parity"] for s in SCENARIOS)
    screen = all(paired["S"][m]["screen_pass"] for m in ("wall_ns", "thread_cpu_ns"))
    control = all(not paired["C"][m]["regression_exceeds_range"] for m in ("wall_ns", "thread_cpu_ns"))
    inclusive = all(not paired[s][m]["regression_exceeds_range"] for s in SCENARIOS
                    for m in ("inclusive_wall_ns", "inclusive_thread_cpu_ns"))
    mechanism = mechanism_pass(counts)
    return dict(paired=paired, semantic_pass=semantic_pass, mechanism_pass=mechanism,
                s_screen_pass=screen, control_no_observed_regression=control,
                inclusive_no_observed_regression=inclusive,
                sc_screen_pass=semantic_pass and mechanism and screen and control and inclusive,
                B=dict(status="timing_missing", complete_restore_coverage=False),
                four_steps_complete=False, recommend_e2e_trigger=False, automatic_e2e=False,
                ttft_claim=False, baseline="synthetic CPU microbenchmark; stage4c frozen P includes stage4b memo",
                spc_state_only="matching CPU baseline missing; not substituted",
                B0="cumulative B0/C not measured", previous_deferix="P remeasured in each pair",
                reason="S/C only; full restore B missing; no E2E or TTFT claim",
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
        support.load_parent_candidate(args.parent_dir)
        initial = source_manifest(args.parent_dir)
        write_json(args.output_dir / "source_manifest_preflight.json", initial)
        for scenario in SCENARIOS:
            verify_scenario(scenario, config, args.parent_dir, evidence=raw["verification"])
            raw["counts"][scenario] = observe_work(scenario, config, args.parent_dir,
                                                   raw["verification"][scenario])
            write_json(args.output_dir / "raw.json", raw)
        before = source_manifest(args.parent_dir)
        assert_sources_unchanged(initial, before, allow_loaded_additions=True)
        write_json(args.output_dir / "source_manifest.json", before)
        freeze_sources(before, args.output_dir, args.parent_dir)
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
        write_json(args.output_dir / "summary.json", summarize(raw["samples"], raw["verification"], raw["counts"]))
        raw["status"] = "complete_proof_stage4c_sc_microbenchmark_B_missing"
        write_json(args.output_dir / "raw.json", raw)
    except BaseException as exc:
        raw.update(status="failed_stop_no_rerun", error=repr(exc))
        write_json(args.output_dir / "raw.json", raw)
        raise


if __name__ == "__main__":
    main()
