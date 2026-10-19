"""Offline real-capsule group-reuse comparison; inspect/verify never time calls.

Each capsule is independent. A cold capture and a second capture in one scope
replay the SAME state, not a historical sequence of record retirements. Timing
is opt-in, serial, and fixed at three rounds. No affinity or host probes.
Measured inputs share post-capture demand; original first-demand collection is
excluded. Cold means an empty group cache, not the original historical process.
Profile mode runs one pair per arm on the first capsule, with separate outputs.
"""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import statistics
import sys

from audit_snapshot_cpu_inputs import digest, input_components


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / ("codex_coding/results/v0.1.20.62/"
    "cpu_inputs_req84_r2/state_plain/cpu_inputs/cpu_inputs_rank0.pkl")
ARMS = ("reference", "group_reuse", "validated_groups")
DEMAND_FIELDS = ("_demand", "_demand_token", "_weighted_demand", "_posterior_reports")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_input(path):
    raw = path.read_bytes()
    receipt_path = path.with_suffix(".json")
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    sha = hashlib.sha256(raw).hexdigest()
    require(sha == receipt["sha256"], "Input does not match JSON SHA256 receipt")
    require(len(raw) == receipt["bytes"], "Input byte count differs from receipt")
    payload = pickle.loads(raw)
    require(payload["rank"] == receipt["rank"] == 0, "Only rank0 is supported")
    require(not payload["errors"] and not receipt["errors"], "Capture contains errors")
    require(len(payload["snapshots"]) == receipt["snapshots"] > 0, "Snapshot count differs")
    require(len(payload["hashes"]) == receipt["hashes"], "Hash count differs")
    rows = []
    for position, capsule in enumerate(payload["snapshots"]):
        require(capsule["schema"] == receipt["schema"] == 2, "Schema 2 is required")
        require(capsule["replay_boundary"] == receipt["replay_boundary"]
                == "frozen_inventory_valuation", "Unexpected replay boundary")
        rows.append(dict(position=position, index=capsule["index"], schema=capsule["schema"],
            records=len(capsule["records"]), nodes=len(capsule["nodes"]),
            cached_weighted_rows=sum(map(len, capsule["adapter_cache"]["_weighted_demand"].values())),
            expected_demand_rows=capsule["expected"]["demand_rows"],
            ready_states=sum(len(endpoints) for _, endpoints, _ in capsule["ready"]),
            input_sha256=digest(input_components(capsule)),
            expected_sha256=digest(capsule["expected"])))
    return payload, dict(path=str(path.resolve()), sha256=sha, receipt_path=str(receipt_path.resolve()),
        receipt_sha256=hashlib.sha256(receipt_raw).hexdigest(), bytes=len(raw), schema=receipt["schema"],
        rank=0, target=receipt["target"], snapshots=len(rows), hashes=len(payload["hashes"]),
        capsules=rows)


def provenance():
    paths = {Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and path.is_relative_to(ROOT) and path.is_file():
                paths.add(path)
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def same_sources(sources):
    require(all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
                for path, sha in sources.items()), "Replay sources changed; discard this run")


def prepare_context(capsule):
    from snapshot_cpu_replay import reconstruct

    context = reconstruct(capsule)
    store = context.adapter.store
    # reconstruct uses __new__; no store constructor established this field.
    if not hasattr(store, "_reclaim_tree_facts"):
        store._reclaim_tree_facts = None
    return context


def checked(context, snapshot):
    from snapshot_cpu_replay import semantic_snapshot

    require(semantic_snapshot(snapshot) == context.capsule["expected"],
            f"Complete online expected mismatch: capsule {context.capsule['index']}")


def demand_receipt(adapter):
    return dict(weighted_rows=sum(map(len, adapter._weighted_demand.values())),
        demand_sha256=digest(tuple((group, prefix, adapter._weighted_demand[group])
                                   for group, prefix, _ in adapter._demand)),
        groups=[dict(group=group, prefix_id=id(prefix), weighted_id=id(adapter._weighted_demand[group]),
                     prefix_tokens=len(prefix), weighted_rows=len(adapter._weighted_demand[group]))
                for group, prefix, _ in adapter._demand], costs_id=id(adapter._costs))


def reset_shared(context, demand):
    """Restore captured caches and fixed post-capture demand, outside measurement."""
    from snapshot_cpu_replay import reset

    reset(context)
    for name, value in demand.items():
        setattr(context.adapter, name, value)
    context.adapter.use_reclaim_group_reuse = False
    context.adapter._reclaim_reuse = None
    context.adapter._reclaim_record_cache = None
    require(context.adapter.store._reclaim_tree_facts is None, "Unexpected transaction tree facts")


def scope_for(helper, arm, candidate_available):
    if arm == "reference":
        return nullcontext()
    if candidate_available:
        return helper.scope(reuse_validation=(arm == ARMS[2]))
    require(arm == ARMS[1], "Candidate scope(reuse_validation=True) is not available")
    return helper.scope()


def native_pair(context, arm, candidate_available, timed=False):
    """The outer clock includes helper construction, scope entry and cleanup."""
    from reclaim_group_reuse import ReclaimGroupReuse
    from snapshot_cpu_replay import execute

    if timed:
        import time

        total_wall, total_cpu = time.perf_counter_ns(), time.thread_time_ns()
    adapter = context.adapter
    helper = ReclaimGroupReuse() if arm != "reference" else None
    adapter._reclaim_reuse = helper
    adapter.use_reclaim_group_reuse = helper is not None
    try:
        with scope_for(helper, arm, candidate_available):
            if timed:
                cold_wall, cold_cpu = time.perf_counter_ns(), time.thread_time_ns()
            cold = execute(context)
            if timed:
                cold_cpu_end, cold_wall_end = time.thread_time_ns(), time.perf_counter_ns()
                warm_wall, warm_cpu = time.perf_counter_ns(), time.thread_time_ns()
            repeated = execute(context)
            if timed:
                warm_cpu_end, warm_wall_end = time.thread_time_ns(), time.perf_counter_ns()
    finally:
        adapter.use_reclaim_group_reuse = False
        adapter._reclaim_reuse = None
    if timed:
        total_cpu_end, total_wall_end = time.thread_time_ns(), time.perf_counter_ns()
        timings = dict(cold=dict(wall_ns=cold_wall_end-cold_wall, cpu_ns=cold_cpu_end-cold_cpu),
            repeated=dict(wall_ns=warm_wall_end-warm_wall, cpu_ns=warm_cpu_end-warm_cpu),
            complete_pair=dict(wall_ns=total_wall_end-total_wall, cpu_ns=total_cpu_end-total_cpu))
    else:
        timings = None
    # Output destruction, equality checks and counter serialization are untimed.
    if helper is not None:
        require(not helper.active and not helper.groups, "Reuse scope leaked entries")
        require(not getattr(helper, "validation_memo", {}), "Validation scope leaked entries")
    return (cold, repeated), timings, dict(adapter._stats)


def validate_and_freeze(context, candidate_available):
    from snapshot_cpu_replay import execute, reset, verify
    import tree_factor_facts

    # Preserve the original captured refresh branch and every expected field.
    original_verification = verify(context)
    tree_factor_facts.use_record_fact_cache = False
    reset(context)
    context.adapter.use_reclaim_group_reuse = False
    original = execute(context)
    checked(context, original)
    adapter = context.adapter
    demand = {name: getattr(adapter, name) for name in DEMAND_FIELDS}
    receipt = demand_receipt(adapter)
    arms = ARMS if candidate_available else ARMS[:2]
    results = {}
    for arm in arms:
        reset_shared(context, demand)
        require(demand_receipt(adapter) == receipt, "Arms do not share identical demand objects")
        outputs, _, counters = native_pair(context, arm, candidate_available)
        for output in outputs:
            checked(context, output)
        require(demand_receipt(adapter) == receipt, "Capture replaced frozen demand inputs")
        if arm != "reference":
            require(counters.get("reclaim_reuse_group_misses", 0) > 0, "Cold group build was not exercised")
            require(counters.get("reclaim_reuse_group_hits", 0) > 0, "Repeated group reuse was not exercised")
        if arm == ARMS[2]:
            require(counters.get("reclaim_validation_checks", 0) > 0, "Cold validation was not exercised")
            require(counters.get("reclaim_validation_hits", 0) > 0, "Repeated validation reuse was not exercised")
        results[arm] = dict(cold_online_equal=True, repeated_online_equal=True, counters=counters)
    return demand, dict(original=original_verification, shared_demand=receipt, arms=results)


def summarize(samples):
    result = []
    for index in sorted({row["capsule_index"] for row in samples}):
        selected = [row for row in samples if row["capsule_index"] == index]
        for phase in ("cold", "repeated", "complete_pair"):
            medians = {arm: statistics.median(row["timings"][phase]["wall_ns"]
                       for row in selected if row["arm"] == arm) for arm in ARMS}
            result.append(dict(capsule_index=index, phase=phase, wall_ns_medians=medians,
                candidate_reduction_vs_baseline_pct=100*(1-medians[ARMS[2]]/medians[ARMS[0]]),
                candidate_reduction_vs_previous_pct=100*(1-medians[ARMS[2]]/medians[ARMS[1]])))
    return result


def profile_path(output, arm):
    return output.with_name(f"{output.stem}.{arm}.prof")


def profile_functions(stats):
    targets = (("reclaim_group_reuse.py", "group_rows"),
               ("reclaim_group_reuse.py", "_valid_weighted_rows"),
               ("factor_reclaim_value.py", "_capture"))
    result = {}
    for filename, name in targets:
        entries = []
        for (source, line, function), (primitive, total, own, cumulative, _) in stats.items():
            if Path(source).name == filename and function == name:
                entries.append(dict(source=source, line=line, primitive_calls=primitive,
                    total_calls=total, self_seconds=own, inclusive_seconds=cumulative))
        result[name] = dict(primitive_calls=sum(row["primitive_calls"] for row in entries),
            total_calls=sum(row["total_calls"] for row in entries),
            self_seconds=sum(row["self_seconds"] for row in entries),
            inclusive_seconds=sum(row["inclusive_seconds"] for row in entries), entries=entries)
    return result


def profile_pair(context, demand, arm, output):
    import cProfile
    import marshal
    import pstats

    reset_shared(context, demand)
    receipt = demand_receipt(context.adapter)
    profiler = cProfile.Profile()
    outputs, timings, counters = profiler.runcall(native_pair, context, arm, True, timed=False)
    # Preparation, original expected checks and writing never enter the profiler.
    require(timings is None, "Profile results must not enter ordinary timing samples")
    for snapshot in outputs:
        checked(context, snapshot)
    require(demand_receipt(context.adapter) == receipt, "Profile replaced frozen inputs")
    stats = pstats.Stats(profiler)
    path = profile_path(output, arm)
    # cProfile/pstats files use marshal; exclusive creation forbids overwrites.
    with path.open("xb") as destination:
        marshal.dump(stats.stats, destination)
    return dict(arm=arm, capsule_index=context.capsule["index"],
        frozen_demand_sha256=receipt["demand_sha256"], full_expected_equal=True,
        path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        functions=profile_functions(stats.stats), counters=counters)


def run(args):
    payload, input_receipt = load_input(args.input)
    report = dict(mode=args.mode, input=input_receipt, samples=[], command=sys.argv,
        python=sys.executable, candidate_interface="ReclaimGroupReuse.scope(reuse_validation=True)",
        boundary=dict(operation="Native FactorReclaimValueAdapter._capture, frozen inventory and demand",
            pair="Cold helper plus same-capsule repeated capture in one scope; no deletion or tree mutation",
            identity="One reconstructed store/runtime/planner/cost object per capsule shared across all arms; frozen demand references shared",
            derived_inputs="_capture freshly rebuilds record snapshots, matches and current READY matching each call",
            excluded=["Pool and GPU operations", "cold_tail and physical reclaim", "Live READY inventory producer", "Demand refresh producer",
                      "Reconstruction, reset, serialization, semantic checks, caller output destruction"],
            demand="reset_shared pre-fixes the verified post-capture demand for all arms; the original first-demand collection/refresh is excluded",
            cold="Cold group cache only, not the historical cold process; helper is new, captured geometry/hash/path caches restored, interpreter/hardware caches unspecified",
            complete_pair="Includes helper construction, both captures, scope entry/exit and helper cache cleanup",
            arms="reference/group_reuse/validated_groups toggle only group_rows reuse; these are not full online transaction modes",
            sequence="Capsules are independent; never claim historical continuous retirements or preserve invented cross-capsule identities"),
        spc_state_only="Missing matching baseline; this is a local CPU replay, not SPC or online TTFT",
        rounds=3 if args.mode == "benchmark" else 0)
    if args.mode == "inspect":
        report["strict_expected_status"] = "not_run"
        return report

    # Hide GPU devices before importing replay dependencies. Do not query CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from reclaim_group_reuse import ReclaimGroupReuse
    import tree_factor_facts

    candidate_available = "reuse_validation" in inspect.signature(ReclaimGroupReuse.scope).parameters
    report["candidate_available"] = candidate_available
    if args.mode in ("benchmark", "profile"):
        require(candidate_available, "Three-arm measurement requires scope(reuse_validation=...); no substitute candidate")
    sources = provenance()
    previous_switch = tree_factor_facts.use_record_fact_cache
    contexts = []
    try:
        report["verification"] = []
        selected = list(zip(payload["snapshots"], input_receipt["capsules"]))
        if args.mode == "profile":
            selected = selected[:1]
        report["selected_capsule_indices"] = [capsule["index"] for capsule, _ in selected]
        for capsule, meta in selected:
            context = prepare_context(capsule)
            demand, verification = validate_and_freeze(context, candidate_available)
            report["verification"].append(dict(index=capsule["index"], **verification))
            contexts.append((context, demand, meta))
        report["strict_expected_status"] = "all_selected_arms_cold_and_repeated_match"
        report["three_arm_verified"] = candidate_available
        # Capture lazily loaded sources before any timing and reject concurrent edits.
        same_sources(sources)
        sources = provenance()
        report["source_sha256"] = sources
        report["compatibility"] = "reconstruct initializes store._reclaim_tree_facts=None; the script retains a defensive guard for older replay revisions"
        if args.mode == "profile":
            context, demand, meta = contexts[0]
            tree_factor_facts.use_record_fact_cache = False
            report["profile_boundary"] = dict(capsules=1, pairs_per_arm=1, arms=list(ARMS),
                profiled="native_pair(timed=False): one cold capture plus one same-scope repeated capture",
                excluded="prepare_context, validate_and_freeze, reset_shared, expected checks and file writing",
                interpretation="cProfile attribution with instrumentation overhead, not unprofiled benchmark samples",
                aggregation="Per-arm profiles include both cold construction and repeated reuse; inclusive times can nest")
            report["profiles"] = []
            for arm in ARMS:
                report["profiles"].append(dict(input_sha256=meta["input_sha256"],
                    **profile_pair(context, demand, arm, args.output)))
        if args.mode == "benchmark":
            report["gc"] = dict(enabled=gc.isenabled(), thresholds=gc.get_threshold(),
                                 policy="Native in-call GC included; no manual collections during samples")
            tree_factor_facts.use_record_fact_cache = False
            for round_index in range(3):
                order = ARMS if round_index != 1 else tuple(reversed(ARMS))
                for context, demand, meta in contexts:
                    expected_receipt = demand_receipt(context.adapter)
                    for arm in order:
                        reset_shared(context, demand)
                        require(demand_receipt(context.adapter) == expected_receipt, "Input identities differ")
                        outputs, timings, counters = native_pair(context, arm, True, timed=True)
                        for output in outputs:
                            checked(context, output)
                        require(demand_receipt(context.adapter) == expected_receipt, "Frozen inputs changed")
                        report["samples"].append(dict(round=round_index, arm=arm, order=list(order),
                            capsule_index=context.capsule["index"], input_sha256=meta["input_sha256"],
                            frozen_demand_sha256=expected_receipt["demand_sha256"],
                            timings=timings, counters=counters, full_expected_equal=True))
                        del output, outputs
            report["summary"] = summarize(report["samples"])
        same_sources(sources)
        require(hashlib.sha256(args.input.read_bytes()).hexdigest() == input_receipt["sha256"],
                "Input file changed during replay")
        return report
    finally:
        tree_factor_facts.use_record_fact_cache = previous_switch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--mode", choices=("inspect", "verify", "benchmark", "profile"), default="inspect",
                        help="profile: first real capsule, one native_pair per arm; benchmark: three serial rounds")
    parser.add_argument("--output", type=Path, help="New JSON under results/v0.1.20.62; missing parent directories are created")
    args = parser.parse_args()
    if args.mode in ("benchmark", "profile") and args.output is None:
        parser.error("benchmark/profile requires --output to retain raw results")
    if args.output is not None:
        if not args.output.resolve().is_relative_to(ROOT / "codex_coding/results/v0.1.20.62"):
            parser.error("--output must be inside codex_coding/results/v0.1.20.62")
        if args.output.exists():
            parser.error("--output must be a new file")
        if args.mode == "profile" and any(profile_path(args.output, arm).exists() for arm in ARMS):
            parser.error("profile files already exist; choose a new output tag")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(args)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x") as destination:
            destination.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
