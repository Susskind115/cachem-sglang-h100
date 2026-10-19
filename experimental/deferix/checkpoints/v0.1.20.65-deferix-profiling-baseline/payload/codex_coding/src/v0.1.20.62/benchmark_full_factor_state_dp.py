r"""Serial CPU benchmark of AB, preserved A-only, and specialized State DP.

Only run the benchmark after integration has frozen the solver sources. Example:
  python -B codex_coding/src/v0.1.20.62/benchmark_full_factor_state_dp.py \
      --output codex_coding/results/v0.1.20.62/state_dp_cpu_r1

--self-test and --help require only the standard library and never replay the
real workload. Pickles are accepted only from the trusted local worker capture.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import shlex
import statistics
import sys
import time
import traceback
from types import SimpleNamespace


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEFAULT_WORKER = ROOT / (
    "codex_coding/results/v0.1.20.62/"
    "full_factor_shadow_compare_r1_20261014/shadow/r1/worker_3750795")
ARMS = ("ab", "old_a", "state_dp")
COST_KEYS = ("cost_path", "recovery_cost_path", "prefill_cost_path", "chain_cost_path")
TOLERANCE = 1e-7
NUMERIC_FIELDS = (
    "score_ms", "baseline_active_tokens", "layout_active_tokens", "restore_ms",
    "action_cost_ms", "exploration_bonus_ms")


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def json_evidence(value):
    # Keep invalid numeric solver outputs reviewable in strict JSON evidence.
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: json_evidence(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_evidence(item) for item in value]
    return value


def write_json(path, value):
    path.write_text(json.dumps(json_evidence(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_row(stream, value):
    stream.write(json.dumps(json_evidence(value), sort_keys=True, allow_nan=False) + "\n")
    stream.flush()


def option_dict(option):
    value = asdict(option)
    value["states"] = list(option.states)
    value["factors"] = list(value["factors"])
    value["resource_eighths"] = option.resource_eighths
    return value


def allocation_dict(allocation):
    return {group: option_dict(option) for group, option in allocation.items()}


def normalize_online(allocation):
    result = deepcopy(allocation)
    for value in result.values():
        value["resource_eighths"] = round(value["resource_state_equivalents"] * 8)
    return result


def differences(expected, actual, path="root", *, exact_scores=False):
    """Exact structure/layout comparison; absolute tolerance only for scores."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        errors = []
        if expected.keys() != actual.keys():
            errors.append(dict(path=path, reason="keys", expected=sorted(expected),
                               actual=sorted(actual)))
        for key in expected.keys() & actual.keys():
            errors.extend(differences(expected[key], actual[key], f"{path}.{key}",
                                      exact_scores=exact_scores))
        return errors
    if isinstance(expected, (tuple, list)) and isinstance(actual, (tuple, list)):
        if len(expected) != len(actual):
            return [dict(path=path, reason="length", expected=expected, actual=actual)]
        return [error for index, (left, right) in enumerate(zip(expected, actual))
                for error in differences(left, right, f"{path}[{index}]", exact_scores=exact_scores)]
    if path.rsplit(".", 1)[-1] in NUMERIC_FIELDS:
        equal = (isinstance(expected, (int, float))
                 and isinstance(actual, (int, float))
                 and math.isfinite(expected) and math.isfinite(actual)
                 and abs(expected - actual) <= TOLERANCE)
        if exact_scores and path.rsplit(".", 1)[-1] == "score_ms":
            equal = equal and expected == actual
    else:
        equal = expected == actual
    return [] if equal else [dict(path=path, reason="value", expected=expected, actual=actual)]


def arm_order(repeat):
    start = repeat % len(ARMS)
    return ARMS[start:] + ARMS[:start]


@contextmanager
def demand_environment(config):
    # AB's constructor reads env before we explicitly set its demand config.
    values = dict(DEFERIX_DEMAND_MODE=config["mode"],
                  DEFERIX_DEMAND_PRIOR_STRENGTH=str(config["strength"]),
                  DEFERIX_DEMAND_POSITION_BINS=str(config["position_bins"]),
                  DEFERIX_DEMAND_LENGTH_BINS=str(config["length_bins"]))
    before = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def load_runtime():
    # Set these before numpy/torch imports, not after initializing thread pools.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
    import numpy
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from chunk_prefill_planner import ChunkPrefillFactorAwarePlanner
    from full_factor_state_planner import (
        FullFactorStatePlanner, evaluate_layout, validate_layouts)
    from full_factor_state_dp import FullFactorStateDPPlanner
    from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig
    from sglang.srt.mem_cache.convreplay_global_allocator import allocate_options_exact
    from sglang.srt.mem_cache.convreplay_unified_value import (
        LayoutOption, RESTORE_CURVE, UnifiedPlannerConfig, UnifiedValuePlanner)

    def factory(arm, receipt, settings):
        config = UnifiedPlannerConfig(**receipt["config"])
        demand = DemandPosteriorConfig(**settings["demand_config"])
        core = UnifiedValuePlanner(restore_table=RESTORE_CURVE, config=config)
        args = (core, *(settings[key] for key in COST_KEYS))
        with demand_environment(asdict(demand)):
            if arm == "ab":
                solver = ChunkPrefillFactorAwarePlanner(*args)
                solver.demand_posterior_config = demand
            else:
                cls = {"old_a": FullFactorStatePlanner,
                       "state_dp": FullFactorStateDPPlanner}[arm]
                solver = cls(*args, demand_config=demand)
        return solver

    def decode(value):
        values = {key: value[key] for key in (*NUMERIC_FIELDS,
                                             "resource_state_equivalents")}
        return LayoutOption(states=tuple(value["states"]), factors=(), **values)

    return SimpleNamespace(factory=factory, allocate=allocate_options_exact,
                           evaluate=evaluate_layout, validate=validate_layouts,
                           decode=decode,
                           versions=dict(numpy=numpy.__version__, torch=torch.__version__))


def source_candidates():
    paths = list(HERE.glob("*.py"))
    paths.extend((ROOT / "main_lib/sglang/python/sglang/srt/mem_cache").glob("convreplay*.py"))
    return {str(path.resolve()): path.read_bytes() for path in paths}


def freeze_sources(output, before_import):
    paths = {str(Path(__file__).resolve())}
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and name.endswith(".py"):
            path = Path(name).resolve()
            if path.is_relative_to(HERE) or path.is_relative_to(ROOT / "main_lib/sglang/python"):
                paths.add(str(path))
    result = []
    for name in sorted(paths):
        path = Path(name)
        payload = path.read_bytes()
        if name in before_import and before_import[name] != payload:
            raise ValueError(f"Source changed during import: {name}")
        frozen = output / "inputs/sources" / path.relative_to(ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        frozen.write_bytes(payload)
        result.append(dict(path=name, sha256=sha256(payload),
                           frozen=str(frozen.relative_to(output))))
    return result


def freeze_inputs(worker, output):
    """Check all receipts before unpickling; preserve the exact source bytes."""
    frozen = output / "inputs"
    frozen.mkdir()
    receipt_bytes = (worker / "settings.json").read_bytes()
    online_bytes = (worker / "shadow_results.jsonl").read_bytes()
    (frozen / "settings.json").write_bytes(receipt_bytes)
    (frozen / "shadow_results.jsonl").write_bytes(online_bytes)
    receipt = json.loads(receipt_bytes)
    if receipt["config"]["enable_factors"]:
        raise ValueError("This benchmark requires enable_factors=False")
    settings = deepcopy(receipt["settings"])
    costs = []
    (frozen / "costs").mkdir()
    for key in COST_KEYS:
        original = settings[key]
        if original is None and key == "chain_cost_path":
            continue
        path = Path(original).resolve()
        payload = path.read_bytes()
        digest = sha256(payload)
        target = frozen / "costs" / (key + ".json")
        target.write_bytes(payload)
        if digest != settings["cost_hashes"][key]:
            write_json(output / "input_mismatch.json", dict(
                kind="cost_hash", path=str(path), frozen=str(target.relative_to(output)),
                expected=settings["cost_hashes"][key], actual=digest))
            raise ValueError(f"Cost hash mismatch: {key}: {path}")
        settings[key] = str(target.resolve())
        costs.append(dict(key=key, path=str(path), sha256=digest,
                          frozen=str(target.relative_to(output))))
    online = [json.loads(line) for line in online_bytes.splitlines() if line.strip()]
    paths = {path.stem: path for path in (worker / "snapshots").glob("*.pkl")}
    ids = [row["snapshot_id"] for row in online]
    if not paths or len(ids) != len(set(ids)) or set(ids) != set(paths):
        raise ValueError("Snapshots and unique online result IDs must match exactly")
    (frozen / "snapshots").mkdir()
    snapshots = []
    with (output / "online_expected.jsonl").open("x") as stream:
        # Log order is the worker's observed order, including any revision gaps.
        for index, row in enumerate(online):
            path = paths[row["snapshot_id"]]
            payload = path.read_bytes()
            digest = sha256(payload)
            target = frozen / "snapshots" / path.name
            target.write_bytes(payload)
            if digest != row["input_sha256"] or not row["input_unchanged"]:
                write_json(output / "input_mismatch.json", dict(
                    kind="snapshot_hash_or_mutation", path=str(path),
                    frozen=str(target.relative_to(output)), expected=row["input_sha256"],
                    actual=digest, input_unchanged=row["input_unchanged"]))
                raise ValueError(f"Untrusted or changed snapshot: {path}")
            snapshots.append(dict(index=index, snapshot_id=row["snapshot_id"],
                                  path=str(path.resolve()), sha256=digest,
                                  frozen=str(target.relative_to(output)),
                                  payload=payload, online=row))
            write_row(stream, row)
    return receipt, settings, snapshots, dict(
        settings_sha256=sha256(receipt_bytes), online_sha256=sha256(online_bytes), costs=costs)


def timed_solve(solver, job, allocate):
    """Same solve body as solve_snapshot; retain menus without wrapping calls."""
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    menus = solver.build_menus(job["inputs"], budget=job["budget"],
                               current_layouts=job["layouts"])
    allocation = allocate(menus, global_budget_state_equivalents=job["budget"],
                          current_layouts=job["layouts"])
    cpu_ns = time.process_time_ns() - cpu
    wall_ns = time.perf_counter_ns() - wall
    return menus, allocation, wall_ns / 1e6, cpu_ns / 1e6


def measure(api, receipt, settings, snapshots, repeats, raw_stream):
    records = []
    effective_config = None
    for repeat in range(repeats):
        for position, arm in enumerate(arm_order(repeat)):
            solver = api.factory(arm, receipt, settings)
            actual = dict(config=asdict(solver.core.config),
                          demand_config=asdict(solver.demand_posterior_config))
            if effective_config is None:
                effective_config = actual
            if actual != effective_config or actual["demand_config"] != settings["demand_config"]:
                raise ValueError(f"Solvers do not share explicit effective config: {arm}")
            for snapshot in snapshots:
                # Deserialize a fresh working copy; canonical input stays bytes.
                job = pickle.loads(snapshot["payload"])
                solver.set_coverage(job["factor_coverage"])
                before = pickle.dumps(job, protocol=5)
                record = dict(repeat=repeat, arm=arm, arm_position=position,
                              sequence_index=snapshot["index"],
                              snapshot_id=snapshot["snapshot_id"],
                              snapshot_sha256=snapshot["sha256"],
                              group_count=len(job["inputs"]), budget=job["budget"],
                              measured=job["_shadow_measured"], epoch=job["epoch"],
                              revision=job["revision"], observed=job["observed"])
                try:
                    menus, allocation, wall_ms, cpu_ms = timed_solve(solver, job, api.allocate)
                    record.update(wall_solve_ms=wall_ms, cpu_solve_ms=cpu_ms,
                                  menus={g: [option_dict(o) for o in options]
                                         for g, options in menus.items()},
                                  allocation=allocation_dict(allocation),
                                  diagnostics=deepcopy(solver.diagnostics),
                                  ab_a=allocation_dict(getattr(solver, "last_a", {})),
                                  ab_b=allocation_dict(getattr(solver, "last_b", {})))
                except Exception:
                    record["error"] = traceback.format_exc()
                    write_row(raw_stream, record)
                    raise
                after = pickle.dumps(job, protocol=5)
                record.update(input_before_sha256=sha256(before), input_after_sha256=sha256(after),
                              input_unchanged=before == after)
                if before != after:
                    record["mutated_input_pickle_hex"] = after.hex()
                write_row(raw_stream, record)
                records.append(record)
                if before != after:
                    raise ValueError(f"Solver mutated snapshot: {arm}, {snapshot['snapshot_id']}")
            # No menu validation or rescoring touches these timing caches.
            del solver
    return records, effective_config


def validate_record(api, scorer, snapshot, record):
    job = pickle.loads(snapshot["payload"])
    scorer.set_coverage(job["factor_coverage"])
    before = pickle.dumps(job, protocol=5)
    errors, rescored = [], {}
    try:
        api.validate(scorer, job["inputs"],
                     {g: api.decode(o) for g, o in record["allocation"].items()},
                     budget=job["budget"])
    except Exception:
        errors.append(dict(path="allocation", reason="infeasible",
                           error=traceback.format_exc()))
    for section in ("allocation", "menus", "ab_a", "ab_b"):
        rescored[section] = {}
        for group, values in record[section].items():
            options = values if section == "menus" else [values]
            checked = []
            for index, option in enumerate(options):
                path = f"{section}.{group}[{index}]"
                try:
                    if option["factors"]:
                        raise ValueError("State-only result contains Factors")
                    evaluated = option_dict(api.evaluate(
                        scorer, *job["inputs"][group], tuple(option["states"])))
                    checked.append(evaluated)
                    errors.extend(differences(evaluated, option, path))
                except Exception:
                    checked.append(None)
                    errors.append(dict(path=path, reason="rescore", error=traceback.format_exc()))
            rescored[section][group] = checked if section == "menus" else checked[0]
    if before != pickle.dumps(job, protocol=5):
        errors.append(dict(path="snapshot", reason="validation mutated input"))
    return dict(repeat=record["repeat"], arm=record["arm"],
                snapshot_id=record["snapshot_id"], errors=errors, rescored=rescored)


def validate_results(api, receipt, settings, snapshots, records, output):
    indexed = {(r["repeat"], r["snapshot_id"], r["arm"]): r for r in records}
    lookup = {s["snapshot_id"]: s for s in snapshots}
    failed, informational = 0, 0
    with (output / "validation.jsonl").open("x") as validation, \
            (output / "differential.jsonl").open("x") as differential, \
            (output / "mismatches.jsonl").open("x") as mismatches:
        def comparison(label, expected, actual, repeat, identity, required, *, exact_scores=False):
            nonlocal failed, informational
            errors = differences(expected, actual, exact_scores=exact_scores)
            if errors:
                failed += int(required)
                informational += int(not required)
                write_row(mismatches, dict(kind=label, required=required, repeat=repeat,
                                          snapshot_id=identity, errors=errors,
                                          expected=expected, actual=actual))
            return not errors

        # Independent old scorer: never use a solver that supplied a timed sample.
        scorer = api.factory("old_a", receipt, settings)
        for record in records:
            result = validate_record(api, scorer, lookup[record["snapshot_id"]], record)
            write_row(validation, result)
            if result["errors"]:
                failed += 1
                write_row(mismatches, dict(kind="rescore_or_feasibility", required=True,
                                          raw_record=record, **result))
        repeats = sorted({r["repeat"] for r in records})
        for repeat in repeats:
            for snapshot in snapshots:
                identity = snapshot["snapshot_id"]
                arms = {arm: indexed[repeat, identity, arm] for arm in ARMS}
                # These are all native returned old-A menus, not reconstructed
                # menus from selected layouts. Compare only after timing ends.
                write_row(differential, dict(
                    repeat=repeat, snapshot_id=identity,
                    native_old_a_menus=arms["old_a"]["menus"],
                    state_dp_menus=arms["state_dp"]["menus"],
                    native_old_a_allocation=arms["old_a"]["allocation"],
                    state_dp_allocation=arms["state_dp"]["allocation"],
                    errors={section: differences(arms["old_a"][section],
                                                 arms["state_dp"][section], exact_scores=True)
                            for section in ("menus", "allocation")}))
                for section in ("menus", "allocation"):
                    comparison(f"new_vs_old_{section}", arms["old_a"][section],
                               arms["state_dp"][section], repeat, identity, True, exact_scores=True)
                comparison("ab_initial_a_vs_old", arms["ab"]["ab_a"],
                           arms["old_a"]["allocation"], repeat, identity, True)
                comparison("ab_vs_state_dp", arms["ab"]["allocation"],
                           arms["state_dp"]["allocation"], repeat, identity, False)
                online = snapshot["online"]
                candidate_arm = ("state_dp" if settings.get("candidate_solver", "a_only")
                                 == "state_dp" else "old_a")
                for arm, name in (("ab", "mirror"), (candidate_arm, "candidate")):
                    comparison(f"online_{name}_allocation", normalize_online(online[name]["allocation"]),
                               arms[arm]["allocation"], repeat, identity, True)
                for section in ("ab_a", "ab_b"):
                    comparison(f"online_{section}", normalize_online(online[section]),
                               arms["ab"][section], repeat, identity, True)
                if repeat:
                    for arm in ARMS:
                        for section in ("menus", "allocation"):
                            comparison(f"repeat_reproducibility_{arm}_{section}",
                                       indexed[0, identity, arm][section], arms[arm][section],
                                       repeat, identity, True)
    return dict(required_mismatch_count=failed, informational_ab_difference_count=informational,
                tolerance=TOLERANCE, tolerance_kind="absolute; numeric score components only",
                new_vs_old_score_ms="exact equality; preserves raw-float global allocator ties",
                states_and_tie_layouts="exact equality; no tie-layout waiver")


def timing_stats(values):
    if not values:
        return dict(count=0, mean=None, median=None, p95=None)
    ordered = sorted(values)
    # Explicit linear interpolation, identical to numpy's default percentile.
    location = (len(ordered) - 1) * .95
    low = math.floor(location)
    fraction = location - low
    p95 = ordered[low] * (1 - fraction) + ordered[math.ceil(location)] * fraction
    return dict(count=len(values), mean=statistics.mean(values),
                median=statistics.median(values), p95=p95)


def summarize(records, validation):
    cohorts = {}
    for name, selected in (("all", records),
                           ("measured", [r for r in records if r["measured"]]),
                           ("unmeasured", [r for r in records if not r["measured"]])):
        times = {arm: {metric: timing_stats([r[metric] for r in selected if r["arm"] == arm])
                       for metric in ("wall_solve_ms", "cpu_solve_ms")} for arm in ARMS}
        pairs = {}
        for candidate, reference in (("state_dp", "old_a"), ("state_dp", "ab"), ("old_a", "ab")):
            indexed = {(r["repeat"], r["snapshot_id"]): r for r in selected if r["arm"] == reference}
            metrics = {}
            for metric in ("wall_solve_ms", "cpu_solve_ms"):
                raw = []
                for r in selected:
                    if r["arm"] != candidate:
                        continue
                    base = indexed[r["repeat"], r["snapshot_id"]][metric]
                    raw.append(dict(repeat=r["repeat"], snapshot_id=r["snapshot_id"],
                                    reference_ms=base, candidate_ms=r[metric],
                                    reduction_percent=100 * (base - r[metric]) / base if base > 0 else None))
                base_total = sum(r["reference_ms"] for r in raw)
                new_total = sum(r["candidate_ms"] for r in raw)
                metrics[metric] = dict(
                    paired_reduction_percent=timing_stats([r["reduction_percent"] for r in raw
                                                          if r["reduction_percent"] is not None]),
                    total_reduction_percent=100 * (base_total - new_total) / base_total if base_total else None,
                    pairs=raw)
            pairs[f"{candidate}_vs_{reference}"] = metrics
        cohorts[name] = dict(timing_ms=times, paired=pairs)
    return dict(
        status="failed" if validation["required_mismatch_count"] else "passed",
        validation=validation, cohorts=cohorts,
        percent_definition="100 * (reference_ms - candidate_ms) / reference_ms; positive is faster",
        measurement_origin="this CPU frozen-snapshot run; no historical timing mixed in",
        spc_state_only=dict(status="missing", timing_ms=None, speedup_percent=None,
                            reason="No comparable SPC solver baseline for these frozen inputs/configuration"),
        roles=dict(ab="ChunkPrefillFactorAwarePlanner (AB reference)",
                   old_a="FullFactorStatePlanner (preserved previous A-only implementation)",
                   state_dp="FullFactorStateDPPlanner (current specialized implementation)"))


def check_files(entries):
    errors = []
    for item in entries:
        path = Path(item["path"])
        if not path.is_file() or sha256(path.read_bytes()) != item["sha256"]:
            errors.append(dict(path=str(path), reason="file changed since freeze"))
    return errors


def run(args):
    output = args.output.resolve()
    worker = args.worker_directory.resolve()
    if output == worker or output.is_relative_to(worker):
        raise ValueError("Output must be a new directory outside the immutable worker capture")
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, *getattr(sys, "orig_argv", [sys.executable, *sys.argv])[1:]]
    status = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                  command=shlex.join(command), argv=command,
                  cwd=str(Path.cwd()), worker_directory=str(worker), output=str(output))
    write_json(output / "status.json", status)
    try:
        receipt, settings, snapshots, provenance = freeze_inputs(worker, output)
        before_import = source_candidates()
        api = load_runtime()
        sources = freeze_sources(output, before_import)
        # Import/unpickle/setup are excluded; reject inconsistent capture metadata.
        for snapshot in snapshots:
            job = pickle.loads(snapshot["payload"])
            row = snapshot["online"]
            for key, value in (("_shadow_id", row["snapshot_id"]),
                               ("_shadow_measured", row["measured"]),
                               *((key, row[key]) for key in ("epoch", "revision", "observed"))):
                if job[key] != value:
                    raise ValueError(f"Snapshot/online metadata mismatch: {snapshot['path']}: {key}")
        manifest = dict(
            **status, **provenance, schema_version=1, receipt=receipt,
            benchmark_settings=settings, sources=sources, repeats=args.repeats,
            snapshot_count=len(snapshots), expected_default_snapshot_count=51,
            snapshots=[{k: v for k, v in s.items() if k not in ("payload", "online")} for s in snapshots],
            sequence="shadow_results.jsonl line order; all captured jobs, no subsampling",
            schedule=[dict(repeat=r, arm_order=arm_order(r)) for r in range(args.repeats)],
            timing_scope="build_menus + allocate_options_exact, serial, one complete sequence per arm",
            excluded="imports, construction, coverage, deserialization/copy, hashing, serialization, validation, rescoring",
            cache_policy="fresh solver/core/cache per arm per repeat; retained across ordered jobs; no extra warmup",
            python=sys.version, executable=sys.executable, platform=platform.platform(),
            cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            versions=api.versions,
            environment={key: os.environ.get(key) for key in (
                "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONHASHSEED")},
            cpu_only=True, torch_threads=1, torch_interop_threads=1,
            limitation="Frozen planner CPU microbenchmark; not serving throughput, TTFT, or GPU performance")
        write_json(output / "manifest.json", manifest)
        with (output / "raw_solve.jsonl").open("x") as stream:
            records, effective = measure(api, receipt, settings, snapshots, args.repeats, stream)
        validation = validate_results(api, receipt, settings, snapshots, records, output)
        guards = sources + provenance["costs"] + manifest["snapshots"]
        guards += [dict(path=str(worker / "settings.json"), sha256=provenance["settings_sha256"],
                        frozen="inputs/settings.json"),
                   dict(path=str(worker / "shadow_results.jsonl"), sha256=provenance["online_sha256"],
                        frozen="inputs/shadow_results.jsonl")]
        file_errors = check_files(guards)
        # Check copied cost/source/snapshot bytes as well as the original files.
        file_errors.extend(check_files([dict(path=str(output / item["frozen"]), sha256=item["sha256"])
                                        for item in guards if "frozen" in item]))
        validation["file_integrity_errors"] = file_errors
        validation["required_mismatch_count"] += len(file_errors)
        summary = summarize(records, validation)
        summary["effective_solver_config"] = effective
        summary["per_repeat"] = [dict(repeat=r, timing_ms={
            arm: {metric: timing_stats([row[metric] for row in records
                                       if row["repeat"] == r and row["arm"] == arm])
                  for metric in ("wall_solve_ms", "cpu_solve_ms")} for arm in ARMS})
            for r in range(args.repeats)]
        write_json(output / "summary.json", summary)
        status.update(status=summary["status"], finished_utc=datetime.now(timezone.utc).isoformat(),
                      required_mismatch_count=validation["required_mismatch_count"])
        write_json(output / "status.json", status)
        print(f"{status['status']}: {len(snapshots)} snapshots x {args.repeats} repeats x 3 arms; {output}")
        return 0 if status["status"] == "passed" else 1
    except BaseException:
        status.update(status="failed", finished_utc=datetime.now(timezone.utc).isoformat(),
                      error=traceback.format_exc())
        write_json(output / "status.json", status)
        print(status["error"], file=sys.stderr)
        return 1


def self_test():
    """Exercise harness contracts using synthetic jobs, without importing solvers."""
    import io
    import tempfile
    import unittest
    from dataclasses import dataclass
    from unittest.mock import patch

    @dataclass
    class Config:
        enable_factors: bool = False

    @dataclass
    class Demand:
        mode: str = "frequency"

    @dataclass
    class Option:
        states: tuple = (64,)
        factors: tuple = ()
        resource_state_equivalents: int = 1
        score_ms: float = -1.0
        baseline_active_tokens: float = 128.0
        layout_active_tokens: float = 64.0
        restore_ms: float = 0.2
        action_cost_ms: float = 0.1
        exploration_bonus_ms: float = 0.0

        @property
        def resource_eighths(self):
            return self.resource_state_equivalents * 8

    class Tests(unittest.TestCase):
        def test_exact_ties_and_all_numeric_components(self):
            value = option_dict(Option())
            self.assertFalse(differences(value, deepcopy(value)))
            for field in NUMERIC_FIELDS:
                changed = deepcopy(value)
                changed[field] += 5e-8
                self.assertFalse(differences(value, changed), field)
                if field == "score_ms":
                    self.assertTrue(differences(value, changed, exact_scores=True))
                changed[field] += 2e-7
                self.assertTrue(differences(value, changed), field)
            changed = deepcopy(value)
            changed["states"] = [128]
            self.assertTrue(differences(value, changed))
            changed["score_ms"] = float("nan")
            self.assertTrue(differences(value, changed))

        def test_serial_rotation_cache_and_timing_boundary(self):
            made, events = [], []

            class Solver:
                def __init__(self, arm):
                    self.arm, self.seen = arm, []
                    self.core = SimpleNamespace(config=Config())
                    self.demand_posterior_config = Demand()
                    self.diagnostics = {}

                def set_coverage(self, coverage):
                    events.append("coverage")

                def build_menus(self, inputs, **kwargs):
                    events.append("build")
                    self.seen.append(inputs["g"][0])
                    self.diagnostics = dict(jobs=len(self.seen))
                    return {"g": [Option()]}

            def factory(arm, *_):
                solver = Solver(arm)
                made.append(solver)
                return solver

            def allocate(menus, **kwargs):
                events.append("allocate")
                return {g: options[0] for g, options in menus.items()}

            def clock():
                events.append("clock")
                return len(events) * 1000000

            snapshots = []
            for index in range(2):
                job = dict(inputs={"g": (index, None)}, budget=1, layouts={},
                           factor_coverage={}, _shadow_measured=True, epoch=1,
                           revision=index, observed=index)
                payload = pickle.dumps(job)
                snapshots.append(dict(index=index, snapshot_id=str(index), payload=payload,
                                      sha256=sha256(payload)))
            api = SimpleNamespace(factory=factory, allocate=allocate)
            stream = io.StringIO()
            with patch.object(time, "perf_counter_ns", clock), \
                    patch.object(time, "process_time_ns", clock):
                records, _ = measure(api, {}, {"demand_config": asdict(Demand())},
                                     snapshots, 3, stream)
            self.assertEqual(len(made), 9)
            self.assertEqual([s.arm for s in made], [a for r in range(3) for a in arm_order(r)])
            self.assertTrue(all(s.seen == [0, 1] for s in made))
            self.assertEqual(len(records), 18)
            self.assertTrue(all(r["input_unchanged"] for r in records))
            self.assertEqual(events, [event for _ in range(18) for event in
                                     ("coverage", "clock", "clock", "build", "allocate", "clock", "clock")])
            summary = summarize(records, dict(required_mismatch_count=0))
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["spc_state_only"]["status"], "missing")
            self.assertEqual(summary["cohorts"]["all"]["timing_ms"]["ab"]["wall_solve_ms"]["count"], 6)

        def test_p95_and_paired_sign(self):
            self.assertAlmostEqual(timing_stats([1, 2, 3, 4])["p95"], 3.85)
            records = [dict(arm=arm, repeat=0, snapshot_id="s", measured=True,
                            wall_solve_ms=value, cpu_solve_ms=value)
                       for arm, value in zip(ARMS, (10, 8, 4))]
            result = summarize(records, dict(required_mismatch_count=1))
            self.assertEqual(result["status"], "failed")
            pairs = result["cohorts"]["all"]["paired"]
            self.assertEqual(pairs["state_dp_vs_old_a"]["wall_solve_ms"]["total_reduction_percent"], 50)
            self.assertEqual(pairs["state_dp_vs_ab"]["cpu_solve_ms"]["paired_reduction_percent"]["mean"], 60)

        def test_mismatch_raw_evidence_and_online_allocations(self):
            option = option_dict(Option())
            allocation = {"g": option}
            online_allocation = {"g": {k: v for k, v in option.items() if k != "resource_eighths"}}
            job = dict(inputs={"g": (None, None)}, factor_coverage={}, budget=1)
            snapshot = dict(snapshot_id="s", payload=pickle.dumps(job), online=dict(
                mirror=dict(allocation=online_allocation), candidate=dict(allocation=online_allocation),
                ab_a=online_allocation, ab_b=online_allocation))
            records = [dict(repeat=0, arm=arm, snapshot_id="s", allocation=deepcopy(allocation),
                            menus={"g": [deepcopy(option)]},
                            ab_a=deepcopy(allocation) if arm == "ab" else {},
                            ab_b=deepcopy(allocation) if arm == "ab" else {}) for arm in ARMS]
            records[-1]["allocation"]["g"]["states"] = [128]
            records[-1]["menus"]["g"][0]["states"] = [128]
            api = SimpleNamespace(
                factory=lambda *_: SimpleNamespace(set_coverage=lambda _: None),
                validate=lambda *a, **kw: None, decode=lambda value: value,
                evaluate=lambda scorer, data, runtime, states: Option(states=states))
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                result = validate_results(api, {}, {}, [snapshot], records, output)
                self.assertEqual(result["required_mismatch_count"], 2)
                self.assertEqual(result["informational_ab_difference_count"], 1)
                rows = [json.loads(line) for line in (output / "mismatches.jsonl").read_text().splitlines()]
                self.assertTrue(any(row["kind"] == "new_vs_old_menus" and row["actual"] for row in rows))
                native = json.loads((output / "differential.jsonl").read_text())
                self.assertEqual(native["native_old_a_menus"], {"g": [option]})
                rescored = [json.loads(line) for line in (output / "validation.jsonl").read_text().splitlines()]
                self.assertEqual(rescored[-1]["rescored"]["allocation"]["g"]["states"], [128])

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker-directory", type=Path, default=DEFAULT_WORKER,
                        help="Trusted local capture with settings.json, shadow_results.jsonl and snapshots/ (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="New result directory; existing directories are refused")
    parser.add_argument("--repeats", type=int, default=3, help="Fresh ordered sequences per arm (default: %(default)s)")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic harness tests only; no solver imports or real snapshot replay")
    args = parser.parse_args()
    if args.self_test:
        if args.output is not None:
            parser.error("--self-test does not use --output")
        return self_test()
    if args.output is None:
        parser.error("--output is required for a benchmark run")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
