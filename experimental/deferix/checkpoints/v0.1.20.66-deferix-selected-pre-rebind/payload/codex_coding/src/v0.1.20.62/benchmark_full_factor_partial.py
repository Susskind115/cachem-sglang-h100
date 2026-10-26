"""Frozen, serial CPU comparison of precise v1, partial precise, and linear arms.

Main owns real execution after sources are frozen. --self-test is synthetic;
--loader-smoke only imports/constructs the three solvers (no replay/timing).
Default: original frozen51, 39 qualified, the same 12 rejected, three repeats.
The common fine v1 score is an imperfect diagnostic reference, not true TTFT
or a theorem that a surrogate-selected layout is suboptimal. Models differ in
linearization, prefix-cost averaging, and credit for partial Factor coverage.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import pickle
import platform
import shlex
import signal
import sys
import traceback
from types import SimpleNamespace

sys.dont_write_bytecode = True
import benchmark_full_factor_bucket as bucket

grid, base = bucket.grid, bucket.base
ARMS = ("precise", "precise_partial", "linear_reference", "linear_hull")
MAX_SECONDS = 600
# Observed in full_factor_bucket_validation_20261015/frozen51/coverage_census.jsonl.
DEFAULT_REJECTED_IDS = tuple(f"3750795-{n:06d}" for n in
                             (42, 43, 44, 45, 48, 49, 51, 52, 53, 55, 56, 57))
DEFAULT_RECEIPT_HASHES = dict(
    settings_sha256="0acded397be7c199c62fe0e9c97c1ef7a6eabc3d616b13f63641a3c457c7a498",
    online_sha256="ed1b071284b5516018cac0931ff2f635c245750ca3476ce019d4c9ff92dc8ea1")
FINE_REFERENCE = (
    "Diagnostic imperfect precise v1 reference; not measured TTFT or proof of "
    "new-model suboptimality. Differences include linearization, prefix-cost "
    "averaging, and partial Factor coverage credit (v1's uncovered-row branch "
    "ignores partial coverage). Positive candidate-minus-v1 means higher "
    "diagnostic v1 cost only; model approximation is not an algorithm error.")


def arm_order(repeat):
    start = repeat % len(ARMS)
    return ARMS[start:] + ARMS[:start]


class Budget:
    def __init__(self, seconds=MAX_SECONDS):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Deadline seconds must be finite and positive")
        self.seconds = seconds
        self.stop = base.time.monotonic() + seconds
        self.stage = "initialization"

    def check(self, stage):
        self.stage = stage
        if base.time.monotonic() >= self.stop:
            self.expired()

    def expired(self, *_):
        raise TimeoutError(f"{self.seconds:g}-second total deadline exceeded at {self.stage}")

    @contextmanager
    def guard(self):
        previous = signal.signal(signal.SIGALRM, self.expired)
        old_timer = signal.setitimer(signal.ITIMER_REAL, max(.001, self.stop - base.time.monotonic()))
        try:
            yield self
        finally:
            signal.setitimer(signal.ITIMER_REAL, *old_timer)
            signal.signal(signal.SIGALRM, previous)


def load_runtime():
    """Public loader: same constructor as GridPlanner; no shadow integration."""
    api = grid.load_runtime()
    from full_factor_bucket_planner import FullFactorBucketPlanner
    from full_factor_partial_planner import FullFactorPartialBucketPlanner
    from full_factor_linear_planner import FullFactorLinearDPPlanner, FullFactorLinearHullPlanner
    original = api.factory
    classes = dict(precise=FullFactorBucketPlanner,
                   precise_partial=FullFactorPartialBucketPlanner,
                   linear_reference=FullFactorLinearDPPlanner, linear_hull=FullFactorLinearHullPlanner)

    def factory(arm, receipt, settings):
        template = original("grid", receipt, settings)
        with base.demand_environment(settings["demand_config"]):
            return classes[arm](template.core, *(settings[k] for k in base.COST_KEYS),
                                demand_config=template.demand_posterior_config)

    api.factory = factory
    return api


def cost_metadata(solver, arm):
    if arm == "precise":
        return None
    if arm == "precise_partial":
        return dict(score_model="precise_partial_v1",
                    service_policy="existing continuous Factor prefix then calibrated suffix prefill",
                    new_factor_planning="excluded; State-only comparison arm")
    metadata = solver.linear_cost_metadata
    if not isinstance(metadata, dict):
        raise TypeError("linear_cost_metadata must be a deterministic dict")
    # Validate serializability outside timing; retain policy, fit, slopes verbatim.
    json.dumps(metadata, sort_keys=True, allow_nan=False)
    return deepcopy(metadata)


def check_default_cohort(worker, snapshots, provenance):
    if worker != base.DEFAULT_WORKER.resolve():
        return
    rejected = tuple(s["snapshot_id"] for s in snapshots if not s["qualified"])
    if len(snapshots) != 51 or sum(s["qualified"] for s in snapshots) != 39 or rejected != DEFAULT_REJECTED_IDS:
        raise ValueError("Default cohort changed: require frozen51 / 39 valid / original 12 rejected IDs")
    if any(provenance[k] != v for k, v in DEFAULT_RECEIPT_HASHES.items()):
        raise ValueError("Default frozen receipt/sequence hash changed")


def prepare(api, receipt, settings, snapshots, stream, budget):
    reporter = api.factory("precise", receipt, settings)
    for snapshot in snapshots:
        budget.check(f"qualification {snapshot['snapshot_id']}")
        job, online = pickle.loads(snapshot["payload"]), snapshot["online"]
        before = pickle.dumps(job, protocol=5)
        expected = dict(_shadow_id=online["snapshot_id"], _shadow_measured=online["measured"],
                        **{k: online[k] for k in ("epoch", "revision", "observed")})
        if any(job[k] != v for k, v in expected.items()):
            raise ValueError("Frozen snapshot/receipt metadata mismatch")
        qualification = grid.verify_frozen_prefix_identities(job)
        snapshot["prefix_identity"] = qualification
        snapshot["qualified"] = bool(qualification["checked"] and qualification["valid"])
        reporter.set_coverage(job["factor_coverage"])
        snapshot["census"] = bucket.census(reporter, job)
        if before != pickle.dumps(job, protocol=5):
            raise ValueError("Qualification/census mutated input")
        base.write_row(stream, {k: v for k, v in snapshot.items() if k not in ("payload", "online")})


def measure(api, receipt, settings, snapshots, repeats, stream, budget=None):
    budget = budget or Budget()
    records, effective, metadata = [], None, {}
    for repeat in range(repeats):
        for position, arm in enumerate(arm_order(repeat)):
            budget.check(f"construct repeat={repeat} arm={arm}")
            solver = api.factory(arm, receipt, settings)
            config = dict(config=asdict(solver.core.config),
                          demand_config=asdict(solver.demand_posterior_config))
            effective = effective or config
            if config != effective or config["demand_config"] != settings["demand_config"]:
                raise ValueError("Effective config/demand differs between arms")
            current_metadata = cost_metadata(solver, arm)
            if arm in metadata and metadata[arm] != current_metadata:
                raise ValueError(f"Nondeterministic cost metadata for {arm}")
            other = "linear_reference" if arm == "linear_hull" else "linear_hull"
            if arm in ("linear_reference", "linear_hull") and other in metadata \
                    and metadata[other] != current_metadata:
                raise ValueError("Linear arms must share the same fitted cost model metadata")
            metadata[arm] = current_metadata
            print(f"repeat={repeat + 1}/{repeats} arm={arm}", flush=True)
            for snapshot in snapshots:
                budget.check(f"solve repeat={repeat} arm={arm} snapshot={snapshot['snapshot_id']}")
                job = pickle.loads(snapshot["payload"])
                before = pickle.dumps(job, protocol=5)
                qualification = grid.verify_frozen_prefix_identities(job)
                if qualification != snapshot["prefix_identity"]:
                    raise ValueError("Prefix identity qualification changed")
                row = dict(repeat=repeat, arm=arm, arm_position=position,
                           snapshot_id=snapshot["snapshot_id"], sequence_index=snapshot["index"],
                           input_sha256=snapshot["sha256"], measured=job["_shadow_measured"],
                           epoch=job["epoch"], revision=job["revision"], observed=job["observed"],
                           budget=job["budget"], prefix_identity=qualification,
                           linear_cost_metadata=current_metadata,
                           status="ok" if snapshot["qualified"] else "rejected")
                stopped = False
                if not snapshot["qualified"]:
                    row.update(reason="prefix_identity", conflicts=qualification["conflicts"])
                else:
                    try:
                        solver.set_coverage(job["factor_coverage"])
                        menus, allocation, wall, cpu = base.timed_solve(solver, job, api.allocate)
                        row.update(wall_solve_ms=wall, cpu_solve_ms=cpu,
                                   menus={g: [base.option_dict(o) for o in opts] for g, opts in menus.items()},
                                   allocation=base.allocation_dict(allocation),
                                   diagnostics=deepcopy(getattr(solver, "diagnostics", {})),
                                   grid_diagnostics=deepcopy(getattr(solver, "grid_diagnostics", {})))
                        if cost_metadata(solver, arm) != current_metadata:
                            raise ValueError("Cost metadata changed during sequence")
                    except TimeoutError as exc:
                        row.update(status="stopped", reason="deadline", error=str(exc))
                        stopped = True
                    except Exception:
                        row.update(status="failed", error=traceback.format_exc())
                after = pickle.dumps(job, protocol=5)
                row.update(input_before_sha256=base.sha256(before), input_after_sha256=base.sha256(after),
                           input_unchanged=before == after)
                base.write_row(stream, row)
                records.append(row)
                if before != after:
                    raise ValueError("Solver mutated frozen input")
                if stopped:
                    raise TimeoutError(row["error"])
                if (snapshot["index"] + 1) % 5 == 0 or snapshot is snapshots[-1]:
                    print(f"  jobs={snapshot['index'] + 1}/{len(snapshots)} status={row['status']}", flush=True)
            del solver
    return records, effective, metadata


def objective(options):
    value = math.fsum(o["score_ms"] for o in options)
    if not math.isfinite(value):
        raise ValueError("Nonfinite objective")
    return value


def objective_comparison(left, right, **context):
    delta = right - left
    return dict(**context, reference_objective_ms=left, candidate_objective_ms=right,
                candidate_minus_reference_ms=delta,
                within_tolerance=math.isfinite(left) and math.isfinite(right) and abs(delta) <= base.TOLERANCE)


def group_evidence(scorer, job, group):
    data, runtime = job["inputs"][group]
    rows, native = scorer.rows(data)
    covered_to = job["factor_coverage"].get(group, 0)
    covered_rows = sum(e <= covered_to for e, _, _ in rows)
    uncovered_rows = len(rows) - covered_rows
    branch = ("empty_demand" if not rows else "all_covered" if not uncovered_rows else
              "all_uncovered" if not covered_rows else "mixed_covered_uncovered")
    return dict(prefix_limit=data.current_prefix_limit, native=native,
                covered_to=covered_to, demand_rows=[list(row) for row in rows],
                effective_sample_size=getattr(data, "effective_sample_size", None),
                capture_row_available=getattr(data, "capture_row_available", None),
                covered_row_count=covered_rows, uncovered_row_count=uncovered_rows,
                has_partial_coverage=bool(rows and any(e > covered_to for e, _, _ in rows)
                                          and any(min(e, covered_to) > native for e, _, _ in rows)),
                v1_group_branch=branch,
                v1_group_menu_path="bucket" if branch == "all_covered" else "general",
                v1_service_rows=[dict(endpoint=e, suffix=s, weight=w, branch=
                                     "covered_recovery_suffix_prefill" if e <= covered_to else
                                     "uncovered_full_prefill_ignores_partial_coverage") for e, s, w in rows],
                ready=sorted(runtime.states), pending=sorted(runtime.pending_states),
                candidate_sites=list(scorer.build_grid_candidates(data, runtime)))


def validate(api, receipt, settings, snapshots, records, stream, budget=None):
    """Validate each arm in its own model; keep v1 as a diagnostic reference."""
    budget = budget or Budget()
    scorers = {}
    for arm in ARMS:
        budget.check(f"validation construct {arm}")
        scorers[arm] = api.factory(arm, receipt, settings)
    by_id = {s["snapshot_id"]: s for s in snapshots}
    validated, raw, errors, comparisons, quality = {}, {}, [], [], []
    for row in records:
        if row["status"] != "ok":
            continue
        key = row["repeat"], row["snapshot_id"], row["arm"]
        if key in raw:
            raise ValueError("Duplicate solve record")
        raw[key] = row
        budget.check(f"validation {key}")
        job = pickle.loads(by_id[row["snapshot_id"]]["payload"])
        before = pickle.dumps(job, protocol=5)
        scorer, fine = scorers[row["arm"]], scorers["precise"]
        scorer.set_coverage(job["factor_coverage"])
        fine.set_coverage(job["factor_coverage"])
        result = dict(repeat=row["repeat"], arm=row["arm"], snapshot_id=row["snapshot_id"],
                      errors=[], menus={}, allocation={}, fine_menus={}, fine_allocation={},
                      group_evidence={}, fine_reference=FINE_REFERENCE)
        try:
            if set(row["menus"]) != set(job["inputs"]):
                raise ValueError("Menu groups differ from input")
            api.grid_validate(scorer, job["inputs"], {g: api.decode(o) for g, o in
                              row["allocation"].items()}, budget=job["budget"])
            for group, options in row["menus"].items():
                budget.check(f"validate menu {key} {group}")
                data, runtime = job["inputs"][group]
                sites = list(scorer.build_grid_candidates(data, runtime))
                if sites != list(fine.build_grid_candidates(data, runtime)):
                    raise ValueError("Candidate geometry differs from precise v1")
                counts = [len(o["states"]) for o in options]
                cap = min(job["budget"], scorer.core.config.max_local_budget_state_equivalents, len(sites))
                expected = list(range(cap + 1)) if scorer.rows(data)[0] else [0]
                if sorted(counts) != expected:
                    raise ValueError(f"Missing/duplicate feasible menu budgets: {group}: {counts} != {expected}")
                result["menus"][group], result["fine_menus"][group] = {}, {}
                for option in options:
                    count = len(option["states"])
                    budget.check(f"rescore menu {key} {group} budget={count}")
                    api.grid_validate(scorer, {group: (data, runtime)}, {group: api.decode(option)}, budget=count)
                    actual = base.option_dict(api.grid_evaluate(scorer, data, runtime, tuple(option["states"])))
                    result["errors"].extend(base.differences(actual, option, f"menus.{group}.{count}"))
                    result["menus"][group][count] = actual
                    result["fine_menus"][group][count] = base.option_dict(api.grid_evaluate(
                        fine, data, runtime, tuple(option["states"])))
                selected = row["allocation"][group]
                if selected not in options:
                    raise ValueError("Selected option absent from menu")
                count = len(selected["states"])
                result["allocation"][group] = result["menus"][group][count]
                result["fine_allocation"][group] = result["fine_menus"][group][count]
                result["group_evidence"][group] = group_evidence(fine, job, group)
            # Reallocate independently rescored menus, outside all solve clocks.
            optimal = api.allocate({g: [api.decode(o) for o in opts.values()]
                                    for g, opts in result["menus"].items()},
                                   global_budget_state_equivalents=job["budget"], current_layouts=job["layouts"])
            chosen = objective(result["allocation"].values())
            expected_score = objective(base.allocation_dict(optimal).values())
            allocation_check = objective_comparison(expected_score, chosen, kind="own_global_objective")
            result["global_objective_check"] = allocation_check
            if not allocation_check["within_tolerance"]:
                result["errors"].append(allocation_check)
            result["fine_global_objective_ms"] = objective(result["fine_allocation"].values())
        except TimeoutError:
            raise
        except Exception:
            result["errors"].append(dict(reason="validation", error=traceback.format_exc()))
        if before != pickle.dumps(job, protocol=5):
            result["errors"].append(dict(reason="Validation mutated input"))
        row["validation_passed"] = not result["errors"]
        errors.extend(dict(repeat=key[0], snapshot_id=key[1], arm=key[2], detail=e) for e in result["errors"])
        if row["validation_passed"]:
            validated[key] = result
        base.write_row(stream, dict(kind="arm_validation", **result))

    # A tie may choose different states, components, or per-group State counts.
    for repeat, identity in sorted({k[:2] for k in validated}):
        budget.check(f"paired comparisons repeat={repeat} snapshot={identity}")
        context = dict(repeat=repeat, snapshot_id=identity)
        left = validated.get((repeat, identity, "linear_reference"))
        right = validated.get((repeat, identity, "linear_hull"))
        if left is not None and right is not None:
            checks = []
            for group, options in left["menus"].items():
                for count, option in options.items():
                    other = right["menus"][group][count]
                    checks.append(objective_comparison(option["score_ms"], other["score_ms"],
                                  **context, kind="linear_menu", group=group, budget=count,
                                  reference=option, candidate=other, layouts_differ=option["states"] != other["states"]))
            checks.append(objective_comparison(objective(left["allocation"].values()),
                          objective(right["allocation"].values()), **context, kind="linear_global",
                          reference=left["allocation"], candidate=right["allocation"],
                          layouts_differ=any(left["allocation"][g]["states"] != right["allocation"][g]["states"]
                                             for g in left["allocation"])))
            comparisons.extend(checks)
            errors.extend(c for c in checks if not c["within_tolerance"])
            if any(not c["within_tolerance"] for c in checks):
                for arm in ARMS[1:]:
                    raw[repeat, identity, arm]["validation_passed"] = False
            for check in checks:
                base.write_row(stream, check)
        # Repeated solves must preserve own objectives; equal-score layouts may vary.
        if repeat:
            for arm in ARMS:
                now, first = validated.get((repeat, identity, arm)), validated.get((0, identity, arm))
                if now is None or first is None:
                    continue
                checks = [objective_comparison(first["menus"][g][n]["score_ms"], o["score_ms"],
                          **context, arm=arm, kind="repeat_menu", group=g, budget=n)
                          for g, opts in now["menus"].items() for n, o in opts.items()]
                checks.append(objective_comparison(objective(first["allocation"].values()),
                              objective(now["allocation"].values()), **context, arm=arm, kind="repeat_global"))
                errors.extend(c for c in checks if not c["within_tolerance"])
                if any(not c["within_tolerance"] for c in checks):
                    raw[repeat, identity, arm]["validation_passed"] = False
                for check in checks:
                    base.write_row(stream, check)
        precise = validated.get((repeat, identity, "precise"))
        if precise is None:
            continue
        for arm in ARMS[1:]:
            candidate = validated.get((repeat, identity, arm))
            if candidate is None:
                continue
            for group, options in precise["fine_menus"].items():
                for count, option in options.items():
                    other = candidate["fine_menus"][group][count]
                    quality.append(dict(**context, arm=arm, kind="menu", group=group, budget=count,
                        precise=option, candidate_fine=other, candidate_own=candidate["menus"][group][count],
                        candidate_minus_precise_ms=other["score_ms"] - option["score_ms"],
                        layouts_differ=option["states"] != other["states"],
                        evidence=precise["group_evidence"][group]))
                option, other = precise["fine_allocation"][group], candidate["fine_allocation"][group]
                quality.append(dict(**context, arm=arm, kind="selected_group", group=group,
                    precise=option, candidate_fine=other, candidate_own=candidate["allocation"][group],
                    candidate_minus_precise_ms=other["score_ms"] - option["score_ms"],
                    layouts_differ=option["states"] != other["states"],
                    evidence=precise["group_evidence"][group]))
            quality.append(dict(**context, arm=arm, kind="selected_global",
                precise=precise["fine_allocation"], candidate_fine=candidate["fine_allocation"],
                candidate_own=candidate["allocation"],
                precise_fine_objective_ms=precise["fine_global_objective_ms"],
                candidate_fine_objective_ms=candidate["fine_global_objective_ms"],
                candidate_minus_precise_ms=candidate["fine_global_objective_ms"] - precise["fine_global_objective_ms"],
                layouts_differ=any(precise["fine_allocation"][g]["states"] != o["states"]
                                   for g, o in candidate["fine_allocation"].items())))
    return errors, comparisons, quality


def quality_stats(rows):
    deltas = [r["candidate_minus_precise_ms"] for r in rows]
    return dict(count=len(rows), higher_fine_v1_count=sum(d > base.TOLERANCE for d in deltas),
                lower_fine_v1_count=sum(d < -base.TOLERANCE for d in deltas),
                tied_fine_v1_count=sum(abs(d) <= base.TOLERANCE for d in deltas),
                differing_states_count=sum(r["layouts_differ"] for r in rows),
                delta_ms=base.timing_stats(deltas), absolute_delta_ms=base.timing_stats(list(map(abs, deltas))),
                max_delta_ms=max(deltas, default=None), min_delta_ms=min(deltas, default=None),
                max_absolute_delta_ms=max(map(abs, deltas), default=None))


def summarize(snapshots, records, errors, comparisons, quality, repeats, *, inspect_only=False):
    qualified = [s for s in snapshots if s["qualified"]]
    rejected = [dict(snapshot_id=s["snapshot_id"], input_sha256=s["sha256"],
                     prefix_identity=s["prefix_identity"]) for s in snapshots if not s["qualified"]]
    lookup = {(r["repeat"], r["snapshot_id"], r["arm"]): r for r in records
              if r["status"] == "ok" and r.get("validation_passed", False)}
    triples = [[lookup[r, s["snapshot_id"], a] for a in ARMS]
               for r in range(repeats) for s in qualified
               if all((r, s["snapshot_id"], a) in lookup for a in ARMS)]
    missing = [dict(repeat=r, snapshot_id=s["snapshot_id"], arm=a)
               for r in range(repeats) for s in qualified for a in ARMS
               if (r, s["snapshot_id"], a) not in lookup] if not inspect_only else []
    cohorts = {}
    for name, selected in (("all", triples), ("measured", [t for t in triples if t[0]["measured"]]),
                           ("unmeasured", [t for t in triples if not t[0]["measured"]])):
        timing = {arm: {key: base.timing_stats([t[i][key] for t in selected])
                       for key in ("wall_solve_ms", "cpu_solve_ms")} for i, arm in enumerate(ARMS)}
        paired = {}
        for candidate, reference in ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)):
            metrics = {}
            for key in ("wall_solve_ms", "cpu_solve_ms"):
                pairs = [dict(repeat=t[0]["repeat"], snapshot_id=t[0]["snapshot_id"],
                              reference_ms=t[reference][key], candidate_ms=t[candidate][key],
                              reduction_percent=100 * (t[reference][key] - t[candidate][key]) / t[reference][key]
                              if t[reference][key] > 0 else None) for t in selected]
                before, after = (math.fsum(p[k] for p in pairs) for k in ("reference_ms", "candidate_ms"))
                metrics[key] = dict(reference_total_ms=before, candidate_total_ms=after,
                    reduction_percent=100 * (before - after) / before if before else None,
                    speedup=before / after if after else None,
                    paired_reduction_percent=base.timing_stats([p["reduction_percent"] for p in pairs
                                                               if p["reduction_percent"] is not None]), pairs=pairs)
            paired[f"{ARMS[candidate]}_vs_{ARMS[reference]}"] = metrics
        cohorts[name] = dict(timing_ms=timing, paired=paired, matched_count=len(selected))
    return dict(status="failed" if errors or any(r["status"] == "failed" for r in records)
                else "inspected" if inspect_only else "incomplete" if missing
                else "partial_input_rejected" if rejected else "passed", errors=errors,
                input_qualification=dict(original_snapshot_count=len(snapshots), valid_snapshot_count=len(qualified),
                                         rejected_snapshot_count=len(rejected), rejected=rejected),
                expected_records=0 if inspect_only else len(snapshots) * repeats * len(ARMS),
                expected_success_records=0 if inspect_only else len(qualified) * repeats * len(ARMS),
                actual_records=len(records), missing=missing, cohorts=cohorts,
                timing_ms=cohorts["all"]["timing_ms"], timing_matched_triplet_count=len(triples),
                per_repeat=[dict(repeat=r, expected_matched_count=len(qualified),
                                 matched_count=sum(t[0]["repeat"] == r for t in triples)) for r in range(repeats)],
                linear_algorithm_comparisons=dict(count=len(comparisons),
                    failures=sum(not c["within_tolerance"] for c in comparisons),
                    equal_objective_differing_states_count=sum(c["within_tolerance"] and c["layouts_differ"]
                                                               for c in comparisons)),
                diagnostic_quality={arm: {kind: quality_stats([q for q in quality if q["arm"] == arm
                                        and q["kind"] == kind]) for kind in ("menu", "selected_group", "selected_global")}
                                    for arm in ARMS[1:]},
                quality_cohort="all independently rescored layouts, including algorithm mismatches; repeated observations",
                quality_records="quality.jsonl: every menu budget, selected group and global selection, both candidates",
                fine_reference=FINE_REFERENCE, tolerance=base.TOLERANCE,
                tolerance_kind="absolute own-model objectives; alternate equal-score layouts allowed",
                timing_cohort="successful independently validated prefix-qualified matched triplets only",
                spc_state_only=dict(status="missing", timing_ms=None, reduction_percent=None,
                                    reason="No matched frozen-input SPC State-only CPU timing"),
                previous_deferix="precise v1 FullFactorBucketPlanner: this run",
                precise_partial="FullFactorPartialStateDPPlanner: this run",
                current_deferix="FullFactorLinearHullPlanner: this run",
                linear_reference="FullFactorLinearDPPlanner: this run",
                limitation="Shadow planner CPU only; no serving/GPU/TTFT result; no candidate adoption theorem")


def loader_smoke(worker):
    receipt = json.loads((worker / "settings.json").read_bytes())
    settings = receipt["settings"]
    for key in base.COST_KEYS:
        if settings[key] is not None and base.sha256(Path(settings[key]).read_bytes()) != settings["cost_hashes"][key]:
            raise ValueError(f"Calibration hash mismatch: {key}")
    api, result = load_runtime(), {}
    for arm in ARMS:
        solver = api.factory(arm, receipt, settings)
        result[arm] = dict(class_name=type(solver).__name__, config=asdict(solver.core.config),
                           demand_config=asdict(solver.demand_posterior_config),
                           linear_cost_metadata=cost_metadata(solver, arm))
    print(json.dumps(base.json_evidence(result), sort_keys=True, indent=2))
    return 0


def run(args):
    output, worker = args.output.resolve(), args.worker_directory.resolve()
    if output == worker or output.is_relative_to(worker):
        raise ValueError("Output must be new and outside immutable worker capture")
    output.mkdir(parents=True, exist_ok=False)
    status = dict(status="running", stage="freeze", command=shlex.join([sys.executable, *sys.argv]),
                  started_utc=datetime.now(timezone.utc).isoformat(), worker_directory=str(worker))
    base.write_json(output / "status.json", status)
    budget = Budget(args.max_seconds)

    def stage(name):
        budget.check(name)
        status["stage"] = name
        base.write_json(output / "status.json", status)
        print(f"stage={name}", flush=True)

    try:
        with budget.guard():
            stage("freeze inputs")
            receipt, settings, snapshots, provenance = base.freeze_inputs(worker, output)
            stage("import and freeze sources")
            before_import = base.source_candidates()
            api = load_runtime()
            sources = base.freeze_sources(output, before_import)
            stage("qualification and census")
            with (output / "coverage_census.jsonl").open("x") as stream:
                prepare(api, receipt, settings, snapshots, stream, budget)
            check_default_cohort(worker, snapshots, provenance)
            manifest = dict(**status, **provenance, schema_version=1, receipt=receipt, settings=settings,
                sources=sources, snapshots=[{k: v for k, v in s.items() if k not in ("payload", "online")}
                                             for s in snapshots],
                repeats=args.repeats, schedule=[dict(repeat=r, arms=arm_order(r)) for r in range(args.repeats)],
                python=sys.version, executable=sys.executable, platform=platform.platform(), versions=api.versions,
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                environment={k: os.environ.get(k) for k in ("PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                cpu_only=True, torch_threads=1, torch_interop_threads=1, inspect_only=args.inspect_only,
                max_total_seconds=args.max_seconds, deadline="entire run; checked at every stage and per job/menu; no completion guarantee",
                sequence="original receipt line order; no subsampling; seeds and inputs unchanged; byte hashes preserved",
                timing="build_menus + allocate_options_exact only; serial complete sequence per arm",
                excluded="imports, construction, qualification, coverage, IO, census, hashing, metadata, validation, rescoring",
                cache="fresh planner/core per arm/repeat; caches retained across ordered jobs; no extra warmup",
                fine_reference=FINE_REFERENCE)
            base.write_json(output / "manifest.json", manifest)
            records, effective, metadata, errors, comparisons, quality = [], None, {}, [], [], []
            if not args.inspect_only:
                stage("measure")
                with (output / "raw_solve.jsonl").open("x") as stream:
                    records, effective, metadata = measure(api, receipt, settings, snapshots, args.repeats, stream, budget)
                stage("validate and diagnostic rescore")
                with (output / "validation.jsonl").open("x") as stream:
                    errors, comparisons, quality = validate(api, receipt, settings, snapshots, records, stream, budget)
                stage("write diagnostic quality")
                with (output / "quality.jsonl").open("x") as stream:
                    for row in quality:
                        budget.check("write quality record")
                        base.write_row(stream, dict(**row, fine_reference=FINE_REFERENCE))
                base.write_json(output / "linear_cost_metadata.json", metadata)
            stage("verify original and frozen integrity")
            guards = sources + provenance["costs"] + manifest["snapshots"] + [
                dict(path=str(worker / name), sha256=provenance[key], frozen="inputs/" + name)
                for name, key in (("settings.json", "settings_sha256"), ("shadow_results.jsonl", "online_sha256"))]
            for item in guards:
                budget.check(f"integrity {item['path']}")
                errors.extend(base.check_files([item, dict(path=str(output / item["frozen"]), sha256=item["sha256"])]))
            stage("summarize")
            summary = summarize(snapshots, records, errors, comparisons, quality, args.repeats, inspect_only=args.inspect_only)
            summary.update(effective_config=effective, linear_cost_metadata=metadata)
            base.write_json(output / "summary.json", summary)
            status.update(status=summary["status"])
    except BaseException as exc:
        status.update(status="incomplete" if isinstance(exc, TimeoutError) else "failed", stage=budget.stage,
                      error=traceback.format_exc(), partial_evidence="Preserved frozen inputs and all flushed JSONL rows; no complete-run claim")
        base.write_json(output / "summary.json", status)
    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    base.write_json(output / "status.json", status)
    print(json.dumps(status, sort_keys=True))
    return 0 if status["status"] in ("passed", "partial_input_rejected", "inspected") else 1


def self_test():
    """Synthetic contracts only; never imports real planners or loads real jobs."""
    import unittest
    from dataclasses import dataclass
    from contextlib import redirect_stdout
    from unittest.mock import patch

    @dataclass
    class Config:
        max_local_budget_state_equivalents: int = 1

    def option(states=(), score=0.0):
        return dict(states=list(states), factors=[], resource_state_equivalents=len(states),
                    resource_eighths=8 * len(states), **{k: score if k == "score_ms" else 0.0 for k in base.NUMERIC_FIELDS})

    def synthetic_snapshot(identity="s", index=0, qualified=True):
        data = SimpleNamespace(current_prefix_limit=128, rows=((128, 32, 1.0),))
        runtime = SimpleNamespace(states={96: 1}, pending_states=set())
        job = dict(inputs={"g": (data, runtime)}, layouts={}, budget=1, factor_coverage={"g": 64},
                   _shadow_measured=True, epoch=1, revision=index, observed=index)
        payload = pickle.dumps(job, protocol=5)
        qualification = dict(valid=qualified, checked=True, conflicts=[] if qualified else [dict(reason="prefix")])
        return dict(snapshot_id=identity, index=index, qualified=qualified, payload=payload,
                    sha256=base.sha256(payload), prefix_identity=qualification)

    class Solver:
        def __init__(self, arm):
            self.arm, self.seen = arm, []
            self.core = SimpleNamespace(config=Config())
            self.demand_posterior_config = Config()
            self.linear_cost_metadata = dict(transfer_policy="partial", fit="synthetic", slopes=[1.0])

        def set_coverage(self, coverage):
            self.coverage = coverage

        def rows(self, data):
            return data.rows, 0

        def build_grid_candidates(self, *_):
            return (64, 96)

        def build_menus(self, inputs, **kwargs):
            self.seen.append(len(self.seen))
            states = (64,) if self.arm != "linear_hull" else (96,)
            return {"g": [option(), option(states, -1.0)]}

    def allocate(menus, **kwargs):
        from itertools import product
        groups = sorted(menus)
        feasible = [opts for opts in product(*(menus[g] for g in groups))
                    if sum(o["resource_state_equivalents"] for o in opts)
                    <= kwargs["global_budget_state_equivalents"]]
        return dict(zip(groups, min(feasible, key=lambda opts: objective(opts))))

    def check(solver, inputs, allocation, *, budget):
        if set(inputs) != set(allocation) or sum(len(o["states"]) for o in allocation.values()) > budget:
            raise ValueError("budget/group violation")
        for o in allocation.values():
            if o["states"] != sorted(set(o["states"])) or not set(o["states"]) <= {64, 96}:
                raise ValueError("invalid states")
            if o["factors"] or o["resource_state_equivalents"] != len(o["states"]):
                raise ValueError("invalid resource")

    def pair_rows():
        result = []
        for arm in ARMS:
            selected = option((96,) if arm == "linear_hull" else (64,), -1.0)
            result.append(dict(repeat=0, snapshot_id="s", arm=arm, status="ok",
                               menus={"g": [option(), selected]}, allocation={"g": selected}))
        return result

    def api_for(score):
        return SimpleNamespace(factory=lambda arm, *_: Solver(arm), grid_evaluate=score,
                               grid_validate=check, decode=lambda o: o, allocate=allocate)

    class Tests(unittest.TestCase):
        def test_rotation_fresh_caches_rejections_timing_scope(self):
            made, events = [], []

            def factory(arm, *_):
                value = Solver(arm)
                made.append(value)
                return value

            def clock():
                events.append("clock")
                return len(events) * 1000000

            def solve_build(solver, inputs, **kwargs):
                events.append("build")
                return original(solver, inputs, **kwargs)

            def alloc(*args, **kwargs):
                events.append("allocate")
                return allocate(*args, **kwargs)

            original = Solver.build_menus
            snaps = [synthetic_snapshot(str(i), i, i >= 12) for i in range(51)]
            api = SimpleNamespace(factory=factory, allocate=alloc)
            stream = io.StringIO()
            with patch.object(grid, "verify_frozen_prefix_identities", side_effect=lambda job:
                              snaps[job["revision"]]["prefix_identity"]), \
                    patch.object(base, "option_dict", side_effect=lambda o: deepcopy(o)), \
                    patch.object(Solver, "build_menus", solve_build), \
                    patch.object(base.time, "perf_counter_ns", clock), \
                    patch.object(base.time, "process_time_ns", clock), redirect_stdout(io.StringIO()):
                records, _, metadata = measure(api, {}, {"demand_config": asdict(Config())}, snaps, 3, stream)
            self.assertEqual([s.arm for s in made], [a for r in range(3) for a in arm_order(r)])
            self.assertEqual(len(made), 12)
            self.assertTrue(all(len(s.seen) == 39 for s in made))
            self.assertEqual(len(records), 612)
            self.assertEqual(len(stream.getvalue().splitlines()), 612)
            self.assertEqual(sum(r["status"] == "rejected" for r in records), 144)
            self.assertTrue(all(r["input_unchanged"] for r in records))
            self.assertEqual(events, [e for _ in range(468) for e in
                                     ("clock", "clock", "build", "allocate", "clock", "clock")])
            self.assertEqual(metadata["linear_hull"]["slopes"], [1.0])
            for r in records:
                r["validation_passed"] = r["status"] == "ok"
            summary = summarize(snaps, records, [], [], [], 3)
            self.assertEqual(summary["timing_matched_triplet_count"], 117)
            self.assertEqual([r["matched_count"] for r in summary["per_repeat"]], [39, 39, 39])
            self.assertEqual(summary["status"], "partial_input_rejected")
            self.assertEqual(summary["spc_state_only"]["status"], "missing")

        def test_own_objectives_ties_and_imperfect_fine_reference(self):
            def score(solver, data, runtime, states):
                return option(states, 0.0 if not states else -1.0 +
                              (0.25 if solver.arm == "precise" and states == (96,) else 0.0))

            with patch.object(base, "option_dict", side_effect=lambda o: deepcopy(o)):
                rows = pair_rows()
                errors, comparisons, quality = validate(api_for(score), {}, {}, [synthetic_snapshot()], rows, io.StringIO())
            self.assertFalse(errors)
            self.assertTrue(all(r["validation_passed"] for r in rows))
            self.assertEqual(len(comparisons), 3)
            self.assertTrue(all(c["within_tolerance"] for c in comparisons))
            self.assertTrue(any(c["layouts_differ"] for c in comparisons))
            hull = [q for q in quality if q["arm"] == "linear_hull" and q["kind"] == "selected_global"]
            self.assertEqual(hull[0]["candidate_minus_precise_ms"], .25)
            example = next(q for q in quality if q["kind"] == "selected_group")
            self.assertTrue(example["evidence"]["has_partial_coverage"])
            self.assertEqual(example["evidence"]["v1_group_branch"], "all_uncovered")
            self.assertIn("ignores_partial", example["evidence"]["v1_service_rows"][0]["branch"])

        def test_per_row_service_branches_separate_from_group_fast_path(self):
            job = pickle.loads(synthetic_snapshot()["payload"])
            data = job["inputs"]["g"][0]
            for rows, expected, path, counts in (
                    ((), "empty_demand", "general", (0, 0)),
                    (((32, 8, .5), (64, 8, .5)), "all_covered", "bucket", (2, 0)),
                    (((32, 8, .5), (128, 8, .5)), "mixed_covered_uncovered", "general", (1, 1)),
                    (((96, 8, .5), (128, 8, .5)), "all_uncovered", "general", (0, 2))):
                data.rows = rows
                result = group_evidence(Solver("precise"), job, "g")
                self.assertEqual(result["v1_group_branch"], expected)
                self.assertEqual(result["v1_group_menu_path"], path)
                self.assertEqual((result["covered_row_count"], result["uncovered_row_count"]), counts)
                self.assertEqual(sum(r["branch"] == "covered_recovery_suffix_prefill"
                                     for r in result["v1_service_rows"]), counts[0])

        def test_bad_objective_missing_budget_and_infeasible_layout(self):
            def score(solver, data, runtime, states):
                return option(states, -1.0 if states else 0.0)

            for defect in ("objective", "budget", "geometry", "global", "resource", "nonfinite"):
                rows = pair_rows()
                if defect == "objective":
                    rows[-1]["menus"]["g"][1]["score_ms"] += 2e-7
                elif defect == "budget":
                    rows[-1]["menus"]["g"].pop(0)
                elif defect == "geometry":
                    rows[-1]["allocation"]["g"]["states"] = [192]
                elif defect == "global":
                    rows[-1]["allocation"]["g"] = rows[-1]["menus"]["g"][0]
                elif defect == "resource":
                    rows[-1]["allocation"]["g"]["resource_state_equivalents"] = 2
                else:
                    rows[-1]["allocation"]["g"]["score_ms"] = float("nan")
                with patch.object(base, "option_dict", side_effect=lambda o: deepcopy(o)):
                    errors, _, _ = validate(api_for(score), {}, {}, [synthetic_snapshot()], rows, io.StringIO())
                self.assertTrue(errors, defect)
                self.assertFalse(rows[-1]["validation_passed"], defect)

        def test_linear_disagreement_is_error_not_quality(self):
            def score(solver, data, runtime, states):
                return option(states, 0.0 if not states else -1.0 +
                              (2e-7 if solver.arm == "linear_hull" else 0.0))

            rows = pair_rows()
            rows[-1]["allocation"]["g"]["score_ms"] += 2e-7
            with patch.object(base, "option_dict", side_effect=lambda o: deepcopy(o)):
                errors, _, _ = validate(api_for(score), {}, {}, [synthetic_snapshot()], rows, io.StringIO())
            self.assertTrue(any(e.get("kind") == "linear_menu" for e in errors))
            self.assertFalse(rows[-1]["validation_passed"])
            self.assertFalse(rows[-2]["validation_passed"])

        def test_equal_global_objectives_with_alternate_group_budgets_and_repeats(self):
            snapshot = synthetic_snapshot()
            job = pickle.loads(snapshot["payload"])
            job["inputs"]["h"] = deepcopy(job["inputs"]["g"])
            job["factor_coverage"]["h"] = 64
            snapshot["payload"] = pickle.dumps(job, protocol=5)
            rows = []
            for repeat in range(2):
                for arm in ARMS:
                    state = (96,) if arm == "linear_hull" else (64,)
                    menus = {g: [option(), option(state, -1.0)] for g in ("g", "h")}
                    group = "h" if (arm == "linear_hull") != bool(repeat) else "g"
                    rows.append(dict(repeat=repeat, arm=arm, snapshot_id="s", status="ok", menus=menus,
                                     allocation={g: menus[g][1 if g == group else 0] for g in menus}))

            def score(solver, data, runtime, states):
                return option(states, -1.0 if states else 0.0)

            with patch.object(base, "option_dict", side_effect=lambda o: deepcopy(o)):
                errors, comparisons, quality = validate(api_for(score), {}, {}, [snapshot], rows, io.StringIO())
            self.assertFalse(errors)
            self.assertTrue(all(r["validation_passed"] for r in rows))
            self.assertTrue(all(c["layouts_differ"] and c["within_tolerance"] for c in comparisons
                                if c["kind"] == "linear_global"))
            self.assertTrue(all(q["candidate_minus_precise_ms"] == 0 for q in quality
                                if q["kind"] == "selected_global"))

        def test_mismatched_cost_metadata_rejected(self):
            def factory(arm, *_):
                solver = Solver(arm)
                if arm == "linear_hull":
                    solver.linear_cost_metadata["slopes"] = [2.0]
                return solver

            api = SimpleNamespace(factory=factory, allocate=allocate)
            snapshot = synthetic_snapshot()
            with patch.object(grid, "verify_frozen_prefix_identities", return_value=snapshot["prefix_identity"]), \
                    patch.object(base, "option_dict", side_effect=lambda o: deepcopy(o)), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "same fitted cost model"):
                    measure(api, {}, {"demand_config": asdict(Config())}, [snapshot], 1, io.StringIO())

        def test_tolerance_deadline_hashes_and_percentiles(self):
            self.assertTrue(objective_comparison(0, 5e-8)["within_tolerance"])
            self.assertFalse(objective_comparison(0, 2e-7)["within_tolerance"])
            self.assertFalse(objective_comparison(0, float("nan"))["within_tolerance"])
            self.assertAlmostEqual(base.timing_stats([1, 2, 3, 4])["p95"], 3.85)
            budget = Budget()
            budget.stop = -1
            with self.assertRaisesRegex(TimeoutError, "600-second.*test"):
                budget.check("test")
            snaps = [synthetic_snapshot(s, i, False) for i, s in enumerate(DEFAULT_REJECTED_IDS)]
            snaps += [synthetic_snapshot(str(i), i) for i in range(39)]
            check_default_cohort(base.DEFAULT_WORKER.resolve(), snaps, DEFAULT_RECEIPT_HASHES)
            snaps[0]["snapshot_id"] = "changed"
            with self.assertRaises(ValueError):
                check_default_cohort(base.DEFAULT_WORKER.resolve(), snaps, DEFAULT_RECEIPT_HASHES)

        def test_paired_gains_quality_and_missing_validation(self):
            snaps = [synthetic_snapshot()]
            rows = [dict(arm=a, repeat=0, snapshot_id="s", measured=True, status="ok", validation_passed=True,
                         wall_solve_ms=v, cpu_solve_ms=v) for a, v in zip(ARMS, (10, 9, 8, 4))]
            summary = summarize(snaps, rows, [], [], [], 1)
            paired = summary["cohorts"]["all"]["paired"]
            self.assertEqual(paired["linear_hull_vs_precise"]["wall_solve_ms"]["reduction_percent"], 60)
            self.assertEqual(paired["linear_hull_vs_linear_reference"]["cpu_solve_ms"]["reduction_percent"], 50)
            self.assertEqual(quality_stats([dict(candidate_minus_precise_ms=.5, layouts_differ=True)])[
                             "higher_fine_v1_count"], 1)
            rows[-1].pop("validation_passed")
            self.assertEqual(summarize(snaps, rows, [], [], [], 1)["status"], "incomplete")

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker-directory", type=Path, default=base.DEFAULT_WORKER)
    parser.add_argument("--output", type=Path, help="New result directory; never overwrites existing results")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS, help="Total run deadline (default: 600 seconds)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="Synthetic harness tests only")
    mode.add_argument("--loader-smoke", action="store_true", help="Import/construct all arms; no captured replay or timing")
    mode.add_argument("--inspect-only", action="store_true", help="Freeze and qualify only; no menus/allocation/timing")
    args = parser.parse_args()
    if args.repeats < 1 or not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("positive --repeats and finite positive --max-seconds required")
    if args.self_test or args.loader_smoke:
        if args.output is not None:
            parser.error("self-test/loader-smoke do not use --output")
        if args.self_test:
            return self_test()
        budget = Budget(args.max_seconds)
        with budget.guard():
            return loader_smoke(args.worker_directory.resolve())
    if args.output is None:
        parser.error("--output required for inspect or real benchmark")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
