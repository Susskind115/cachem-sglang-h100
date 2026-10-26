"""CPU grid/bucket comparison on the original frozen worker jobs.

Run timed comparisons only after the main author freezes both implementations.
--inspect-only freezes/qualifies the same inputs and reports coverage without
building menus or allocating. --self-test/--help never import real planners.
Use --output under codex_coding/results/v0.1.20.62 (must not already exist).
"""

import argparse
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
import sys
import traceback
from types import SimpleNamespace

sys.dont_write_bytecode = True
import benchmark_full_factor_grid as grid

base = grid.base
ARMS = ("grid", "bucket")
MAX_SECONDS = 300


def arm_order(repeat):
    return ARMS if repeat % 2 == 0 else ARMS[::-1]


def load_runtime():
    api = grid.load_runtime()
    from full_factor_bucket_planner import FullFactorBucketPlanner
    factory = api.factory

    def make(arm, receipt, settings):
        slow = factory("grid", receipt, settings)
        if arm == "grid":
            return slow
        with base.demand_environment(settings["demand_config"]):
            return FullFactorBucketPlanner(slow.core, *(settings[k] for k in base.COST_KEYS),
                                           demand_config=slow.demand_posterior_config)
    api.factory = make
    return api


def census(solver, job):
    """Mirror only the covered-group gate; never execute either local DP."""
    groups = {}
    geometry = grid.geometry(solver, job, "grid")
    for group, (data, _) in job["inputs"].items():
        rows, native = solver.rows(data)
        covered_to = job["factor_coverage"].get(group, 0)
        reason = ("empty_demand" if not rows else "mixed_or_uncovered"
                  if any(e > covered_to for e, _, _ in rows) else None)
        groups[group] = dict(eligible=reason is None, fallback_reason=reason,
                             demand_rows=len(rows), covered_rows=sum(e <= covered_to for e, _, _ in rows),
                             covered_to=covered_to, native=native, **geometry["groups"][group])
    return dict(groups=groups, group_count=len(groups),
                eligible_groups=sum(g["eligible"] for g in groups.values()),
                fallback_groups=sum(not g["eligible"] for g in groups.values()),
                job_candidate_count=geometry["job_candidate_count"],
                max_group_candidate_count=geometry["max_group_candidate_count"],
                inventory_conflicts=geometry["inventory_conflicts"])


def prepare(api, receipt, settings, snapshots, stream):
    reporter = api.factory("grid", receipt, settings)
    for snapshot in snapshots:
        job, online = pickle.loads(snapshot["payload"]), snapshot["online"]
        before = pickle.dumps(job, protocol=5)
        expected = dict(_shadow_id=online["snapshot_id"], _shadow_measured=online["measured"],
                        **{k: online[k] for k in ("epoch", "revision", "observed")})
        if any(job[k] != value for k, value in expected.items()):
            raise ValueError("Snapshot/receipt metadata mismatch")
        qualification = grid.verify_frozen_prefix_identities(job)
        snapshot["prefix_identity"] = qualification
        snapshot["qualified"] = qualification["valid"] and qualification["checked"]
        reporter.set_coverage(job["factor_coverage"])
        snapshot["census"] = census(reporter, job)
        if before != pickle.dumps(job, protocol=5):
            raise ValueError("Input inspection mutated frozen job")
        base.write_row(stream, {k: v for k, v in snapshot.items() if k not in ("payload", "online")})


def measure(api, receipt, settings, snapshots, repeats, stream):
    records, effective = [], None
    for repeat in range(repeats):
        for position, arm in enumerate(arm_order(repeat)):
            solver = api.factory(arm, receipt, settings)
            config = dict(config=asdict(solver.core.config),
                          demand_config=asdict(solver.demand_posterior_config))
            effective = effective or config
            if config != effective or config["demand_config"] != settings["demand_config"]:
                raise ValueError("Effective planner/demand configs differ")
            print(f"repeat={repeat + 1}/{repeats} arm={arm}", flush=True)
            for snapshot in snapshots:
                job = pickle.loads(snapshot["payload"])
                before = pickle.dumps(job, protocol=5)
                qualification = grid.verify_frozen_prefix_identities(job)
                if qualification != snapshot["prefix_identity"]:
                    raise ValueError("Input qualification changed")
                row = dict(repeat=repeat, arm=arm, arm_position=position,
                           snapshot_id=snapshot["snapshot_id"], sequence_index=snapshot["index"],
                           input_sha256=snapshot["sha256"], budget=job["budget"],
                           measured=job["_shadow_measured"], prefix_identity=qualification,
                           status="rejected" if not snapshot["qualified"] else "ok")
                if not snapshot["qualified"]:
                    row.update(reason="prefix_identity", conflicts=qualification["conflicts"])
                else:
                    solver.set_coverage(job["factor_coverage"])
                    try:
                        menus, allocation, wall, cpu = base.timed_solve(solver, job, api.allocate)
                        row.update(wall_solve_ms=wall, cpu_solve_ms=cpu,
                                   menus={g: [base.option_dict(o) for o in opts] for g, opts in menus.items()},
                                   allocation=base.allocation_dict(allocation),
                                   diagnostics=deepcopy(solver.diagnostics),
                                   grid_diagnostics=deepcopy(solver.grid_diagnostics))
                    except TimeoutError:
                        raise
                    except Exception:
                        row.update(status="failed", error=traceback.format_exc())
                after = pickle.dumps(job, protocol=5)
                row.update(input_before_sha256=base.sha256(before), input_after_sha256=base.sha256(after),
                           input_unchanged=before == after)
                base.write_row(stream, row)
                records.append(row)
                if before != after:
                    raise ValueError("Planner mutated frozen input")
            del solver
    return records, effective


def compare_options(left, right, context, reported=None):
    """Layouts/components may differ at a numeric tie; retain the full witness."""
    left_score, right_score = left["score_ms"], right["score_ms"]
    delta = right_score - left_score
    equal = math.isfinite(left_score) and math.isfinite(right_score) and abs(delta) <= base.TOLERANCE
    witness = dict(**context, grid=left, bucket=right, grid_rescored_objective_ms=left_score,
                   bucket_rescored_objective_ms=right_score, bucket_minus_grid_ms=delta,
                   layouts_differ=left.get("states") != right.get("states"), numeric_tie=equal,
                   within_tolerance=equal)
    if reported is not None:
        witness["reported"] = reported
    different = left != right or (reported is not None and reported["grid"] != reported["bucket"])
    return equal, witness if different or not equal else None


def validate(api, receipt, settings, snapshots, records, stream):
    scorer = api.factory("grid", receipt, settings)
    by_id = {s["snapshot_id"]: s for s in snapshots}
    raw = {(r["repeat"], r["snapshot_id"], r["arm"]): r for r in records}
    rescored, errors, comparisons = {}, [], []
    for row in records:
        if row["status"] != "ok":
            continue
        snapshot = by_id[row["snapshot_id"]]
        job = pickle.loads(snapshot["payload"])
        before = pickle.dumps(job, protocol=5)
        scorer.set_coverage(job["factor_coverage"])
        result = dict(repeat=row["repeat"], arm=row["arm"], snapshot_id=row["snapshot_id"],
                      errors=[], menus={}, allocation={})
        try:
            if set(row["menus"]) != set(job["inputs"]):
                raise ValueError("Menu groups differ from inputs")
            api.grid_validate(scorer, job["inputs"],
                              {g: api.decode(o) for g, o in row["allocation"].items()}, budget=job["budget"])
            for group, options in row["menus"].items():
                data, runtime = job["inputs"][group]
                counts = [len(o["states"]) for o in options]
                cap = min(job["budget"], scorer.core.config.max_local_budget_state_equivalents,
                          snapshot["census"]["groups"][group]["candidate_count"])
                expected = list(range(cap + 1)) if scorer.rows(data)[0] else [0]
                if sorted(counts) != expected:
                    raise ValueError(f"Menu must cover every feasible State budget: {group}: {counts} != {expected}")
                result["menus"][group] = {}
                for option in options:
                    count = len(option["states"])
                    api.grid_validate(scorer, {group: (data, runtime)}, {group: api.decode(option)}, budget=count)
                    actual = base.option_dict(api.grid_evaluate(scorer, data, runtime, tuple(option["states"])))
                    result["errors"].extend(base.differences(actual, option, f"menus.{group}.{count}"))
                    result["menus"][group][count] = actual
                selected = row["allocation"][group]
                if selected not in options:
                    raise ValueError("Allocation option is absent from its menu")
                actual = base.option_dict(api.grid_evaluate(scorer, data, runtime, tuple(selected["states"])))
                result["errors"].extend(base.differences(actual, selected, f"allocation.{group}"))
                result["allocation"][group] = actual
                sites = list(scorer.build_grid_candidates(data, runtime))
                if row["grid_diagnostics"][group]["sites"] != sites:
                    raise ValueError("Planner used different complete grid/substitutions")
            if row["arm"] == "bucket":
                diag = row["diagnostics"]["bucket"]
                expected = snapshot["census"]
                if (diag["fast_groups"], diag["fallback_groups"]) != (
                        expected["eligible_groups"], expected["fallback_groups"]):
                    raise ValueError("Bucket fast/fallback counts differ from input census")
                for group, detail in expected["groups"].items():
                    if diag["groups"][group]["path"] != ("bucket" if detail["eligible"] else "general"):
                        raise ValueError("Bucket group path differs from eligibility")
        except TimeoutError:
            raise
        except Exception:
            result["errors"].append(dict(reason="validation", error=traceback.format_exc()))
        if before != pickle.dumps(job, protocol=5):
            result["errors"].append(dict(reason="validation mutated input"))
        row["validation_passed"] = not result["errors"]
        errors.extend(dict(repeat=row["repeat"], arm=row["arm"], snapshot_id=row["snapshot_id"], detail=e)
                      for e in result["errors"])
        if row["validation_passed"]:
            rescored[row["repeat"], row["snapshot_id"], row["arm"]] = result
        base.write_row(stream, result)
    for (repeat, identity, arm), left in rescored.items():
        if arm != "grid" or (repeat, identity, "bucket") not in rescored:
            continue
        right = rescored[repeat, identity, "bucket"]
        context = dict(repeat=repeat, snapshot_id=identity)
        pair_ok = True
        for group, options in left["menus"].items():
            for count, option in options.items():
                reported = {a: next(o for o in raw[repeat, identity, a]["menus"][group]
                                    if len(o["states"]) == count) for a in ARMS}
                equal, witness = compare_options(option, right["menus"][group][count],
                                                  dict(**context, kind="menu", group=group, budget=count), reported)
                if witness:
                    comparisons.append(witness)
                if not equal:
                    errors.append(witness)
                    pair_ok = False
        totals = {a: dict(score_ms=math.fsum(o["score_ms"] for o in result["allocation"].values()),
                          states={g: o["states"] for g, o in result["allocation"].items()})
                  for a, result in (("grid", left), ("bucket", right))}
        equal, witness = compare_options(totals["grid"], totals["bucket"], dict(**context, kind="allocation"),
                                          {a: raw[repeat, identity, a]["allocation"] for a in ARMS})
        if witness:
            comparisons.append(witness)
        if not equal:
            errors.append(witness)
        if not pair_ok or not equal:
            for a in ARMS:
                raw[repeat, identity, a]["validation_passed"] = False
        base.write_row(stream, dict(**context, kind="paired_allocation", **totals,
                                   within_tolerance=equal))
    return errors, comparisons


def summarize(snapshots, records, errors, comparisons, repeats, *, inspect_only=False):
    qualified = [s for s in snapshots if s["qualified"]]
    lookup = {(r["repeat"], r["snapshot_id"], r["arm"]): r for r in records
              if r["status"] == "ok" and r.get("validation_passed", False)}
    pairs = [(lookup[r, s["snapshot_id"], "grid"], lookup[r, s["snapshot_id"], "bucket"])
             for r in range(repeats) for s in qualified
             if all((r, s["snapshot_id"], a) in lookup for a in ARMS)]
    missing = [dict(repeat=r, snapshot_id=s["snapshot_id"], arm=a)
               for r in range(repeats) for s in qualified for a in ARMS
               if (r, s["snapshot_id"], a) not in lookup] if not inspect_only else []
    coverage = {}
    for name, cohort in (("all_inputs", snapshots), ("qualified_inputs", qualified)):
        coverage[name] = {key: sum(s["census"][key] for s in cohort)
                          for key in ("group_count", "eligible_groups", "fallback_groups")}
        coverage[name]["candidate_counts"] = base.timing_stats([
            g["candidate_count"] for s in cohort for g in s["census"]["groups"].values()
            if g["candidate_count"] is not None])
        coverage[name]["fallback_reasons"] = {
            reason: sum(g["fallback_reason"] == reason for s in cohort for g in s["census"]["groups"].values())
            for reason in ("empty_demand", "mixed_or_uncovered")}
    timing = {arm: {key: base.timing_stats([r[key] for pair in pairs for r in pair if r["arm"] == arm])
                    for key in ("wall_solve_ms", "cpu_solve_ms")} for arm in ARMS}
    paired = {}
    for key in ("wall_solve_ms", "cpu_solve_ms"):
        slow, fast = (sum(pair[i][key] for pair in pairs) for i in (0, 1))
        paired[key] = dict(grid_ms=slow, bucket_ms=fast,
                           reduction_vs_previous_percent=100 * (slow - fast) / slow if slow else None,
                           speedup=slow / fast if fast else None, reduction_vs_spc_percent=None)
    bucket = [r["diagnostics"]["bucket"] for r in records if r["arm"] == "bucket" and r["status"] == "ok"]
    counters = {key: sum(d[key] for d in bucket) for key in
                sorted({k for d in bucket for k, v in d.items() if isinstance(v, (int, float))})}
    return dict(status="failed" if errors or any(r["status"] == "failed" for r in records)
                else "inspected" if inspect_only else "incomplete" if missing
                else "partial_input_rejected" if len(qualified) < len(snapshots) else "passed",
                errors=errors, differences=comparisons,
                tie_layout_difference_count=sum(d["numeric_tie"] and d["layouts_differ"] for d in comparisons),
                input_qualification=dict(original_snapshot_count=len(snapshots), valid_snapshot_count=len(qualified),
                                         rejected_snapshot_count=len(snapshots) - len(qualified)),
                coverage_census=coverage, coverage_count_unit="group occurrences across frozen snapshots",
                bucket_counters=counters, actual_records=len(records),
                expected_records=0 if inspect_only else len(snapshots) * repeats * len(ARMS),
                expected_success_records=0 if inspect_only else len(qualified) * repeats * len(ARMS),
                fallback_reasons={reason: sum(d["fallback_reasons"].get(reason, 0) for d in bucket)
                                  for reason in sorted({r for d in bucket for r in d["fallback_reasons"]})},
                timing_ms=timing, paired_timing=paired, timing_pair_count=len(pairs), missing=missing,
                per_repeat=[dict(repeat=r, expected_matched_count=len(qualified),
                                 matched_count=sum(a["repeat"] == r for a, _ in pairs)) for r in range(repeats)],
                tolerance=base.TOLERANCE, tolerance_kind="absolute; independently rescored objectives; numeric ties allowed",
                timing_cohort="successful, independently validated, prefix-qualified matched pairs only",
                spc_state_only="missing: no matching frozen-input CPU timing; baseline improvement unavailable",
                previous_deferix="FullFactorGridPlanner: this run" if not inspect_only else "not timed",
                current_deferix="FullFactorBucketPlanner: this run" if not inspect_only else "not timed",
                limitation="Planner CPU only; no online/GPU conclusion; no bitwise equivalence claim")


def run(args):
    output, worker = args.output.resolve(), args.worker_directory.resolve()
    if output == worker or output.is_relative_to(worker):
        raise ValueError("Output must be new and outside the worker capture")
    output.mkdir(parents=True, exist_ok=False)
    status = dict(status="running", command=shlex.join([sys.executable, *sys.argv]),
                  started_utc=datetime.now(timezone.utc).isoformat())
    base.write_json(output / "status.json", status)
    try:
        with grid.deadline(MAX_SECONDS):
            receipt, settings, snapshots, provenance = base.freeze_inputs(worker, output)
            before_import = base.source_candidates()
            api = load_runtime()
            sources = base.freeze_sources(output, before_import)
            with (output / "coverage_census.jsonl").open("x") as stream:
                prepare(api, receipt, settings, snapshots, stream)
            if worker == base.DEFAULT_WORKER.resolve() and (
                    len(snapshots), sum(s["qualified"] for s in snapshots)) != (51, 39):
                raise ValueError("Default cohort changed: expected 51 jobs, 39 valid, 12 rejected")
            manifest = dict(**status, **provenance, receipt=receipt, settings=settings, sources=sources,
                            snapshots=[{k: v for k, v in s.items() if k not in ("payload", "online")}
                                       for s in snapshots], repeats=args.repeats,
                            schedule=[arm_order(r) for r in range(args.repeats)],
                            python=sys.version, platform=platform.platform(), versions=api.versions,
                            affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                            cpu_only=True, inspect_only=args.inspect_only, max_total_seconds=MAX_SECONDS,
                            timing="build_menus + allocate_options_exact only; serial; original capture order",
                            cache="fresh planner/core per arm/repeat; retained between jobs; no extra warmup",
                            excluded="setup, qualification, coverage, census, deserialize, reporting, validation, IO")
            base.write_json(output / "manifest.json", manifest)
            records, effective, errors, comparisons = [], None, [], []
            if not args.inspect_only:
                with (output / "raw_solve.jsonl").open("x") as stream:
                    records, effective = measure(api, receipt, settings, snapshots, args.repeats, stream)
                with (output / "validation.jsonl").open("x") as stream:
                    errors, comparisons = validate(api, receipt, settings, snapshots, records, stream)
            guards = sources + provenance["costs"] + manifest["snapshots"] + [
                dict(path=str(worker / name), sha256=provenance[key], frozen="inputs/" + name)
                for name, key in (("settings.json", "settings_sha256"), ("shadow_results.jsonl", "online_sha256"))]
            errors.extend(base.check_files(guards))
            errors.extend(base.check_files([dict(path=str(output / e["frozen"]), sha256=e["sha256"]) for e in guards]))
            summary = summarize(snapshots, records, errors, comparisons, args.repeats, inspect_only=args.inspect_only)
            summary["effective_config"] = effective
            base.write_json(output / "summary.json", summary)
            status.update(status=summary["status"], coverage_census=summary["coverage_census"])
    except Exception as exc:
        status.update(status="incomplete" if isinstance(exc, TimeoutError) else "failed", error=traceback.format_exc())
        base.write_json(output / "summary.json", status)
    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    base.write_json(output / "status.json", status)
    print(json.dumps(status))
    return 0 if status["status"] in ("passed", "partial_input_rejected", "inspected") else 1


def self_test():
    from contextlib import redirect_stdout
    from dataclasses import dataclass
    from unittest.mock import patch

    def option(states, score=0.0):
        return dict(states=list(states), factors=[], resource_state_equivalents=len(states),
                    resource_eighths=8 * len(states), **dict.fromkeys(base.NUMERIC_FIELDS, score))

    left, right = option((64,)), option((96,), 5e-8)
    equal, difference = compare_options(left, right, {})
    assert equal and difference["layouts_differ"] and difference["numeric_tie"]
    assert not compare_options(left, option((96,), 2e-7), {})[0]
    assert not compare_options(left, option((96,), float("nan")), {})[0]
    assert [arm_order(r) for r in range(3)] == [ARMS, ARMS[::-1], ARMS]
    solver = SimpleNamespace(rows=lambda data: (data.rows, 0),
                             build_grid_candidates=lambda *_: (64, 96))
    runtime = SimpleNamespace(states={96: 1}, pending_states=set())
    data = SimpleNamespace(rows=((128, 64, 1.0),), current_prefix_limit=128)
    job = dict(inputs={"g": (data, runtime)}, factor_coverage={"g": 128}, budget=1, _shadow_measured=True)
    assert census(solver, job)["eligible_groups"] == 1
    job["factor_coverage"]["g"] = 64
    assert census(solver, job)["fallback_groups"] == 1
    data.rows = ()
    assert census(solver, job)["groups"]["g"]["fallback_reason"] == "empty_demand"

    @dataclass
    class Config:
        max_local_budget_state_equivalents: int = 1

    solved, factories = [], []
    qualification = dict(valid=True, checked=True, conflicts=[])
    payload = pickle.dumps(job)
    snapshots = [dict(snapshot_id=str(i), index=i, payload=payload, sha256=base.sha256(payload),
                      qualified=i >= 12, prefix_identity=qualification,
                      census=dict(group_count=1, eligible_groups=0, fallback_groups=1,
                                  groups={"g": dict(candidate_count=2, fallback_reason="empty_demand")}))
                 for i in range(51)]

    def factory(arm, *_):
        factories.append(arm)
        return SimpleNamespace(core=SimpleNamespace(config=Config()), demand_posterior_config=Config(),
                               set_coverage=lambda _: None, diagnostics=dict(bucket=dict(
                                   fast_groups=0, fallback_groups=1, fallback_reasons={"empty_demand": 1})),
                               grid_diagnostics={})

    def solve(solver, job, allocate):
        solved.append(job)
        return {"g": [option(())]}, {"g": option(())}, 1.0, 1.0

    api = SimpleNamespace(factory=factory, allocate=None)
    stream = io.StringIO()
    with patch.object(grid, "verify_frozen_prefix_identities", lambda _: qualification), \
            patch.object(base, "timed_solve", solve), patch.object(base, "option_dict", lambda o: o), \
            redirect_stdout(io.StringIO()):
        records, _ = measure(api, {}, {"demand_config": asdict(Config())}, snapshots, 3, stream)
    assert factories == ["grid", "bucket", "bucket", "grid", "grid", "bucket"]
    assert len(solved) == 234 and len(records) == len(stream.getvalue().splitlines()) == 306
    assert sum(r["status"] == "rejected" for r in records) == 72
    for row in records:
        row["validation_passed"] = row["status"] == "ok"
    summary = summarize(snapshots, records, [], [], 3)
    assert summary["status"] == "partial_input_rejected" and summary["timing_pair_count"] == 117
    assert [r["matched_count"] for r in summary["per_repeat"]] == [39, 39, 39]

    data.rows = ((128, 64, 1.0),)
    job["factor_coverage"]["g"] = 128
    solver.core = SimpleNamespace(config=Config())
    solver.set_coverage = lambda _: None
    snapshot = dict(snapshot_id="test", payload=pickle.dumps(job), census=census(solver, job))
    delta = [5e-8]

    def score(solver, data, runtime, states):
        return option(states, 0.0 if not states else 1.0 + (delta[0] if states == (96,) else 0.0))

    def check(solver, inputs, allocation, *, budget):
        assert set(inputs) == set(allocation)
        assert sum(len(o["states"]) for o in allocation.values()) <= budget
        assert all(set(o["states"]) <= {64, 96} for o in allocation.values())

    api = SimpleNamespace(factory=lambda *_: solver, grid_evaluate=score, grid_validate=check, decode=lambda o: o)

    def pair():
        result = []
        for arm, states in (("grid", (64,)), ("bucket", (96,))):
            selected = score(solver, data, runtime, states)
            result.append(dict(repeat=0, arm=arm, snapshot_id="test", status="ok",
                               menus={"g": [option(()), selected]}, allocation={"g": selected},
                               grid_diagnostics={"g": dict(sites=[64, 96])},
                               diagnostics=dict(bucket=dict(fast_groups=1, fallback_groups=0,
                                                            groups={"g": dict(path="bucket")}))))
        return result

    with patch.object(base, "option_dict", lambda o: o):
        errors, differences = validate(api, {}, {}, [snapshot], pair(), io.StringIO())
        assert not errors and len(differences) == 2 and all(d["numeric_tie"] for d in differences)
        delta[0] = 2e-7
        rows = pair()
        errors, _ = validate(api, {}, {}, [snapshot], rows, io.StringIO())
        assert len(errors) == 2 and all(not r["validation_passed"] for r in rows)
        delta[0] = 0
        rows = pair()
        rows[1]["menus"]["g"].pop(0)
        errors, _ = validate(api, {}, {}, [snapshot], rows, io.StringIO())
        assert errors and not rows[1]["validation_passed"]
        rows = pair()
        rows[1]["allocation"]["g"]["states"] = [192]
        errors, _ = validate(api, {}, {}, [snapshot], rows, io.StringIO())
        assert errors and not rows[1]["validation_passed"]
    print("PASS: coverage gates, independent menu/allocation rescoring, ties, objective failures, "
          "missing budgets, infeasible layouts, serial rotation/fresh factories, "
          "synthetic 51 jobs/39 valid/12 rejected/3 repeats; no real timed replay")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-directory", type=Path, default=base.DEFAULT_WORKER)
    parser.add_argument("--output", type=Path, help="New result directory, never overwritten")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inspect-only", action="store_true", help="Census only; no menus, allocation, or timing")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.output is None or args.repeats < 1:
        parser.error("--output and positive --repeats are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
