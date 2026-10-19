"""Frozen CPU comparison; run only after the main author freezes both planners.

--self-test/--help do not import planners or replay captured jobs. Runtime API:
full_factor_grid_planner exports FullFactorGridPlanner (StateDP constructor and
build_menus API, options contain actual depths), GridInventoryConflict,
evaluate_grid_layout(solver, data, runtime, states), and validate_grid_layouts
(solver, inputs, layouts, *, budget). No AB/grid allocation equality is required.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import platform
import signal
import shlex
import sys
import traceback
from types import SimpleNamespace

sys.dont_write_bytecode = True
import benchmark_full_factor_state_dp as base
from full_factor_grid_guard import verify_frozen_prefix_identities

ARMS = ("sparse", "grid")
MAX_SECONDS = 300


@base.contextmanager
def deadline(seconds):
    def expired(*_):
        raise TimeoutError("Frozen CPU comparison exceeded its 300-second budget")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, .001))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def arm_order(repeat):
    return ARMS[repeat % 2:] + ARMS[:repeat % 2]


def load_runtime():
    api = base.load_runtime()
    from full_factor_grid_planner import (
        FullFactorGridPlanner, GridInventoryConflict,
        evaluate_grid_layout, validate_grid_layouts)
    factory = api.factory

    def make(arm, receipt, settings):
        sparse = factory("state_dp", receipt, settings)
        if arm == "sparse":
            return sparse
        with base.demand_environment(settings["demand_config"]):
            return FullFactorGridPlanner(sparse.core, *(settings[k] for k in base.COST_KEYS),
                                         demand_config=sparse.demand_posterior_config)
    api.factory, api.conflict = make, GridInventoryConflict
    api.grid_evaluate, api.grid_validate = evaluate_grid_layout, validate_grid_layouts
    return api


def geometry(solver, job, arm):
    """Reporting only: preserve occupants as lists, including conflicting cells."""
    groups, conflicts = {}, []
    for group, (data, runtime) in job["inputs"].items():
        ready, pending = set(runtime.states), set(runtime.pending_states)
        legal = {s for s in ready | pending if 0 < s <= data.current_prefix_limit}
        occupants = {}
        for actual in sorted(legal):
            occupants.setdefault((actual + 63) // 64 * 64, []).append(actual)
        conflicts.extend(dict(group=group, anchor=cell, actuals=values)
                         for cell, values in occupants.items() if len(values) > 1)
        conflicts.extend(dict(group=group, anchor=(s + 63) // 64 * 64, actuals=[s],
                              reason="ready_pending_overlap") for s in sorted(ready & pending & legal))
        rows, _ = solver.rows(data)
        sparse = sorted({int(e) // 64 * 64 for e, _, _ in rows if e >= 64}
                        | {s for s in ready | pending
                           if 0 < s <= data.current_prefix_limit and s % 64 == 0})
        anchors = list(range(64, data.current_prefix_limit + 1, 64))
        ambiguous = any(len(v) > 1 for v in occupants.values()) or bool(ready & pending & legal)
        grid = solver.build_grid_candidates(data, runtime) if arm == "grid" and not ambiguous else None
        groups[group] = dict(candidate_count=len(sparse) if arm == "sparse" else
                             len(grid) if grid is not None else None, grid_sites=grid,
                             sparse_sites=sparse, original_grid_anchors=anchors,
                             replacements=[dict(anchor=a, actuals=v) for a, v in occupants.items()
                                           if v != [a]], ready=sorted(ready), pending=sorted(pending))
    counts = [g["candidate_count"] for g in groups.values() if g["candidate_count"] is not None]
    return dict(groups=groups, group_count=len(groups),
                job_candidate_count=sum(counts) if len(counts) == len(groups) else None,
                max_group_candidate_count=max(counts, default=0), inventory_conflicts=conflicts)


def measure(api, receipt, settings, snapshots, repeats, stream):
    records, effective = [], None
    stop = base.time.monotonic() + MAX_SECONDS
    for repeat in range(repeats):
        for position, arm in enumerate(arm_order(repeat)):
            if base.time.monotonic() >= stop:
                return records, effective
            print(f"repeat={repeat + 1}/{repeats} arm={arm} start", flush=True)
            solver = api.factory(arm, receipt, settings)
            reporter = api.factory(arm, receipt, settings)
            config = dict(config=asdict(solver.core.config),
                          demand_config=asdict(solver.demand_posterior_config))
            effective = effective or config
            if config != effective or config["demand_config"] != settings["demand_config"]:
                raise ValueError("Effective config/demand mismatch")
            for snapshot in snapshots:
                if base.time.monotonic() >= stop:
                    return records, effective
                job = pickle.loads(snapshot["payload"])
                before = pickle.dumps(job, protocol=5)
                qualification = verify_frozen_prefix_identities(job)
                if qualification != snapshot["prefix_identity"]:
                    raise ValueError("Prefix qualification changed between preflight and solve")
                record = dict(repeat=repeat, arm=arm, arm_position=position,
                              snapshot_id=snapshot["snapshot_id"], sequence_index=snapshot["index"],
                              input_sha256=snapshot["sha256"], measured=job["_shadow_measured"],
                              budget=job["budget"], status="ok", prefix_identity=qualification,
                              group_count=len(job["inputs"]), job_candidate_count=None,
                              max_group_candidate_count=None)
                try:
                    if not qualification["valid"] or not qualification["checked"]:
                        record.update(status="rejected", reason="prefix_identity",
                                      conflicts=qualification["conflicts"])
                    else:
                        solver.set_coverage(job["factor_coverage"])
                        with deadline(stop - base.time.monotonic()):
                            menus, allocation, wall, cpu = base.timed_solve(solver, job, api.allocate)
                        record.update(wall_solve_ms=wall, cpu_solve_ms=cpu,
                                      menus={g: [base.option_dict(o) for o in opts] for g, opts in menus.items()},
                                      allocation=base.allocation_dict(allocation),
                                      diagnostics=deepcopy(solver.diagnostics),
                                      grid_diagnostics=deepcopy(getattr(solver, "grid_diagnostics", {})))
                except Exception as exc:
                    if isinstance(exc, TimeoutError):
                        record.update(status="stopped", reason="time_budget", error=str(exc))
                    elif not isinstance(exc, api.conflict):
                        record.update(status="failed", reason=type(exc).__name__, error=traceback.format_exc())
                    else:
                        record.update(status="rejected", reason="GridInventoryConflict",
                                      conflict=dict(group=exc.group, anchor=exc.anchor,
                                                    endpoints=exc.endpoints, reason=exc.reason),
                                      error=traceback.format_exc())
                if qualification["valid"] and qualification["checked"]:
                    record.update(geometry(reporter, job, arm))
                if arm == "grid" and record.get("inventory_conflicts") and record["status"] != "stopped":
                    record.update(status="rejected", reason="GridInventoryConflict",
                                  wall_solve_ms=None, cpu_solve_ms=None)
                after = pickle.dumps(job, protocol=5)
                record.update(input_before_sha256=base.sha256(before), input_after_sha256=base.sha256(after),
                              input_unchanged=before == after)
                base.write_row(stream, record)
                records.append(record)
                if before != after:
                    raise ValueError("Planner or reporting mutated frozen job")
                done = snapshot["index"] + 1
                if done % 5 == 0 or done == len(snapshots) or record["status"] == "stopped":
                    print(f"repeat={repeat + 1} arm={arm} snapshots={done}/{len(snapshots)} "
                          f"elapsed_s={MAX_SECONDS - (stop - base.time.monotonic()):.1f} "
                          f"status={record['status']}", flush=True)
                if record["status"] == "stopped":
                    return records, effective
            del solver, reporter
    return records, effective


def validate(api, receipt, settings, snapshots, records, stream):
    indexed, errors, deltas = {}, [], []
    scorers = {a: api.factory(a, receipt, settings) for a in ARMS}
    for record in records:
        if record["status"] != "ok":
            continue
        arm, identity = record["arm"], record["snapshot_id"]
        snapshot = next(s for s in snapshots if s["snapshot_id"] == identity)
        job, scorer = pickle.loads(snapshot["payload"]), scorers[arm]
        before = pickle.dumps(job, protocol=5)
        scorer.set_coverage(job["factor_coverage"])
        evaluate, check = ((api.grid_evaluate, api.grid_validate) if arm == "grid"
                           else (api.evaluate, api.validate))
        result = dict(repeat=record["repeat"], arm=arm, snapshot_id=identity, errors=[], rescored={})
        try:
            check(scorer, job["inputs"], {g: api.decode(o) for g, o in record["allocation"].items()},
                  budget=job["budget"])
            for group, options in record["menus"].items():
                for option in options:
                    actual = base.option_dict(evaluate(scorer, *job["inputs"][group], tuple(option["states"])))
                    result["errors"].extend(base.differences(actual, option, f"menus.{group}"))
            for group, option in record["allocation"].items():
                actual = base.option_dict(evaluate(scorer, *job["inputs"][group], tuple(option["states"])))
                result["errors"].extend(base.differences(actual, option, f"allocation.{group}"))
                result["rescored"][group] = actual
            result["selected_actuals"] = {
                g: [dict(actual=s, anchor=(s + 63) // 64 * 64,
                         classification="ready" if s in job["inputs"][g][1].states else
                         "pending" if s in job["inputs"][g][1].pending_states else "new")
                    for s in o["states"]] for g, o in record["allocation"].items()}
            result["selected_counts"] = {phase: sum(s["classification"] == phase
                for values in result["selected_actuals"].values() for s in values)
                for phase in ("ready", "pending", "new")}
            if arm == "sparse":
                result["errors"].extend(base.differences(base.normalize_online(snapshot["online"]["ab_a"]),
                                                         record["allocation"], "saved_ab_a"))
            key = (record["repeat"], identity, arm)
            if record["repeat"]:
                result["errors"].extend(base.differences(indexed[0, identity, arm]["allocation"],
                                                         record["allocation"], "repeat"))
            indexed[key] = record
        except Exception:
            result["errors"].append(dict(reason="validation", error=traceback.format_exc()))
        if before != pickle.dumps(job, protocol=5):
            result["errors"].append(dict(reason="validation mutated job"))
        record["validation_passed"] = not result["errors"]
        errors.extend(result["errors"])
        base.write_row(stream, result)
    # Rescore both actual layouts with the SAME grid service/action cost model.
    for key, sparse in indexed.items():
        repeat, identity, arm = key
        if arm != "sparse" or (repeat, identity, "grid") not in indexed:
            continue
        grid = indexed[repeat, identity, "grid"]
        job = pickle.loads(next(s["payload"] for s in snapshots if s["snapshot_id"] == identity))
        scorer = scorers["grid"]
        scorer.set_coverage(job["factor_coverage"])
        try:
            before = pickle.dumps(job, protocol=5)
            costs = {a: [api.grid_evaluate(scorer, *job["inputs"][g], tuple(o["states"]),
                                           require_candidates=a == "grid")
                         for g, o in row["allocation"].items()]
                     for a, row in (("sparse", sparse), ("grid", grid))}
            totals = {a: {k: sum(getattr(o, k) for o in opts) for k in base.NUMERIC_FIELDS}
                      for a, opts in costs.items()}
            deltas.append(dict(repeat=repeat, snapshot_id=identity, costs=totals,
                               grid_minus_sparse_ms=totals["grid"]["score_ms"] - totals["sparse"]["score_ms"],
                               actual_layouts_differ=any(sparse["allocation"][g]["states"] != o["states"]
                                                        for g, o in grid["allocation"].items()),
                               layout_differences=base.differences(sparse["allocation"], grid["allocation"])))
            if before != pickle.dumps(job, protocol=5):
                raise ValueError("Common rescore mutated frozen job")
        except Exception:
            errors.append(dict(repeat=repeat, snapshot_id=identity, reason="common_rescore",
                               error=traceback.format_exc()))
    return errors, deltas


def summarize(records, errors, deltas, snapshots, repeats, effective):
    qualified = [s for s in snapshots if s["prefix_identity"]["valid"] and s["prefix_identity"]["checked"]]
    input_rejected = [dict(snapshot_id=s["snapshot_id"], conflicts=s["prefix_identity"]["conflicts"])
                      for s in snapshots if not s["prefix_identity"]["valid"] or not s["prefix_identity"]["checked"]]
    rejected = [r for r in records if r["status"] != "ok"]
    lookup = {(r["repeat"], r["snapshot_id"], r["arm"]): r for r in records
              if r["status"] == "ok" and r.get("validation_passed", True)}
    pairs = [(lookup[r, s["snapshot_id"], "sparse"], lookup[r, s["snapshot_id"], "grid"])
             for r in range(repeats) for s in qualified
             if all((r, s["snapshot_id"], a) in lookup for a in ARMS)]
    matched = [record for pair in pairs for record in pair]
    timing = {a: {k: base.timing_stats([r[k] for r in matched if r["arm"] == a])
                  for k in ("wall_solve_ms", "cpu_solve_ms")} for a in ARMS}
    paired = {k: dict(sparse_ms=sum(a[k] for a, b in pairs), grid_ms=sum(b[k] for a, b in pairs))
              for k in ("wall_solve_ms", "cpu_solve_ms")}
    for values in paired.values():
        values["reduction_percent"] = (100 * (values["sparse_ms"] - values["grid_ms"]) /
                                       values["sparse_ms"] if values["sparse_ms"] else None)
    missing = [dict(repeat=r, snapshot_id=s["snapshot_id"], arm=a)
               for r in range(repeats) for s in qualified for a in ARMS
               if (r, s["snapshot_id"], a) not in lookup]
    return dict(status="failed" if errors or any(r["status"] == "failed" for r in rejected)
                else "incomplete" if missing else "partial_input_rejected" if input_rejected else "passed",
                errors=errors, rejected=rejected, timing_ms=timing, score_deltas=deltas,
                missing=missing, stop_reason="time_budget" if len(records) < 2 * repeats * len(snapshots)
                or any(r["status"] == "stopped" for r in rejected) else None,
                input_qualification=dict(original_snapshot_count=len(snapshots), valid_snapshot_count=len(qualified),
                                         rejected_snapshot_count=len(input_rejected), rejected=input_rejected),
                per_repeat=[dict(repeat=r, expected_matched_count=len(qualified),
                                 matched_count=sum(a["repeat"] == r for a, b in pairs)) for r in range(repeats)],
                timing_cohort="successful, validated, prefix-qualified matched pairs only",
                paired_timing=paired, timing_pair_count=len(pairs),
                candidate_counts={a: {k: base.timing_stats([r[k] for r in records
                    if r["arm"] == a and r[k] is not None])
                    for k in ("job_candidate_count", "max_group_candidate_count", "group_count")} for a in ARMS},
                score_delta_sign="grid - sparse; negative is better; either sign is legitimate",
                effective_config=effective, expected_records=2 * repeats * len(snapshots),
                expected_success_records=2 * repeats * len(qualified), actual_records=len(records),
                paired_count=len(deltas), spc_state_only="missing: no matching frozen-input CPU baseline",
                previous_deferix="sparse: this run", current_deferix="grid: this run",
                limitation="Planner CPU comparison only; no online TTFT/GPU conclusion")


def run(args):
    output, worker = args.output.resolve(), args.worker_directory.resolve()
    if output == worker or output.is_relative_to(worker):
        raise ValueError("Output must be new and outside the worker capture")
    output.mkdir(parents=True, exist_ok=False)
    status = dict(status="running", command=shlex.join([sys.executable, *sys.argv]),
                  started_utc=datetime.now(timezone.utc).isoformat())
    base.write_json(output / "status.json", status)
    try:
        receipt, settings, snapshots, provenance = base.freeze_inputs(worker, output)
        sources_before = base.source_candidates()
        api = load_runtime()
        sources = base.freeze_sources(output, sources_before)
        for s in snapshots:
            job, online = pickle.loads(s["payload"]), s["online"]
            expected = dict(_shadow_id=online["snapshot_id"], _shadow_measured=online["measured"],
                            **{k: online[k] for k in ("epoch", "revision", "observed")})
            if any(job[k] != v for k, v in expected.items()):
                raise ValueError("Snapshot/receipt metadata mismatch")
            before = pickle.dumps(job, protocol=5)
            s["prefix_identity"] = verify_frozen_prefix_identities(job)
            if before != pickle.dumps(job, protocol=5):
                raise ValueError("Prefix verifier mutated frozen job")
        manifest = dict(**status, **provenance, receipt=receipt, settings=settings, sources=sources,
                        snapshots=[{k: v for k, v in s.items() if k not in ("payload", "online")} for s in snapshots],
                        repeats=args.repeats, snapshot_count=len(snapshots), expected_default_count=51,
                        schedule=[arm_order(r) for r in range(args.repeats)], python=sys.version,
                        platform=platform.platform(), versions=api.versions, cpu_only=True,
                        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                        timing="build_menus + allocate_options_exact only; serial; capture log order",
                        cache="fresh solver/core per arm/repeat; retained across jobs; no extra warmup",
                        max_measurement_seconds=MAX_SECONDS,
                        excluded="setup, prefix qualification, coverage, deserialize, hash, reporting, validation, rescore, IO")
        base.write_json(output / "manifest.json", manifest)
        with (output / "raw_solve.jsonl").open("x") as stream:
            records, effective = measure(api, receipt, settings, snapshots, args.repeats, stream)
        with (output / "validation.jsonl").open("x") as stream:
            errors, deltas = validate(api, receipt, settings, snapshots, records, stream)
        guards = sources + provenance["costs"] + manifest["snapshots"] + [
            dict(path=str(worker / name), sha256=provenance[key], frozen="inputs/" + name)
            for name, key in (("settings.json", "settings_sha256"), ("shadow_results.jsonl", "online_sha256"))]
        errors.extend(base.check_files(guards))
        errors.extend(base.check_files([dict(path=str(output / e["frozen"]), sha256=e["sha256"]) for e in guards]))
        summary = summarize(records, errors, deltas, snapshots, args.repeats, effective)
        base.write_json(output / "summary.json", summary)
        status.update(status=summary["status"])
    except Exception:
        status.update(status="failed", error=traceback.format_exc())
    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    base.write_json(output / "status.json", status)
    print(json.dumps(status))
    return 0 if status["status"] in ("passed", "partial_input_rejected") else 1


def self_test():
    from contextlib import redirect_stdout
    from dataclasses import dataclass
    import io
    from unittest.mock import patch
    solver = SimpleNamespace(rows=lambda data: (((128, 64, 1.0),), 0),
                             build_grid_candidates=lambda data, runtime: (64, 96, 192))
    data = SimpleNamespace(current_prefix_limit=192)
    runtime = SimpleNamespace(states={65: 1, 96: 2}, pending_states={192})
    job = dict(inputs={"g": (data, runtime)})
    value = geometry(solver, job, "grid")
    assert value["inventory_conflicts"] == [dict(group="g", anchor=128, actuals=[65, 96])]
    assert value["groups"]["g"]["replacements"] == [dict(anchor=128, actuals=[65, 96])]
    assert value["job_candidate_count"] is None
    runtime.states = {96: 2}
    value = geometry(solver, job, "grid")
    assert value["job_candidate_count"] == 3 and value["groups"]["g"]["grid_sites"] == (64, 96, 192)
    runtime.pending_states.add(96)
    assert geometry(solver, job, "grid")["inventory_conflicts"][0]["reason"] == "ready_pending_overlap"
    assert [arm_order(i) for i in range(3)] == [ARMS, ARMS[::-1], ARMS]
    runtime.pending_states.remove(96)
    job.update(factor_coverage={}, budget=1)

    def option(states):
        value = dict(states=list(states), factors=[], resource_state_equivalents=len(states),
                     resource_eighths=8 * len(states), **dict.fromkeys(base.NUMERIC_FIELDS, 0))
        value["score_ms"] = sum(states) / 64
        return value

    def grid_score(solver, data, runtime, states, *, require_candidates=True):
        assert not require_candidates or states != (128,), "Old anchor needs the reference-only scoring API"
        return SimpleNamespace(**option(states))

    api = SimpleNamespace(factory=lambda *_: SimpleNamespace(set_coverage=lambda _: None),
                          decode=lambda value: value, evaluate=lambda s, d, r, states: option(states),
                          grid_evaluate=grid_score, validate=lambda *a, **k: None,
                          grid_validate=lambda *a, **k: None)
    snapshot = dict(snapshot_id="synthetic", payload=pickle.dumps(job),
                    online=dict(ab_a={"g": option((128,))}))
    for actual, sign in ((96, -1), (192, 1)):
        records = [dict(repeat=0, arm=arm, snapshot_id="synthetic", status="ok",
                        allocation={"g": option((s,))}, menus={"g": [option((s,))]})
                   for arm, s in (("sparse", 128), ("grid", actual))]
        with patch.object(base, "option_dict", lambda value: vars(value) if isinstance(value, SimpleNamespace) else value):
            errors, deltas = validate(api, {}, {}, [snapshot], records, io.StringIO())
        assert not errors, errors
        assert deltas[0]["grid_minus_sparse_ms"] * sign > 0
        assert deltas[0]["actual_layouts_differ"]
    with deadline(1):
        pass
    job.update(prefixes={"g": tuple(range(192))}, _shadow_measured=True)
    runtime.state_prefix_identities = {
        s: "sha256:" + base.sha256(b"".join(t.to_bytes(8, "little") for t in range(s)))
        for s in (96, 192)}
    valid_payload = pickle.dumps(job)
    bad = deepcopy(job)
    bad["inputs"]["g"][1].state_prefix_identities[96] = "sha256:wrong"
    bad_payload = pickle.dumps(bad)
    snapshots = []
    for i in range(51):
        payload = bad_payload if i < 12 else valid_payload
        snapshots.append(dict(index=i, snapshot_id=str(i), payload=payload, sha256=base.sha256(payload),
                              prefix_identity=verify_frozen_prefix_identities(pickle.loads(payload))))

    @dataclass
    class Config:
        mode: str = "frequency"

    solved, covered = [], []

    def factory(arm, *_):
        return SimpleNamespace(**vars(solver), arm=arm, core=SimpleNamespace(config=Config()),
                               demand_posterior_config=Config(), diagnostics={},
                               set_coverage=lambda _: covered.append(arm))

    def fake_solve(solver, job, allocate):
        assert verify_frozen_prefix_identities(job)["valid"], "Rejected input reached solve"
        solved.append(solver.arm)
        return {"g": [option((96,))]}, {"g": option((96,))}, 1.0, 1.0

    api = SimpleNamespace(factory=factory, allocate=None, conflict=ValueError)
    raw = io.StringIO()
    with patch.object(base, "timed_solve", fake_solve), patch.object(base, "option_dict", lambda value: value), \
            redirect_stdout(io.StringIO()):
        records, effective = measure(api, {}, {"demand_config": asdict(Config())}, snapshots, 3, raw)
    assert len(records) == len(raw.getvalue().splitlines()) == 306
    assert len(solved) == len(covered) == 234 and all(r["input_unchanged"] for r in records)
    rejected = [r for r in records if r["status"] == "rejected"]
    assert len(rejected) == 72 and all(r["reason"] == "prefix_identity" and r["conflicts"] for r in rejected)
    assert all("allocation" not in r and "wall_solve_ms" not in r for r in rejected)
    summary = summarize(records, [], [], snapshots, 3, effective)
    assert summary["status"] == "partial_input_rejected" and not summary["missing"]
    assert summary["input_qualification"]["valid_snapshot_count"] == 39
    assert summary["input_qualification"]["rejected_snapshot_count"] == 12
    assert [r["matched_count"] for r in summary["per_repeat"]] == [39, 39, 39]
    assert all(summary["timing_ms"][a]["wall_solve_ms"]["count"] == 117 for a in ARMS)
    next(r for r in records if r["status"] == "ok")["validation_passed"] = False
    summary = summarize(records, [], [], snapshots, 3, effective)
    assert all(summary["timing_ms"][a]["wall_solve_ms"]["count"] == 116 for a in ARMS)
    assert summary["status"] == "incomplete"
    print("PASS: geometry, conflicts, scores, deadline; synthetic 51 inputs/39 valid/12 rejected, "
          "3 matched repeats, no rejected solves, matched-only timing; no real replay")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-directory", type=Path, default=base.DEFAULT_WORKER)
    parser.add_argument("--output", type=Path, help="New result directory (never overwritten)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.output is None or args.repeats < 1:
        parser.error("--output and positive --repeats are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
