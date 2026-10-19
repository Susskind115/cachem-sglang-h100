"""Causal frozen-inventory full/backpointer versus dynamic-cap CPU replay.

Validation is separate from the three serial timing pairs. This is not TTFT,
serving performance, or a candidate-driven inventory simulation.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))

from compare_spc_linear_fast import identity

CONFIG = dict(global_budget=272, min_cap=4, quantum=4, half_life_rounds=4,
              headroom=4, near_fraction=.75, shrink_fraction=.25)
TIMING_ORDER = (("full", "dynamic"), ("dynamic", "full"), ("full", "dynamic"))
LIMITATIONS = (
    "Offline inventory is fixed to the original frozen records, not a candidate closed loop. "
    "Arrivals are cumulative counts sampled at refresh, not an exact per-request EMA; "
    "no future interpolation is performed. "
    "Cached menus retain their actual solve cap; growth applies only at the next recorded rebuild. "
    "Signed score delta is dynamic minus full (lower is better); greedy allocation can make "
    "either sign possible. CPU replay excludes thaw, validation, diagnostics and report writing "
    "from timing. No TTFT or online serving claim is made."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_capture(capture):
    """Partition newly seen rows at decision max-sequence boundaries, without synthesis."""
    rows = [row for row in capture["rows"] if row["measured"]]
    require(bool(rows) and bool(capture["decisions"]), "no measured rows or decisions")
    sequences = [row["sequence"] for row in rows]
    require(all(type(seq) is int and seq >= 0 for seq in sequences), "invalid sequence")
    require(sequences == sorted(set(sequences)), "duplicate or unordered measured sequences")
    by_sequence = {row["sequence"]: row for row in rows}
    plan, previous, boundary, previous_round = [], {}, -1, None
    for decision in capture["decisions"]:
        round_id = decision["generation"]
        require(type(round_id) is int and (previous_round is None or round_id > previous_round),
                "duplicate or unordered decision generation")
        refs = decision["menu_sequences"]
        require(bool(refs), f"round {round_id}: empty menu references")
        require(set(previous) <= set(refs), f"round {round_id}: disappeared cached group")
        for group, seq in refs.items():
            require(seq in by_sequence, f"round {round_id}: missing/unmeasured sequence {seq}")
            row = by_sequence[seq]
            require(row["group"] == group, f"sequence {seq}: group mismatch")
            require(row["payload"]["data"]["family"]["family_id"] == group and
                    row["payload"]["runtime"]["family_id"] == group,
                    f"sequence {seq}: payload family mismatch")
            require(group not in previous or seq >= previous[group],
                    f"round {round_id}: sequence rollback for {group}")
        upper = max(refs.values())
        unseen = [row for row in rows if boundary < row["sequence"] <= upper]
        groups = [row["group"] for row in unseen]
        require(len(groups) == len(set(groups)),
                f"round {round_id}: multiple builds for one group; cannot synthesize intermediate feedback")
        require(all(refs.get(row["group"]) == row["sequence"] for row in unseen),
                f"round {round_id}: unreferenced intermediate snapshot; cannot synthesize replay")
        changed = {group: seq for group, seq in refs.items() if previous.get(group) != seq}
        require(set(changed.values()) == {row["sequence"] for row in unseen},
                f"round {round_id}: noncausal menu reference")
        arrivals = {group: by_sequence[seq]["payload"]["data"]["family"]["arrivals"]
                    for group, seq in refs.items()}
        require(all(type(value) is int and value >= 0 for value in arrivals.values()),
                f"round {round_id}: invalid cumulative arrivals")
        if plan:
            require(all(value >= plan[-1]["arrivals"].get(group, 0)
                        for group, value in arrivals.items()), "cumulative arrivals decreased")
        plan.append(dict(round_id=round_id, refs=dict(refs), new=tuple(unseen),
                         arrivals=arrivals, recorded_layouts=decision["layouts"]))
        previous, boundary, previous_round = dict(refs), upper, round_id
    require(boundary == sequences[-1], "unreferenced trailing measured snapshots")
    return rows, plan


class PhaseClock:
    def __init__(self, enabled):
        self.enabled = enabled
        self.values = {phase: dict(wall_ms=0.0, thread_cpu_ms=0.0)
                       for phase in ("menu", "control", "global")}

    def call(self, phase, function, *args, **kwargs):
        if not self.enabled:
            return function(*args, **kwargs)
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        result = function(*args, **kwargs)
        self.values[phase]["thread_cpu_ms"] += (time.thread_time_ns() - cpu) / 1e6
        self.values[phase]["wall_ms"] += (time.perf_counter_ns() - wall) / 1e6
        return result


def controller_diagnostics(controller):
    value = controller.diagnostics
    return deepcopy(value() if callable(value) else value)


def begin_controller_round(controller, round_id, arrivals):
    controller.begin_round(round_id, dict(arrivals))


def legal_owned_count(runtime, n, stride):
    return sum(0 < source <= n * stride and source % stride == 0
               for source in set(runtime.states) | set(runtime.pending_states))


def query_controller_cap(controller, group, runtime, n, stride):
    owned = legal_owned_count(runtime, n, stride)
    return controller.cap_for(group, legal_sources=n, owned_count=owned), owned


def replay(plan, contexts, ops, variant, config, *, collect=False, on_build=None, timed=False):
    """One fresh controller/cache; candidate feedback never reads recorded layouts."""
    require(variant in ("full", "dynamic"), "unknown variant")
    require(not timed or (not collect and on_build is None), "validation cannot run inside timing")
    wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
    controller = ops.controller_factory(config) if variant == "dynamic" else None
    clock = PhaseClock(timed)
    cache, trace, builds, uses = {}, [], 0, 0
    for step in plan:
        if controller is not None:
            clock.call("control", begin_controller_round, controller, step["round_id"], step["arrivals"])
        new_sequences = set()
        for row in step["new"]:
            group, seq = row["group"], row["sequence"]
            core, data, runtime = contexts[seq]
            n = data.current_prefix_limit // ops.stride
            cap = None
            if controller is not None:
                cap, owned = clock.call("control", query_controller_cap,
                                        controller, group, runtime, n, ops.stride)
            elif collect:
                owned = legal_owned_count(runtime, n, ops.stride)
            # Clear stale search metadata if the builder has an empty-demand early return.
            core.last_state_search = {}
            menu = clock.call("menu", ops.build, core, data, runtime, ops.model, solve_cap=cap)
            search = core.last_state_search
            actual_cap = search.get("state_budget", 0)
            if on_build is not None:
                on_build(row, menu, search, cap)
            cache[group] = dict(sequence=seq, cap=actual_cap, menu=menu + [ops.empty()],
                                requested_cap=cap)
            if collect:
                k = [len(option.states) for option in menu]
                cache[group]["metrics"] = dict(
                    legal_sources=n, source_stride=ops.stride, source_first=ops.stride if n else None,
                    source_last=n * ops.stride if n else None, prefix_limit=data.current_prefix_limit,
                    complete_source_preserved=(search.get("legal_sources", n) == n),
                    menu_k_count=len(set(k)), menu_k=k, menu_items=len(menu),
                    output_state_elements=sum(k), lattice_cells=n * actual_cap,
                    feasible_cells=n * actual_cap - actual_cap * (actual_cap - 1) // 2,
                    ready=len(runtime.states), pending=len(runtime.pending_states), owned=owned)
            new_sequences.add(seq)
            builds += 1
        choices = {group: cache[group]["menu"] for group in step["refs"]}
        allocation = clock.call("global", ops.allocate, choices,
                                global_budget_state_equivalents=config.global_budget)
        if controller is not None:
            for group in step["refs"]:
                clock.call("control", controller.record_selection, group,
                           len(allocation[group].states), cache[group]["cap"])
        uses += len(choices)
        if collect:
            diagnostics = controller_diagnostics(controller) if controller is not None else {}
            groups = {}
            for group, seq in step["refs"].items():
                entry = cache[group]
                groups[group] = dict(entry["metrics"], sequence=seq, built=seq in new_sequences,
                    actual_cap=entry["cap"], requested_cap=entry["requested_cap"],
                    heat=diagnostics.get("groups", {}).get(group, {}).get("heat"),
                    arrivals=step["arrivals"][group], selected=len(allocation[group].states),
                    hit_cap=entry["cap"] > 0 and len(allocation[group].states) == entry["cap"],
                    local_best_k=len(min(entry["menu"][:-1], key=lambda option:
                        (option.score_ms, option.resource_eighths)).states) if len(entry["menu"]) > 1 else 0)
            trace.append(dict(round_id=step["round_id"], groups=groups,
                layouts={group: list(option.states) for group, option in allocation.items()},
                score_ms=sum(option.score_ms for option in allocation.values()),
                group_scores_ms={group: option.score_ms for group, option in allocation.items()},
                diagnostics=diagnostics))
    elapsed = dict(wall_ms=(time.perf_counter_ns() - wall) / 1e6,
                   thread_cpu_ms=(time.thread_time_ns() - cpu) / 1e6)
    return dict(trace=trace, builds=builds, menu_uses=uses, cache_hits=uses - builds,
                phases=clock.values, total_replay=elapsed)


def thaw_contexts(rows, ops):
    return {row["sequence"]: ops.thaw(row["payload"]) for row in rows}


def verify(rows, plan, ops, config):
    """Keep full comparison menus here only, and release them before timing."""
    full_menus, checks = {}, []

    def check_full(row, menu, search, cap):
        frozen = ops.freeze(menu)
        require(identity(frozen) == identity(row["options"]),
                f"full menu bitwise mismatch: sequence {row['sequence']}")
        full_menus[row["sequence"]] = frozen

    full = replay(plan, thaw_contexts(rows, ops), ops, "full", config,
                  collect=True, on_build=check_full)
    for step, result in zip(plan, full["trace"]):
        require(result["layouts"] == step["recorded_layouts"],
                f"original global layouts mismatch: round {step['round_id']}")

    def check_dynamic(row, menu, search, cap):
        core_n = row["payload"]["data"]["current_prefix_limit"] // ops.stride
        actual = search.get("state_budget", 0)
        require(type(cap) is int and cap >= 0, "invalid controller cap")
        core, data, _runtime = dynamic_contexts[row["sequence"]]
        demand, _expected_native = core.posterior_demand(data)
        if demand:
            expected_cap = min(cap, core._state_budget(), core_n)
            require(type(actual) is int and actual == expected_cap,
                    f"actual solve cap differs from required K: sequence {row['sequence']}")
            require(search.get("legal_sources") == core_n, "source set was truncated")
        else:
            expected_cap = 0
            require(actual == 0 and not menu, "empty demand must have zero solve layers and empty menu")
        expected = [option for option in full_menus[row["sequence"]]
                    if len(option["states"]) <= expected_cap]
        require([len(option["states"]) for option in expected] == list(range(1, expected_cap + 1)),
                f"full oracle missing required K: sequence {row['sequence']}")
        require(identity(ops.freeze(menu)) == identity(expected),
                f"dynamic menu bitwise mismatch at covered K: sequence {row['sequence']}")
        checks.append(dict(sequence=row["sequence"], full_raw_bitwise_equal=True,
                           covered_k_bitwise_equal=True, actual_cap=actual,
                           complete_source_preserved=True))

    dynamic_contexts = thaw_contexts(rows, ops)
    dynamic = replay(plan, dynamic_contexts, ops, "dynamic", config,
                     collect=True, on_build=check_dynamic)
    differences = []
    for original, candidate in zip(full["trace"], dynamic["trace"]):
        group_diffs = {}
        for group, entry in candidate["groups"].items():
            baseline = original["groups"][group]
            covered = {0, *entry["menu_k"]}
            group_diffs[group] = dict(
                original_selected_k=baseline["selected"], candidate_selected_k=entry["selected"],
                original_selected_k_uncovered=baseline["selected"] not in covered,
                original_local_best_k=baseline["local_best_k"],
                original_local_best_k_uncovered=baseline["local_best_k"] not in covered,
                layout_changed=original["layouts"][group] != candidate["layouts"][group],
                score_delta_ms=candidate["group_scores_ms"][group] - original["group_scores_ms"][group])
        differences.append(dict(round_id=original["round_id"], groups=group_diffs,
            full_score_ms=original["score_ms"], dynamic_score_ms=candidate["score_ms"],
            score_delta_ms=candidate["score_ms"] - original["score_ms"],
            layout_changed=original["layouts"] != candidate["layouts"]))
    return dict(full=full, dynamic=dynamic, differences=differences, checks=checks)


def benchmark(rows, plan, ops, config):
    measurements = []
    for repeat, order in enumerate(TIMING_ORDER, 1):
        for position, variant in enumerate(order, 1):
            contexts = thaw_contexts(rows, ops)
            result = replay(plan, contexts, ops, variant, config, timed=True)
            measurements.append(dict(repeat=repeat, position=position, variant=variant,
                phases=result["phases"], total_replay=result["total_replay"],
                builds=result["builds"], cache_hits=result["cache_hits"]))
            del result, contexts
    return measurements


def build_totals(result):
    entries = [entry for step in result["trace"] for entry in step["groups"].values() if entry["built"]]
    return dict(builds=result["builds"], menu_uses=result["menu_uses"], cache_hits=result["cache_hits"],
                **{key: sum(entry[key] for entry in entries) for key in
                   ("menu_items", "menu_k_count", "output_state_elements", "lattice_cells", "feasible_cells")},
                selection_cap_hits=sum(entry["hit_cap"] for step in result["trace"]
                                       for entry in step["groups"].values()))


def quality_summary(differences):
    deltas = [row["score_delta_ms"] for row in differences]
    return dict(changed_decisions=sum(row["layout_changed"] for row in differences),
        changed_group_decisions=sum(group["layout_changed"] for row in differences
                                    for group in row["groups"].values()),
        cumulative_signed_score_delta_ms=sum(deltas),
        max_signed_score_delta_ms=max(deltas), min_signed_score_delta_ms=min(deltas),
        final_signed_score_delta_ms=deltas[-1],
        total_original_selected_uncovered=sum(group["original_selected_k_uncovered"]
            for row in differences for group in row["groups"].values()),
        total_original_local_best_uncovered=sum(group["original_local_best_k_uncovered"]
            for row in differences for group in row["groups"].values()),
        delta_definition="dynamic minus full, signed; lower is better; greedy permits either sign")


def runtime_ops():
    from spc_dynamic_cap import CapConfig, DynamicCapController
    from spc_linear_backpointer import build_backpointer_family_options
    from spc_linear_cost import fit_linear_cost_model
    from spc_linear_snapshot import freeze_menu, thaw_input
    from sglang.srt.mem_cache.convreplay_unified_value import (
        BATCH_CURVE, LayoutOption, STATE_LATTICE_STRIDE, allocate_options_globally,
    )
    return SimpleNamespace(build=build_backpointer_family_options,
        model=fit_linear_cost_model(BATCH_CURVE), thaw=thaw_input, freeze=freeze_menu,
        controller_factory=DynamicCapController, stride=STATE_LATTICE_STRIDE,
        allocate=allocate_options_globally,
        empty=lambda: LayoutOption((), (), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)), CapConfig(**CONFIG)


def source_paths():
    local = (Path(__file__).name, "compare_spc_linear_fast.py", "spc_dynamic_cap.py",
             "spc_linear_backpointer.py", "spc_linear_fast.py", "spc_linear_cost.py",
             "spc_linear_snapshot.py")
    native = ("convreplay_state_skeleton.py", "convreplay_unified_value.py",
              "convreplay_demand_profile.py")
    return [HERE / name for name in local] + [
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache" / name for name in native]


def source_hashes():
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths()}


def render_report(summary, trace):
    lines = ["# Offline dynamic-cap replay", "", f"Status: {summary['status']}", "", LIMITATIONS, "",
             f"Input: `{summary['input']}`", f"SHA256: `{summary['input_sha256']}`", "",
             f"Command: `{summary['command']}`", "", "Configuration:", "",
             "```json", json.dumps(summary["config"], sort_keys=True), "```", ""]
    if summary["status"] != "passed":
        return "\n".join(lines + [f"Failure: {summary['error']}", ""])
    lines += ["Full means the current full backpointer, remeasured here. No fast/reference rerun.",
              "Historical SPC State-only / previous Deferix matching timing baselines: missing; "
              "no substitution or improvement claim versus them.", "",
              "| Variant | Builds | Uses | Cache hits | Menu items | N*K | Feasible cells | State elements |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for variant, totals in summary["totals"].items():
        lines.append(f"| {variant} | " + " | ".join(str(totals[key]) for key in
            ("builds", "menu_uses", "cache_hits", "menu_items", "lattice_cells", "feasible_cells", "output_state_elements")) + " |")
    lines += ["", "Phase means in ms; wall/thread CPU. Total is measured independently; "
              "it contains the phases and replay overhead. Never add total to phase times.", "",
              "| Variant | Menu | Control | Global | Total replay |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for variant, means in summary["timing_means"].items():
        lines.append(f"| {variant} | " + " | ".join(
            f"{means[key]['wall_ms']:.6f}/{means[key]['thread_cpu_ms']:.6f}"
            for key in ("menu", "control", "global", "total_replay")) + " |")
    lines += ["", "Round quality (dynamic minus full, signed):", "",
              "| Round | Full score ms | Dynamic score ms | Delta ms | Layout changed | Uncovered original K |",
              "| --- | ---: | ---: | ---: | --- | ---: |"]
    for row in trace["differences"]:
        lines.append(f"| {row['round_id']} | {row['full_score_ms']:.9f} | {row['dynamic_score_ms']:.9f} | "
                     f"{row['score_delta_ms']:+.9f} | {row['layout_changed']} | "
                     f"{sum(group['original_selected_k_uncovered'] for group in row['groups'].values())} |")
    lines += ["", "Quality summary:", "", "```json", json.dumps(summary["quality"], indent=2), "```"]
    lines += ["", "Per-round cap, sampled heat, selected K, ready/pending, cap hits, menu K and complete "
              "source extent are in trace.json, together with controller diagnostics and both global layouts.",
              "Uncovered original K is diagnostic only and is never controller feedback.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", "..") or "\\" in args.tag:
        parser.error("tag must be a new directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
    raw = args.input.read_bytes()
    summary = dict(status="failed", input=str(args.input.resolve()),
        input_sha256=hashlib.sha256(raw).hexdigest(), config=CONFIG,
        command=[sys.executable, "-B", str(Path(__file__).resolve()),
                 "--input", str(args.input), "--tag", args.tag], limitations=LIMITATIONS)
    trace = {}
    try:
        summary["source_hashes_before"] = source_hashes()
        ops, config = runtime_ops()
        rows, plan = prepare_capture(json.loads(raw))
        require(all(identity(row["model"]) == identity(ops.model.receipt()) for row in rows),
                "frozen cost model differs")
        trace = verify(rows, plan, ops, config)
        summary.update(snapshots=len(rows), decisions=len(plan), config=asdict(config),
            totals={name: build_totals(trace[name]) for name in ("full", "dynamic")},
            quality=quality_summary(trace["differences"]),
            observed_cumulative_arrivals=sorted({value for step in plan for value in step["arrivals"].values()}),
            all_full_menus_raw_bitwise_equal=True, all_covered_k_bitwise_equal=True,
            original_global_equals_recorded=True, complete_sources_preserved=True)
        # verify() has returned only scalar/layout traces, not full all-K menus.
        measurements = benchmark(rows, plan, ops, config)
        means = {}
        for variant in ("full", "dynamic"):
            selected = [row for row in measurements if row["variant"] == variant]
            means[variant] = {phase: {unit: statistics.fmean(
                (row["total_replay"] if phase == "total_replay" else row["phases"][phase])[unit]
                for row in selected) for unit in ("wall_ms", "thread_cpu_ms")}
                for phase in ("menu", "control", "global", "total_replay")}
        summary.update(measurements=measurements, timing_means=means,
            timing_order=TIMING_ORDER, warmup="Independent correctness replay before timing; no extra warmup",
            source_hashes_after=source_hashes(),
            input_sha256_after=hashlib.sha256(args.input.read_bytes()).hexdigest(),
            cpu_affinity=sorted(os.sched_getaffinity(0)))
        require(summary["source_hashes_before"] == summary["source_hashes_after"], "sources changed during replay")
        require(summary["input_sha256"] == summary["input_sha256_after"], "input changed during replay")
        summary.update(status="passed", sources_unchanged=True, input_unchanged=True)
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for name, value in (("summary.json", summary), ("trace.json", trace)):
            (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        (output / "report.md").write_text(render_report(summary, trace))
    print(json.dumps(dict(status=summary["status"], output=str(output), totals=summary["totals"]), indent=2))


if __name__ == "__main__":
    main()
