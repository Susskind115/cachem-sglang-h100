"""CPU menu-only profiling on the verified 52-row frozen dynamic-cap replay.

Use current native backpointer builders, never online caps or copied algorithms.
Ordinary three-pair timings and one cProfile pass per variant are independent.
"""

import argparse
import cProfile
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
import statistics
import sys
import time
from types import CodeType

import compare_spc_dynamic_cap as replay
from compare_spc_linear_fast import identity


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
DEFAULT_INPUT = RESULTS / ("spc_linear_capture_20261017/rate8/spc_state_only_r1/"
                           "state_plain/spc_linear_snapshots_rank0.json")
DEFAULT_HISTORY = RESULTS / "spc_dynamic_cap_frozen_20261017"
VARIANTS = ("full", "dynamic")
LIMITS = (
    "CPU menu build only, not TTFT. Frozen original inventory and inputs; caps come "
    "only from verified offline built rows. No strategy change, closed-loop inventory "
    "simulation, GPU or online measurement. Timings exclude thaw, validation, global "
    "allocation, controller, I/O and profiling. cProfile times are perturbed measurements: "
    "nested cumulative times overlap and must not be added; profile percentages must "
    "not be scaled into exact unprofiled milliseconds. No coarse wrappers or "
    "per-iteration timers are installed."
)


def require(condition, message):
    replay.require(condition, message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def bind_evidence(capture, input_sha, history, trace, *, expected_rows=52, expected_decisions=20):
    """Bind every built/cached trace entry to the exact snapshot and causal plan."""
    require(capture.get("schema_version") == 1 and capture.get("diagnostic") is True,
            "expected schema-1 diagnostic capture")
    require(history.get("status") == "passed" and history.get("sources_unchanged") is True
            and history.get("input_unchanged") is True, "historical replay is not verified")
    require(history.get("input_sha256") == input_sha == history.get("input_sha256_after"),
            "snapshot SHA mismatch; online caps cannot be paired with this input")
    for key in ("all_full_menus_raw_bitwise_equal", "all_covered_k_bitwise_equal",
                "original_global_equals_recorded", "complete_sources_preserved"):
        require(history.get(key) is True, f"historical verification missing: {key}")
    rows, plan = replay.prepare_capture(capture)
    require(len(rows) == len(capture["rows"]) == expected_rows
            and history.get("snapshots") == expected_rows, "expected unique complete snapshot count")
    require(len(plan) == expected_decisions == history.get("decisions"), "decision count mismatch")
    require(identity(history["config"]) == identity(replay.CONFIG), "historical config mismatch")
    checks = trace.get("checks", [])
    require(len(checks) == expected_rows, "historical checks count mismatch")
    checked = {item["sequence"]: item for item in checks}
    require(len(checked) == expected_rows and set(checked) == {r["sequence"] for r in rows},
            "historical checks need unique complete sequences")
    built = {}
    steps = trace["dynamic"]["trace"]
    require(len(steps) == len(plan), "dynamic trace decision count mismatch")
    for step, old in zip(plan, steps):
        require(old["round_id"] == step["round_id"], "trace round mismatch")
        require(set(old["groups"]) == set(step["refs"]), "trace group set mismatch")
        new_sequences = {row["sequence"] for row in step["new"]}
        for group, seq in step["refs"].items():
            entry = old["groups"][group]
            require(type(entry["sequence"]) is int and entry["sequence"] == seq,
                    "trace sequence/group mismatch")
            require(type(entry["built"]) is bool and entry["built"] == (seq in new_sequences),
                    "trace built flag differs from original cache/rebuild plan")
            cap = entry["actual_cap"]
            require(type(cap) is int and cap >= 0, "invalid actual_cap")
            require(entry["complete_source_preserved"] is True, "truncated historical sources")
            require(entry["menu_k"] == list(range(1, cap + 1)), "historical missing K")
            if entry["built"]:
                require(seq not in built, "duplicate built sequence")
                check = checked[seq]
                require(check.get("full_raw_bitwise_equal") is True
                        and check.get("covered_k_bitwise_equal") is True
                        and check.get("complete_source_preserved") is True
                        and check["actual_cap"] == cap, "historical per-row check mismatch")
                built[seq] = dict(sequence=seq, group=group, actual_cap=cap,
                                  legal_sources=entry["legal_sources"],
                                  source_stride=entry["source_stride"],
                                  prefix_limit=entry["prefix_limit"], round_id=old["round_id"])
            require(seq in built and built[seq]["actual_cap"] == cap,
                    "cached cap changed without rebuild")
    require(set(built) == {row["sequence"] for row in rows}, "missing built sequence")
    for row in rows:
        entry = built[row["sequence"]]
        stride = entry["source_stride"]
        prefix = row["payload"]["data"]["current_prefix_limit"]
        require(type(stride) is int and stride > 0 and entry["prefix_limit"] == prefix
                and entry["legal_sources"] == prefix // stride, "snapshot source extent mismatch")
    return rows, plan, built


def expected_menu(row, variant, caps):
    if variant == "full":
        return row["options"]
    return [option for option in row["options"]
            if len(option["states"]) <= caps[row["sequence"]]["actual_cap"]]


def check_output(row, variant, menu, context, ops, caps):
    expected = expected_menu(row, variant, caps)
    seq = row["sequence"]
    require(identity(ops.freeze(menu)) == identity(expected),
            f"{variant} menu bitwise mismatch: sequence {seq}")
    cap = len(row["options"]) if variant == "full" else caps[seq]["actual_cap"]
    require([len(option.states) for option in menu] == list(range(1, cap + 1)),
            f"{variant} missing K: sequence {seq}")
    search = context[0].last_state_search
    require(search.get("state_budget", 0) == cap, f"{variant} actual cap mismatch: {seq}")
    require(not menu or search.get("legal_sources") == caps[seq]["legal_sources"],
            f"{variant} truncated sources: {seq}")


def contexts_for(rows, ops, caps):
    contexts = replay.thaw_contexts(rows, ops)
    for row in rows:
        seq = row["sequence"]
        core, data, runtime = contexts[seq]
        require(identity(row["model"]) == identity(ops.model.receipt()), "cost model drift")
        require(data.family.family_id == runtime.family_id == row["group"], "family mismatch")
        require(ops.stride == caps[seq]["source_stride"], "native stride differs from trace")
        require(caps[seq]["actual_cap"] <= len(row["options"]), "cap exceeds full menu")
        core.last_state_search = {}
    return contexts


def check_contexts(rows, contexts, freeze_input):
    for row in rows:
        require(identity(freeze_input(*contexts[row["sequence"]])) == identity(row["payload"]),
                f"builder mutated frozen input: sequence {row['sequence']}")


def validate(rows, plan, caps, trace, ops, config):
    """All K and all global decisions; cache persists across original rebuilds."""
    menus, checks = {name: {} for name in VARIANTS}, []
    for variant in VARIANTS:
        contexts = contexts_for(rows, ops, caps)
        for row in rows:
            seq = row["sequence"]
            cap = None if variant == "full" else caps[seq]["actual_cap"]
            menu = ops.build(*contexts[seq], ops.model, solve_cap=cap)
            check_output(row, variant, menu, contexts[seq], ops, caps)
            menus[variant][seq] = menu
            checks.append(dict(sequence=seq, variant=variant, all_fields_bitwise_equal=True,
                               every_k_exact=True, cap=len(menu)))
        check_contexts(rows, contexts, ops.freeze_input)
    global_checks = []
    for variant in VARIANTS:
        cache = {}
        history_steps = trace[variant]["trace"]
        require(len(history_steps) == len(plan), "historical global count mismatch")
        for step, old in zip(plan, history_steps):
            for row in step["new"]:
                cache[row["group"]] = menus[variant][row["sequence"]] + [ops.empty()]
            allocation = ops.allocate({group: cache[group] for group in step["refs"]},
                global_budget_state_equivalents=config.global_budget)
            layouts = {group: list(option.states) for group, option in allocation.items()}
            scores = {group: option.score_ms for group, option in allocation.items()}
            require(old["round_id"] == step["round_id"] and layouts == old["layouts"],
                    f"{variant} historical global layout mismatch: round {step['round_id']}")
            require(identity(scores) == identity(old["group_scores_ms"])
                    and identity(sum(scores.values())) == identity(old["score_ms"]),
                    f"{variant} historical global score bitwise mismatch")
            if variant == "full":
                require(layouts == step["recorded_layouts"], "original captured layouts mismatch")
            global_checks.append(dict(variant=variant, round_id=step["round_id"],
                layouts=layouts, group_scores_ms=scores, exact=True))
    return dict(menus=checks, global_decisions=global_checks,
                all_full_captured_bitwise_equal=True, all_dynamic_fullprefix_bitwise_equal=True)


def ordinary_benchmark(rows, caps, ops):
    measurements = []
    for repeat, order in enumerate(replay.TIMING_ORDER, 1):
        for position, variant in enumerate(order, 1):
            contexts = contexts_for(rows, ops, caps)
            for row in rows:
                seq = row["sequence"]
                context = contexts[seq]
                cap = None if variant == "full" else caps[seq]["actual_cap"]
                # Drop the previous output outside the measured builder interval.
                menu = None
                cpu = time.thread_time_ns()
                wall = time.perf_counter_ns()
                menu = ops.build(*context, ops.model, solve_cap=cap)
                wall_stop = time.perf_counter_ns()
                cpu_stop = time.thread_time_ns()
                measurements.append(dict(repeat=repeat, position=position, variant=variant,
                    sequence=seq, wall_ms=(wall_stop - wall) / 1e6,
                    thread_cpu_ms=(cpu_stop - cpu) / 1e6))
                check_output(row, variant, menu, context, ops, caps)
            check_contexts(rows, contexts, ops.freeze_input)
    return measurements


def timing_summary(measurements):
    totals = []
    for repeat, order in enumerate(replay.TIMING_ORDER, 1):
        for variant in order:
            selected = [row for row in measurements
                        if row["repeat"] == repeat and row["variant"] == variant]
            totals.append(dict(repeat=repeat, variant=variant, builds=len(selected),
                **{unit: sum(row[unit] for row in selected)
                   for unit in ("wall_ms", "thread_cpu_ms")}))
    means = {variant: {unit: statistics.fmean(row[unit] for row in totals
                if row["variant"] == variant) for unit in ("wall_ms", "thread_cpu_ms")}
             for variant in VARIANTS}
    return dict(rounds=3, serial=True, profiled=False, totals=totals, means=means,
                dynamic_reduction_percent={unit: 100 * (1 - means["dynamic"][unit] / means["full"][unit])
                                           for unit in ("wall_ms", "thread_cpu_ms")})


def code_key(function):
    code = function.__code__
    return code.co_filename, code.co_firstlineno, code.co_name


def code_labels(functions):
    """Resolve nested lambdas/comprehensions from live code, never fixed line numbers."""
    labels = {}

    def visit(code, owner):
        key = (code.co_filename, code.co_firstlineno, code.co_name)
        labels[key] = getattr(code, "co_qualname", owner)
        for child in code.co_consts:
            if isinstance(child, CodeType):
                visit(child, owner + "." + child.co_name)

    for function in functions:
        visit(function.__code__, function.__qualname__)
        labels[code_key(function)] = function.__qualname__
    return labels


def describe_key(key, labels):
    filename, line, name = key
    return dict(file=filename, line=line, function=name, qualified_name=labels.get(key, name))


def metric(primitive, calls, own, cumulative):
    return dict(primitive_calls=primitive, calls=calls, self_ms=own * 1000,
                cumulative_ms=cumulative * 1000)


def profile_row(key, values, labels):
    row = dict(**describe_key(key, labels), **metric(*values))
    if key[0] == "<string>" and key[2] == "__init__":
        row.update(status="unavailable/ambiguous",
            qualified_name="generated __init__ (class identity unavailable in pstats)",
            reason="Generated constructors share a pstats key; counts, times and callers may be overwritten.",
            primitive_calls=None, calls=None, self_ms=None, cumulative_ms=None)
    return row


def direct_children(stats, parent, labels):
    children = []
    for key, value in stats.items():
        edge = value[4].get(parent)
        if edge is not None:
            # Caller edges use total, primitive, self, cumulative, unlike function rows.
            calls, primitive, own, cumulative = edge
            children.append(profile_row(key, (primitive, calls, own, cumulative), labels))
    return sorted(children, key=lambda row: row["cumulative_ms"]
                  if row["cumulative_ms"] is not None else -1., reverse=True)


def profile_summary(stats, targets, labels):
    functions = [profile_row(key, value[:4], labels)
                 for key, value in stats.items()]
    selected = {}
    for name, function in targets.items():
        key = code_key(function)
        value = stats.get(key, (0, 0, 0., 0., {}))
        selected[name] = profile_row(key, value[:4], labels)
        ambiguous = selected[name].get("status") == "unavailable/ambiguous"
        children = [] if ambiguous else direct_children(stats, key, labels)
        complete_children = not ambiguous and all(child["cumulative_ms"] is not None for child in children)
        selected[name].update(direct_children=children,
            inclusive_minus_direct_children_ms=value[3] * 1000 - sum(
                child["cumulative_ms"] for child in children) if complete_children else None)
        if ambiguous:
            selected[name]["qualified_name"] = function.__qualname__
    available = [row for row in functions if row["self_ms"] is not None]
    return dict(functions=functions, self_accounting_complete=False,
        by_self=sorted(available, key=lambda row: row["self_ms"], reverse=True),
        by_cumulative=sorted(available, key=lambda row: row["cumulative_ms"], reverse=True),
        targets=selected)


def profile_pass(rows, caps, ops, output, targets, labels, ordinary):
    """Exactly one real builder call per row and variant; aggregate saved afterward."""
    results = {}
    for variant in VARIANTS:
        contexts = contexts_for(rows, ops, caps)
        aggregate = None
        per_row = []
        elapsed = []
        for row in rows:
            seq = row["sequence"]
            cap = None if variant == "full" else caps[seq]["actual_cap"]
            profiler = cProfile.Profile()
            menu = None
            cpu = time.thread_time_ns()
            wall = time.perf_counter_ns()
            menu = profiler.runcall(ops.build, *contexts[seq], ops.model, solve_cap=cap)
            wall_stop = time.perf_counter_ns()
            cpu_stop = time.thread_time_ns()
            elapsed.append(dict(sequence=seq, wall_ms=(wall_stop - wall) / 1e6,
                                thread_cpu_ms=(cpu_stop - cpu) / 1e6))
            current = pstats.Stats(profiler)
            current.dump_stats(str(output / f"{variant}_seq{seq}.pstats"))
            per_row.append(dict(sequence=seq, **profile_summary(current.stats, targets, labels)))
            if aggregate is None:
                aggregate = current
            else:
                aggregate.add(current)
            check_output(row, variant, menu, contexts[seq], ops, caps)
        check_contexts(rows, contexts, ops.freeze_input)
        aggregate.dump_stats(str(output / f"{variant}.pstats"))
        result = profile_summary(aggregate.stats, targets, labels)
        totals = {unit: sum(row[unit] for row in elapsed)
                  for unit in ("wall_ms", "thread_cpu_ms")}
        result.update(profiled_intervals=elapsed, profiled_totals=totals,
            perturbation_vs_ordinary_mean={unit: totals[unit] / ordinary["means"][variant][unit]
                                          for unit in totals})
        save(output / f"{variant}_functions.json", result)
        save(output / f"{variant}_per_sequence.json", per_row)
        results[variant] = dict(passes=1, builds=len(rows), **result,
                               representative=next((item for item in per_row if item["sequence"] == 47), None))
    return results


def runtime():
    # Public imports are CPU-only; no package stubs or algorithm replacements.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    ops, config = replay.runtime_ops()
    import spc_linear_backpointer as backpointer
    from spc_linear_snapshot import freeze_input
    from sglang.srt.mem_cache.convreplay_state_skeleton import _LowerHull
    from sglang.srt.mem_cache.convreplay_unified_value import DemandRow, LayoutOption, UnifiedValuePlanner

    ops.freeze_input = freeze_input
    targets = dict(builder=ops.build, posterior=UnifiedValuePlanner.posterior_demand,
        baseline=UnifiedValuePlanner.baseline_active, frontier=backpointer._linear_state_skeleton_frontier,
        path_ranks=backpointer._path_ranks, best_terminal=backpointer._best_terminal,
        backtrack=backpointer._backtrack, state_only_active=backpointer._state_only_active,
        action_cost=UnifiedValuePlanner._action_cost, option_init=LayoutOption.__init__,
        demand_row_init=DemandRow.__init__,
        resource_eighths=LayoutOption.resource_eighths.fget, hull_add=_LowerHull.add,
        hull_best=_LowerHull.best, line_value=backpointer._IndexedLine.value)
    labels = code_labels(targets.values())
    return ops, config, targets, labels


def hashes(paths):
    return {str(path.resolve()): digest(path.read_bytes()) for path in paths}


def source_paths():
    return sorted(set(replay.source_paths() + [Path(__file__),
        HERE / "test_profile_spc_dynamic_menu.py", HERE / "profile_spc_linear.py",
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_runtime_plan.py"]))


def table(lines, rows):
    lines += ["| Function | Calls | Self ms | Inclusive ms |",
              "| --- | ---: | ---: | ---: |"]
    for row in rows:
        label = f"{row['qualified_name']} ({Path(row['file']).name}:{row['line']})"
        if row.get("status") == "unavailable/ambiguous":
            lines.append(f"| {label}: unavailable/ambiguous | N/A | N/A | N/A |")
        else:
            lines.append(f"| {label} | {row['calls']} | {row['self_ms']:.6f} | {row['cumulative_ms']:.6f} |")


def render_report(summary):
    lines = ["# Frozen dynamic menu CPU profile", "", f"Status: {summary['status']}", "", LIMITS, "",
             f"Command: `{summary['command']}`", "",
             "Workload: historical rate8 capture, 52 snapshots / 20 global decisions; "
             "source stride 64; global budget 272 State equivalents. The snapshot stores "
             "no model name; model identity cannot be independently established here.",
             "SPC State-only matched serving baseline: missing. Previous Deferix matched "
             "serving baseline: missing. Current Deferix serving measurement: missing. "
             "No speedup versus these baselines is claimed.",
             "Full/backpointer below is a current CPU remeasurement. Historical menu means "
             "are separate old measurements including phase-clock overhead, not substituted baselines.", ""]
    if summary["status"] != "passed":
        return "\n".join(lines + [f"Failure: {summary.get('error', 'incomplete')}", ""])
    lines += ["All captured full menus and dynamic full-prefix menus match bitwise, for every K. "
              "Both variants reproduce all 20 historical global layouts and scores using "
              "the original cache/rebuild schedule and native greedy allocator.", "",
              "## Ordinary timing", "", "Three serial pairs: full/dynamic, dynamic/full, full/dynamic. "
              "Correctness replay is the only warmup. Totals sum 52 build intervals; "
              "thread CPU includes the two wall-clock reads. Units are milliseconds.", "",
              "| Repeat | Variant | Total wall ms | Thread CPU ms |",
              "| --- | --- | ---: | ---: |"]
    for row in summary["ordinary"]["totals"]:
        lines.append(f"| {row['repeat']} | {row['variant']} | {row['wall_ms']:.6f} | {row['thread_cpu_ms']:.6f} |")
    for variant, means in summary["ordinary"]["means"].items():
        lines.append(f"\n{variant} mean: wall {means['wall_ms']:.6f}, thread CPU {means['thread_cpu_ms']:.6f} ms.")
    lines.append(f"\nDynamic versus remeasured full reduction: "
                 f"{summary['ordinary']['dynamic_reduction_percent']['wall_ms']:.3f}% wall; "
                 f"{summary['ordinary']['dynamic_reduction_percent']['thread_cpu_ms']:.3f}% thread CPU.")
    lines += ["", f"Historical menu means (wall ms): {summary['historical_menu_wall_ms']}"]
    for variant in VARIANTS:
        profile = summary["profiles"][variant]
        lines += ["", f"## {variant}: all 52 rows", "",
                  f"Profiled wall {profile['profiled_totals']['wall_ms']:.6f} ms; thread CPU "
                  f"{profile['profiled_totals']['thread_cpu_ms']:.6f} ms. Perturbation versus ordinary "
                  f"mean: wall {profile['perturbation_vs_ordinary_mean']['wall_ms']:.3f}x, thread CPU "
                  f"{profile['perturbation_vs_ordinary_mean']['thread_cpu_ms']:.3f}x. "
                  "Profile intervals include profiler enable/disable; pstats exclude outer timers.", "",
                  "Self ranking of unambiguous pstats keys. Generated constructor entries are "
                  "unavailable/ambiguous; this is not complete self-time accounting.", ""]
        table(lines, profile["by_self"][:18])
        lines += ["", "Menu components (inclusive rows overlap):", ""]
        table(lines, profile["targets"].values())
        frontier = profile["targets"]["frontier"]
        lines += ["", f"Frontier inclusive: {frontier['cumulative_ms']:.6f} ms; "
                  f"inclusive minus ALL direct-child edge cumulative times: "
                  f"{frontier['inclusive_minus_direct_children_ms']:.6f} ms; "
                  f"cProfile self: {frontier['self_ms']:.6f} ms.", "",
                  "Frontier direct children (each edge includes its own descendants):", ""]
        table(lines, frontier["direct_children"])
        lines += ["", "Builder direct children: native sorted includes callback lambdas/generators; "
                  "LayoutOption.__init__ is option construction. Builder self is residual "
                  "source/cap setup, arithmetic, tuple/set/dict orchestration and option-loop "
                  "work; it is not a separately timed option-only stage. "
                  "DemandRow/LayoutOption generated constructors share a pstats key and may "
                  "overwrite each other. Their metrics are unavailable/ambiguous, never inferred "
                  "as zero or recovered by filtering a surviving caller edge. Native pstats "
                  "are retained without reconstruction.", ""]
        table(lines, profile["targets"]["builder"]["direct_children"])
        rep = summary["representative"][variant]
        lines += ["", f"### Sequence 47: N=217, {variant} cap={rep['cap']}", "",
                  f"Ordinary mean wall {rep['wall_ms']:.6f} ms, thread CPU {rep['thread_cpu_ms']:.6f} ms. "
                  "These cProfile counters come from the same single all-row pass, with no extra run. "
                  "This is a large-N example; aggregate conclusions use all 52 rows.", ""]
        table(lines, profile["representative"]["targets"].values())
    lines += ["", "## Interpretation", "",
        "posterior/baseline form demand and reference active work. Frontier self excludes "
        "separately recorded child calls such as hull operations, path ranks, terminal selection "
        "and backtracking. On Python 3.12, inlined list comprehensions remain in self, including "
        "array initialization and preprocessing; self is not pure DP transition time. "
        "_path_ranks ranks parent paths per layer; "
        "_best_terminal scans terminal states per K; _backtrack materializes each winning path. "
        "_state_only_active evaluates each option's expected active tokens; _action_cost "
        "evaluates installation/retirement cost. Resource properties and sorting appear "
        "as function/edge rows above; generated option construction is unavailable/ambiguous.", "",
        "Use all-row dynamic self ranking for the next CPU investigation; use cumulative "
        "time to locate the containing stage. The profiler changes per-call costs, especially "
        "for frequently called small functions. No exact unprofiled component split is available. "
        "Do not add frontier inclusive to its children or add sorted inclusive to its callbacks.", "",
        "Raw data: raw/ordinary.json; full/dynamic native pstats and function/caller-edge "
        "tables in raw/profiles; per-sequence profiles include every row. "
        "raw/validation.json contains all-K and global checks. raw/caps.json records the "
        "built-row mapping. Input and source hashes before/after are in inputhash.json "
        "and sourcehash.json. No strategy, parameter, core source, archive or commit changed.", ""]
    return "\n".join(lines)


def run(args):
    output = RESULTS / args.tag
    output.mkdir(exist_ok=False)
    raw_dir = output / "raw"
    raw_dir.mkdir()
    profile_dir = raw_dir / "profiles"
    profile_dir.mkdir()
    inputs = [args.input, args.history / "summary.json", args.history / "trace.json"]
    sources = source_paths()
    before_inputs, before_sources = hashes(inputs), hashes(sources)
    original_affinity = os.sched_getaffinity(0)
    summary = dict(status="failed", command=[sys.executable, "-B", *sys.argv], limitations=LIMITS,
                   python=platform.python_version(), input=str(args.input.resolve()),
                   history=str(args.history.resolve()), ordinary=None, profiles=None)
    try:
        if args.cpu is not None:
            require(args.cpu in original_affinity, "CPU outside allowed affinity")
            os.sched_setaffinity(0, {args.cpu})
        summary["cpu_affinity"] = sorted(os.sched_getaffinity(0))
        ops, config, targets, labels = runtime()
        capture = json.loads(args.input.read_bytes())
        history = json.loads(inputs[1].read_bytes())
        trace = json.loads(inputs[2].read_bytes())
        summary["historical_menu_wall_ms"] = {
            variant: history["timing_means"][variant]["menu"]["wall_ms"] for variant in VARIANTS}
        rows, plan, caps = bind_evidence(capture, before_inputs[str(args.input.resolve())], history, trace)
        summary["history_source_matches_current"] = {
            name: digest((ROOT / name).read_bytes()) == sha
            for name, sha in history["source_hashes_before"].items()}
        save(raw_dir / "caps.json", list(caps.values()))
        verification = validate(rows, plan, caps, trace, ops, config)
        save(raw_dir / "validation.json", verification)
        require(caps[47]["legal_sources"] == 217 and caps[47]["actual_cap"] == 60,
                "representative sequence 47 does not match N217/cap60")
        print("Validated 52 full/all-K + dynamic-prefix menus and 20 global decisions per variant.", flush=True)
        measurements = ordinary_benchmark(rows, caps, ops)
        save(raw_dir / "ordinary.json", measurements)
        summary["ordinary"] = timing_summary(measurements)
        print("Completed three ordinary serial timing pairs; starting one profile pass per variant.", flush=True)
        summary["profiles"] = profile_pass(rows, caps, ops, profile_dir, targets, labels, summary["ordinary"])
        summary["representative"] = {}
        for variant in VARIANTS:
            selected = [row for row in measurements if row["sequence"] == 47 and row["variant"] == variant]
            summary["representative"][variant] = dict(N=217,
                cap=len(next(row for row in rows if row["sequence"] == 47)["options"])
                    if variant == "full" else 60,
                **{unit: statistics.fmean(row[unit] for row in selected)
                   for unit in ("wall_ms", "thread_cpu_ms")})
        summary.update(status="passed", snapshots=len(rows), decisions=len(plan),
                       config=history["config"], warmup="correctness replay only")
    except BaseException as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        after_inputs, after_sources = hashes(inputs), hashes(sources)
        stable = before_inputs == after_inputs and before_sources == after_sources
        summary.update(inputs_unchanged=before_inputs == after_inputs,
                       sources_unchanged=before_sources == after_sources)
        if not stable:
            summary.update(status="failed", error="input/source drift during measurement")
        save(output / "inputhash.json", dict(before=before_inputs, after=after_inputs))
        save(output / "sourcehash.json", dict(before=before_sources, after=after_sources))
        save(output / "summary.json", summary)
        (output / "report.md").write_text(render_report(summary))
        os.sched_setaffinity(0, original_affinity)
    print(json.dumps(dict(status=summary["status"], output=str(output), ordinary=summary["ordinary"]), indent=2))
    return 0 if summary["status"] == "passed" else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--tag", required=True, help="new directory under results/v0.1.20.62")
    parser.add_argument("--cpu", type=int, help="optional single allocated CPU")
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", "..") or "\\" in args.tag:
        parser.error("tag must be a new directory name")
    return args


if __name__ == "__main__":
    sys.exit(run(parse_args()))
