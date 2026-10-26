"""Replay measured diagnostic menus, then profile the original CPU linear build.

Input is launch_spc_linear_capture's schema-1 rows/decisions JSON. Importing
this module does no replay or timing. Run only after CPU resource coordination.
"""

import argparse
import cProfile
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import pstats
import statistics
import sys
import time

from spc_linear_cost import build_linear_family_options, fit_linear_cost_model
from spc_linear_snapshot import freeze_menu, thaw_input


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
TOLERANCE = 1e-9
ROUNDS = 3


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_capture(value):
    if (value.get("schema_version") != 1 or value.get("diagnostic") is not True
            or not isinstance(value.get("rows"), list)
            or not isinstance(value.get("decisions"), list)):
        raise ValueError("expected schema-1 diagnostic rows/decisions capture")
    previous = -1
    measured = []
    for row in value["rows"]:
        for key in ("sequence", "group", "measured", "payload", "model", "options", "build_wall_ms"):
            if key not in row:
                raise ValueError(f"capture row is missing {key}")
        sequence = row["sequence"]
        if type(sequence) is not int or sequence <= previous:
            raise ValueError("sequences must be unique nonnegative integers in call order")
        previous = sequence
        if type(row["measured"]) is not bool:
            raise ValueError("every row needs an explicit boolean measured flag")
        if row["measured"]:
            measured.append(row)
    if not measured:
        raise ValueError("capture has no measured linear builds")
    return measured


def compare_menus(expected, actual, tolerance=TOLERANCE):
    """Compare every field and menu order; State endpoints are always exact."""
    from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption

    names = {item.name for item in fields(LayoutOption)}
    errors = []
    maximum = 0.0
    if len(expected) != len(actual):
        errors.append(f"menu length: captured={len(expected)}, replay={len(actual)}")
    for index, option in enumerate(expected):
        if set(option) != names:
            errors.append(f"option {index}: captured fields differ: {set(option) ^ names}")
    for index, option in enumerate(actual):
        if set(option) != names:
            errors.append(f"option {index}: replay fields differ: {set(option) ^ names}")
    for index, (left, right) in enumerate(zip(expected, actual)):
        for name in sorted(names):
            if name not in left or name not in right:
                continue
            a, b = left[name], right[name]
            if name == "states":
                if (a != b or any(type(state) is not int for state in a)
                        or any(type(state) is not int for state in b)):
                    errors.append(f"option {index}.states: captured={a!r}, replay={b!r}")
            elif name == "factors":
                if a != [] or b != []:
                    errors.append(f"option {index}.factors: expected empty State-only factors")
            elif (type(a) not in (int, float) or type(b) not in (int, float)
                  or not math.isfinite(a) or not math.isfinite(b)):
                errors.append(f"option {index}.{name}: expected finite numbers")
            else:
                delta = abs(a - b)
                maximum = max(maximum, delta)
                if delta > tolerance:
                    errors.append(f"option {index}.{name}: abs_error={delta!r}")
    return dict(equal=not errors, max_abs_error=maximum, errors=errors)


def menu_summary(menu):
    best = min(menu, key=lambda option: option["score_ms"], default=None)
    return dict(
        menu_size=len(menu), ks=[len(option["states"]) for option in menu],
        best_k=None if best is None else len(best["states"]),
        best_states=None if best is None else best["states"],
        best_score_ms=None if best is None else best["score_ms"],
        best_resource_state_equivalents=(
            None if best is None else best["resource_state_equivalents"]
        ),
    )


def verify_rows(rows, model):
    contexts, verification, menus = [], [], []
    receipt = model.receipt()
    for row in rows:
        if row["model"] != receipt:
            raise ValueError(f"sequence {row['sequence']}: model differs from original BATCH_CURVE fit")
        core, data, runtime = thaw_input(row["payload"])
        if data.family.family_id != row["group"] or runtime.family_id != row["group"]:
            raise ValueError(f"sequence {row['sequence']}: group/input identity mismatch")
        result = freeze_menu(build_linear_family_options(core, data, runtime, model))
        comparison = compare_menus(row["options"], result)
        verification.append(dict(sequence=row["sequence"], group=row["group"], **comparison))
        menus.append(dict(
            sequence=row["sequence"], group=row["group"], measured=True,
            captured=menu_summary(row["options"]), replay=menu_summary(result),
            captured_options=row["options"], replay_options=result,
        ))
        contexts.append((core, data, runtime))
    return contexts, verification, menus


def serial_benchmark(contexts, rows, model):
    """Time only build calls, excluding thaw, verification, I/O and cProfile."""
    measurements = []
    for round_id in range(ROUNDS):
        for row, context in zip(rows, contexts):
            wall_start = time.perf_counter_ns()
            cpu_start = time.thread_time_ns()
            output = build_linear_family_options(*context, model)
            cpu_stop = time.thread_time_ns()
            wall_stop = time.perf_counter_ns()
            measurements.append(dict(
                round=round_id + 1, sequence=row["sequence"], group=row["group"],
                wall_ms=(wall_stop - wall_start) / 1e6,
                thread_cpu_ms=(cpu_stop - cpu_start) / 1e6,
            ))
            comparison = compare_menus(row["options"], freeze_menu(output))
            if not comparison["equal"]:
                raise ValueError(f"serial replay drift at sequence {row['sequence']}: {comparison}")
    return measurements


def aggregate_profile(contexts, rows, model, destination):
    """One aggregate profiling pass over the same measured inputs."""
    profiler = cProfile.Profile()
    try:
        for row, context in zip(rows, contexts):
            output = profiler.runcall(build_linear_family_options, *context, model)
            comparison = compare_menus(row["options"], freeze_menu(output))
            if not comparison["equal"]:
                raise ValueError(f"profile replay drift at sequence {row['sequence']}: {comparison}")
    finally:
        profiler.dump_stats(str(destination))
    functions = []
    for (filename, line, name), (primitive, calls, own, cumulative, _) in pstats.Stats(profiler).stats.items():
        functions.append(dict(file=filename, line=line, function=name,
                              primitive_calls=primitive, calls=calls,
                              tottime_s=own, cumtime_s=cumulative))
    key_names = {"build_linear_family_options", "posterior_demand", "baseline_active",
                 "state_skeleton_frontier", "_portfolio_active", "_action_cost",
                 "_state_budget", "add", "best", "value"}
    return dict(
        passes=1, calls=len(contexts),
        by_tottime=sorted(functions, key=lambda row: row["tottime_s"], reverse=True)[:30],
        by_cumtime=sorted(functions, key=lambda row: row["cumtime_s"], reverse=True)[:30],
        key_functions=sorted((row for row in functions if row["function"] in key_names),
                             key=lambda row: row["cumtime_s"], reverse=True),
    )


def source_hashes():
    import sglang.srt.mem_cache.convreplay_demand_profile as demand
    import sglang.srt.mem_cache.convreplay_runtime_plan as contract
    import sglang.srt.mem_cache.convreplay_state_skeleton as skeleton
    import sglang.srt.mem_cache.convreplay_unified_value as unified
    import spc_linear_cost as linear
    import spc_linear_snapshot as snapshot

    paths = [Path(__file__), *(Path(module.__file__) for module in
             (demand, contract, skeleton, unified, linear, snapshot))]
    return {str(path.resolve()): digest(path.read_bytes()) for path in paths}


def benchmark_summary(measurements):
    totals = [dict(
        round=round_id,
        wall_ms=sum(row["wall_ms"] for row in measurements if row["round"] == round_id),
        thread_cpu_ms=sum(row["thread_cpu_ms"] for row in measurements if row["round"] == round_id),
    ) for round_id in range(1, ROUNDS + 1)]
    return dict(rounds=ROUNDS, serial=True, cprofile_included=False, round_totals=totals,
                median_total_wall_ms=statistics.median(row["wall_ms"] for row in totals))


def write_report(output, summary):
    lines = ["# Original SPC linear CPU replay", "",
             f"Status: {summary['status']}. Measured builds: {summary['measured_rows']} / {summary['total_rows']}.",
             f"All LayoutOption fields and menu order match: {summary['menus_equal']}.",
             f"Maximum numeric absolute error: {summary['max_abs_error']:.17g}; tolerance: {TOLERANCE}.",
             "State endpoints require exact equality.", "",
             "Replay boundary: original build only; thaw, I/O and verification are excluded from timing.",
             "Captured build_wall_ms belongs to a diagnostic run and is not a performance baseline.",
             "No optimization, online speedup, GPU result or baseline comparison is inferred.", "",
             "| Sequence | Group | Original best k | Replay best k | Menu size |", "| --- | --- | ---: | ---: | ---: |"]
    for menu in summary["menus"]:
        group = str(menu["group"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {menu['sequence']} | {group} | {menu['captured']['best_k']} | "
                     f"{menu['replay']['best_k']} | {menu['captured']['menu_size']} |")
    if summary.get("benchmark"):
        lines += ["", "Three serial rounds, separate from cProfile:", ""]
        for row in summary["benchmark"]["round_totals"]:
            lines.append(f"- Round {row['round']}: wall {row['wall_ms']:.6f} ms; "
                         f"thread CPU {row['thread_cpu_ms']:.6f} ms.")
    if summary.get("profile"):
        for key in ("by_tottime", "by_cumtime", "key_functions"):
            lines += ["", f"## {key}", "", "| Function | Calls | tottime (s) | cumtime (s) |",
                      "| --- | ---: | ---: | ---: |"]
            for row in summary["profile"][key]:
                location = f"{row['file']}:{row['line']}:{row['function']}".replace("|", "\\|")
                lines.append(f"| {location} | {row['calls']} | {row['tottime_s']:.9f} | {row['cumtime_s']:.9f} |")
    if not summary["menus_equal"]:
        lines += ["", "Mismatch details are in raw/verification.json. Timing was skipped."]
    lines += ["", f"Input SHA256: {summary['input_sha256']}",
              "Source SHA256 values: sourcehash.json. Capture-source equivalence is not asserted here."]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def run(args):
    # Use normal SGLang imports, with CUDA hidden before its public __init__ runs.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
    from sglang.srt.mem_cache.convreplay_unified_value import BATCH_CURVE

    original_affinity = os.sched_getaffinity(0)
    if args.cpu is not None and args.cpu not in original_affinity:
        raise ValueError("selected CPU is outside this process's allowed affinity")
    output = RESULTS / args.tag
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "raw"
    raw.mkdir()
    try:
        if args.cpu is not None:
            os.sched_setaffinity(0, {args.cpu})
        data = args.input.read_bytes()
        capture = json.loads(data)
        rows = read_capture(capture)
        (raw / "input.json").write_bytes(data)
        hashes = source_hashes()
        inputhash = dict(path=str(args.input.resolve()), sha256=digest(data), bytes=len(data))
        save(output / "inputhash.json", inputhash)
        save(output / "sourcehash.json", hashes)
        model = fit_linear_cost_model(BATCH_CURVE)
        contexts, verification, menus = verify_rows(rows, model)
        save(raw / "verification.json", verification)
        save(raw / "menus.json", menus)
        equal = all(row["equal"] for row in verification)
        summary = dict(
            schema_version=1, status="verified" if equal else "menu_mismatch",
            input_sha256=inputhash["sha256"], source_hashes=hashes,
            total_rows=len(capture["rows"]), measured_rows=len(rows),
            excluded_unmeasured_rows=len(capture["rows"]) - len(rows),
            menus_equal=equal, max_abs_error=max(row["max_abs_error"] for row in verification),
            absolute_tolerance=TOLERANCE, states_exact=True, model=model.receipt(),
            menus=[{key: value for key, value in row.items()
                    if key not in ("captured_options", "replay_options")} for row in menus],
            decisions=capture["decisions"], benchmark=None, profile=None,
            command=sys.argv, python=sys.executable, python_version=platform.python_version(),
            cpu_affinity=sorted(os.sched_getaffinity(0)), requested_cpu=args.cpu,
            timing_boundary="build_linear_family_options only; no thaw/verification/I/O",
        )
        if equal and not args.verify_only:
            measurements = serial_benchmark(contexts, rows, model)
            save(raw / "serial_rounds.json", measurements)
            summary["benchmark"] = benchmark_summary(measurements)
            summary["profile"] = aggregate_profile(contexts, rows, model, raw / "profile.pstats")
            summary["status"] = "complete"
        stable = hashes == source_hashes()
        summary["sources_unchanged"] = stable
        if not stable:
            summary["status"] = "source_drift"
        save(output / "summary.json", summary)
        write_report(output, summary)
        print(json.dumps(dict(status=summary["status"], output=str(output),
                              measured_rows=len(rows), menus_equal=equal,
                              max_abs_error=summary["max_abs_error"],
                              best_k=[row["captured"]["best_k"] for row in menus])))
        return 0 if equal and stable else 1
    except BaseException as error:
        save(output / "failure.json", dict(status="failed", error=repr(error)))
        raise
    finally:
        os.sched_setaffinity(0, original_affinity)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tag", required=True, help="new directory under results/v0.1.20.62")
    parser.add_argument("--cpu", type=int, help="CPU allocated by the coordinator")
    parser.add_argument("--verify-only", action="store_true", help="replay equality only; no timing/profiling")
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    return args


if __name__ == "__main__":
    sys.exit(run(parse_args()))
