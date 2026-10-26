"""Frozen all-K bitwise comparison and serial backpointer CPU benchmark."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from compare_spc_linear_fast import identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
    from spc_linear_backpointer import build_backpointer_family_options
    from spc_linear_cost import build_linear_family_options, fit_linear_cost_model
    from spc_linear_fast import build_fast_family_options
    from spc_linear_snapshot import freeze_menu, thaw_input
    from sglang.srt.mem_cache.convreplay_unified_value import (
        BATCH_CURVE, LayoutOption, allocate_options_globally,
    )

    raw = args.input.read_bytes()
    capture = json.loads(raw)
    rows = [row for row in capture["rows"] if row["measured"]]
    assert rows
    model = fit_linear_cost_model(BATCH_CURVE)
    builders = dict(reference=build_linear_family_options, fast=build_fast_family_options,
                    backpointer=build_backpointer_family_options)
    paths = [HERE / name for name in ("spc_linear_cost.py", "spc_linear_fast.py",
             "spc_linear_backpointer.py", "spc_linear_snapshot.py", Path(__file__).name)] + [
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache" / name for name in (
            "convreplay_state_skeleton.py", "convreplay_unified_value.py")]
    def hashes():
        return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    before = hashes()
    menus, checks = {}, []
    for row in rows:
        assert row["model"] == model.receipt()
        context = thaw_input(row["payload"])
        expected = identity(row["options"])
        menus[row["sequence"]] = {}
        for name, build in builders.items():
            options = build(*context, model)
            actual = freeze_menu(options)
            exact = identity(actual) == expected
            checks.append(dict(sequence=row["sequence"], variant=name, exact=exact, options=len(options)))
            if not exact:
                (output / "mismatch.json").write_text(json.dumps(dict(
                    sequence=row["sequence"], variant=name, expected=row["options"], actual=actual), indent=2))
                raise AssertionError(f"Menu mismatch: {row['sequence']} {name}")
            menus[row["sequence"]][name] = options
    global_checks = []
    for decision in capture["decisions"]:
        for name in builders:
            choices = {group: menus[sequence][name] + [LayoutOption(
                (), (), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
                for group, sequence in decision["menu_sequences"].items()}
            allocation = allocate_options_globally(choices, global_budget_state_equivalents=272)
            assert {group: list(option.states) for group, option in allocation.items()} == decision["layouts"]
            global_checks.append(dict(generation=decision["generation"], variant=name, exact=True))
    measurements = []
    for repeat, order in enumerate((("reference", "fast", "backpointer"),
                                    ("backpointer", "reference", "fast"),
                                    ("fast", "backpointer", "reference")), 1):
        for name in order:
            contexts = [thaw_input(row["payload"]) for row in rows]
            wall = cpu = 0.0
            for context in contexts:
                c0, w0 = time.thread_time_ns(), time.perf_counter_ns()
                builders[name](*context, model)
                wall += (time.perf_counter_ns() - w0) / 1e6
                cpu += (time.thread_time_ns() - c0) / 1e6
            measurements.append(dict(repeat=repeat, variant=name, wall_ms=wall, thread_cpu_ms=cpu))
    mean = {name: statistics.fmean(row["wall_ms"] for row in measurements if row["variant"] == name)
            for name in builders}
    assert before == hashes()
    summary = dict(status="passed", snapshots=len(rows), menus_verified=checks,
                   global_decisions_verified=global_checks, all_float_fields_bitwise_equal=True,
                   ordinary_timing=measurements, mean_ms=mean,
                   speedup_vs_fast={name: mean["fast"] / value for name, value in mean.items()},
                   input=str(args.input.resolve()), input_sha256=hashlib.sha256(raw).hexdigest(),
                   source_hashes=before, sources_unchanged=True, cpu_affinity=sorted(os.sched_getaffinity(0)),
                   command=[sys.executable, "-B", *sys.argv],
                   scope="All K, unchanged scores and global greedy; CPU build only, not serving latency")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "snapshots", "mean_ms", "speedup_vs_fast")}, indent=2))


if __name__ == "__main__":
    main()
