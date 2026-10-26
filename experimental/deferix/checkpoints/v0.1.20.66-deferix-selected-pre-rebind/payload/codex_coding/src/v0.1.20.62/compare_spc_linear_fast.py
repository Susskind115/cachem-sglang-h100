"""Exact frozen-menu differential and serial timing for SPC linear fast paths."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))


def identity(value):
    if isinstance(value, float):
        return ("float", struct.pack("!d", value).hex())
    if isinstance(value, dict):
        return tuple((key, identity(child)) for key, child in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(identity(child) for child in value)
    return (type(value).__name__, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be new directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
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
    builders = dict(reference=build_linear_family_options,
                    fast_frontier=lambda *values: build_fast_family_options(*values, fast_score=False),
                    fast=build_fast_family_options)
    sources = [HERE / name for name in ("spc_linear_cost.py", "spc_linear_fast.py", "spc_linear_snapshot.py",
                                       Path(__file__).name)] + [
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache" / name for name in (
            "convreplay_state_skeleton.py", "convreplay_unified_value.py")]
    def hashes():
        return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    before = hashes()
    menus, checks = {}, []
    for row in rows:
        assert row["model"] == model.receipt()
        core, data, runtime = thaw_input(row["payload"])
        expected = identity(row["options"])
        menus[row["sequence"]] = {}
        for name, build in builders.items():
            menu = build(core, data, runtime, model)
            frozen = freeze_menu(menu)
            equal = identity(frozen) == expected
            checks.append(dict(sequence=row["sequence"], variant=name, exact=equal, options=len(menu)))
            menus[row["sequence"]][name] = menu
            if not equal:
                (output / "mismatch.json").write_text(json.dumps(dict(
                    sequence=row["sequence"], variant=name, expected=row["options"], actual=frozen), indent=2))
                raise AssertionError(f"Menu bitwise mismatch: {row['sequence']} {name}")
    global_checks = []
    for decision in capture["decisions"]:
        for name in builders:
            choices = {}
            for group, sequence in decision["menu_sequences"].items():
                assert sequence in menus
                empty = LayoutOption((), (), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                choices[group] = menus[sequence][name] + [empty]
            allocation = allocate_options_globally(choices, global_budget_state_equivalents=272)
            selected = {group: list(option.states) for group, option in allocation.items()}
            assert selected == decision["layouts"], (decision["generation"], name)
            global_checks.append(dict(generation=decision["generation"], variant=name, exact=True))
    timing = []
    order = (("reference", "fast_frontier", "fast"), ("fast", "reference", "fast_frontier"),
             ("fast_frontier", "fast", "reference"))
    for repeat, names in enumerate(order, 1):
        for name in names:
            contexts = [thaw_input(row["payload"]) for row in rows]
            wall = cpu = 0.0
            for context in contexts:
                c0, w0 = time.thread_time_ns(), time.perf_counter_ns()
                builders[name](*context, model)
                wall += (time.perf_counter_ns() - w0) / 1e6
                cpu += (time.thread_time_ns() - c0) / 1e6
            timing.append(dict(repeat=repeat, variant=name, wall_ms=wall, thread_cpu_ms=cpu))
    means = {name: statistics.fmean(row["wall_ms"] for row in timing if row["variant"] == name)
             for name in builders}
    assert before == hashes()
    summary = dict(status="passed", snapshots=len(rows), menus_verified=checks,
                   global_decisions_verified=global_checks, ordinary_timing=timing, mean_ms=means,
                   speedup={name: means["reference"] / value for name, value in means.items()},
                   input=str(args.input.resolve()), input_sha256=hashlib.sha256(raw).hexdigest(),
                   source_hashes=before, sources_unchanged=True, all_float_fields_bitwise_equal=True,
                   scope="Same frozen inputs, all K menus and global greedy choices; no online performance claim",
                   command=[sys.executable, "-B", *sys.argv], cpu_affinity=sorted(os.sched_getaffinity(0)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "snapshots", "mean_ms", "speedup")}, indent=2))


if __name__ == "__main__":
    main()
