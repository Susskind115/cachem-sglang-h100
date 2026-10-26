"""Low-frequency CPU boundary check, separate from cProfile and serving."""

import argparse
from contextlib import contextmanager
import functools
import json
from pathlib import Path
import statistics
import sys
import time

import profile_spc_dynamic_menu as profile


@contextmanager
def boundaries(module, core_class, counters):
    targets = ((module, "_linear_state_skeleton_frontier", "frontier"),
               (core_class, "posterior_demand", "posterior"))
    originals = []

    def wrapped(function, name):
        @functools.wraps(function)
        def call(*args, **kwargs):
            cpu, wall = time.thread_time_ns(), time.perf_counter_ns()
            try:
                return function(*args, **kwargs)
            finally:
                wall_end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
                counters[name]["wall_ms"] += (wall_end - wall) / 1e6
                counters[name]["cpu_ms"] += (cpu_end - cpu) / 1e6
                counters[name]["calls"] += 1
        return call

    try:
        for owner, key, name in targets:
            old = getattr(owner, key)
            originals.append((owner, key, old))
            setattr(owner, key, wrapped(old, name))
        yield
    finally:
        for owner, key, old in reversed(originals):
            setattr(owner, key, old)


def measure(rows, contexts, caps, ops, detailed):
    import spc_linear_backpointer as module
    from sglang.srt.mem_cache.convreplay_unified_value import UnifiedValuePlanner
    from contextlib import nullcontext

    counters = {name: dict(wall_ms=0., cpu_ms=0., calls=0)
                for name in ("frontier", "posterior")}
    original = (module._linear_state_skeleton_frontier, UnifiedValuePlanner.posterior_demand)
    result, total = [], dict(wall_ms=0., cpu_ms=0.)
    scope = boundaries(module, UnifiedValuePlanner, counters) if detailed else nullcontext()
    with scope:
        for row in rows:
            seq = row["sequence"]
            output = None
            before = {key: dict(value) for key, value in counters.items()}
            cpu, wall = time.thread_time_ns(), time.perf_counter_ns()
            output = ops.build(*contexts[seq], ops.model, solve_cap=caps[seq]["actual_cap"])
            wall_end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
            elapsed = dict(wall_ms=(wall_end - wall) / 1e6, cpu_ms=(cpu_end - cpu) / 1e6)
            for key in total:
                total[key] += elapsed[key]
            phases = {key: {unit: value[unit] - before[key][unit] for unit in value}
                      for key, value in counters.items()}
            if detailed:
                assert all(value["calls"] == 1 for value in phases.values())
                elapsed["other_ms"] = elapsed["wall_ms"] - sum(p["wall_ms"] for p in phases.values())
                assert elapsed["other_ms"] >= 0
            profile.check_output(row, "dynamic", output, contexts[seq], ops, caps)
            result.append(dict(sequence=seq, total=elapsed, phases=phases))
    assert original == (module._linear_state_skeleton_frontier, UnifiedValuePlanner.posterior_demand)
    profile.check_contexts(rows, contexts, ops.freeze_input)
    return dict(total=total, phases=counters, rows=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must name a new result directory")
    destination = profile.RESULTS / args.tag
    destination.mkdir(exist_ok=False)
    inputs = [profile.DEFAULT_INPUT, profile.DEFAULT_HISTORY / "summary.json",
              profile.DEFAULT_HISTORY / "trace.json"]
    sources = profile.source_paths() + [Path(__file__).resolve()]
    before = profile.hashes(inputs + sources)
    ops, config, _, _ = profile.runtime()
    capture, history, trace = (json.loads(path.read_bytes()) for path in inputs)
    rows, plan, caps = profile.bind_evidence(capture, before[str(inputs[0])], history, trace)
    verification = profile.validate(rows, plan, caps, trace, ops, config)
    records = []
    for repeat, order in enumerate(((False, True), (True, False), (False, True)), 1):
        for detailed in order:
            contexts = profile.contexts_for(rows, ops, caps)
            records.append(dict(repeat=repeat, detailed=detailed,
                **measure(rows, contexts, caps, ops, detailed)))
    after = profile.hashes(inputs + sources)
    assert before == after
    plain = statistics.fmean(row["total"]["wall_ms"] for row in records if not row["detailed"])
    timed = [row for row in records if row["detailed"]]
    parent = statistics.fmean(row["total"]["wall_ms"] for row in timed)
    frontier = statistics.fmean(row["phases"]["frontier"]["wall_ms"] for row in timed)
    posterior = statistics.fmean(row["phases"]["posterior"]["wall_ms"] for row in timed)
    summary = dict(status="passed", command=[sys.executable, "-B", *sys.argv],
        source_and_input_hashes=before, sources_inputs_unchanged=True, verification=verification,
        ordinary_dynamic_ms=plain, boundary_dynamic_ms=parent,
        frontier_ms=frontier, posterior_ms=posterior, other_ms=parent-frontier-posterior,
        frontier_fraction=frontier/parent, observed_timing_ratio=parent/plain,
        records=records, limitations="Only 52 whole-frontier and 52 posterior calls instrumented per pass. "
        "Other includes scoring, option work, wrapper overhead and remaining builder work. "
        "Timing difference includes ordinary variation; not an exact instrumentation overhead estimate. "
        "All inputs and caps are historical frozen CPU data, not current online TTFT or GPU timings.")
    profile.save(destination / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("records", "verification", "source_and_input_hashes")}, indent=2))


if __name__ == "__main__":
    main()
