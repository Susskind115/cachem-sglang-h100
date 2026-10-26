"""Measure fixed-geometry reuse relative to the previous DP optimization."""

import argparse
import copy
import json
import statistics
import xml.etree.ElementTree as ET
from unittest import mock

import benchmark_planner_cpu as bench


def paired_measurements(before, after, repeats):
    samples = {
        version: {name: [] for name in ("cold_eight", "switch_family", "same_family")}
        for version in ("before", "after")
    }
    counts = {}
    for iteration in range(repeats):
        order = ("before", "after") if iteration % 2 == 0 else ("after", "before")
        outputs = {}
        for version in order:
            timing, outputs[version] = bench.timed_cases(
                before if version == "before" else after, 1
            )
            for name, values in timing.items():
                samples[version][name].append(values["median_ms"])
                counts[(version, name)] = values["numerical_searches"]
        bench.equivalent(outputs["before"], outputs["after"])
    return {
        version: {
            name: {
                "median_ms": statistics.median(values),
                "samples_ms": values,
                "numerical_searches": counts[(version, name)],
            }
            for name, values in groups.items()
        }
        for version, groups in samples.items()
    }


def geometry_counts(prepared):
    planner, stock, jobs = copy.deepcopy(prepared)
    group = next(iter(jobs))
    model = planner._unified_planner
    tokens, evidence = jobs[group]
    planner.observe(tokens, evidence=evidence, native_depth=0, runtimes=stock)
    with mock.patch.object(
        model, "factor_prefix_candidates", wraps=model.factor_prefix_candidates
    ) as build:
        planner.observe(tokens, evidence=evidence, native_depth=0, runtimes=stock)
    geometry = model._factor_geometry_cache
    return {
        "templates": len(geometry),
        "new_domain_builds_after_weight_update": build.call_count,
        "cached_numeric_bytes": sum(
            sum(array.nbytes for array in table[-3:]) for table in geometry.values()
        ),
    }


def main(args):
    bench.BASE = "61c8644bf"
    bench.OUT = bench.ROOT / "codex_coding/results/v0.1.20.60/p6_planner_geometry"
    if args.verify_only:
        report = json.loads((bench.OUT / "paired.json").read_text())
        cases = ET.parse(bench.OUT / "tests.xml").getroot().findall(".//testcase")
        assert all(c.find("failure") is None and c.find("error") is None for c in cases)
        assert report["plans_equal"] and report["differential_comparisons"] == 360
        assert report["geometry"]["new_domain_builds_after_weight_update"] == 0
        summary = {
            "stage": "v0.1.20.60",
            "base_commit": bench.BASE,
            "tests_passed": len(cases),
            "geometry_tests": sum(
                "test_convreplay_factor_geometry" in c.get("classname", "")
                for c in cases
            ),
            "differential_comparisons": report["differential_comparisons"],
            "evolving_plan_comparisons": report["evolving_plan_comparisons"],
            "geometry": report["geometry"],
            "timings": {
                case: {
                    "before_ms": report["before"][case]["median_ms"],
                    "after_ms": report["after"][case]["median_ms"],
                    "reduction_fraction": 1
                    - report["after"][case]["median_ms"]
                    / report["before"][case]["median_ms"],
                }
                for case in report["before"]
            },
            "cache_contract": "At most eight fixed templates; conservative 262144-cell bound per template (at most 4 MiB of retained numeric arrays each). Oversized searches fall back to scalar evaluation without candidate pruning.",
            "fresh_inputs": "Posterior weights, conditional suffix means, forecast horizon, exploration and inventory/action costs are recomputed; immutable topology/effect descriptions are reused only for matching geometry.",
            "limits": report["limits"]
            + [
                "Seven interleaved samples per case, median reported. One old-version cold solve took 436ms; raw samples are retained and no cause is asserted.",
                "The no-change family-result cache was already present. This change also reuses structures after demand weights change.",
                "No archive updates, main-project commit, push, online benchmark or GPU planner migration.",
            ],
        }
        (bench.OUT / "verification.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2))
        return
    old_value, old_online = bench.references()
    before = bench.history(old_online.ConvReplayOnlinePlanner)
    after = bench.history(bench.current_online.ConvReplayOnlinePlanner)
    timings = paired_measurements(before, after, args.repeats)
    report = {
        "base_commit": bench.BASE,
        "timing_order": "alternating before/after per repetition",
        **timings,
        "plans_equal": True,
        "differential_comparisons": bench.differential(old_value),
        "evolving_plan_comparisons": bench.evolving_replay(before, after),
        "geometry": geometry_counts(after),
        "before_profile": bench.profile_one(before),
        "after_profile": bench.profile_one(after),
        "limits": [
            "CPU metadata replay only; no serving or GPU solver in this change.",
            "Compare against the previous DP/cache implementation, not the original unoptimized planner.",
            "Timing includes fresh weighted values and DP after each arrival; cached geometry is shared across compatible families.",
        ],
    }
    assert report["geometry"]["new_domain_builds_after_weight_update"] == 0
    bench.OUT.mkdir(parents=True, exist_ok=True)
    (bench.OUT / f"{args.label}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: val for key, val in report.items() if not key.endswith("profile")},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="optimized")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    main(args)
