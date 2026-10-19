"""Ensure cadence1 reproduces the previous planner's actual envelopes."""

import json
import benchmark_planner_cpu as bench


def main():
    bench.BASE = "467e6f7cf"
    _, reference = bench.references()
    before = bench.history(reference.ConvReplayOnlinePlanner)
    after = bench.history(bench.current_online.ConvReplayOnlinePlanner)
    count = bench.evolving_replay(before, after)
    output = (
        bench.ROOT
        / "codex_coding/results/v0.1.20.60/p7_refresh_cadence/default_parity.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "reference_commit": bench.BASE,
        "evolving_plan_comparisons": count,
        "placements_and_plan_ids_equal": True,
        "default_interval": 1,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
