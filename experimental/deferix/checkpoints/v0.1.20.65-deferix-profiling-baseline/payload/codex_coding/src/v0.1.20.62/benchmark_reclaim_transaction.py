"""Serial CPU reclaim microbenchmark; run only under the main agent's budget.

This is not online TTFT. SPC State-only is not applicable to this local Factor
transaction microbenchmark. Historical prepare-wide reuse is not online-validated.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

from test_reclaim_transaction import (ROOT, build_fixture, cleanup, provenance,
                                      verify_pair)


def counters(cache):
    report = cache.value_adapter.report()
    names = ("reclaim_reuse_group_hits", "reclaim_reuse_group_misses",
             "reclaim_reuse_groups_rebuilt", "snapshot_captures", "refresh_checks",
             "coverage_summary_rows", "loss_calls")
    result = {name: report.get(name, 0) for name in names}
    result["cold_service_queries"] = report["cold_tail"]["stats"].get("service_queries", 0)
    result["reclaim_calls"] = cache.stats["reclaim_calls"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    base = ROOT / "codex_coding/results/v0.1.20.62/reclaim_transaction_stage1_20261016"
    output = args.output_dir or base
    if args.output_dir is None and output.exists():
        output = base.with_name(base.name + "_" + datetime.now(timezone.utc).strftime("%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    config = dict(seed=20261016, groups=6, rows=4, shortage=19)
    result = dict(status="running", config=config, rounds=3, samples=[], verification={},
                  workload_kind="synthetic CPU microbenchmark",
                  geometry=dict(demand_families=12, demand_rows=48, initial_tree_records=18),
                  metric="CPU full reclaim transaction including scope, excluding fixture build",
                  online_ttft=False, spc_state_only="not applicable",
                  historical_deferix="not measured; reference is this source with reuse disabled",
                  timed_wrappers=False, timed_oracle=False,
                  cost_query_observation="total _service calls observed only in untimed verification; native cold queries in timed counters")
    destination = output / "raw.json"
    def save():
        destination.write_text(json.dumps(result, indent=2) + "\n")
    save()
    for scenario, tail in (("whole", False), ("tail", True)):
        observed = {}
        signature = verify_pair(tail=tail, oracle=False, probe_losses=False,
                                metrics=observed, **config)
        result["verification"][scenario] = dict(steps=len(signature), semantic_parity=True,
                                                metrics=observed, action_signatures=[
                                                    {k: step[k] for k in ("required", "selected", "action", "expected", "actual")}
                                                    for step in signature])
        save()
    # Interleave pairs, reverse order in round 1; all timing is serial.
    for round_index in range(3):
        modes = ("reference", "reuse") if round_index % 2 == 0 else ("reuse", "reference")
        for scenario, tail in (("whole", False), ("tail", True)):
            for mode in modes:
                fixture = build_fixture(mode, tail=tail, **{k: v for k, v in config.items() if k != "shortage"})
                cache = fixture.cache
                try:
                    target = cache.pool.available_pages + config["shortage"]
                    before = counters(cache)
                    started = time.perf_counter_ns()
                    cache._reclaim_for_pages(target)
                    elapsed = time.perf_counter_ns() - started
                    after = counters(cache)
                    assert after["snapshot_captures"] - before["snapshot_captures"] == result["verification"][scenario]["steps"]
                    result["samples"].append(dict(round=round_index, scenario=scenario,
                        mode=mode, elapsed_ns=elapsed,
                        counters={k: after[k] - before[k] for k in before}))
                    save()
                finally:
                    cleanup(fixture)
    result["summary"] = {}
    for scenario in ("whole", "tail"):
        row = {}
        for mode in ("reference", "reuse"):
            values = [sample["elapsed_ns"] / 1e6 for sample in result["samples"]
                      if sample["scenario"] == scenario and sample["mode"] == mode]
            row[mode] = dict(samples_ms=values, mean_ms=statistics.mean(values),
                             median_ms=statistics.median(values))
        row["mean_reduction_pct"] = 100 * (1 - row["reuse"]["mean_ms"] / row["reference"]["mean_ms"])
        result["summary"][scenario] = row
    result["provenance"] = provenance()
    result["status"] = "passed"
    save()
    print(json.dumps(result["summary"], indent=2))
    print(destination)


if __name__ == "__main__":
    main()
