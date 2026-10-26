"""Fixed-observation cadence sweep; ideal immediate captures are diagnostic only."""

import json
import statistics
import time

import benchmark_planner_cpu as bench
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_unified_value import (
    UnifiedRuntimeFamily,
    FactorRuntime,
    route_runtime,
    runtime_units,
)
from sglang.srt.mem_cache.base_prefix_cache import PrefixMatchEvidence

OUT = bench.ROOT / "codex_coding/results/v0.1.20.60/p7_refresh_cadence"


def main():
    workload = json.loads((bench.TRACE / "workload.json").read_text())
    old = json.loads((bench.TRACE / "deferix/result.json").read_text())
    w = old["log_window"]
    log = (
        (bench.TRACE / "deferix/server/server.log")
        .read_bytes()[w["start"] : w["end"]]
        .decode(errors="replace")
    )
    events = bench.re_observations(log)
    reports = []
    profiles = []
    for interval in (1, 4, 8, 16):
        planner = ConvReplayOnlinePlanner(
            policy="unified",
            budget_state_equivalents=18,
            min_join_tokens=256,
            max_factor_tokens=256,
            refresh_interval=interval,
            refresh_warmup_requests=8,
        )
        inventory = {}
        plans = {}
        cpu = []
        active = []
        peak = 0
        installs = 0
        for position, (rid, reason, matched, expected_group) in enumerate(events):
            job = workload["jobs"][int(rid.rsplit("_", 1)[-1])]
            stock = inventory.get(expected_group, UnifiedRuntimeFamily(expected_group))
            route = route_runtime(
                stock,
                position=position,
                token_count=len(job["tokens"]),
                prefix_legal_limit=int(matched),
                baseline_cached_tokens=0,
            )
            depth = route["endpoint"] or 0
            active.append(len(job["tokens"]) - depth)
            started = time.perf_counter()
            result = planner.observe(
                job["tokens"],
                evidence=PrefixMatchEvidence(int(matched), reason),
                native_depth=0,
                runtimes=inventory,
            )
            cpu.append((time.perf_counter() - started) * 1000)
            group = planner.last_event["family_id"]
            assert group == expected_group
            if result is not None:
                plans = {p.group_id: p for p in result.plans}
                # This replay retires immediately; serving retains readers and
                # may wait for replacement publication before freeing objects.
                for g, item in inventory.items():
                    selected = plans.get(g)
                    wanted = (
                        set(selected.selected_lattice_states) if selected else set()
                    )
                    item.states = {s: r for s, r in item.states.items() if s in wanted}
                    wanted_factors = (
                        {(f.source, f.stop) for f in selected.factors}
                        if selected
                        else set()
                    )
                    item.factors = {
                        key: f
                        for key, f in item.factors.items()
                        if key in wanted_factors
                    }
            selected = plans.get(group)
            item = inventory.setdefault(group, UnifiedRuntimeFamily(group))
            if selected:
                for source in selected.selected_lattice_states:
                    if (
                        source not in item.states
                        and depth <= source <= len(job["tokens"])
                        and planner.capture_prefix_matches(group, job["tokens"], source)
                    ):
                        item.states[source] = position + 1
                        installs += 1
                for factor in selected.factors:
                    if (
                        factor.source in item.states
                        and depth <= factor.source
                        and factor.stop <= len(job["tokens"])
                        and planner.capture_prefix_matches(
                            group, job["tokens"], factor.stop
                        )
                    ):
                        item.factors[(factor.source, factor.stop)] = FactorRuntime(
                            factor.source,
                            factor.stop,
                            (factor.stop - factor.source + 15) // 16,
                            {factor.stop},
                            position + 1,
                            continuous=True,
                        )
            peak = max(peak, sum(runtime_units(item) for item in inventory.values()))
        assert peak <= 18
        profiles.append(
            {
                g: family.demand_profile.snapshot()
                for g, family in planner.families.items()
            }
        )
        assert profiles[-1] == profiles[0]
        report = {
            "interval": interval,
            "warmup": 8,
            "requests": len(events),
            "refreshes": planner.refresh_count,
            "deferred": planner.deferred_count,
            "cpu_mean_ms": statistics.mean(cpu),
            "cpu_refresh_amortized_total_ms": sum(cpu),
            "cpu_max_ms": max(cpu),
            "ideal_replay_active_tokens_mean": statistics.mean(active),
            "state_installs": installs,
            "peak_units": peak,
            "profiles_equal": True,
        }
        reports.append(report)
        print(json.dumps(report), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metadata_sweep.json").write_text(
        json.dumps(
            {
                "runs": reports,
                "limits": [
                    "Fixed recorded overlap evidence plus ideal immediate capture/retirement; not serving latency or a live cache simulation.",
                    "Actual serving may differ through capture alignment, READY timing, retained old objects, batching and resource fragmentation.",
                    "All 1040 observations are recorded with identical decayed demand profiles for every cadence.",
                ],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
