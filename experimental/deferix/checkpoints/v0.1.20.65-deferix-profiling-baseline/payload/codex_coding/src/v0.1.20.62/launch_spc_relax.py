"""Process-local SPC local4/local272 comparison over the frozen pressure chain.

Both arms use identical counters. Difference start/stop count and *_total fields;
start resets max fields, and group summaries describe the last actual builds.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import functools
import os
import sys
import time


def parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--spc-local-state-cap", type=int, choices=(4, 272), default=4)
    options, remaining = parser.parse_known_args(argv)
    options.explicit = any(arg.split("=", 1)[0] == "--spc-local-state-cap" for arg in argv)
    return options, remaining


def _timing():
    return dict(count=0, wall_ms_total=0.0, cpu_ms_total=0.0,
                wall_ms_max=0.0, cpu_ms_max=0.0)


def _record_time(stats, wall, cpu):
    cpu_ms = (time.thread_time_ns() - cpu) / 1e6
    wall_ms = (time.perf_counter_ns() - wall) / 1e6
    stats["count"] += 1
    stats["wall_ms_total"] += wall_ms
    stats["cpu_ms_total"] += cpu_ms
    stats["wall_ms_max"] = max(stats["wall_ms_max"], wall_ms)
    stats["cpu_ms_max"] = max(stats["cpu_ms_max"], cpu_ms)


def _validate(runtime, cap):
    planner = runtime._online_planner
    core = planner._unified_planner
    if core is None:
        raise ValueError("SPC relax requires the unified State-only planner")
    args = runtime.model_runner.server_args
    actual = dict(
        policy=planner.policy, global_allocator=planner.global_allocator,
        budget_state_equivalents=planner.budget_state_equivalents,
        asynchronous=planner.async_planning, enable_factors=planner.enable_factors,
        ab_cost_path=planner.ab_cost_path, ab_enabled=planner._ab_planner is not None,
        async_worker_enabled=getattr(runtime, "_async_worker", None) is not None,
        core_enable_factors=core.config.enable_factors,
        global_budget=core.config.global_budget_state_equivalents,
        local_cap=core.config.max_local_budget_state_equivalents,
        state_capture=args.convreplay_state_capture,
        state_capacity=runtime.materialized_state_pool.capacity,
    )
    expected = dict(
        policy="unified", global_allocator="greedy", budget_state_equivalents=272,
        asynchronous=False, enable_factors=False, ab_cost_path=None, ab_enabled=False,
        async_worker_enabled=False, core_enable_factors=False, global_budget=272,
        local_cap=cap, state_capture="exact", state_capacity=272,
    )
    conflicts = {key: (actual[key], value) for key, value in expected.items()
                 if actual[key] != value}
    if conflicts:
        raise ValueError(f"SPC relax runtime mismatch: {conflicts}")
    return dict(
        global_allocator=planner.global_allocator,
        budget_state_equivalents=planner.budget_state_equivalents,
        asynchronous=planner.async_planning, enable_factors=planner.enable_factors,
        ab_cost_path=planner.ab_cost_path, state_capture=args.convreplay_state_capture,
        state_capacity=runtime.materialized_state_pool.capacity,
        refresh_interval=planner.refresh_interval,
        refresh_warmup_requests=planner.refresh_warmup_requests,
        demand_decay=planner.demand_decay, unified=asdict(core.config),
    )


def install(base, options):
    """Install after the original chain, including its MEMORY_LOCAL_CAP wrapper."""
    if base.full or base.base.budget.accounting.full is not None:
        raise ValueError("SPC relax cannot load Full Factor hooks")
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
    from sglang.srt.mem_cache.convreplay_unified_value import UnifiedValuePlanner

    accounting = base.base.budget.accounting
    runtime_cls = base.base.budget.hooks.Runtime
    cap = options.spc_local_state_cap
    flags = dict(spc_local_state_cap=cap, explicit=options.explicit)
    # Reimport/bootstrap must not stack timers or silently change an installed arm.
    installed = getattr(runtime_cls.__init__, "_spc_relax_flags", None)
    if installed is not None:
        if installed != flags:
            raise ValueError("SPC relax arm is already installed in this process")
        return
    original_init = runtime_cls.__init__

    @functools.wraps(original_init)
    def initialize(runtime, *args, **kwargs):
        original_init(runtime, *args, **kwargs)
        _validate(runtime, 4)
        planner = runtime._online_planner
        core = planner._unified_planner
        core.config = replace(core.config, max_local_budget_state_equivalents=cap)
        config = _validate(runtime, cap)
        stats = dict(
            schema_version=1, mode="baseline" if cap == 4 else "relax", flags=dict(flags),
            config=config, cpu_clock="thread_time_ns",
            build_family_options=_timing(), observe=_timing(),
            allocation=dict(count=0, wall_ms_total=0.0, wall_ms_max=0.0,
                            last_allocation_ms=0.0), groups={},
        )
        planner._spc_relax_stats = core._spc_relax_stats = stats

    initialize._spc_relax_flags = flags
    runtime_cls.__init__ = initialize
    original_build = UnifiedValuePlanner.build_family_options

    @functools.wraps(original_build)
    def build(core, input_data, runtime):
        stats = getattr(core, "_spc_relax_stats", None)
        if stats is None:
            return original_build(core, input_data, runtime)
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            result = original_build(core, input_data, runtime)
        finally:
            _record_time(stats["build_family_options"], wall, cpu)
        group = str(input_data.family.family_id)
        previous = stats["groups"].get(group, {})
        # This revision reports State DP details in last_state_search, rather
        # than _last_state_dp*. Do not add a second DP or menu computation.
        search = dict(getattr(core, "last_state_search", {}))
        algorithm = search.get("algorithm") if result else None
        counts = dict(previous.get("algorithm_counts", {}))
        if algorithm is not None:
            counts[algorithm] = counts.get(algorithm, 0) + 1
        maximum = max((len(option.states) for option in result), default=0)
        stats["groups"][group] = dict(
            build_count=previous.get("build_count", 0) + 1, option_count=len(result),
            max_k=maximum, max_k_seen=max(previous.get("max_k_seen", 0), maximum),
            algorithm=algorithm, algorithm_counts=counts,
            last_state_search=search if result else {},
            last_option=(dict(states=list(result[-1].states), k=len(result[-1].states),
                              score_ms=result[-1].score_ms,
                              resource_state_equivalents=result[-1].resource_state_equivalents)
                         if result else None),
        )
        return result

    UnifiedValuePlanner.build_family_options = build
    original_observe = ConvReplayOnlinePlanner.observe

    @functools.wraps(original_observe)
    def observe(planner, *args, **kwargs):
        stats = getattr(planner, "_spc_relax_stats", None)
        if stats is None:
            return original_observe(planner, *args, **kwargs)
        refresh_before = planner.refresh_count
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            result = original_observe(planner, *args, **kwargs)
        finally:
            _record_time(stats["observe"], wall, cpu)
        # Deferred observations retain last_allocation_ms. In this validated
        # synchronous/no-AB path, each successful refresh allocates exactly once.
        if planner.refresh_count > refresh_before:
            allocation = stats["allocation"]
            elapsed = planner.last_allocation_ms
            allocation["count"] += 1
            allocation["wall_ms_total"] += elapsed
            allocation["wall_ms_max"] = max(allocation["wall_ms_max"], elapsed)
            allocation["last_allocation_ms"] = elapsed
        return result

    ConvReplayOnlinePlanner.observe = observe
    original_snapshot = accounting.memory_snapshot

    @functools.wraps(original_snapshot)
    def memory_snapshot(runtime, *args, **kwargs):
        config = _validate(runtime, cap)
        planner = runtime._online_planner
        stats = planner._spc_relax_stats
        if config != stats["config"]:
            raise ValueError("SPC relax planner configuration changed after initialization")
        result = dict(original_snapshot(runtime, *args, **kwargs))
        # The existing control hook snapshots start before enabling lifecycle
        # measurement, and stop while it is still enabled. Keep sums monotonic.
        if not base.base.budget.hooks.ENABLED:
            for name in ("build_family_options", "observe"):
                stats[name]["wall_ms_max"] = stats[name]["cpu_ms_max"] = 0.0
            stats["allocation"]["wall_ms_max"] = 0.0
        payload = deepcopy(stats)
        payload.update(refresh_count=planner.refresh_count, deferred_count=planner.deferred_count)
        result["spc_relax"] = payload
        return result

    accounting.memory_snapshot = memory_snapshot


def bootstrap(argv):
    options, remaining = parse_experiment(argv)
    for key, expected in (("FACTOR_MEMORY_METHOD", "spc_state_only"), ("MEMORY_LOCAL_CAP", "4")):
        if os.environ.get(key) != expected:
            raise ValueError(f"SPC relax requires {key}={expected}")
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *remaining]
        import launch_lazy_candidate_pressure as base
    finally:
        # Spawn needs the original experiment flag as well as the server flags.
        sys.argv = original_argv
    install(base, options)
    return base


if __name__ in ("__main__", "__mp_main__"):
    base = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(base.serving_argv))
        finally:
            base.base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
