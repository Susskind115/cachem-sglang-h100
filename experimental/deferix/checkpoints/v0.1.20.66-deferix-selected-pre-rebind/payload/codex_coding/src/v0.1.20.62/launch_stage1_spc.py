"""Stage-1 SPC execution alignment; preserve the periodic State-only policy."""

import argparse
import functools
import os
import sys
from types import SimpleNamespace

import launch_reclaim_strategy_confirmation as execution


BUCKETS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192]
EXPECTED_POLICY = dict(refresh_interval=8, refresh_warmup_requests=1,
                       global_allocator="greedy", asynchronous=False,
                       local_state_cap=4, enable_factors=False)
ENGINE_VALUES = {
    "--convreplay-online-refresh-interval": "8",
    "--convreplay-online-refresh-warmup-requests": "1",
    "--convreplay-online-global-allocator": "greedy",
    "--convreplay-materialized-state-capacity": "272",
    "--convreplay-online-cache-budget": "272",
    "--max-total-tokens": "524288",
    "--chunked-prefill-size": "8192",
    "--max-prefill-tokens": "8192",
}


def parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--prefill-graph-cap", type=int, choices=(8192,), default=8192)
    parser.add_argument("--custom-ar-pull-mib", type=int, choices=(32,), default=32)
    parser.add_argument("--cuda-graph-bs-prefill", nargs="+", type=int)
    options, remaining = parser.parse_known_args(argv)
    if options.cuda_graph_bs_prefill is not None and not set(
            options.cuda_graph_bs_prefill).issubset(BUCKETS):
        raise ValueError("Stage-1 SPC requires the accepted prefill bucket set")
    forbidden = {"--convreplay-online-async-planner", "--convreplay-online-ab-cost-path",
                 "--reclaim-policy"}
    if any(arg.split("=", 1)[0] in forbidden for arg in remaining):
        raise ValueError("Stage-1 SPC cannot enable async A/B or Factor reclaim policies")
    for flag, expected in ENGINE_VALUES.items():
        # Validate both argparse spellings and reject ambiguous repeated settings.
        values = []
        for index, arg in enumerate(remaining):
            if arg == flag:
                values.append(remaining[index + 1] if index + 1 < len(remaining) else None)
            elif arg.startswith(flag + "="):
                values.append(arg.split("=", 1)[1])
        if values != [expected]:
            raise ValueError(f"Stage-1 SPC requires exactly one {flag} {expected}: {values}")
    for flag in ("--convreplay-online-state-only", "--enable-convreplay-online-planner",
                 "--enable-prefill-gdn-graph"):
        if remaining.count(flag) != 1:
            raise ValueError(f"Stage-1 SPC requires {flag}")
    # Discard the old 4K list and reuse the serving helper's full 6K/8K defaults.
    _, remaining = execution.parse_experiment([
        "--prefill-graph-cap", str(options.prefill_graph_cap), *remaining])
    return remaining


def spc_policy(runtime):
    planner = runtime._online_planner
    core = planner._unified_planner
    result = dict(
        refresh_interval=planner.refresh_interval,
        refresh_warmup_requests=planner.refresh_warmup_requests,
        global_allocator=planner.global_allocator,
        asynchronous=planner.async_planning,
        local_state_cap=core.config.max_local_budget_state_equivalents,
        enable_factors=planner.enable_factors,
        ab_cost_path=planner.ab_cost_path,
        ab_planner_enabled=planner._ab_planner is not None,
        async_worker_enabled=getattr(runtime, "_async_worker", None) is not None,
        cache_budget_state_equivalents=planner.budget_state_equivalents,
        refresh_count=planner.refresh_count,
        deferred_count=planner.deferred_count,
        last_refresh_counts=dict(planner._last_refresh_counts),
        group_request_counts={key: family.request_count for key, family in planner.families.items()},
    )
    expected = dict(EXPECTED_POLICY, ab_cost_path=None, ab_planner_enabled=False,
                    async_worker_enabled=False, cache_budget_state_equivalents=272)
    conflicts = {key: (result[key], value) for key, value in expected.items()
                 if result[key] != value}
    if conflicts:
        raise ValueError(f"Stage-1 SPC runtime policy mismatch: {conflicts}")
    if runtime.materialized_state_pool.capacity != 272:
        raise ValueError("Stage-1 SPC runtime State capacity must be 272")
    args = runtime.model_runner.server_args
    if (args.chunked_prefill_size != 8192 or args.max_prefill_tokens != 8192
            or runtime.model_runner.token_to_kv_pool.size != 524288):
        raise ValueError("Stage-1 SPC runtime chunk/prefill/KV capacity mismatch")
    return result


def install_hooks(accounting):
    execution.install_runtime_snapshot(SimpleNamespace(
        budget=SimpleNamespace(accounting=accounting)))
    original_snapshot = accounting.memory_snapshot
    if not getattr(original_snapshot, "_stage1_spc_snapshot", False):
        @functools.wraps(original_snapshot)
        def memory_snapshot(runtime, *args, **kwargs):
            policy = spc_policy(runtime)
            result = dict(original_snapshot(runtime, *args, **kwargs))
            result["spc_policy"] = policy
            return result

        memory_snapshot._stage1_spc_snapshot = True
        # The old control hook resolves this module attribute at start/stop.
        accounting.memory_snapshot = memory_snapshot

    original_init = accounting.Runtime.__init__
    if not getattr(original_init, "_stage1_spc_init", False):
        @functools.wraps(original_init)
        def initialize(runtime, *args, **kwargs):
            original_init(runtime, *args, **kwargs)
            spc_policy(runtime)

        initialize._stage1_spc_init = True
        accounting.Runtime.__init__ = initialize


def bootstrap(argv):
    remaining = parse_experiment(argv)
    for key, expected in (("FACTOR_MEMORY_METHOD", "spc_state_only"),
                          ("MEMORY_LOCAL_CAP", "4"),
                          ("FULL_FACTOR_SKIP_LEGACY_INSTALL", "1")):
        if os.environ.get(key) != expected:
            raise ValueError(f"Stage-1 SPC requires {key}={expected}")
    execution._configure_custom_ar(32)
    # Import only the original SPC chain, after AR import-time settings are fixed.
    import launch_quality_full_baseline as base
    if base.accounting.full is not None:
        raise ValueError("Stage-1 SPC unexpectedly loaded Full Factor hooks")
    install_hooks(base.accounting)
    return base, remaining


if __name__ in ("__main__", "__mp_main__"):
    base, serving_argv = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(serving_argv))
        finally:
            base.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
