"""Runtime assertions for SPC528/exact versus Full65536/leftsnap, 8K/AR32."""

import argparse
import os
import sys

from custom_ar32_config import configure_env, describe_communicator

configured = configure_env(dict(os.environ), extended=True)
for key in os.environ.keys() - configured.keys():
    os.environ.pop(key, None)
os.environ.update(configured)
IS_FULL = os.environ["FACTOR_MEMORY_METHOD"] == "full_factor"
BUCKETS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192]

if IS_FULL:
    from launch_reclaim_strategy_confirmation import bootstrap

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--factor-tree-facts", choices=("on",), required=True)
    parser.add_argument("--factor-coverage-summary", choices=("on",), required=True)
    options, remaining = parser.parse_known_args(sys.argv[1:])
    base, serving_argv = bootstrap(remaining)
    from factor_reclaim_value import FactorReclaimValueAdapter

    FactorReclaimValueAdapter.use_coverage_summary = True
else:
    import launch_toolmind_paged_full as base

    serving_argv = sys.argv[1:]

accounting = base.budget.accounting
original_snapshot = accounting.memory_snapshot


def snapshot(runtime):
    result = original_snapshot(runtime)
    runner, planner = runtime.model_runner, runtime._online_planner
    graph, comm = runner.prefill_cuda_graph_runner, runner.tp_group.ca_comm
    args = runner.server_args
    result["replay_execution"] = dict(
        state_capture=args.convreplay_state_capture,
        buckets=list(graph.capture_num_tokens), graph_max_tokens=graph.max_num_tokens,
        ar=describe_communicator(comm), ar_disabled=comm.disabled,
        async_planner=planner.async_planning, ab_enabled=planner._ab_planner is not None,
        allocator=planner.global_allocator, refresh_interval=planner.refresh_interval,
        refresh_warmup_requests=planner.refresh_warmup_requests,
        enable_planned_factors=planner.enable_factors,
    )
    assert args.convreplay_state_capture == ("leftsnap" if IS_FULL else "exact")
    assert list(graph.capture_num_tokens) == BUCKETS and graph.max_num_tokens == 8192
    assert not comm.disabled and comm.max_pull_size == 32 * 1024 * 1024
    assert args.chunked_prefill_size == args.max_prefill_tokens == 8192
    assert result["state_capacity"] == (16 if IS_FULL else 528)
    assert result["budget_accounting"]["dominant_capacity_state_equivalents"] == 528
    assert planner.async_planning == IS_FULL and (planner._ab_planner is not None) == IS_FULL
    assert not planner.enable_factors
    assert planner.global_allocator == ("dp" if IS_FULL else "greedy")
    assert planner.refresh_interval == 8
    assert planner.refresh_warmup_requests == (8 if IS_FULL else 1)
    if IS_FULL:
        assert result["full_factor"]["capacity_tokens"] == 65536
        assert result["shared_storage"]["factor_page_capacity"] == 4096
        assert result["full_factor"]["tail_reclaim_enabled"]
        assert result["full_factor"]["tail_reclaim_headroom_pages"] == 8
    return result


accounting.memory_snapshot = snapshot

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(serving_argv))
    finally:
        if IS_FULL:
            base.configured.reuse.save()
        base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
