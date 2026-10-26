"""Historical paged/LRU entrypoint with explicit 4K/AR16/exact checks."""

import os
import sys

from custom_ar32_config import configure_env, describe_communicator

configured = configure_env(dict(os.environ), extended=False)
for key in os.environ.keys() - configured.keys():
    os.environ.pop(key, None)
os.environ.update(configured)

import launch_toolmind_paged_full as base

original_snapshot = base.budget.accounting.memory_snapshot
BUCKETS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def snapshot(runtime):
    result = original_snapshot(runtime)
    runner = runtime.model_runner
    args = runner.server_args
    graph = runner.prefill_cuda_graph_runner
    comm = runner.tp_group.ca_comm
    planner = runtime._online_planner
    result["replay_execution"] = dict(
        state_capture=args.convreplay_state_capture,
        buckets=list(graph.capture_num_tokens),
        graph_max_tokens=graph.max_num_tokens,
        ar=describe_communicator(comm),
        ar_disabled=comm.disabled,
        async_planner=planner.async_planning,
        ab_enabled=planner._ab_planner is not None,
        enable_planned_factors=planner.enable_factors,
        refresh_interval=planner.refresh_interval,
        refresh_warmup_requests=planner.refresh_warmup_requests,
        allocator=planner.global_allocator,
        local_state_cap=planner._unified_planner.config.max_local_budget_state_equivalents,
    )
    assert args.convreplay_state_capture == "exact"
    assert list(graph.capture_num_tokens) == BUCKETS and graph.max_num_tokens == 4096
    assert not comm.disabled and comm.max_pull_size == 16 * 1024 * 1024
    assert planner.async_planning == base.IS_FULL
    assert (planner._ab_planner is not None) == base.IS_FULL
    assert not planner.enable_factors
    assert planner.refresh_interval == 8
    assert planner.refresh_warmup_requests == (8 if base.IS_FULL else 1)
    assert planner.global_allocator == ("dp" if base.IS_FULL else "greedy")
    assert planner._unified_planner.config.max_local_budget_state_equivalents == 4
    if base.IS_FULL:
        assert type(base.full.STORE).__name__ == "PagedFullFactorCache"
        assert base.full.STORE.eviction_policy == "lru"
    return result


base.budget.accounting.memory_snapshot = snapshot

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        if base.IS_FULL:
            base.configured.reuse.save()
        base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
