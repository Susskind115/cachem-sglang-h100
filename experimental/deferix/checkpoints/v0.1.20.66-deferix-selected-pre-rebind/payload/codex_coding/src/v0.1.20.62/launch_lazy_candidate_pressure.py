"""32768-token pressure contract with an explicit diagnostic maintenance mode."""

import argparse
from dataclasses import asdict
from functools import partial
import math
import os
import sys

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--candidate-maintenance", choices=("eager", "lazy", "spc"), required=True)
parser.add_argument("--candidate-audit-dir")
parser.add_argument("--factor-tree-facts", choices=("on",))
parser.add_argument("--factor-coverage-summary", choices=("on",))
parser.add_argument("--linear-state-prior", choices=("none", "tail"), default="none")
parser.add_argument("--linear-state-prior-strength", type=float, default=2.0)
parser.add_argument("--planner-execution", choices=("async", "sync"), default="async")
parser.add_argument("--factor-reclaim-context", choices=("reference", "reuse", "reuse_facts", "reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"),
                    default="reference")
options, remaining = parser.parse_known_args(sys.argv[1:])
full = options.candidate_maintenance != "spc"
linear = full and os.environ.get("FULL_FACTOR_STATE_PLANNER", "ab") == "linear_hull"
if not math.isfinite(options.linear_state_prior_strength) or options.linear_state_prior_strength < 0:
    parser.error("--linear-state-prior-strength must be finite and nonnegative")
if not linear and (options.linear_state_prior != "none" or options.linear_state_prior_strength != 2.0):
    parser.error("State prior options require the linear_hull planner")
if options.planner_execution == "sync" and not linear:
    parser.error("--planner-execution sync requires Full Factor linear_hull")
if options.planner_execution == "sync":
    contract_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    contract_parser.add_argument("--dp-size", "--data-parallel-size", type=int, default=1)
    contract_parser.add_argument("--pp-size", "--pipeline-parallel-size", type=int, default=1)
    contract_parser.add_argument("--enable-dp-attention", action="store_true")
    contract_parser.add_argument("--disable-overlap-schedule", action="store_true")
    sync_contract, _ = contract_parser.parse_known_args(remaining)
    from linear_planner_execution import validate_sync_contract
    try:
        validate_sync_contract(sync_contract)
    except ValueError as error:
        parser.error(str(error))
state_prior_config = None
if not full and options.factor_reclaim_context != "reference":
    parser.error("--factor-reclaim-context requires Full Factor for reuse modes")
assert (os.environ["FACTOR_MEMORY_METHOD"] == "full_factor") == full

if full:
    from launch_reclaim_strategy_confirmation import bootstrap
    base, serving_argv = bootstrap(remaining)
    if linear:
        from linear_state_prior import LinearStatePriorConfig
        from chunk_prefill_planner import worker
        import sglang.srt.mem_cache.convreplay_async_planner as async_planner

        state_prior_config = LinearStatePriorConfig(
            mode=options.linear_state_prior, strength=options.linear_state_prior_strength)
        # The immutable configuration is carried by the spawned worker target.
        if options.planner_execution == "async":
            async_planner._worker = partial(worker, state_prior_config=state_prior_config)
        else:
            from linear_planner_job import create_solver, solve_job
            from linear_planner_execution import InlineSnapshotExecutor, install_runtime_boundary

            observer = base.configured.base
            factory = partial(
                InlineSnapshotExecutor,
                solver_factory=partial(create_solver, state_prior_config=state_prior_config),
                solve_job=solve_job,
                prepare_snapshot=observer.prepare_snapshot,
                validate_result=observer.validate_result,
            )
            install_runtime_boundary(observer.hooks.Runtime, async_planner, executor_factory=factory)
    from factor_reclaim_value import FactorReclaimValueAdapter
    from tree_factor_cache import TreeFullFactorCache
    from full_factor_paged_cache import PagedFullFactorCache
    TreeFullFactorCache.default_reclaim_context = options.factor_reclaim_context
    assert options.factor_tree_facts == options.factor_coverage_summary == "on"
    FactorReclaimValueAdapter.use_coverage_summary = True
    if options.candidate_maintenance == "eager":
        def eager_prepare(store, requests):
            store._drain()
            store._maintain_candidates()
            return PagedFullFactorCache.prepare(store, requests)
        TreeFullFactorCache.prepare = eager_prepare
    if options.candidate_audit_dir:
        from lazy_candidate_pressure_audit import install
        install(TreeFullFactorCache, options.candidate_audit_dir, base.budget.hooks.rank)
else:
    from custom_ar32_config import configure_env
    configured = configure_env(dict(os.environ), extended=True)
    for key in os.environ.keys() - configured.keys():
        os.environ.pop(key, None)
    os.environ.update(configured)
    import launch_toolmind_paged_full as base
    from launch_reclaim_strategy_confirmation import install_runtime_snapshot
    install_runtime_snapshot(base)
    serving_argv = remaining

from custom_ar32_config import describe_communicator
original_snapshot = base.budget.accounting.memory_snapshot


def snapshot(runtime):
    result = original_snapshot(runtime)
    runner, planner = runtime.model_runner, runtime._online_planner
    graph, comm, args = runner.prefill_cuda_graph_runner, runner.tp_group.ca_comm, runner.server_args
    result["replay_execution"] = dict(
        state_capture=args.convreplay_state_capture, buckets=list(graph.capture_num_tokens),
        graph_max_tokens=graph.max_num_tokens, ar=describe_communicator(comm),
        ar_disabled=comm.disabled, async_planner=planner.async_planning,
        ab_enabled=planner._ab_planner is not None, candidate_maintenance=options.candidate_maintenance,
        factor_reclaim_context=options.factor_reclaim_context if full else None,
        state_planner=os.environ.get("FULL_FACTOR_STATE_PLANNER", "ab") if full else "spc",
        linear_state_prior=asdict(state_prior_config) if state_prior_config is not None else None,
        planner_execution=options.planner_execution if full else "sync",
        snapshot_planning=planner.async_planning,
        audited=bool(options.candidate_audit_dir))
    if linear:
        from linear_planner_execution import execution_report
        result["planner_execution"] = execution_report(runtime, options.planner_execution)
        assert getattr(runtime, "_planner_execution", "async") == options.planner_execution
    shared_budget = getattr(runtime, "_full_factor_shared_budget", 0)
    assert result["state_capacity"] == ((shared_budget or 16) if full else 272)
    assert result["budget_accounting"]["dominant_capacity_state_equivalents"] == 272
    assert args.convreplay_state_capture == ("leftsnap" if full else "exact")
    assert list(graph.capture_num_tokens) == [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192]
    assert graph.max_num_tokens == args.chunked_prefill_size == args.max_prefill_tokens == 8192
    assert not comm.disabled and comm.max_pull_size == 33554432
    assert planner.async_planning == full and (planner._ab_planner is not None) == full
    if full:
        factor = result["full_factor"]
        shared_budget = getattr(runtime, "_full_factor_shared_budget", 0)
        assert shared_budget in (0, 272), "This workload keeps the matched 272-State total budget"
        capacity = runtime._full_factor_token_capacity if shared_budget else 32768
        assert factor["capacity_tokens"] == capacity
        assert result["shared_storage"]["factor_page_capacity"] == capacity // 16
        if shared_budget:
            assert result["shared_storage"]["protected_state_slots"] == 0
        assert factor["tail_reclaim_enabled"] and factor["tail_reclaim_headroom_pages"] == 8
        assert factor["reclaim_selection"] == "sequential"
        assert factor["reclaim_context"] == options.factor_reclaim_context
    return result


base.budget.accounting.memory_snapshot = snapshot

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(serving_argv))
    finally:
        if full:
            base.configured.reuse.save()
        base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
