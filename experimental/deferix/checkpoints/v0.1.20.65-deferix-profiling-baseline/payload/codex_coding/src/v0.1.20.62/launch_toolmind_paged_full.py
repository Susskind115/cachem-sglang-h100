"""Full coverage policy over the engine's State/Factor page arena and restore graphs."""

import os
import functools
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

PREVIOUS = Path(__file__).resolve().parents[1] / "v0.1.20.61"
sys.path.insert(0, str(PREVIOUS))
IS_FULL = os.environ["FACTOR_MEMORY_METHOD"] == "full_factor"
FACTOR_CAPACITY = int(os.environ.get("FULL_FACTOR_CAPACITY", "65536"))
_pool_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_pool_parser.add_argument("--convreplay-full-factor-shared-budget", type=int, default=0)
_pool_options, _ = _pool_parser.parse_known_args(sys.argv[1:])
if not _pool_options.convreplay_full_factor_shared_budget and FACTOR_CAPACITY not in (32768, 65536):
    raise ValueError("This experiment supports Factor capacity32768 or65536")
STATE_EQUIVALENTS = 16 + FACTOR_CAPACITY // 128
if IS_FULL:
    import launch_full_factor as full
    from full_factor_paged_cache import PagedFullFactorCache

    # Install the storage adapter before the existing policy instrumentation.
    reclaim_mode = os.environ.get("FULL_FACTOR_RECLAIM_MODE", "whole")
    if reclaim_mode == "prefix":
        from full_factor_prefix_reclaim import PrefixRetainingFactorCache
        full.FullFactorCache = PrefixRetainingFactorCache
    elif reclaim_mode == "cost":
        from full_factor_cost_reclaim import CostAwareFactorCache
        full.FullFactorCache = CostAwareFactorCache
    elif reclaim_mode == "tree":
        from tree_factor_cache import TreeFullFactorCache
        full.FullFactorCache = TreeFullFactorCache
    elif reclaim_mode == "whole":
        full.FullFactorCache = PagedFullFactorCache
    else:
        raise ValueError("Unknown Full Factor reclaim mode")
    import launch_chunk_prefill_planner as configured

    original_finish = full.Runtime.finish_state_installs

    def finish(runtime, request_id):
        result = original_finish(runtime, request_id)
        full.STORE.finish(request_id)
        return result

    full.Runtime.finish_state_installs = finish

import launch_quality_full_baseline as budget

KV_RECLAIM_CALLS = dict(device_leaf=0, demote=0, drop_subtree=0)


def count_kv_reclaim(method, label):
    owner = budget.hooks.UnifiedRadixCache
    original = getattr(owner, method)

    @functools.wraps(original)
    def counted(*args, **kwargs):
        KV_RECLAIM_CALLS[label] += 1
        return original(*args, **kwargs)

    setattr(owner, method, counted)


for method, label in (("_evict_device_leaf", "device_leaf"),
                      ("_demote", "demote"),
                      ("_drop_subtree_no_host", "drop_subtree")):
    count_kv_reclaim(method, label)


def memory_snapshot(runtime):
    result = budget.original_snapshot(runtime)
    result["kv_tree_reclaim_calls"] = dict(KV_RECLAIM_CALLS)
    accounting = budget.accounting
    state_bytes = accounting.nbytes(runtime.materialized_state_pool.temporal[:, 0])
    spec = runtime.shared_factor_pool.spec
    raw_token_bytes = spec.layers * spec.conv_dim * spec.conv_dtype.itemsize
    assert state_bytes == 128 * raw_token_bytes
    raw_bytes = g_bytes = beta_bytes = aux_bytes = 0
    if IS_FULL:
        store = full.STORE
        pool = runtime.shared_factor_pool
        shared_budget = getattr(runtime, "_full_factor_shared_budget", 0)
        if shared_budget:
            assert store.capacity == runtime._full_factor_token_capacity == pool.page_capacity * 16
        else:
            assert store.capacity == FACTOR_CAPACITY and pool.page_capacity == FACTOR_CAPACITY // 16
            assert result["state_capacity"] == 16
        arena = runtime.hot_arena
        raw_bytes = store.capacity * raw_token_bytes
        g_bytes = accounting.nbytes(pool.factor_g)
        beta_bytes = accounting.nbytes(pool.factor_beta)
        aux_bytes = sum(accounting.nbytes(t) for t in
                        (store.zero_state, store.zero_conv, store.slots, store.gate_slots))
        raw_storage = pool.conv_inputs.untyped_storage().data_ptr()
        state_storage = runtime.materialized_state_pool.temporal.untyped_storage().data_ptr()
        assert raw_storage == state_storage == arena.backing.untyped_storage().data_ptr()
        assert arena.backing.numel() == (
            shared_budget * state_bytes if shared_budget else 16 * state_bytes + raw_bytes
        )
        assert store.raw is pool.conv_inputs and store.g is pool.factor_g and store.beta is pool.factor_beta
        parts = result["components"]
        # Partition the shared allocation by fixed quota; never count a view twice.
        parts["persistent_state_arena_bytes"] = 16 * state_bytes
        parts["legacy_factor_gates_bytes"] = 0
        parts["full_factor_storage_bytes"] = raw_bytes + g_bytes + beta_bytes + aux_bytes
        if shared_budget:
            # Count the entire backing once; typed maximum capacities overlap.
            parts["persistent_state_arena_bytes"] = 0
            parts["shared_state_factor_arena_bytes"] = arena.backing.numel()
            parts["full_factor_storage_bytes"] = g_bytes + beta_bytes + aux_bytes
        result["other_allocated_bytes"] = result["torch_allocated_bytes"] - sum(parts.values())
        result["shared_storage"] = dict(
            backend="existing_paged_hot_arena", same_raw_and_state_storage=True,
            arena_bytes=arena.backing.numel(), protected_state_slots=arena.protected_state_slots,
            page_tokens=spec.page_tokens, factor_page_capacity=pool.page_capacity,
            raw_view_shape=list(pool.conv_inputs.shape),
            ownership=asdict(pool.memory_report()),
            allocation_policy=f"Fixed16 State and{FACTOR_CAPACITY} Factor-token quotas in one existing arena.")
        if shared_budget:
            result["shared_storage"].update(
                allocation_policy="Shared physical budget; existing State planner and Factor reclaimer",
                total_state_equivalents=shared_budget,
                state_handle_capacity=runtime.materialized_state_pool.capacity,
                state_planning_budget=runtime._online_planner.budget_state_equivalents,
                capacity_snapshot=runtime.shared_storage.snapshot(),
            )
        result["long_restore"] = dict(
            mode="engine_paged", graph_lengths=sorted(store.direct_library.graphs),
            graph_count=len(store.direct_library.graphs), max_tokens=8192)
    else:
        assert accounting.full is None and result["state_capacity"] == STATE_EQUIVALENTS
    shared_budget = getattr(runtime, "_full_factor_shared_budget", 0)
    dominant = (runtime.hot_arena.backing.numel() if shared_budget else
                result["components"]["persistent_state_arena_bytes"] + raw_bytes)
    equivalents = shared_budget or STATE_EQUIVALENTS
    assert dominant == equivalents * state_bytes
    result["budget_accounting"] = dict(
        state_temporal_bytes_per_slot=state_bytes, factor_raw_bytes_per_token=raw_token_bytes,
        state_to_factor_tokens=128, dominant_capacity_state_equivalents=equivalents,
        dominant_capacity_bytes=dominant, full_factor_raw_bytes=None if shared_budget else raw_bytes,
        full_factor_g_bytes=g_bytes, full_factor_beta_bytes=beta_bytes,
        full_factor_aux_bytes=aux_bytes,
        criterion=("Shared State/Factor backing counted once; handle maxima are not reservations; "
                   "gates/windows/graphs separate." if shared_budget else
                   "State temporal + Factor raw quota; shared views counted once; gates/windows/graphs separate."))
    return result


budget.accounting.memory_snapshot = memory_snapshot

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        if IS_FULL:
            configured.reuse.save()
        budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
