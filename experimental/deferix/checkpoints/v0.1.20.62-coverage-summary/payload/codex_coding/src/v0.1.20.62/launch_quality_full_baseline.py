"""Byte accounting for fixed token-equivalent budgets; no policy changes."""

import sys
import time

import launch_memory_comparison as accounting

hooks = accounting.hooks
original_snapshot = accounting.memory_snapshot


def memory_snapshot(runtime):
    result = original_snapshot(runtime)
    state_bytes = accounting.nbytes(runtime.materialized_state_pool.temporal[:, 0])
    spec = runtime.shared_factor_pool.spec
    raw_token_bytes = spec.layers * spec.conv_dim * spec.conv_dtype.itemsize
    assert state_bytes == 128 * raw_token_bytes, (state_bytes, raw_token_bytes)
    raw_bytes = g_bytes = beta_bytes = aux_bytes = 0
    if accounting.full is not None:
        store = accounting.full.STORE
        raw_bytes = accounting.nbytes(store.raw)
        g_bytes = accounting.nbytes(store.g)
        beta_bytes = accounting.nbytes(store.beta)
        aux_bytes = sum(accounting.nbytes(t) for t in (store.zero_state, store.zero_conv, store.slots))
    result["budget_accounting"] = dict(
        state_temporal_bytes_per_slot=state_bytes,
        factor_raw_bytes_per_token=raw_token_bytes,
        state_to_factor_tokens=128,
        dominant_capacity_bytes=result["components"]["persistent_state_arena_bytes"]+raw_bytes,
        full_factor_raw_bytes=raw_bytes,
        full_factor_g_bytes=g_bytes,
        full_factor_beta_bytes=beta_bytes,
        full_factor_aux_bytes=aux_bytes,
        criterion="State temporal + Factor raw capacity; gates/windows/graphs are separate, not byte-matched.",
    )
    assert result["budget_accounting"]["dominant_capacity_bytes"] == 272 * state_bytes
    return result


accounting.memory_snapshot = memory_snapshot

if accounting.full is not None:
    cache_class = accounting.full.FullFactorCache
    original_prepare = cache_class.prepare
    original_clear = cache_class.clear

    def prepare(store, requests):
        if hooks.ENABLED and not getattr(store, "_quality_pressure_seen", False):
            needed = 0
            for req in requests:
                if (req.sampling_params.custom_params or {}).get("convreplay_disable_online_observation"):
                    continue
                if len(req.prefix_indices) and req.rid not in store.leases:
                    continue
                needed += req.extend_range.length
                if needed > len(store.free):
                    hooks.emit(dict(kind="first_factor_pressure", time_ns=time.perf_counter_ns(),
                                    completed_before=hooks.COMPLETED, rid=req.rid,
                                    used_tokens=store.capacity-len(store.free), free_tokens=len(store.free),
                                    capacity_tokens=store.capacity, batch_capture_tokens=needed))
                    store._quality_pressure_seen = True
                    break
        return original_prepare(store, requests)

    def clear(store):
        result = original_clear(store)
        store._quality_pressure_seen = False
        return result

    cache_class.prepare = prepare
    cache_class.clear = clear


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    import os

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
