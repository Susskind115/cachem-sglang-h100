"""Preserve serving policies while accounting for the 528-State-equivalent trial."""

import os
import sys

IS_FULL = os.environ["FACTOR_MEMORY_METHOD"] == "full_factor"
if IS_FULL:
    import launch_chunk_prefill_planner as configured
    base = configured.base
else:
    base = None

import launch_quality_full_baseline as budget


def memory_snapshot(runtime):
    # Bypass only the old experiment's hard-coded 272-unit accounting assertion.
    result = budget.original_snapshot(runtime)
    accounting = budget.accounting
    state_bytes = accounting.nbytes(runtime.materialized_state_pool.temporal[:, 0])
    spec = runtime.shared_factor_pool.spec
    raw_token_bytes = spec.layers * spec.conv_dim * spec.conv_dtype.itemsize
    assert state_bytes == 128 * raw_token_bytes
    raw_bytes = g_bytes = beta_bytes = aux_bytes = 0
    if IS_FULL:
        store = accounting.full.STORE
        assert store.capacity == 65536
        assert result["state_capacity"] == 16
        raw_bytes = accounting.nbytes(store.raw)
        g_bytes = accounting.nbytes(store.g)
        beta_bytes = accounting.nbytes(store.beta)
        aux_bytes = sum(accounting.nbytes(t) for t in
                        (store.zero_state, store.zero_conv, store.slots))
        library = store.direct_library
        result["long_restore"] = dict(
            mode=os.environ["LONG_RESTORE_MODE"], graph_lengths=sorted(library.graphs),
            graph_count=len(library.graphs), max_tokens=library.slots.numel())
    else:
        assert accounting.full is None and result["state_capacity"] == 528
    dominant = result["components"]["persistent_state_arena_bytes"] + raw_bytes
    assert dominant == 528 * state_bytes
    result["budget_accounting"] = dict(
        state_temporal_bytes_per_slot=state_bytes,
        factor_raw_bytes_per_token=raw_token_bytes,
        state_to_factor_tokens=128, dominant_capacity_state_equivalents=528,
        dominant_capacity_bytes=dominant, full_factor_raw_bytes=raw_bytes,
        full_factor_g_bytes=g_bytes, full_factor_beta_bytes=beta_bytes,
        full_factor_aux_bytes=aux_bytes,
        criterion="State temporal + Factor raw capacity; gates/windows/graphs separate, not byte-matched.",
    )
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
