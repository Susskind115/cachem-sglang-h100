"""Host-only pool accounting at control boundaries for matched-memory serving."""

from dataclasses import asdict, replace
import functools
import json
import os
from pathlib import Path
import sys

import torch

PREVIOUS = Path(__file__).resolve().parents[1] / "v0.1.20.61"
sys.path.insert(0, str(PREVIOUS))
IS_FULL = os.environ.get("FACTOR_MEMORY_METHOD") == "full_factor"
if IS_FULL:
    import launch_full_factor as full
    hooks = full.hooks
else:
    import launch_state_breakdown
    import launch_online_lifecycle as hooks
    full = None

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager as Runtime
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition

PEAK_STATE_SLOTS = 0
original_init = Runtime.__init__


@functools.wraps(original_init)
def initialize(runtime, *args, **kwargs):
    original_init(runtime, *args, **kwargs)
    local_cap = os.environ.get("MEMORY_LOCAL_CAP")
    if local_cap:
        core = runtime._online_planner._unified_planner
        core.config = replace(core.config, max_local_budget_state_equivalents=int(local_cap))


Runtime.__init__ = initialize
original_record = StatePlanTransition._record


@functools.wraps(original_record)
def record(transition, *args, **kwargs):
    global PEAK_STATE_SLOTS
    result = original_record(transition, *args, **kwargs)
    PEAK_STATE_SLOTS = max(PEAK_STATE_SLOTS, transition.pool.capacity - transition.pool.available_size())
    return result


StatePlanTransition._record = record


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def model_storage_bytes(model):
    storages = {}
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device.type == "cuda":
            storage = tensor.untyped_storage()
            storages[(tensor.device.index, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def memory_snapshot(runtime):
    device = runtime.hot_arena.backing.device
    pool = runtime.materialized_state_pool
    core = runtime._online_planner._unified_planner
    state_bytes = nbytes(pool.temporal[:, 0]) + sum(nbytes(t[:, 0]) for t in pool.conv)
    cache = runtime.model_runner.req_to_token_pool.mamba_pool.mamba_cache
    kv = runtime.model_runner.token_to_kv_pool
    kv_size = kv.get_kv_size_bytes()
    kv_size = sum(kv_size) if isinstance(kv_size, (tuple, list)) else kv_size
    full_bytes = direct_bytes = 0
    full_stats = None
    if full is not None:
        store = full.STORE
        full_stats = store.report()
        full_bytes = sum(nbytes(t) for t in (store.raw, store.g, store.beta, store.zero_state, store.zero_conv, store.slots))
        direct_bytes = store.stats["direct_graph_torch_bytes"]
    allocated = torch.cuda.memory_allocated(device)
    free, total = torch.cuda.mem_get_info(device)
    planned = {group: list(plan.selected_lattice_states) for group, plan in runtime._runtime_plan_catalog.plans.items()}
    parts = dict(model_storage_bytes=model_storage_bytes(runtime.model_runner.model),
        attention_kv_bytes=int(kv_size), native_mamba_bytes=int(cache.mem_usage_bytes()),
        persistent_state_arena_bytes=nbytes(runtime.hot_arena.backing),
        persistent_conv_windows_bytes=nbytes(runtime.conv_window_pool.windows),
        legacy_factor_gates_bytes=runtime.shared_factor_pool.capacity_bytes,
        install_staging_bytes=sum(s.staging_bytes + s.metadata_bytes for s in runtime.install_graph_states),
        full_factor_storage_bytes=full_bytes, direct_restore_graph_increment_bytes=direct_bytes)
    return dict(rank=hooks.rank(), method=os.environ["FACTOR_MEMORY_METHOD"],
        torch_allocated_bytes=allocated, torch_reserved_bytes=torch.cuda.memory_reserved(device),
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        device_total_bytes=total, device_used_bytes=total-free, components=parts,
        other_allocated_bytes=allocated-sum(parts.values()),
        state_bytes_per_slot=state_bytes, state_capacity=pool.capacity,
        occupied_state_slots=pool.capacity-pool.available_size(), peak_state_slots=PEAK_STATE_SLOTS,
        live_state_payload_bytes=(pool.capacity-pool.available_size())*state_bytes,
        peak_state_payload_bytes=PEAK_STATE_SLOTS*state_bytes,
        arena=asdict(runtime.hot_arena.report()), kv_token_capacity=kv.size,
        local_state_cap=core.config.max_local_budget_state_equivalents,
        planned_states_per_family=planned, runtime_families=len(runtime._online_planner.families),
        full_factor=full_stats,
        allocator=runtime._online_planner.global_allocator,
        asynchronous=runtime._online_planner.async_planning,
        disable_overlap=runtime.model_runner.server_args.disable_overlap_schedule)


original_prepare = Req.init_next_round_input


@functools.wraps(original_prepare)
def prepare(req, *args, **kwargs):
    global PEAK_STATE_SLOTS
    command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
    if command in ("start", "stop"):
        torch.cuda.synchronize()
        if command == "start":
            PEAK_STATE_SLOTS = 0
            torch.cuda.reset_peak_memory_stats()
        payload = memory_snapshot(hooks.RUNTIME)
        target = Path(os.environ["LIFECYCLE_OUTPUT"]) / f"memory_rank{hooks.rank()}_{command}.json"
        target.write_text(json.dumps(payload, indent=2) + "\n")
    return original_prepare(req, *args, **kwargs)


Req.init_next_round_input = prepare


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
