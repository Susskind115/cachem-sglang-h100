"""Flat memory accounting for the selected shared-arena Deferix runtime."""

from dataclasses import asdict, is_dataclass

import torch


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def model_storage_bytes(model):
    storages = {}
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device.type == "cuda":
            storage = tensor.untyped_storage()
            storages[(tensor.device.index, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def _snapshot(value):
    if is_dataclass(value):
        value = asdict(value)
    elif hasattr(value, "_asdict"):
        value = value._asdict()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot(item) for item in value]
    return value


def _describe_communicator(comm):
    # Keep the core AR32 schema without depending on an experiment launcher.
    config = getattr(comm, "config", None)
    return {
        "class": type(comm).__name__,
        "max_pull_size": getattr(comm, "max_pull_size", None),
        "max_push_size": getattr(comm, "max_push_size", None),
        "config": {name: _snapshot(getattr(config, name, None))
                   for name in ("graph", "eager")},
    }


def memory_snapshot(runtime) -> dict:
    """Read existing allocations and counters; do not initialize diagnostics."""
    from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode

    from .linear_state_prior import LinearStatePriorConfig

    store, config = runtime._full_factor_store, runtime._deferix_config
    observer = runtime._deferix_observer
    runner, planner = runtime.model_runner, runtime._online_planner
    pool, factors = runtime.materialized_state_pool, runtime.shared_factor_pool
    arena, spec = runtime.hot_arena, factors.spec
    device, args = arena.backing.device, runner.server_args
    budget = runtime._full_factor_shared_budget
    temporal_bytes = nbytes(pool.temporal[:, 0])
    slot_bytes = temporal_bytes + sum(nbytes(t[:, 0]) for t in pool.conv)
    raw_token_bytes = spec.layers * spec.conv_dim * spec.conv_dtype.itemsize
    arena_bytes = nbytes(arena.backing)
    storage = arena.backing.untyped_storage().data_ptr()
    assert config is not None and budget > 0
    assert temporal_bytes <= arena.state_frames * arena.frame_bytes
    assert arena_bytes == budget * arena.state_frames * arena.frame_bytes
    assert factors.conv_inputs.untyped_storage().data_ptr() == storage
    assert pool.temporal.untyped_storage().data_ptr() == storage
    assert store.raw is factors.conv_inputs
    assert store.g is factors.factor_g and store.beta is factors.factor_beta
    assert store.capacity == runtime._full_factor_token_capacity == factors.page_capacity * spec.page_tokens
    g_bytes, beta_bytes = nbytes(store.g), nbytes(store.beta)
    aux_bytes = sum(nbytes(t) for t in
                    (store.zero_state, store.zero_conv, store.slots, store.gate_slots))
    kv = runner.token_to_kv_pool
    kv_bytes = kv.get_kv_size_bytes()
    kv_bytes = sum(kv_bytes) if isinstance(kv_bytes, (tuple, list)) else kv_bytes
    # Typed State and Factor capacities overlap; account for their backing once.
    parts = dict(
        model_storage_bytes=model_storage_bytes(runner.model),
        attention_kv_bytes=int(kv_bytes),
        native_mamba_bytes=int(runner.req_to_token_pool.mamba_pool.mamba_cache.mem_usage_bytes()),
        persistent_state_arena_bytes=0,
        shared_state_factor_arena_bytes=arena_bytes,
        persistent_conv_windows_bytes=nbytes(runtime.conv_window_pool.windows),
        legacy_factor_gates_bytes=0,
        install_staging_bytes=sum(s.staging_bytes + s.metadata_bytes for s in runtime.install_graph_states),
        full_factor_storage_bytes=g_bytes + beta_bytes + aux_bytes,
        direct_restore_graph_increment_bytes=store.stats["direct_graph_torch_bytes"],
    )
    allocated = torch.cuda.memory_allocated(device)
    free, total = torch.cuda.mem_get_info(device)
    occupied = pool.capacity - pool.available_size()
    peak = observer.peak_state_slots
    result = dict(
        rank=runner.ps.tp_rank, method="full_factor",
        torch_allocated_bytes=allocated,
        torch_reserved_bytes=torch.cuda.memory_reserved(device),
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        device_total_bytes=total, device_used_bytes=total - free,
        components=parts, other_allocated_bytes=allocated - sum(parts.values()),
        state_bytes_per_slot=slot_bytes, state_capacity=pool.capacity,
        occupied_state_slots=occupied, peak_state_slots=peak,
        live_state_payload_bytes=occupied * slot_bytes,
        peak_state_payload_bytes=peak * slot_bytes,
        arena=asdict(arena.report()), kv_token_capacity=kv.size,
        local_state_cap=planner._unified_planner.config.max_local_budget_state_equivalents if planner is not None else None,
        planned_states_per_family={group: list(plan.selected_lattice_states)
                                   for group, plan in runtime._runtime_plan_catalog.plans.items()},
        runtime_families=len(planner.families) if planner is not None else 0, full_factor=store.report(),
        allocator=planner.global_allocator if planner is not None else "tree_events",
        asynchronous=planner.async_planning if planner is not None else False,
        disable_overlap=args.disable_overlap_schedule,
        kv_tree_reclaim_calls=dict(observer.kv_reclaim_calls),
    )
    result["shared_storage"] = dict(
        backend="existing_paged_hot_arena", same_raw_and_state_storage=True,
        arena_bytes=arena_bytes, protected_state_slots=arena.protected_state_slots,
        page_tokens=spec.page_tokens, factor_page_capacity=factors.page_capacity,
        raw_view_shape=list(factors.conv_inputs.shape), ownership=asdict(factors.memory_report()),
        allocation_policy="Shared physical budget; existing State planner and Factor reclaimer",
        total_state_equivalents=budget, state_handle_capacity=pool.capacity,
        state_planning_budget=planner.budget_state_equivalents if planner is not None else budget,
        capacity_snapshot=runtime.shared_storage.snapshot(),
    )
    result["quiescence"] = dict(state_readers=sum(pool._reader_refs),
        factor_readers=sum(factors._reader_refs.values()), leases=len(store.leases),
        pending=len(store.pending), continuations=len(store.continuations))
    result["budget_accounting"] = dict(
        state_temporal_bytes_per_slot=temporal_bytes, factor_raw_bytes_per_token=raw_token_bytes,
        state_to_factor_tokens=temporal_bytes // raw_token_bytes,
        dominant_capacity_state_equivalents=budget, dominant_capacity_bytes=arena_bytes,
        full_factor_raw_bytes=None, full_factor_g_bytes=g_bytes,
        full_factor_beta_bytes=beta_bytes, full_factor_aux_bytes=aux_bytes,
        criterion="Shared State/Factor backing counted once; handle maxima are not reservations; gates/windows/graphs separate.",
    )
    lengths = sorted(store.direct_library.graphs)
    result["long_restore"] = dict(mode="engine_paged_kda_eager" if getattr(runtime, "is_kda", False)
                                 else "engine_paged", graph_lengths=lengths,
                                  graph_count=len(lengths), max_tokens=max(lengths, default=0))
    graph, comm = runner.prefill_cuda_graph_runner, runner.tp_group.ca_comm
    ar = _describe_communicator(comm)
    result["custom_all_reduce_v2"] = dict(
        ar, disabled=bool(comm.disabled), graph_inputs_registered=getattr(comm, "_graph_counter", None))
    backend = getattr(graph, "backend", None)
    result["prefill_graph"] = dict(
        buckets=list(graph.capture_num_tokens),
        shapes=[dict(size=key.size, variant_label=key.variant_label)
                for key in (getattr(backend, "_graphs", None) or {})],
        stats=dict(getattr(graph, "gdn_graph_stats", None) or {}),
    )
    executor = getattr(runtime, "_async_worker", None)
    mode = (getattr(runtime, "_planner_execution", "async" if planner.async_planning else "sync")
            if planner is not None else "tree_events")
    result["planner_execution"] = dict(
        mode=mode, snapshot_protocol="versioned_snapshot",
        local_executor=getattr(executor, "execution_mode", "async") if executor is not None else None,
        background_worker=executor is not None and mode == "async",
        counters=dict(getattr(runtime, "_planner_execution_stats", {})),
    )
    prior = LinearStatePriorConfig(mode=config.state_prior_mode, strength=config.state_prior_strength)
    replay = dict(
        state_capture=args.convreplay_state_capture, buckets=list(graph.capture_num_tokens),
        graph_max_tokens=graph.max_num_tokens, ar=ar, ar_disabled=comm.disabled,
        async_planner=planner.async_planning if planner is not None else False,
        ab_enabled=planner is not None and planner._ab_planner is not None,
        factor_reclaim_context=result["full_factor"]["reclaim_context"],
        linear_state_prior=asdict(prior), planner_execution=mode,
        snapshot_planning=planner.async_planning if planner is not None else False,
    )
    # Launcher-only options are absent unless the migrated runtime exposes them.
    for name in ("candidate_maintenance", "state_planner", "audited"):
        for owner in (runtime, store, config):
            if hasattr(owner, name):
                replay[name] = getattr(owner, name)
                break
    result["replay_execution"] = replay
    adapter = store.value_adapter
    result["boundary_identity_reuse"] = dict(
        plan=runtime.use_plan_identity_reuse, restore=store.use_restore_identity_reuse,
        tree=store.use_boundary_identity_reuse,
    )
    result["boundary_identity_contract"] = dict(
        identity_mode=prefix_identity_mode(),
        **{name: getattr(store, name, False) for name in
           ("use_radix_fact_view", "use_fact_event_ledger", "use_topology_delta")},
        use_record_input_proof=getattr(adapter, "use_record_input_proof", False),
    )
    plan_cache = getattr(runtime, "_plan_identity_cache", {})
    restore_cache = getattr(store, "_restore_identity_cache", {})
    result["boundary_identity_cache"] = dict(
        plan_groups=len(plan_cache), plan_endpoints=sum(len(v[1]) for v in plan_cache.values()),
        restore_prefixes=len(restore_cache), restore_endpoints=sum(len(v[1]) for v in restore_cache.values()),
    )
    for name in ("cross_transaction_group_rows", "lightweight_split_publish",
                 "lightweight_withdraw_delta", "withdraw_fact_count_fix", "event_coverage"):
        if hasattr(store, "use_" + name):
            result[name] = dict(enabled=getattr(store, "use_" + name))
    if hasattr(store, "use_ready_prefix_inheritance"):
        result["ready_prefix_inheritance"] = dict(
            enabled=store.use_ready_prefix_inheritance,
            planner_enabled=getattr(planner, "use_ready_prefix_inheritance", False))
    for name, attr in (("records_incremental", "use_incremental_records"),
                       ("records_event_scope", "use_record_events"),
                       ("records_check_mode", "records_check_mode")):
        if hasattr(adapter, attr):
            result[name] = getattr(adapter, attr)
    if hasattr(store, "information_features"):
        result["native_information_reuse"] = dict(
            enabled=True, features=sorted(store.information_features),
            identity_mode=prefix_identity_mode(), counters=dict(store.information_stats))
        if hasattr(store, "use_native_state"):
            result["native_information_reuse"]["native_state"] = store.use_native_state
    if hasattr(store, "use_native_sequence_identity"):
        result["native_sequence_identity"] = dict(
            enabled=store.use_native_sequence_identity, identity_mode=prefix_identity_mode(),
            cache_policy_changed=False, retained_native_buffers=False,
            planner_integer_input=getattr(planner, "use_native_sequence_identity", False))
    # Source fingerprints and optional diagnostics must come from their owner.
    for name in ("group_rows_key_rebind",):
        if hasattr(runtime, name):
            result[name] = _snapshot(getattr(runtime, name))
    return result
