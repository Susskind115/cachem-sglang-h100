"""Static all-factor bootstrap for the scheduler-independent prefix runtime."""

from __future__ import annotations

import hashlib
from array import array
from dataclasses import replace
from itertools import pairwise

import torch


from sglang.srt.mem_cache.replayssm_prefix_model_adapter import (
    ReplaySSMModelRestoreRequest,
    ReplaySSMSegmentedFactorCaptureRequest,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMFactorBlockRef
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMReplicaTier,
    ReplaySSMRestoreCosts,
    ReplaySSMRestoreMode,
    ReplaySSMStaticLayoutAdapter,
    ReplaySSMStaticPolicy,
)


_ONLINE_PLANNER_POLICIES = frozenset(
    {
        "planner_v2",
        "planner_v3_cluster",
        "planner_v3_cluster_milp_shadow",
        "planner_v3_cluster_milp_advisory",
        "planner_v3_cluster_milp_authoritative",
        "planner_v3_cluster_manual",
    }
)


def _mixed_prefix_extend_eligible(batch, model_runner, policy_name: str) -> bool:
    args = model_runner.server_args
    if not getattr(args, "enable_linear_replayssm_mixed_prefix_extend", False):
        return False
    if (
        len(batch.reqs) != 1
        or not batch.forward_mode.is_extend()
        or batch.forward_mode.is_target_verify()
        or getattr(batch, "spec_info", None) is not None
        or (
            policy_name in _ONLINE_PLANNER_POLICIES
            and policy_name
            not in (
                "planner_v3_cluster_milp_authoritative",
                "planner_v3_cluster_manual",
            )
        )
        or getattr(args, "tp_size", 1) not in (1, 2)
        or getattr(args, "pp_size", 1) != 1
        or not getattr(args, "disable_overlap_schedule", False)
        or getattr(args, "enable_dp_attention", False)
    ):
        return False
    req = batch.reqs[0]
    return (
        getattr(req, "multimodal_inputs", None) is None
        and getattr(req, "input_embeds", None) is None
        and getattr(req, "positional_embed_overrides", None) is None
    )


def _prefix_hash(token_ids: list[int], length: int) -> str:
    if length == 0:
        return "root"
    payload = array("q", token_ids[:length]).tobytes()
    return hashlib.sha256(payload).hexdigest()


def replayssm_runtime_compatibility(
    server_args, model_config, parallel_state
) -> ReplaySSMCompatibilityKey:
    hf_config = model_config.hf_config
    return ReplaySSMCompatibilityKey(
        model_id=str(server_args.model_path),
        model_revision=str(getattr(hf_config, "_commit_hash", None) or "runtime"),
        tp_rank=int(parallel_state.tp_rank),
        tp_size=int(server_args.tp_size),
        dtype=str(server_args.mamba_ssm_dtype or "model-default"),
        layer_group="all-gdn",
    )


def _layout_horizon(layout: ReplaySSMDesiredLayout) -> int:
    lengths = [node.token_length for node in layout.state_replicas]
    lengths.extend(edge.child.token_length for edge in layout.factor_replicas)
    return max(lengths, default=0)


def _hbm_factor_spans(execution, *, max_spans: int | None = None) -> tuple:
    records = {record.handle: record for record in execution.records}
    spans = []
    for step in execution.program.steps:
        if step.mode != ReplaySSMRestoreMode.FOLD_FACTORS:
            continue
        if step.tier != ReplaySSMReplicaTier.HBM:
            return ()
        for handle in step.replicas:
            record = records.get(handle)
            if record is None or not isinstance(
                record.payload, ReplaySSMFactorBlockRef
            ):
                return ()
            spans.extend(record.payload.spans)
    if not spans or (max_spans is not None and len(spans) > max_spans):
        return ()
    return tuple(spans)


def _direct_hbm_factor_spans(execution) -> tuple:
    return _hbm_factor_spans(execution, max_spans=3)


def _async_hbm_factor_initial_eligible(execution) -> bool:
    has_factor = False
    for step in execution.program.steps:
        if step.mode == ReplaySSMRestoreMode.ROOT_STATE:
            continue
        if step.mode not in (
            ReplaySSMRestoreMode.LOAD_STATE,
            ReplaySSMRestoreMode.FOLD_FACTORS,
        ):
            return False
        if step.tier != ReplaySSMReplicaTier.HBM:
            return False
        has_factor = has_factor or step.mode == ReplaySSMRestoreMode.FOLD_FACTORS
    return has_factor


def _cap_physical_hbm_layout(layout, runtime, tier):
    if tier != ReplaySSMReplicaTier.HBM or runtime.physical_budget is None:
        return layout
    factor_page_bytes = runtime.factor_page_bytes
    factor_block_pages = (
        1
        if factor_page_bytes == 0
        else max(1, runtime.factor_block_bytes // factor_page_bytes)
    )
    factor_capacity = runtime.persistent_factor_page_capacity // factor_block_pages
    states = dict(tuple(layout.state_replicas.items())[: runtime.state_capacity])
    factors = dict(tuple(layout.factor_replicas.items())[:factor_capacity])
    return replace(
        layout,
        state_replicas=states,
        factor_replicas=factors,
        endpoint_states=frozenset(layout.endpoint_states & states.keys()),
        endpoint_factors=frozenset(layout.endpoint_factors & factors.keys()),
    )


def _select_binding_recovery(
    batch, model_runner, policy_name, binding, token_ids, execution
):
    """Choose a pinned prefix only when replay can join the normal text forward."""
    runtime = model_runner.req_to_token_pool.replayssm_prefix_runtime
    if (
        getattr(
            model_runner.server_args, "linear_replayssm_planner_recovery_mode", "legacy"
        )
        != "selected"
        or not _mixed_prefix_extend_eligible(batch, model_runner, policy_name)
        or runtime.canonical_factor_groups
    ):
        return None
    req = batch.reqs[0]
    capture_source = getattr(req, "replayssm_seed_restore_source_length", None)
    if capture_source is not None and getattr(
        req, "replayssm_seed_track_length", None
    ) is not None:
        from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
            ReplaySSMLatencyRecoveryOption,
        )

        boundary = req.replayssm_seed_track_length
        if not (
            0 < capture_source < boundary < len(req.get_fill_ids())
            and capture_source <= len(token_ids)
            and (len(token_ids) < boundary or getattr(req, "replayssm_seed_from_replay", False))
        ):
            raise ValueError(
                "forward State capture must be strictly after the cached prefix"
            )
        if capture_source % 64 or boundary % 64:
            raise ValueError("forward State capture requires an aligned source and target")
        allocator = getattr(model_runner, "token_to_kv_pool_allocator", None)
        required = len(token_ids) - capture_source
        custom = getattr(getattr(req, "sampling_params", None), "custom_params", None)
        legacy_requested = (
            getattr(
                model_runner.server_args, "linear_replayssm_planner_recovery_probe", False
            )
            and isinstance(custom, dict)
            and custom.get("replayssm_recovery_mode") == "legacy"
        )
        enough = not legacy_requested and (
            allocator is None
            or allocator.available_size()
            >= (required + allocator.page_size - 1)
            // allocator.page_size
            * allocator.page_size
        )
        source_prefix = tuple(token_ids[:capture_source])
        selected = (
            runtime.compile_selected_recovery(
                binding,
                option=ReplaySSMLatencyRecoveryOption(source_prefix, source_prefix, 0.0),
                token_ids=token_ids,
                costs=_restore_costs(model_runner, policy_name),
            )
            if enough
            else None
        )
        if selected is None:
            model_runner.req_to_token_pool.release_replayssm_seed_track_slot(req)
            req.replayssm_seed_track_length = None
            req.replayssm_seed_restore_source_length = None
            batch.mamba_track_indices = None
            batch.mamba_track_mask = None
            batch.mamba_track_seqlens = None
        return selected
    if (
        getattr(req, "replayssm_seed_track_length", None) is not None
        or getattr(req, "replayssm_segmented_factor_capture_edge", None) is not None
    ):
        return None
    probe = None
    if getattr(
        model_runner.server_args, "linear_replayssm_planner_recovery_probe", False
    ):
        custom = getattr(getattr(req, "sampling_params", None), "custom_params", None)
        if isinstance(custom, dict):
            if custom.get("replayssm_recovery_mode") == "legacy":
                return None
            if "replayssm_recovery_factor_tokens" in custom:
                probe = (
                    custom.get("replayssm_recovery_source_tokens"),
                    custom["replayssm_recovery_factor_tokens"],
                )
    choose = getattr(runtime.online_planner, "select_recovery_choice", None)
    if choose is None:
        return None
    if probe is None:
        from sglang.srt.mem_cache.replayssm_prefix_latency_profile import (
            latency_v3_padding_mask_matches,
            latency_v3_gdn_graph_matches,
            latency_v3_execution_optimizations_match,
        )

        model = getattr(
            getattr(runtime.online_planner, "config", None),
            "milp_latency_v3_model",
            None,
        )
        if model is not None and not latency_v3_execution_optimizations_match(
            model, model_runner.server_args
        ):
            return None
        mask_enabled = getattr(
            model_runner.server_args, "enable_prefill_moe_padding_mask", False
        )
        gdn_graph = getattr(model_runner.server_args, "enable_prefill_gdn_graph", False)
        if (model is None and gdn_graph) or (
            model is not None and not latency_v3_gdn_graph_matches(model, gdn_graph)
        ):
            return None
        if (model is None and mask_enabled) or (
            model is not None
            and not latency_v3_padding_mask_matches(model, mask_enabled)
        ):
            return None
        option = choose(
            binding=binding,
            token_ids=token_ids,
            suffix_tokens=int(req.extend_range.length),
            execution=execution,
        )
    else:
        from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
            ReplaySSMLatencyRecoveryOption,
        )

        candidate = runtime.ready_latency_candidate(binding, token_ids)
        source_length, factor_tokens = probe
        if candidate is None or not candidate.state_prefixes:
            return None
        source = (
            max(candidate.state_prefixes, key=len)
            if source_length is None
            else next(
                (
                    prefix
                    for prefix in candidate.state_prefixes
                    if len(prefix) == source_length
                ),
                None,
            )
        )
        if source is None or type(factor_tokens) is not int or factor_tokens < 0:
            return None
        stop = len(source) + factor_tokens
        if stop > len(token_ids):
            return None
        option = ReplaySSMLatencyRecoveryOption(source, tuple(token_ids[:stop]), 0.0)
    if option is None:
        return None
    if not _option_restores_recurrent_prefix(option):
        return None
    replay_tokens = len(token_ids) - len(option.restored_prefix)
    allocator = getattr(model_runner, "token_to_kv_pool_allocator", None)
    if allocator is not None and replay_tokens:
        page_size = allocator.page_size
        required = (replay_tokens + page_size - 1) // page_size * page_size
        if allocator.available_size() < required:
            return None
    return runtime.compile_selected_recovery(
        binding,
        option=option,
        token_ids=token_ids,
        costs=_restore_costs(model_runner, policy_name),
    )


def _option_restores_recurrent_prefix(option):
    return bool(option.source_prefix or option.restored_prefix)


def _restore_costs(model_runner, policy_name: str) -> ReplaySSMRestoreCosts:
    if policy_name in _ONLINE_PLANNER_POLICIES:
        return ReplaySSMRestoreCosts(
            state_hbm=model_runner.server_args.linear_replayssm_planner_state_hbm_ms,
            state_dram=model_runner.server_args.linear_replayssm_planner_state_dram_ms,
            factor_hbm=model_runner.server_args.linear_replayssm_planner_factor_hbm_ms,
            factor_dram=model_runner.server_args.linear_replayssm_planner_factor_dram_ms,
            recompute=model_runner.server_args.linear_replayssm_planner_recompute_ms,
        )
    return ReplaySSMRestoreCosts(
        state_hbm=0.1,
        state_dram=1.0,
        factor_hbm=0.2,
        factor_dram=0.8,
        recompute=2.0,
    )


def build_replayssm_prefix_restore_requests(batch, model_runner):
    if not model_runner.server_args.enable_linear_replayssm_prefix_runtime:
        return None
    if not batch.forward_mode.is_extend() or not batch.reqs:
        return None
    runtime = getattr(model_runner.req_to_token_pool, "replayssm_prefix_runtime", None)
    if runtime is None:
        raise RuntimeError("ReplaySSM prefix runtime flag has no initialized runtime")
    compatibility = replayssm_runtime_compatibility(
        model_runner.server_args, model_runner.model_config, model_runner.ps
    )
    requests = []
    for req in batch.reqs:
        req.replayssm_factor_capture_edge = None
        req.replayssm_factor_capture_run = None
        req.replayssm_factor_capture_length = None
        req.replayssm_factor_capture_start = 0
        req.replayssm_factor_capture_origin = None
        # A continuation owns the State produced by its previous prefill chunk.
        # Retraction resets extend_batch_idx, so a rescheduled first chunk still restores.
        if getattr(req, "extend_batch_idx", 1) > 1:
            continue
        target_length = len(req.prefix_indices)
        if target_length == 0:
            continue
        fill_ids = list(req.get_fill_ids())
        token_ids = fill_ids[:target_length]
        policy_name = getattr(
            model_runner.server_args,
            "linear_replayssm_prefix_static_policy",
            ReplaySSMStaticPolicy.ALL_FACTOR.value,
        )
        native_source_key = getattr(req, "mamba_recovery_source_key", None)
        native_source_length = getattr(req, "mamba_recovery_source_prefix_len", None)
        if (
            policy_name in _ONLINE_PLANNER_POLICIES
            and isinstance(native_source_key, tuple)
            and native_source_key
            and native_source_key[0] in ("legacy", "unified")
            and native_source_length == target_length
        ):
            continue
        costs = _restore_costs(model_runner, policy_name)
        binding = getattr(req, "replayssm_prefix_state_binding", None)
        if (
            policy_name in _ONLINE_PLANNER_POLICIES
            and binding is not None
            and binding.compatibility == compatibility
            and binding.node.token_length == target_length
        ):
            execution = runtime.compile_state_binding_restore(binding, costs=costs)
            if execution is not None:
                observe_choice = getattr(runtime.online_planner, "observe_recovery_choice", None)
                if observe_choice is not None:
                    try:
                        observe_choice(
                            binding=binding, token_ids=token_ids,
                            suffix_tokens=len(fill_ids) - target_length,
                            execution=execution,
                        )
                    except Exception:
                        execution.release()
                        raise
                extend_range = getattr(req, "extend_range", None)
                extend_length = 0 if extend_range is None else int(extend_range.length)
                capture_target = target_length + extend_length
                capture_edge = None
                state_capture_pending = (
                    getattr(req, "replayssm_seed_track_length", None) is not None
                )
                if getattr(
                    model_runner.server_args,
                    "linear_replayssm_planner_recovery_probe",
                    False,
                ):
                    custom = getattr(
                        getattr(req, "sampling_params", None), "custom_params", None
                    )
                    state_capture_pending = state_capture_pending or (
                        isinstance(custom, dict)
                        and bool(custom.get("replayssm_disable_capture"))
                    )
                if (
                    not state_capture_pending
                    and 0 < extend_length <= runtime.block.factor_block_size
                ):
                    capture_edge = runtime.match_desired_factor_capture(
                        binding=binding,
                        token_ids=fill_ids,
                        target_length=capture_target,
                    )
                if (
                    capture_edge is None
                    and not state_capture_pending
                    and capture_target <= len(fill_ids)
                ):
                    capture_edge = runtime.match_desired_segmented_factor_capture(
                        binding=binding,
                        token_ids=fill_ids,
                        prefix_length=target_length,
                        sequence_length=capture_target,
                    )
                if capture_edge is not None:
                    runtime.prepare_factor_capture(
                        req, capture_edge, prefix_length=target_length,
                        max_pages=getattr(model_runner.server_args, "linear_replayssm_prefix_capture_max_pages", 1),
                    )
                selected = None
                if capture_edge is None:
                    try:
                        selected = _select_binding_recovery(
                            batch,
                            model_runner,
                            policy_name,
                            binding,
                            token_ids,
                            execution,
                        )
                    except Exception:
                        execution.release()
                        raise
                if selected is not None:
                    execution.release()
                    execution = selected
                active_slot = int(
                    model_runner.req_to_token_pool.translate_mamba_indices(
                        req.mamba_pool_idx.view(1)
                    )[0].item()
                )
                requests.append(
                    ReplaySSMModelRestoreRequest(
                        execution=execution,
                        active_slot=active_slot,
                        req_pool_index=int(req.req_pool_idx),
                        token_ids=torch.tensor(token_ids, dtype=torch.int64),
                        kv_indices=req.prefix_indices[:target_length].detach().clone(),
                        attention_prefix_length=target_length
                        if selected is not None
                        else None,
                        mixed_extend_start_length=execution.program.target.token_length
                        if selected is not None
                        else None,
                        factor_native_spans=(
                            _hbm_factor_spans(execution)
                            if selected is not None
                            and getattr(
                                model_runner.server_args,
                                "enable_linear_replayssm_factor_native_scan",
                                False,
                            )
                            else ()
                        ),
                        selected_recovery=selected is not None,
                        forward_state_capture=(
                            selected is not None
                            and getattr(req, "replayssm_seed_restore_source_length", None)
                            is not None
                        ),
                        selected_recovery_diagnostic_recipient=(
                            req
                            if selected is not None
                            and getattr(
                                model_runner.server_args,
                                "enable_replayssm_selected_recovery_telemetry",
                                False,
                            )
                            else None
                        ),
                    )
                )
                continue
        if policy_name in _ONLINE_PLANNER_POLICIES:
            if runtime.online_planner is None:
                raise RuntimeError("Planner V2 policy has no online control service")
            namespace = runtime.online_planner.resolve_chain(
                token_ids, target_length, req.extra_key
            ).namespace
        else:
            chain_root_length = min(runtime.block.factor_block_size, target_length)
            namespace_seed = (
                f"{compatibility.model_id}:{req.extra_key!r}:"
                f"{_prefix_hash(token_ids, chain_root_length)}"
            )
            namespace = hashlib.sha256(namespace_seed.encode("utf-8")).hexdigest()
        boundaries = list(range(0, target_length, runtime.block.block_size))
        if not boundaries or boundaries[-1] != target_length:
            boundaries.append(target_length)
        nodes = tuple(
            ReplaySSMLogicalNodeId(
                namespace=namespace,
                prefix_hash=_prefix_hash(token_ids, length),
                token_length=length,
            )
            for length in boundaries
        )
        edges = tuple(
            ReplaySSMLogicalEdgeId(parent, child) for parent, child in pairwise(nodes)
        )
        policy = (
            ReplaySSMStaticPolicy.RECOMPUTE
            if policy_name in _ONLINE_PLANNER_POLICIES
            else ReplaySSMStaticPolicy(policy_name)
        )
        previous = runtime.desired_store.get(namespace, compatibility)
        if (
            (
                policy_name in ("all_factor", "prefix_factor_half")
                or policy_name in _ONLINE_PLANNER_POLICIES
            )
            and previous is not None
            and (
                policy_name in _ONLINE_PLANNER_POLICIES
                or _layout_horizon(previous) >= target_length
            )
        ):
            layout = previous
        else:
            tier = (
                ReplaySSMReplicaTier.DRAM
                if runtime.dram_factor_capacity > 0
                else ReplaySSMReplicaTier.HBM
            )
            layout = ReplaySSMStaticLayoutAdapter.build(
                policy=policy,
                epoch=runtime.allocate_plan_epoch(),
                block=runtime.block,
                edges=edges,
                compatibility=compatibility,
                tier=tier,
                factor_prefix_blocks=getattr(
                    model_runner.server_args,
                    "linear_replayssm_prefix_factor_limit_blocks",
                    None,
                ),
            )
            layout = _cap_physical_hbm_layout(layout, runtime, tier)
        realization = runtime.reconcile(layout)
        execution = runtime.compile_restore(
            root=nodes[0],
            edges=edges,
            compatibility=compatibility,
            costs=costs,
        )
        mixed_extend_start_length = None
        direct_factor_spans = ()
        factor_native_spans = ()
        async_factor_initial = False
        # Pending objects elsewhere in the desired layout do not invalidate
        # the READY prefix before this program's first recompute step.
        selected_fallback = (
            policy_name in ("planner_v3_cluster_milp_authoritative", "planner_v3_cluster_manual")
            and getattr(model_runner.server_args, "linear_replayssm_planner_recovery_mode", "legacy") == "selected"
        )
        if (realization.complete or selected_fallback) and _mixed_prefix_extend_eligible(
            batch, model_runner, policy_name
        ):
            first_recompute = next(
                (
                    step
                    for step in execution.program.steps
                    if step.mode == ReplaySSMRestoreMode.RECOMPUTE
                ),
                None,
            )
            capture_source = getattr(req, "replayssm_seed_restore_source_length", None)
            if selected_fallback and capture_source is not None:
                mixed_extend_start_length = int(capture_source)
                execution.release()
                execution = runtime.compile_restore(
                    root=nodes[0],
                    edges=tuple(edge for edge in edges if edge.child.token_length <= mixed_extend_start_length),
                    compatibility=compatibility,
                    costs=costs,
                )
            elif (
                first_recompute is not None
                and first_recompute.start.token_length < target_length
            ):
                mixed_extend_start_length = first_recompute.start.token_length
                execution.release()
                prefix_edges = tuple(
                    edge
                    for edge in edges
                    if edge.child.token_length <= mixed_extend_start_length
                )
                execution = runtime.compile_restore(
                    root=nodes[0],
                    edges=prefix_edges,
                    compatibility=compatibility,
                    costs=costs,
                )
                if getattr(
                    model_runner.server_args,
                    "enable_linear_replayssm_direct_factor_initial",
                    False,
                ):
                    direct_factor_spans = _direct_hbm_factor_spans(execution)
                if getattr(
                    model_runner.server_args,
                    "enable_linear_replayssm_factor_native_scan",
                    False,
                ):
                    factor_native_spans = _hbm_factor_spans(execution)
                if getattr(
                    model_runner.server_args,
                    "enable_linear_replayssm_async_factor_initial",
                    False,
                ):
                    async_factor_initial = (
                        execution.program.target not in layout.state_replicas
                        and _async_hbm_factor_initial_eligible(execution)
                    )
            elif first_recompute is None and any(
                step.mode == ReplaySSMRestoreMode.FOLD_FACTORS
                for step in execution.program.steps
            ):
                mixed_extend_start_length = target_length
                if getattr(
                    model_runner.server_args,
                    "enable_linear_replayssm_direct_factor_initial",
                    False,
                ):
                    direct_factor_spans = _direct_hbm_factor_spans(execution)
                if getattr(
                    model_runner.server_args,
                    "enable_linear_replayssm_factor_native_scan",
                    False,
                ):
                    factor_native_spans = _hbm_factor_spans(execution)
                if getattr(
                    model_runner.server_args,
                    "enable_linear_replayssm_async_factor_initial",
                    False,
                ):
                    async_factor_initial = (
                        execution.program.target not in layout.state_replicas
                        and _async_hbm_factor_initial_eligible(execution)
                    )
        active_slot = int(
            model_runner.req_to_token_pool.translate_mamba_indices(
                req.mamba_pool_idx.view(1)
            )[0].item()
        )
        requests.append(
            ReplaySSMModelRestoreRequest(
                execution=execution,
                active_slot=active_slot,
                req_pool_index=int(req.req_pool_idx),
                token_ids=torch.tensor(token_ids, dtype=torch.int64),
                kv_indices=req.prefix_indices[:target_length].detach().clone(),
                desired_layout=layout,
                attention_prefix_length=(
                    target_length if mixed_extend_start_length is not None else None
                ),
                mixed_extend_start_length=mixed_extend_start_length,
                direct_factor_spans=direct_factor_spans,
                factor_native_spans=factor_native_spans,
                async_factor_initial=async_factor_initial,
                selected_recovery=selected_fallback and mixed_extend_start_length is not None,
                forward_state_capture=(
                    selected_fallback
                    and mixed_extend_start_length is not None
                    and getattr(req, "replayssm_seed_restore_source_length", None) is not None
                ),
                selected_recovery_diagnostic_recipient=(
                    req if selected_fallback and getattr(model_runner.server_args, "enable_replayssm_selected_recovery_telemetry", False) else None
                ),
            )
        )
    return requests or None


def apply_replayssm_mixed_prefix_extend(forward_batch, batch, model_runner) -> None:
    """Merge a recurrent replay tail into the request's normal EXTEND forward."""
    requests = forward_batch.replayssm_prefix_restore_requests
    if not requests or len(requests) != 1 or len(batch.reqs) != 1:
        return
    request = requests[0]
    start = request.mixed_extend_start_length
    attention_prefix = request.attention_prefix_length
    if start is None or attention_prefix is None:
        return
    if (
        not forward_batch.forward_mode.is_extend()
        or forward_batch.forward_mode.is_target_verify()
        or forward_batch.spec_info is not None
    ):
        raise RuntimeError("ReplaySSM mixed prefix extend requires plain EXTEND")
    if model_runner.server_args.tp_size not in (1, 2) or model_runner.server_args.pp_size != 1:
        raise RuntimeError("ReplaySSM mixed prefix extend requires TP1/TP2 and PP1")
    if batch.multimodal_inputs and batch.multimodal_inputs[0] is not None:
        raise RuntimeError("ReplaySSM mixed prefix extend currently requires text input")
    if forward_batch.input_embeds is not None or forward_batch.replace_embeds is not None:
        raise RuntimeError("ReplaySSM mixed prefix extend does not support input embeds")
    if forward_batch.global_num_tokens_cpu is not None:
        raise RuntimeError("ReplaySSM mixed prefix extend does not support DP attention")
    forward_state_capture = getattr(request, "forward_state_capture", False)
    if forward_state_capture:
        req = batch.reqs[0]
        boundary = getattr(req, "replayssm_seed_track_length", None)
        if (
            boundary is None
            or boundary <= start
            or (boundary <= attention_prefix and not getattr(req, "replayssm_seed_from_replay", False))
            or start % 64
            or boundary % 64
            or getattr(req, "replayssm_factor_capture_edge", None) is not None
        ):
            raise RuntimeError("invalid forward State capture rewind")
    elif getattr(request, "selected_recovery", False):
        req = batch.reqs[0]
        if (
            getattr(req, "replayssm_seed_track_length", None) is not None
            or getattr(req, "replayssm_factor_capture_edge", None) is not None
        ):
            raise RuntimeError("selected recovery cannot rewrite an active capture")
        # Planner seed tracking carries placeholder tensors even with no capture.
        forward_batch.mamba_track_indices = None
        forward_batch.mamba_track_mask = None
        forward_batch.mamba_track_seqlens = None
    elif (
        forward_batch.mamba_track_mask is not None
        and not bool(forward_batch.mamba_track_mask.any())
    ):
        # Placeholder tracking tensors are not an active capture operation.
        forward_batch.mamba_track_indices = None
        forward_batch.mamba_track_mask = None
        forward_batch.mamba_track_seqlens = None
    if not forward_state_capture and any(
        value is not None
        for value in (
            forward_batch.mamba_track_indices,
            forward_batch.mamba_track_mask,
            forward_batch.mamba_track_seqlens,
        )
    ):
        raise RuntimeError(
            "ReplaySSM mixed prefix extend does not support State tracking: "
            f"start={start}, attention_prefix={attention_prefix}, "
            f"track_mask={forward_batch.mamba_track_mask}, "
            f"track_seqlens={forward_batch.mamba_track_seqlens}, "
            f"seed_length={getattr(batch.reqs[0], 'replayssm_seed_track_length', None)}, "
            f"seed_source={getattr(batch.reqs[0], 'replayssm_seed_restore_source_length', None)}"
        )

    end = int(forward_batch.seq_lens_cpu[0])
    if not 0 <= start <= attention_prefix < end:
        raise RuntimeError("ReplaySSM mixed prefix extend has invalid sequence bounds")
    req = batch.reqs[0]
    fill_ids = req.get_fill_ids()
    if len(fill_ids) < end:
        raise RuntimeError("ReplaySSM mixed prefix extend token payload is incomplete")
    old_extend = end - attention_prefix
    if forward_batch.input_ids.shape[0] != old_extend:
        raise RuntimeError("ReplaySSM mixed prefix extend saw an unexpected input size")
    replay_kv = request.kv_indices[start:attention_prefix].to(
        forward_batch.out_cache_loc.device, non_blocking=True
    )
    forward_batch.input_ids = forward_batch.input_ids.new_tensor(fill_ids[start:end])
    forward_batch.out_cache_loc = torch.cat(
        (replay_kv, forward_batch.out_cache_loc)
    )
    active_tokens = end - start
    device = forward_batch.seq_lens.device
    forward_batch.extend_num_tokens = active_tokens
    forward_batch.extend_seq_lens = torch.tensor(
        [active_tokens], dtype=torch.int32, device=device
    )
    forward_batch.extend_prefix_lens = torch.tensor(
        [start], dtype=torch.int32, device=device
    )
    forward_batch.extend_seq_lens_cpu = [active_tokens]
    forward_batch.extend_prefix_lens_cpu = [start]
    forward_batch.extend_start_loc = torch.zeros(1, dtype=torch.int32, device=device)
    forward_batch.positions = torch.arange(
        start, end, dtype=forward_batch.positions.dtype, device=device
    )
    if forward_batch.extend_logprob_start_lens_cpu is not None:
        forward_batch.extend_logprob_start_lens_cpu = [
            forward_batch.extend_logprob_start_lens_cpu[0]
            + attention_prefix
            - start
        ]
    forward_batch.num_token_non_padded_cpu = active_tokens
    if forward_batch.num_token_non_padded is not None:
        forward_batch.num_token_non_padded.fill_(active_tokens)
    if model_runner.model_config.model_is_mrope:
        forward_batch.mrope_positions = forward_batch.positions.unsqueeze(0).expand(
            3, -1
        )
        forward_batch.replayssm_text_mrope_from_positions = True
    direct_factor_spans = getattr(request, "direct_factor_spans", ())
    factor_native_spans = getattr(request, "factor_native_spans", ())
    factor_spans = direct_factor_spans or factor_native_spans
    if factor_spans:
        forward_batch.replayssm_direct_factor_pages = torch.tensor(
            [[span.page_id for span in factor_spans]],
            dtype=torch.int32,
            device=device,
        )
        forward_batch.replayssm_direct_factor_offsets = torch.tensor(
            [[span.offset for span in factor_spans]],
            dtype=torch.int32,
            device=device,
        )
        forward_batch.replayssm_direct_factor_lengths = torch.tensor(
            [[span.length for span in factor_spans]],
            dtype=torch.int32,
            device=device,
        )
    forward_batch.replayssm_mixed_extend_start_length = start
    forward_batch.replayssm_mixed_extend_attention_prefix_length = attention_prefix
    forward_batch.replayssm_selected_graph_eligible = bool(
        getattr(request, "selected_recovery", False)
        and not factor_spans
        and (
            not forward_state_capture
            or getattr(model_runner.server_args, "enable_prefill_state_capture_graph", False)
        )
    )
    runtime = model_runner.req_to_token_pool.replayssm_prefix_runtime
    replay_tokens = attention_prefix - start
    if replay_tokens:
        runtime.record_mixed_extend(replay_tokens=replay_tokens)


def build_replayssm_segmented_factor_capture_requests(batch, model_runner):
    runtime = getattr(
        model_runner.req_to_token_pool, "replayssm_prefix_runtime", None
    )
    if runtime is None or not batch.forward_mode.is_extend():
        return None
    costs = _restore_costs(model_runner, "planner_v2")
    requests = []
    for req in batch.reqs:
        edge = getattr(req, "replayssm_segmented_factor_capture_edge", None)
        scratch = getattr(req, "replayssm_seed_track_idx", None)
        binding = getattr(req, "replayssm_prefix_state_binding", None)
        if edge is None or scratch is None or binding is None:
            continue
        layout = runtime.desired_store.get(edge.parent.namespace, binding.compatibility)
        execution = runtime.compile_state_binding_restore(binding, costs=costs)
        if (
            layout is None
            or execution is None
            or execution.program.target != edge.parent
            or edge not in layout.factor_replicas
        ):
            if execution is not None:
                execution.release()
            req.replayssm_segmented_factor_capture_edge = None
            continue
        token_ids = tuple(int(token) for token in req.get_fill_ids())
        req_index = int(req.req_pool_idx)
        kv_indices = model_runner.req_to_token_pool.req_to_token[
            req_index, : len(token_ids)
        ].detach().clone()
        active_slot = int(
            model_runner.req_to_token_pool.translate_mamba_indices(
                scratch.view(1)
            )[0].item()
        )
        restore = ReplaySSMModelRestoreRequest(
            execution=execution,
            active_slot=active_slot,
            req_pool_index=req_index,
            token_ids=torch.tensor(token_ids, dtype=torch.int64),
            kv_indices=kv_indices,
            desired_layout=layout,
        )
        requests.append(
            ReplaySSMSegmentedFactorCaptureRequest(restore=restore, edge=edge)
        )
    return requests or None
