"""Load measured ReplaySSM latency surfaces for asynchronous planning."""

from __future__ import annotations

import json
from pathlib import Path

from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMPairedRecomputeModel,
    ReplaySSMPairedStateSourceModel,
    ReplaySSMPartialStateSourceModel,
    ReplaySSMLatencyProfilePoint,
    ReplaySSMLatencyV3Model,
    ReplaySSMMILPClusterCandidate,
)


def load_replayssm_latency_profile(
    path: str,
) -> tuple[ReplaySSMLatencyProfilePoint, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("ReplaySSM latency profile schema_version must be 1")
    raw_points = payload.get("points")
    if not isinstance(raw_points, list) or not raw_points:
        raise ValueError("ReplaySSM latency profile must contain measured points")
    points = tuple(
        ReplaySSMLatencyProfilePoint(
            recovery_tokens=int(point["recovery_tokens"]),
            factor_tokens=int(point["factor_tokens"]),
            new_tokens=int(point["new_tokens"]),
            state_loaded=bool(point["state_loaded"]),
            latency_ms=float(point["latency_ms"]),
        )
        for point in raw_points
    )
    keys = {
        (
            point.recovery_tokens,
            point.factor_tokens,
            point.new_tokens,
            point.state_loaded,
        )
        for point in points
    }
    if len(keys) != len(points):
        raise ValueError("ReplaySSM latency profile contains duplicate coordinates")
    return points


def load_replayssm_latency_v3_model(path: str) -> ReplaySSMLatencyV3Model:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("latency_v3")
    if not isinstance(raw, dict):
        raise TypeError("latency_v3 profile metadata is missing or invalid")
    paired_raw = raw.get("paired_recompute_model")
    state_source_raw = raw.get("paired_state_source_model")
    partial_raw = raw.get("partial_state_source_model")
    return ReplaySSMLatencyV3Model(
        endpoint_state_ms=tuple(
            (int(suffix), float(latency))
            for suffix, latency in raw["endpoint_state_ms"]
        ),
        state_bucket_coefficients=tuple(
            float(value) for value in raw["bucket_coefficients"]
        ),
        max_state_recovery_tokens=int(raw["max_state_recovery_tokens"]),
        p95_error_ms=float(raw["p95_error_ms"]),
        paired_p95_error_ms=(
            None
            if raw.get("paired_p95_error_ms") is None
            else float(raw["paired_p95_error_ms"])
        ),
        execution_buckets=tuple(
            int(value) for value in raw.get("execution_buckets", ())
        ),
        execution_coefficients=tuple(
            float(value) for value in raw.get("execution_coefficients", ())
        ),
        execution_contract=tuple(
            sorted(
                (key, json.dumps(value, sort_keys=True))
                for key, value in raw.get("execution_contract", {}).items()
            )
        ),
        execution_max_factor_tokens=int(raw.get("execution_max_factor_tokens", 0)),
        execution_recompute_ramp_tokens=int(raw.get("execution_recompute_ramp_tokens", 0)),
        active_token_domain=bool(raw.get("active_token_domain", False)),
        state_admission_ms=raw.get("state_admission_ms"),
        factor_admission_ms=raw.get("factor_admission_ms"),
        state_backfill_ms=raw.get("state_backfill_ms"),
        paired_recompute_model=(
            None
            if paired_raw is None
            else ReplaySSMPairedRecomputeModel(
                intercept_ms=float(paired_raw["intercept_ms"]),
                context_ms_per_1024=float(paired_raw["context_ms_per_1024"]),
                recompute_ms_per_64=float(paired_raw["recompute_ms_per_64"]),
                active_ms_per_128=float(paired_raw["active_ms_per_128"]),
                forced_bucket_ms=float(paired_raw["forced_bucket_ms"]),
                min_context_tokens=int(paired_raw.get("min_context_tokens", 256)),
                max_context_tokens=int(paired_raw.get("max_context_tokens", 1280)),
                max_recompute_tokens=int(
                    paired_raw.get("max_recompute_tokens", 128)
                ),
                max_new_tokens=int(paired_raw.get("max_new_tokens", 129)),
            )
        ),
        paired_state_source_model=(
            None
            if state_source_raw is None
            else ReplaySSMPairedStateSourceModel(
                intercept_ms=float(state_source_raw["intercept_ms"]),
                recompute_ms_per_256=float(
                    state_source_raw["recompute_ms_per_256"]
                ),
                suffix_ms_per_1024=float(
                    state_source_raw["suffix_ms_per_1024"]
                ),
                bucket_cross_ms=float(state_source_raw["bucket_cross_ms"]),
                min_source_tokens=int(
                    state_source_raw.get("min_source_tokens", 64)
                ),
                max_source_tokens=int(
                    state_source_raw.get("max_source_tokens", 320)
                ),
                min_recovery_tokens=int(
                    state_source_raw.get("min_recovery_tokens", 1)
                ),
                max_recovery_tokens=int(
                    state_source_raw.get("max_recovery_tokens", 256)
                ),
                min_new_tokens=int(
                    state_source_raw.get("min_new_tokens", 1053)
                ),
                max_new_tokens=int(
                    state_source_raw.get("max_new_tokens", 2101)
                ),
                min_target_tokens=int(
                    state_source_raw.get("min_target_tokens", 320)
                ),
                max_target_tokens=int(
                    state_source_raw.get("max_target_tokens", 352)
                ),
            )
        ),
        partial_state_source_model=(
            None
            if partial_raw is None
            else ReplaySSMPartialStateSourceModel(
                recompute_ms_per_256=float(
                    partial_raw["recompute_ms_per_256"]
                ),
                bucket_cross_ms=float(partial_raw["bucket_cross_ms"]),
                min_source_tokens=int(
                    partial_raw.get("min_source_tokens", 64)
                ),
                max_source_tokens=int(
                    partial_raw.get("max_source_tokens", 320)
                ),
                max_recovery_tokens=int(
                    partial_raw.get("max_recovery_tokens", 256)
                ),
                min_normal_tokens=int(
                    partial_raw.get("min_normal_tokens", 1083)
                ),
                max_normal_tokens=int(
                    partial_raw.get("max_normal_tokens", 2132)
                ),
            )
        ),
    )


def latency_v3_padding_mask_matches(model, enabled):
    expected = dict(model.execution_contract).get(
        "enable_prefill_moe_padding_mask", "false"
    )
    return expected == json.dumps(bool(enabled))


def latency_v3_gdn_graph_matches(model, enabled):
    expected = dict(model.execution_contract).get("enable_prefill_gdn_graph", "false")
    return expected == json.dumps(bool(enabled))


def latency_v3_execution_optimizations_match(model, server_args):
    contract = dict(model.execution_contract)
    return all(
        contract.get(key, "false") == json.dumps(bool(getattr(server_args, key, False)))
        for key in ("enable_prefill_mha_graph", "enable_fp32_lm_head_weight_cache", "enable_prefill_factor_capture_graph", "enable_prefill_state_capture_graph")
    )


def validate_latency_v3_execution_contract(model, server_args):
    """A measured execution model must not silently price another runtime path."""
    if (
        getattr(server_args, "tp_size", 1) == 2
        and getattr(server_args, "linear_replayssm_prefix_static_policy", None)
        == "planner_v3_cluster_milp_authoritative"
        and dict(model.execution_contract).get("tp_size") != "2"
    ):
        raise ValueError("TP2 authoritative recovery requires an explicit TP2 execution profile")
    if not latency_v3_execution_optimizations_match(model, server_args) and not (
        getattr(server_args, "linear_replayssm_prefix_static_policy", None)
        == "planner_v3_cluster_manual"
        and getattr(server_args, "linear_replayssm_planner_recovery_probe", False)
    ):
        raise ValueError(
            "latency_v3 execution profile mismatch: MHA graph or FP32 weight cache"
        )
    if not latency_v3_gdn_graph_matches(
        model, getattr(server_args, "enable_prefill_gdn_graph", False)
    ) and not (
        getattr(server_args, "linear_replayssm_prefix_static_policy", None)
        == "planner_v3_cluster_manual"
        and getattr(server_args, "linear_replayssm_planner_recovery_probe", False)
    ):
        raise ValueError("latency_v3 execution profile mismatch: prefill GDN graph")
    mask_enabled = getattr(server_args, "enable_prefill_moe_padding_mask", False)
    if not latency_v3_padding_mask_matches(model, mask_enabled) and not (
        getattr(server_args, "linear_replayssm_prefix_static_policy", None)
        == "planner_v3_cluster_manual"
        and getattr(server_args, "linear_replayssm_planner_recovery_probe", False)
    ):
        raise ValueError(
            "latency_v3 execution profile mismatch: prefill MoE padding mask"
        )
    if not model.execution_buckets:
        return
    if tuple(server_args.cuda_graph_config.prefill.bs) != model.execution_buckets:
        raise ValueError("latency_v3 execution profile Graph buckets do not match")
    for key, expected in model.execution_contract:
        if key in ("enable_prefill_moe_padding_mask", "enable_prefill_gdn_graph"):
            continue
        actual = (
            server_args.cuda_graph_config.prefill.backend
            if key == "prefill_graph_backend"
            else getattr(server_args, key)
        )
        if json.dumps(actual, sort_keys=True) != expected:
            raise ValueError(f"latency_v3 execution profile mismatch: {key}")


def load_replayssm_manual_layout(path: str) -> ReplaySSMMILPClusterCandidate:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("best_manual_layout", payload)
    if not isinstance(raw, dict):
        raise TypeError("ReplaySSM manual layout must be a JSON object")
    states = tuple(
        tuple(int(token) for token in prefix) for prefix in raw["state_prefixes"]
    )
    factors = tuple(
        (
            tuple(int(token) for token in parent),
            tuple(int(token) for token in child),
        )
        for parent, child in raw["factor_edges"]
    )
    if not states or any(len(prefix) % 64 for prefix in states):
        raise ValueError(
            "manual layout States must be non-empty 64-token boundaries"
        )
    if any(
        len(child) <= len(parent)
        or len(child) - len(parent) > 16
        or child[: len(parent)] != parent
        for parent, child in factors
    ):
        raise ValueError("manual layout contains an invalid Factor edge")
    objects = (
        *states,
        *(parent for parent, _child in factors),
        *(child for _parent, child in factors),
    )
    if any(len(prefix) < 16 for prefix in objects):
        raise ValueError(
            "manual layout objects must identify a 16-token cluster root"
        )
    roots = {prefix[:16] for prefix in objects}
    if len(roots) != 1:
        raise ValueError("manual layout objects must share one cluster root")
    return ReplaySSMMILPClusterCandidate(
        namespace=str(raw.get("namespace") or "manual-layout"),
        state_prefixes=states,
        factor_edges=factors,
    )
