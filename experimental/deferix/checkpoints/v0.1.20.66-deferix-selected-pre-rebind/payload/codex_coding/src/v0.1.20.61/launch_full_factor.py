"""Isolated full-Factor experiment; the production planner remains unchanged."""

import copy
from contextlib import ExitStack
import os
import sys
import logging

import torch

import launch_online_lifecycle as hooks
from full_factor_cache import FullFactorCache
from factor_capture_capacity import capture_mapping_capacity
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager as Runtime,
)
from sglang.srt.model_executor import gdn_prefill_graph as gdn

STORE = None
SKIP_LEGACY_INSTALL = os.environ.get("FULL_FACTOR_SKIP_LEGACY_INSTALL") == "1"
HEAD_STATS = dict(calls=0, hits=0, builds=0, uncached=0, cached_bytes=0)
LOG = logging.getLogger("full_factor_options")
init_original = Runtime.__init__


def init(runtime, *args, **kwargs):
    global STORE
    init_original(runtime, *args, **kwargs)
    if SKIP_LEGACY_INSTALL and (
        runtime._online_planner is None
        or runtime._online_planner.enable_factors
        or getattr(
            runtime.model_runner.server_args, "convreplay_online_cache_budget", None
        )
        is None
    ):
        raise ValueError(
            "Skipping legacy Factor slots requires bounded State-only online planning"
        )
    capacity = getattr(runtime, "_full_factor_token_capacity", 0)
    if not capacity:
        capacity = int(os.environ.get("FULL_FACTOR_CAPACITY", "32768"))
    STORE = FullFactorCache(
        runtime,
        capacity=capacity,
        max_batch_tokens=capture_mapping_capacity(runtime),
        restore_mode=os.environ.get("FULL_FACTOR_RESTORE", "legacy"),
        reuse_batch_restore=os.environ.get("FULL_FACTOR_BATCH_REUSE") == "1",
        eviction_policy=os.environ.get("FULL_FACTOR_EVICTION", "lru"),
    )


Runtime.__init__ = init

warm_original = Runtime.maybe_prewarm_canonical_restore_graphs


def warm(runtime):
    result = warm_original(runtime)
    if STORE is not None:
        STORE.warm_direct()
    return result


Runtime.maybe_prewarm_canonical_restore_graphs = warm

graph_original = gdn.gdn_prefill_graph_forward


def graph(*args, **kwargs):
    if STORE is not None:
        STORE.capture_layer(
            args[0], args[1], args[2], args[6], args[7], kwargs.get("layer_index", 0)
        )
    if SKIP_LEGACY_INSTALL:
        kwargs = dict(kwargs, install_states=())
    return graph_original(*args, **kwargs)


gdn.gdn_prefill_graph_forward = graph

from sglang.srt.layers import radix_linear_attention as linear_attn

linear_original = linear_attn.RadixLinearAttention.forward


def linear(layer, forward_batch, mixed_qkv, a, b):
    if (
        STORE is not None
        and forward_batch.forward_mode.is_extend()
        and getattr(forward_batch, "gdn_prefill_graph_metadata", None) is None
        and linear_attn.get_tc_piecewise_forward_context() is None
    ):
        # Capture before the eager backend applies convolution to mixed_qkv.
        pool = linear_attn.get_attn_backend().linear_attn_backend.req_to_token_pool
        layer_index = pool.mamba2_layer_index(layer.layer_id)
        STORE.capture_layer(
            mixed_qkv, a, b, layer.A_log, layer.dt_bias, layer_index
        )
    return linear_original(layer, forward_batch, mixed_qkv, a, b)


linear_attn.RadixLinearAttention.forward = linear

prepare_original = Runtime.prepare_state_only_batch


def prepare(runtime, requests):
    prepare_original(runtime, requests)
    STORE.prepare(requests)


Runtime.prepare_state_only_batch = prepare

publish_original = Runtime.register_tree_spans_for_request


def publish(runtime, tree, req, tokens):
    publish_original(runtime, tree, req, tokens)
    if not getattr(STORE, "requires_native_insert_result", False):
        STORE.publish(tree, req, tokens)


Runtime.register_tree_spans_for_request = publish

has_original = Runtime.has_logical_span


def has(runtime, binding, endpoint):
    return (
        STORE.valid(binding, endpoint)
        if STORE.owns(binding.group)
        else has_original(runtime, binding, endpoint)
    )


Runtime.has_logical_span = has

ensure_original = Runtime.ensure_logical_factor_view


def ensure(runtime, binding, endpoint):
    return (
        STORE.valid(binding, endpoint)
        if STORE.owns(binding.group)
        else ensure_original(runtime, binding, endpoint)
    )


Runtime.ensure_logical_factor_view = ensure

invalidate_original = Runtime.invalidate_logical_span


def invalidate(runtime, binding):
    return (
        STORE.invalidate(binding)
        if STORE.owns(binding.group)
        else invalidate_original(runtime, binding)
    )


Runtime.invalidate_logical_span = invalidate

acquire_original = Runtime.acquire_route_lease


def acquire(runtime, rid, group, endpoint):
    return (
        STORE.acquire(rid, group, endpoint)
        if STORE.owns(group)
        else acquire_original(runtime, rid, group, endpoint)
    )


Runtime.acquire_route_lease = acquire

release_original = Runtime.release_route_lease


def release(runtime, rid):
    STORE.release(rid)
    return release_original(runtime, rid)


Runtime.release_route_lease = release

restore_original = Runtime.restore


def restore(runtime, batch):
    try:
        with ExitStack() as readers:
            STORE.restore(batch, readers)
        if batch.convreplay_restore_groups:
            view = copy.copy(batch)
            view.convreplay_restore_endpoints = [
                None if STORE.owns(g) else e
                for g, e in zip(
                    batch.convreplay_restore_groups, batch.convreplay_restore_endpoints
                )
            ]
            return restore_original(runtime, view)
        return restore_original(runtime, batch)
    except BaseException:
        for rid in getattr(batch, "rids", ()):
            runtime.release_route_lease(rid)
        raise
    finally:
        batch.convreplay_restore_endpoints = None
        batch.convreplay_restore_groups = None


Runtime.restore = restore

clear_original = Runtime.reset_runtime_state


def clear(runtime):
    clear_original(runtime)
    STORE.clear()


Runtime.reset_runtime_state = clear

snapshot_original = hooks.snapshot


def snapshot(runtime):
    return dict(
        snapshot_original(runtime),
        full_factor=STORE.report(),
        head_cache=dict(HEAD_STATS),
        skip_legacy_install=SKIP_LEGACY_INSTALL,
    )


hooks.snapshot = snapshot

from sglang.srt.layers.logits_processor import LogitsProcessor

head_original = LogitsProcessor._get_fp32_lm_head_weight


def head_weight(processor, weight):
    previous = processor._fp32_lm_head_weight_cache
    value = head_original(processor, weight)
    if hooks.ENABLED:
        HEAD_STATS["calls"] += 1
        cached = processor._fp32_lm_head_weight_cache
        if cached is not None and value is cached[2]:
            HEAD_STATS["hits" if cached is previous else "builds"] += 1
            HEAD_STATS["cached_bytes"] = value.numel() * value.element_size()
        else:
            HEAD_STATS["uncached"] += 1
        if HEAD_STATS["calls"] == 1:
            HEAD_STATS.update(
                enabled=processor.cache_fp32_lm_head_weight,
                weight_shape=list(weight.shape),
                weight_is_inference=torch.is_inference(weight),
            )
            LOG.info(
                "Full Factor options skip_legacy_install=%s head=%s",
                SKIP_LEGACY_INSTALL,
                HEAD_STATS,
            )
    return value


LogitsProcessor._get_fp32_lm_head_weight = head_weight

if os.environ.get("FULL_FACTOR_PROFILE") == "1":
    from token_restore_probe import TokenRestoreLibrary, TokenGraph
    from sglang.srt.model_executor.convreplay_transfer_graph import (
        ConvReplayTransferGraph,
    )
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.mem_cache.convreplay_async_planner import AsyncABWorker
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner

    for method, name in (
        ("prepare", "full_capture_metadata"),
        ("restore", "full_restore"),
        ("recover", "full_recover"),
        ("_promote", "full_promote"),
        ("publish", "full_tree_publish"),
    ):
        hooks.annotate(FullFactorCache, method, name)
    hooks.annotate(TokenRestoreLibrary, "restore", "direct_restore")
    hooks.annotate(TokenGraph, "replay_token", "direct_graph_submit")
    hooks.annotate(ConvReplayTransferGraph, "copy", "state_transfer")
    hooks.annotate(LogitsProcessor, "_get_fp32_lm_head_weight", "head_weight")
    hooks.annotate(Runtime, "_apply_online_envelope", "plan_apply")
    hooks.annotate(ConvReplayOnlinePlanner, "accept_async", "plan_accept")
    hooks.annotate(GroupCoordinator, "broadcast_object", "tp_object_broadcast")
    hooks.annotate(AsyncABWorker, "advance", "worker_poll")
    hooks.annotate(AsyncABWorker, "submit", "worker_submit")

if os.environ.get("FULL_FACTOR_COLD_TRACE") == "1":
    import cold_factor_trace

    cold_factor_trace.install(hooks, FullFactorCache)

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
