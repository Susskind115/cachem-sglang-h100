from array import array
from types import SimpleNamespace

import pytest
import torch
from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
    recover_replayssm_factor_suffix_all_layers,
)
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocation import alloc_req_slots
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.mamba_radix_cache import MambaRadixCache
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, HybridReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


def _build_cache(
    *,
    shared_checkpoints=False,
    factor_pool_size=None,
    logical_hits=False,
    extra_buffer=False,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    server_args = ServerArgs(model_path="dummy", page_size=1)
    server_args._mamba_cache_chunk_size = 64
    server_args.enable_linear_replayssm_factor_prefix_cache = True
    server_args.enable_linear_replayssm_shared_checkpoint_prefix_cache = (
        shared_checkpoints
    )
    server_args.linear_replayssm_factor_prefix_hit_mode = (
        "logical" if logical_hits else "eager"
    )
    set_global_server_args_for_scheduler(server_args)
    with envs.SGLANG_MAMBA_SSM_DTYPE.override("float32"):
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=128,
            n_groups=2,
            num_heads=4,
            head_dim=32,
            state_size=32,
            conv_kernel=4,
        )
        cache_params = Mamba2CacheParams(shape=shape, layers=[0])
    req_pool = HybridReqToTokenPool(
        size=8,
        mamba_size=16,
        mamba_spec_state_size=8,
        max_context_len=128,
        device="cuda",
        enable_memory_saver=False,
        cache_params=cache_params,
        mamba_layer_ids=[0],
        enable_mamba_extra_buffer=extra_buffer,
        speculative_num_draft_tokens=None,
        enable_linear_replayssm=True,
        linear_replayssm_cache_len=16,
        linear_replayssm_factor_pool_mode="dynamic",
        linear_replayssm_factor_pool_size=factor_pool_size,
        enable_linear_replayssm_shared_checkpoint_prefix_cache=shared_checkpoints,
        linear_replayssm_shared_checkpoint_pool_size=2,
        linear_replayssm_recovery_endpoint_pool_size=8,
    )
    kv_pool = HybridLinearKVPool(
        size=2048,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=2,
        head_dim=8,
        full_attention_layer_ids=[1],
        device="cuda",
        enable_memory_saver=False,
        mamba_pool=req_pool.mamba_pool,
    )
    allocator = TokenToKVPoolAllocator(
        size=2048,
        dtype=torch.bfloat16,
        device="cuda",
        kvcache=kv_pool,
        need_sort=False,
    )
    tree = MambaRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
        )
    )
    return tree, allocator, req_pool


def _build_unified_cache(
    *, shared_checkpoints=False, logical_hits=False, extra_buffer=False
):
    tree, allocator, req_pool = _build_cache(
        shared_checkpoints=shared_checkpoints,
        logical_hits=logical_hits,
        extra_buffer=extra_buffer,
    )
    tree = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=extra_buffer,
        )
    )
    return tree, allocator, req_pool


def _make_req(rid, tokens):
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )


def test_extra_buffer_finished_endpoint_survives_cleanup_and_rehits():
    tree, allocator, req_pool = _build_unified_cache(extra_buffer=True)
    tracked_tokens = list(range(1, 65))
    tokens = tracked_tokens + [700]
    producer = _make_req("extra-buffer-producer", tokens)
    req_pool.alloc([producer])
    req_pool.write(
        (producer.req_pool_idx, slice(0, len(tokens))), allocator.alloc(len(tokens))
    )

    # Simulate one 64-token prefill tracking event. The scheduler swaps the next
    # index after tracking, so the other ping-pong slot owns the checkpoint.
    producer.mamba_next_track_idx = 1
    producer.mamba_last_track_seqlen = len(tracked_tokens)
    keep_idx = req_pool.get_mamba_ping_pong_keep_idx(producer)
    tracked_slot = int(producer.mamba_ping_pong_track_buffer[keep_idx])
    req_pool.mamba_pool.mamba_cache.temporal[:, tracked_slot].normal_()
    for conv in req_pool.mamba_pool.mamba_cache.conv:
        conv[:, tracked_slot].normal_()

    # A finished decode may leave one deferred factor after the tracked state.
    # Without a source checkpoint for a RecoveryBundle, cache only the tracked
    # endpoint instead of attaching that factor to a longer physical leaf.
    factor_page = int(
        req_pool.req_index_to_replayssm_factor_page_mapping[producer.req_pool_idx]
    )
    state = req_pool.mamba_pool.mamba_cache
    state.replayssm_d[:, factor_page, :, 0].normal_()
    state.replayssm_k[:, factor_page, :, 0].normal_()
    state.replayssm_g[:, factor_page, :, 0].uniform_(-0.05, 0.0)
    if state.replayssm_conv_inputs is not None:
        state.replayssm_conv_inputs[:, factor_page, :, 0].normal_()
    req_pool.mamba_pool.replayssm_write_pos[producer.mamba_pool_idx] = 1
    producer.last_node = tree.root_node_handle()
    producer.cache_protected_len = 0

    tree.cache_finished_req(
        producer, is_insert=True, kv_len_to_handle=len(producer.origin_input_ids)
    )

    hit = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tracked_tokens))))
    assert len(hit.device_indices) == len(tracked_tokens)
    node = tree.tree_core.node_by_id(hit.last_device_node)
    mamba_data = node.component_data[ComponentType.MAMBA]
    assert mamba_data.value is not None
    assert int(mamba_data.value[0]) == tracked_slot
    assert "replayssm_factor_span" not in mamba_data.metadata
    assert producer.mamba_pool_idx is None
    assert producer.mamba_ping_pong_track_buffer is None


def _finish_req(tree, allocator, req_pool, req, cursor):
    req_pool.alloc([req])
    kv = allocator.alloc(len(req.origin_input_ids))
    req_pool.write((req.req_pool_idx, slice(0, len(req.origin_input_ids))), kv)
    req_pool.mamba_pool.replayssm_write_pos[req.mamba_pool_idx] = cursor
    req.last_node = tree.root_node
    req.cache_protected_len = 0
    tree.cache_finished_req(
        req, is_insert=True, kv_len_to_handle=len(req.origin_input_ids)
    )


def _seed_unified_logical_bundle(tree, allocator, req_pool, *, rid_prefix):
    state = req_pool.mamba_pool.mamba_cache
    base_tokens = list(range(1, 65))
    base = _make_req(f"{rid_prefix}-base", base_tokens)
    req_pool.alloc([base])
    req_pool.write(
        (base.req_pool_idx, slice(0, len(base_tokens))),
        allocator.alloc(len(base_tokens)),
    )
    state.temporal[:, base.mamba_pool_idx].normal_()
    for conv_state in state.conv:
        conv_state[:, base.mamba_pool_idx].normal_()
    req_pool.mamba_pool.replayssm_write_pos[base.mamba_pool_idx] = 0
    base.last_node = tree.root_node_handle()
    base.cache_protected_len = 0
    tree.cache_finished_req(base, is_insert=True, kv_len_to_handle=len(base_tokens))
    req_pool.free(base)

    branch_tokens = base_tokens + [701] * 6
    branch = _make_req(f"{rid_prefix}-branch", branch_tokens)
    req_pool.alloc([branch])
    req_pool.write(
        (branch.req_pool_idx, slice(0, len(branch_tokens))),
        allocator.alloc(len(branch_tokens)),
    )
    match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(branch.origin_input_ids), req=branch, cow_mamba=True
        )
    )
    assert len(match.device_indices) == len(base_tokens)
    tree.inc_lock_ref(match.last_device_node)
    req_pool.mamba_pool.copy_from(
        branch.mamba_cow_src_index, branch.mamba_pool_idx.unsqueeze(0)
    )
    page = int(req_pool.req_index_to_replayssm_factor_page_mapping[branch.req_pool_idx])
    state.replayssm_d[:, page].normal_()
    state.replayssm_k[:, page].normal_()
    state.replayssm_g[:, page].uniform_(-0.05, 0.0)
    state.replayssm_conv_inputs[:, page].normal_()
    for conv_state in state.conv:
        conv_state[:, branch.mamba_pool_idx].normal_()
    req_pool.mamba_pool.replayssm_write_pos[branch.mamba_pool_idx] = 6
    branch.last_node = match.last_device_node
    branch.cache_protected_len = len(base_tokens)
    tree.cache_finished_req(branch, is_insert=True, kv_len_to_handle=len(branch_tokens))
    req_pool.free(branch)
    return branch_tokens


def _prepare_unified_logical_extension(
    tree, allocator, req_pool, *, rid, parent_tokens, suffix
):
    state = req_pool.mamba_pool.mamba_cache
    tokens = parent_tokens + suffix
    req = _make_req(rid, tokens)
    match = tree.match_prefix(
        MatchPrefixParams(key=RadixKey(req.origin_input_ids), req=req, cow_mamba=True)
    )
    assert len(match.device_indices) == len(parent_tokens)
    assert req.mamba_logical_cursor is not None
    tree.inc_lock_ref(match.last_device_node)
    req_pool.alloc([req])
    private_page = req_pool._replayssm_factor_page_by_req[int(req.req_pool_idx)]
    logical_pool = req_pool.replayssm_logical_state_pool
    descriptor = logical_pool.state_descriptor(req.mamba_logical_cursor)
    logical_pool.prepare_many([req.mamba_logical_cursor], [private_page])
    start = descriptor.pending_len
    end = start + len(suffix)
    state.replayssm_d[:, private_page, :, start:end].normal_()
    state.replayssm_k[:, private_page, :, start:end].normal_()
    state.replayssm_g[:, private_page, :, start:end].uniform_(-0.05, 0.0)
    state.replayssm_conv_inputs[:, private_page, :, start:end].normal_()
    logical_pool.advance_many([req.mamba_logical_cursor], len(suffix))
    req_pool.write(
        (req.req_pool_idx, slice(0, len(tokens))), allocator.alloc(len(tokens))
    )
    req.last_node = match.last_device_node
    req.cache_protected_len = len(parent_tokens)
    return req, tokens, private_page


def test_exact_endpoint_donation_recovery_and_eviction():
    torch.manual_seed(19)
    tree, allocator, req_pool = _build_cache()
    tokens = list(range(1, 70))
    producer = _make_req("producer", tokens)
    req_pool.alloc([producer])
    kv = allocator.alloc(len(tokens))
    req_pool.write((producer.req_pool_idx, slice(0, len(tokens))), kv)

    pool = req_pool.mamba_pool
    state = pool.mamba_cache
    state_slot = int(producer.mamba_pool_idx)
    factor_page = int(
        req_pool.req_index_to_replayssm_factor_page_mapping[
            producer.req_pool_idx
        ].item()
    )
    cursor = 5
    state.temporal[:, state_slot].normal_()
    for conv in state.conv:
        conv[:, state_slot].normal_()
    state.replayssm_d[:, factor_page].normal_(std=0.03)
    state.replayssm_k[:, factor_page].normal_(std=0.03)
    state.replayssm_g[:, factor_page].uniform_(-0.05, 0.0)
    checkpoint = state.temporal[:, state_slot].clone()
    expected_conv = [conv[:, state_slot].clone() for conv in state.conv]

    expected = checkpoint.clone()
    _, hv, _, _ = checkpoint.shape
    heads = state.replayssm_k.shape[2]
    for layer in range(checkpoint.shape[0]):
        for head_v in range(hv):
            head_k = head_v // (hv // heads)
            d = state.replayssm_d[layer, factor_page, head_v, :cursor]
            k = state.replayssm_k[layer, factor_page, head_k, :cursor]
            g = state.replayssm_g[layer, factor_page, head_v, :cursor]
            weights = torch.exp(g.sum() - g.cumsum(dim=0))
            expected[layer, head_v] = checkpoint[layer, head_v] * torch.exp(
                g.sum()
            ) + torch.einsum("tv,tk,t->vk", d, k, weights)

    pool.replayssm_write_pos[producer.mamba_pool_idx] = cursor
    producer.last_node = tree.root_node
    producer.cache_protected_len = 0
    tree.cache_finished_req(producer, is_insert=True, kv_len_to_handle=len(tokens))
    hit = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
    assert len(hit.device_indices) == len(tokens)
    assert hit.last_device_node.mamba_factor_span.length == cursor
    req_pool.free(producer)
    assert req_pool.replayssm_factor_page_allocator.available_size() == 15

    consumer = _make_req("consumer", tokens + [99])
    match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(consumer.origin_input_ids), req=consumer, cow_mamba=True
        )
    )
    assert len(match.device_indices) == len(tokens)
    span = consumer.mamba_recovery_factor_span
    assert req_pool.replayssm_factor_page_allocator.ref_counts(span) == (1, 1)
    req_pool.mamba_pool.copy_from(
        consumer.mamba_cow_src_index, consumer.mamba_pool_idx.unsqueeze(0)
    )
    recover_replayssm_factor_suffix_all_layers(
        checkpoint_state=state.temporal,
        d_cache=state.replayssm_d,
        k_cache=state.replayssm_k,
        g_cache=state.replayssm_g,
        state_indices=consumer.mamba_pool_idx.unsqueeze(0),
        factor_page_indices=torch.tensor(
            [span.page_id], dtype=torch.int32, device="cuda"
        ),
        factor_lengths=torch.tensor([span.length], dtype=torch.int32, device="cuda"),
        is_kda=pool.replayssm_is_kda,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(
        state.temporal[:, consumer.mamba_pool_idx].squeeze(1),
        expected,
        rtol=2e-4,
        atol=2e-4,
    )
    for conv, expected_item in zip(state.conv, expected_conv):
        torch.testing.assert_close(
            conv[:, consumer.mamba_pool_idx].squeeze(1), expected_item
        )

    req_pool.release_replayssm_factor_reader(span)
    tree.evict_mamba(1)
    assert req_pool.replayssm_factor_page_allocator.available_size() == 16
    assert not req_pool.replayssm_factor_page_allocator.is_live(span)


def test_aligned_and_no_hit_paths_do_not_pin_factor_pages():
    tree, allocator, req_pool = _build_cache()
    tokens = list(range(1, 65))
    producer = _make_req("aligned", tokens)
    _finish_req(tree, allocator, req_pool, producer, cursor=0)
    req_pool.free(producer)

    hit = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
    assert len(hit.device_indices) == len(tokens)
    assert hit.last_device_node.mamba_factor_span is None
    assert req_pool.replayssm_factor_page_allocator.available_size() == 16

    miss = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", [999, 1000]))))
    assert len(miss.device_indices) == 0
    assert req_pool.replayssm_factor_page_allocator.available_size() == 16


def test_unified_cache_exact_endpoint_owns_and_releases_factor_span():
    tree, allocator, req_pool = _build_unified_cache()
    tokens = list(range(1, 70))
    producer = _make_req("unified-producer", tokens)
    req_pool.alloc([producer])
    kv = allocator.alloc(len(tokens))
    req_pool.write((producer.req_pool_idx, slice(0, len(tokens))), kv)
    req_pool.mamba_pool.replayssm_write_pos[producer.mamba_pool_idx] = 5
    producer.last_node = tree.root_node_handle()
    producer.cache_protected_len = 0

    tree.cache_finished_req(
        producer, is_insert=True, kv_len_to_handle=len(producer.origin_input_ids)
    )
    req_pool.free(producer)

    consumer = _make_req("unified-consumer", tokens + [99])
    match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(consumer.origin_input_ids), req=consumer, cow_mamba=True
        )
    )
    assert len(match.device_indices) == len(tokens)
    span = consumer.mamba_recovery_factor_span
    assert span is not None
    assert span.length == 5
    assert req_pool.replayssm_factor_page_allocator.ref_counts(span) == (1, 1)

    req_pool.release_replayssm_factor_reader(span)
    evicted = tree.evict(EvictParams(mamba_num=1))
    assert evicted.mamba_num_evicted == 1
    assert req_pool.replayssm_factor_page_allocator.available_size() == 16
    assert not req_pool.replayssm_factor_page_allocator.is_live(span)


@pytest.mark.parametrize("branch_count", [2, 4, 8])
def test_single_page_siblings_share_checkpoint_and_recover_exactly(branch_count):
    torch.manual_seed(20 + branch_count)
    tree, allocator, req_pool = _build_cache(shared_checkpoints=True)
    pool = req_pool.mamba_pool
    state = pool.mamba_cache

    base_tokens = list(range(1, 65))
    base = _make_req("base", base_tokens)
    req_pool.alloc([base])
    base_kv = allocator.alloc(len(base_tokens))
    req_pool.write((base.req_pool_idx, slice(0, len(base_tokens))), base_kv)
    base_slot = int(base.mamba_pool_idx)
    state.temporal[:, base_slot].normal_()
    for conv_state in state.conv:
        conv_state[:, base_slot].normal_()
    base_temporal = state.temporal[:, base_slot].clone()
    pool.replayssm_write_pos[base.mamba_pool_idx] = 0
    base.last_node = tree.root_node
    base.cache_protected_len = 0
    tree.cache_finished_req(base, is_insert=True, kv_len_to_handle=len(base_tokens))
    req_pool.free(base)

    endpoints = []
    expected_states = []
    expected_convs = []
    for branch in range(branch_count):
        suffix_len = branch + 1
        tokens = base_tokens + [1000 + branch] * suffix_len
        req = _make_req(f"branch-{branch}", tokens)
        req_pool.alloc([req])
        kv = allocator.alloc(len(tokens))
        req_pool.write((req.req_pool_idx, slice(0, len(tokens))), kv)
        match = tree.match_prefix(
            MatchPrefixParams(
                key=RadixKey(req.origin_input_ids), req=req, cow_mamba=True
            )
        )
        assert len(match.device_indices) == len(base_tokens)
        assert req.mamba_recovery_source_prefix_len == len(base_tokens)
        pool.copy_from(req.mamba_cow_src_index, req.mamba_pool_idx.unsqueeze(0))

        active_slot = int(req.mamba_pool_idx)
        branch_convs = []
        for conv_state in state.conv:
            conv_state[:, active_slot].normal_(mean=branch + 1)
            branch_convs.append(conv_state[:, active_slot].clone())

        factor_page = int(
            req_pool.req_index_to_replayssm_factor_page_mapping[req.req_pool_idx].item()
        )
        state.replayssm_d[:, factor_page].normal_(std=0.03)
        state.replayssm_k[:, factor_page].normal_(std=0.03)
        state.replayssm_g[:, factor_page].uniform_(-0.05, 0.0)
        pool.replayssm_write_pos[req.mamba_pool_idx] = suffix_len

        expected = base_temporal.clone()
        _, hv, _, _ = expected.shape
        heads = state.replayssm_k.shape[2]
        for layer in range(expected.shape[0]):
            for head_v in range(hv):
                head_k = head_v // (hv // heads)
                d = state.replayssm_d[layer, factor_page, head_v, :suffix_len]
                k = state.replayssm_k[layer, factor_page, head_k, :suffix_len]
                g = state.replayssm_g[layer, factor_page, head_v, :suffix_len]
                weights = torch.exp(g.sum() - g.cumsum(dim=0))
                expected[layer, head_v] = expected[layer, head_v] * torch.exp(
                    g.sum()
                ) + torch.einsum("tv,tk,t->vk", d, k, weights)

        req.last_node = tree.root_node
        req.cache_protected_len = len(base_tokens)
        tree.cache_finished_req(req, is_insert=True, kv_len_to_handle=len(tokens))
        req_pool.free(req)

        endpoint_hit = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )
        bundle = endpoint_hit.last_device_node.mamba_recovery_bundle
        assert bundle is not None
        endpoints.append((tokens, bundle))
        expected_states.append(expected)
        expected_convs.append(branch_convs)

    bundle_pool = req_pool.replayssm_recovery_bundle_pool
    assert bundle_pool.available_checkpoint_size() == 1
    assert bundle_pool.available_endpoint_size() == 8 - branch_count
    assert {bundle.checkpoint for _, bundle in endpoints} == {
        endpoints[0][1].checkpoint
    }
    assert bundle_pool.checkpoint_ref_count(endpoints[0][1].checkpoint) == branch_count

    for branch, ((tokens, bundle), expected, branch_convs) in enumerate(
        zip(endpoints, expected_states, expected_convs)
    ):
        consumer = _make_req(f"consumer-{branch}", tokens + [9000 + branch])
        req_pool.alloc([consumer])
        match = tree.match_prefix(
            MatchPrefixParams(
                key=RadixKey(consumer.origin_input_ids), req=consumer, cow_mamba=True
            )
        )
        assert len(match.device_indices) == len(tokens)
        assert consumer.mamba_recovery_bundle == bundle
        req_pool.restore_replayssm_recovery_bundle(
            bundle, consumer.mamba_pool_idx.unsqueeze(0)
        )
        span = bundle.factor_span
        recover_replayssm_factor_suffix_all_layers(
            checkpoint_state=state.temporal,
            d_cache=state.replayssm_d,
            k_cache=state.replayssm_k,
            g_cache=state.replayssm_g,
            state_indices=consumer.mamba_pool_idx.unsqueeze(0),
            factor_page_indices=torch.tensor(
                [span.page_id], dtype=torch.int32, device="cuda"
            ),
            factor_lengths=torch.tensor(
                [span.length], dtype=torch.int32, device="cuda"
            ),
            is_kda=pool.replayssm_is_kda,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            state.temporal[:, consumer.mamba_pool_idx].squeeze(1),
            expected,
            rtol=2e-4,
            atol=2e-4,
        )
        for conv_state, expected_conv in zip(state.conv, branch_convs):
            torch.testing.assert_close(
                conv_state[:, consumer.mamba_pool_idx].squeeze(1), expected_conv
            )
        req_pool.release_replayssm_recovery_bundle_reader(bundle)
        req_pool.free_mamba_cache(consumer)
        req_pool.free(consumer)

    evicted = tree.evict_replayssm_factor_pages(branch_count)
    assert evicted == branch_count
    assert bundle_pool.available_checkpoint_size() == 2
    assert bundle_pool.available_endpoint_size() == 8
    assert req_pool.replayssm_factor_page_allocator.available_size() == 16


def test_unified_cache_routes_shared_bundle_without_freeing_logical_handle():
    tree, allocator, req_pool = _build_unified_cache(shared_checkpoints=True)
    pool = req_pool.mamba_pool
    state = pool.mamba_cache
    base_tokens = list(range(1, 65))

    base = _make_req("unified-base", base_tokens)
    req_pool.alloc([base])
    base_kv = allocator.alloc(len(base_tokens))
    req_pool.write((base.req_pool_idx, slice(0, len(base_tokens))), base_kv)
    state.temporal[:, base.mamba_pool_idx].normal_()
    for conv_state in state.conv:
        conv_state[:, base.mamba_pool_idx].normal_()
    pool.replayssm_write_pos[base.mamba_pool_idx] = 0
    base.last_node = tree.root_node_handle()
    base.cache_protected_len = 0
    tree.cache_finished_req(base, is_insert=True, kv_len_to_handle=len(base_tokens))
    req_pool.free(base)

    branch_tokens = []
    for branch in range(4):
        tokens = base_tokens + [2000 + branch] * (branch + 1)
        req = _make_req(f"unified-branch-{branch}", tokens)
        req_pool.alloc([req])
        kv = allocator.alloc(len(tokens))
        req_pool.write((req.req_pool_idx, slice(0, len(tokens))), kv)
        match = tree.match_prefix(
            MatchPrefixParams(
                key=RadixKey(req.origin_input_ids), req=req, cow_mamba=True
            )
        )
        assert len(match.device_indices) == len(base_tokens)
        pool.copy_from(req.mamba_cow_src_index, req.mamba_pool_idx.unsqueeze(0))
        factor_page = int(
            req_pool.req_index_to_replayssm_factor_page_mapping[req.req_pool_idx].item()
        )
        state.replayssm_d[:, factor_page].normal_(std=0.03)
        state.replayssm_k[:, factor_page].normal_(std=0.03)
        state.replayssm_g[:, factor_page].uniform_(-0.05, 0.0)
        pool.replayssm_write_pos[req.mamba_pool_idx] = branch + 1
        req.last_node = tree.root_node_handle()
        req.cache_protected_len = len(base_tokens)
        tree.cache_finished_req(req, is_insert=True, kv_len_to_handle=len(tokens))
        assert req.mamba_pool_idx is None
        assert req_pool.mamba_allocator.available_size() == 15
        req_pool.free(req)
        branch_tokens.append(tokens)

    bundle_pool = req_pool.replayssm_recovery_bundle_pool
    assert bundle_pool.available_checkpoint_size() == 1
    assert bundle_pool.available_endpoint_size() == 4
    tree.sanity_check()

    # Recovery bundles and their shared source anchor do not release active
    # state slots. State-pressure eviction must not count or destroy them.
    state_available = req_pool.mamba_allocator.available_size()
    evicted = tree.evict(EvictParams(mamba_num=5))
    assert evicted.mamba_num_evicted == 0
    assert req_pool.mamba_allocator.available_size() == state_available
    assert bundle_pool.available_checkpoint_size() == 1
    assert bundle_pool.available_endpoint_size() == 4

    checkpoints = set()
    for branch, tokens in enumerate(branch_tokens):
        consumer = _make_req(f"unified-hit-{branch}", tokens + [7000 + branch])
        req_pool.alloc([consumer])
        match = tree.match_prefix(
            MatchPrefixParams(
                key=RadixKey(consumer.origin_input_ids), req=consumer, cow_mamba=True
            )
        )
        assert len(match.device_indices) == len(tokens)
        bundle = consumer.mamba_recovery_bundle
        assert bundle is not None
        checkpoints.add(bundle.checkpoint)
        req_pool.restore_replayssm_recovery_bundle(
            bundle, consumer.mamba_pool_idx.unsqueeze(0)
        )
        req_pool.release_replayssm_recovery_bundle_reader(bundle)
        req_pool.free_mamba_cache(consumer)
        req_pool.free(consumer)
    assert len(checkpoints) == 1

    evicted = tree.evict_replayssm_factor_pages(4)
    assert evicted == 4
    assert bundle_pool.available_checkpoint_size() == 2
    assert bundle_pool.available_endpoint_size() == 8
    assert req_pool.replayssm_factor_page_allocator.available_size() == 16


def test_dynamic_factor_pool_capacity_is_independent_from_state_slots():
    _, _, req_pool = _build_cache(factor_pool_size=32)
    state = req_pool.mamba_pool.mamba_cache
    assert req_pool.mamba_allocator.size == 16
    assert req_pool.replayssm_factor_page_allocator.size == 32
    assert state.replayssm_d.shape[1] == 33
    assert state.replayssm_k.shape[1] == 33
    assert state.replayssm_g.shape[1] == 33


def test_factor_admission_evicts_past_shared_cache_refs():
    _, _, req_pool = _build_cache(factor_pool_size=2, logical_hits=True)
    factor_allocator = req_pool.replayssm_factor_page_allocator
    first_page, pinned_page = factor_allocator.alloc_for_owners(["shared", "pinned"])
    shared = factor_allocator.freeze(first_page, owner="shared", offset=0, length=4)
    pinned = factor_allocator.freeze(pinned_page, owner="pinned", offset=0, length=4)
    factor_allocator.add_cache_ref(shared)

    class SharedRefEvictionTree:
        def __init__(self):
            self.calls = 0

        @staticmethod
        def supports_mamba():
            return True

        def evict_replayssm_factor_pages(self, _num_pages):
            self.calls += 1
            factor_allocator.release_cache(shared)
            return 1

    tree = SharedRefEvictionTree()
    req = _make_req("factor-admission", [1, 2])
    req.mamba_logical_cursor = SimpleNamespace(slot_id=1)

    indices = alloc_req_slots(req_pool, [req], tree)

    assert len(indices) == 1
    assert tree.calls == 2
    assert not factor_allocator.is_live(shared)
    req_pool.free(req)
    factor_allocator.release_cache(pinned)
    assert factor_allocator.available_size() == factor_allocator.size


def test_logical_bundle_hit_uses_no_temporal_slot_and_releases_on_finish():
    torch.manual_seed(41)
    tree, allocator, req_pool = _build_cache(shared_checkpoints=True, logical_hits=True)
    state = req_pool.mamba_pool.mamba_cache
    base_tokens = list(range(1, 65))
    base = _make_req("logical-base", base_tokens)
    req_pool.alloc([base])
    base_kv = allocator.alloc(len(base_tokens))
    req_pool.write((base.req_pool_idx, slice(0, len(base_tokens))), base_kv)
    state.temporal[:, base.mamba_pool_idx].normal_()
    for conv_state in state.conv:
        conv_state[:, base.mamba_pool_idx].normal_()
    req_pool.mamba_pool.replayssm_write_pos[base.mamba_pool_idx] = 0
    base.last_node = tree.root_node
    base.cache_protected_len = 0
    tree.cache_finished_req(base, is_insert=True, kv_len_to_handle=len(base_tokens))
    req_pool.free(base)

    branch_tokens = base_tokens + [701] * 8
    branch = _make_req("logical-branch", branch_tokens)
    req_pool.alloc([branch])
    branch_kv = allocator.alloc(len(branch_tokens))
    req_pool.write((branch.req_pool_idx, slice(0, len(branch_tokens))), branch_kv)
    match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(branch.origin_input_ids), req=branch, cow_mamba=True
        )
    )
    assert len(match.device_indices) == len(base_tokens)
    req_pool.mamba_pool.copy_from(
        branch.mamba_cow_src_index, branch.mamba_pool_idx.unsqueeze(0)
    )
    branch.mamba_cow_src_index = None
    factor_page = int(
        req_pool.req_index_to_replayssm_factor_page_mapping[branch.req_pool_idx]
    )
    state.replayssm_d[:, factor_page].normal_()
    state.replayssm_k[:, factor_page].normal_()
    state.replayssm_g[:, factor_page].normal_()
    for conv_state in state.conv:
        conv_state[:, branch.mamba_pool_idx].normal_()
    req_pool.mamba_pool.replayssm_write_pos[branch.mamba_pool_idx] = 8
    branch.last_node = tree.root_node
    branch.cache_protected_len = len(base_tokens)
    tree.cache_finished_req(branch, is_insert=True, kv_len_to_handle=len(branch_tokens))
    req_pool.free(branch)

    cached = tree.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", branch_tokens)))
    )
    bundle = cached.last_device_node.mamba_recovery_bundle
    assert bundle is not None
    state_slots_before = req_pool.mamba_allocator.available_size()
    consumer = _make_req("logical-consumer", branch_tokens + [801, 802])
    match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(consumer.origin_input_ids), req=consumer, cow_mamba=True
        )
    )
    assert len(match.device_indices) == len(branch_tokens)
    assert consumer.mamba_pool_idx is None
    assert consumer.mamba_logical_cursor is not None
    assert req_pool.mamba_allocator.available_size() == state_slots_before
    assert req_pool.replayssm_recovery_bundle_pool.ref_counts(bundle) == (1, 1)
    tree.inc_lock_ref(match.last_device_node)

    req_pool.alloc([consumer])
    assert consumer.mamba_pool_idx is None
    assert int(req_pool.req_index_to_mamba_index_mapping[consumer.req_pool_idx]) == 0
    assert int(
        req_pool.req_index_to_replayssm_logical_cursor_mapping[
            consumer.req_pool_idx
        ]
    ) == consumer.mamba_logical_cursor.slot_id
    private_page = req_pool._replayssm_factor_page_by_req[int(consumer.req_pool_idx)]
    req_pool.replayssm_logical_state_pool.prepare_many(
        [consumer.mamba_logical_cursor], [private_page]
    )
    torch.testing.assert_close(
        state.replayssm_d[:, private_page, :, :8],
        state.replayssm_d[:, bundle.factor_span.page_id, :, :8],
    )

    consumer_kv = allocator.alloc(len(consumer.origin_input_ids))
    req_pool.write(
        (consumer.req_pool_idx, slice(0, len(consumer.origin_input_ids))), consumer_kv
    )
    consumer.last_node = match.last_device_node
    consumer.cache_protected_len = len(match.device_indices)
    consumer.set_extend_range(0, len(consumer.origin_input_ids))
    cursor = consumer.mamba_logical_cursor
    tree.cache_unfinished_req(consumer)
    assert consumer.mamba_logical_cursor == cursor
    assert consumer.mamba_pool_idx is None
    assert req_pool.mamba_allocator.available_size() == state_slots_before
    assert req_pool.replayssm_recovery_bundle_pool.ref_counts(bundle) == (1, 1)
    tree.cache_finished_req(
        consumer,
        is_insert=True,
        kv_len_to_handle=len(consumer.origin_input_ids),
    )
    assert consumer.mamba_logical_cursor is None
    assert req_pool.replayssm_recovery_bundle_pool.ref_counts(bundle) == (1, 0)
    req_pool.free(consumer)


def test_unified_logical_finish_publishes_multi_page_endpoint_for_rehit():
    torch.manual_seed(47)
    tree, allocator, req_pool = _build_unified_cache(
        shared_checkpoints=True, logical_hits=True
    )
    state = req_pool.mamba_pool.mamba_cache
    base_tokens = list(range(1, 65))

    base = _make_req("publish-base", base_tokens)
    req_pool.alloc([base])
    req_pool.write(
        (base.req_pool_idx, slice(0, len(base_tokens))),
        allocator.alloc(len(base_tokens)),
    )
    state.temporal[:, base.mamba_pool_idx].normal_()
    for conv_state in state.conv:
        conv_state[:, base.mamba_pool_idx].normal_()
    req_pool.mamba_pool.replayssm_write_pos[base.mamba_pool_idx] = 0
    base.last_node = tree.root_node_handle()
    base.cache_protected_len = 0
    tree.cache_finished_req(base, is_insert=True, kv_len_to_handle=len(base_tokens))
    req_pool.free(base)

    branch_tokens = base_tokens + [701] * 6
    branch = _make_req("publish-branch", branch_tokens)
    req_pool.alloc([branch])
    req_pool.write(
        (branch.req_pool_idx, slice(0, len(branch_tokens))),
        allocator.alloc(len(branch_tokens)),
    )
    branch_match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(branch.origin_input_ids), req=branch, cow_mamba=True
        )
    )
    assert len(branch_match.device_indices) == len(base_tokens)
    tree.inc_lock_ref(branch_match.last_device_node)
    req_pool.mamba_pool.copy_from(
        branch.mamba_cow_src_index, branch.mamba_pool_idx.unsqueeze(0)
    )
    branch_page = int(
        req_pool.req_index_to_replayssm_factor_page_mapping[branch.req_pool_idx]
    )
    state.replayssm_d[:, branch_page].normal_()
    state.replayssm_k[:, branch_page].normal_()
    state.replayssm_g[:, branch_page].uniform_(-0.05, 0.0)
    state.replayssm_conv_inputs[:, branch_page].normal_()
    for conv_state in state.conv:
        conv_state[:, branch.mamba_pool_idx].normal_()
    req_pool.mamba_pool.replayssm_write_pos[branch.mamba_pool_idx] = 6
    branch.last_node = branch_match.last_device_node
    branch.cache_protected_len = len(base_tokens)
    tree.cache_finished_req(branch, is_insert=True, kv_len_to_handle=len(branch_tokens))
    req_pool.free(branch)

    consumer_tokens = branch_tokens + [801, 802]
    consumer = _make_req("publish-consumer", consumer_tokens)
    consumer_match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(consumer.origin_input_ids), req=consumer, cow_mamba=True
        )
    )
    assert len(consumer_match.device_indices) == len(branch_tokens)
    assert consumer.mamba_logical_cursor is not None
    tree.inc_lock_ref(consumer_match.last_device_node)
    req_pool.alloc([consumer])
    private_page = req_pool._replayssm_factor_page_by_req[int(consumer.req_pool_idx)]
    logical_pool = req_pool.replayssm_logical_state_pool
    logical_pool.prepare_many([consumer.mamba_logical_cursor], [private_page])
    state.replayssm_d[:, private_page, :, 6:8].normal_()
    state.replayssm_k[:, private_page, :, 6:8].normal_()
    state.replayssm_g[:, private_page, :, 6:8].uniform_(-0.05, 0.0)
    state.replayssm_conv_inputs[:, private_page, :, 6:8].normal_()
    logical_pool.advance_many([consumer.mamba_logical_cursor], 2)
    req_pool.write(
        (consumer.req_pool_idx, slice(0, len(consumer_tokens))),
        allocator.alloc(len(consumer_tokens)),
    )
    consumer.last_node = consumer_match.last_device_node
    consumer.cache_protected_len = len(branch_tokens)
    tree.cache_finished_req(
        consumer, is_insert=True, kv_len_to_handle=len(consumer_tokens)
    )

    assert consumer.mamba_logical_cursor is None
    assert req_pool._replayssm_factor_page_by_req[int(consumer.req_pool_idx)] == -1
    req_pool.free(consumer)
    published_match = tree.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", consumer_tokens)))
    )
    assert len(published_match.device_indices) == len(consumer_tokens)
    published_node = tree.tree_core.node_by_id(published_match.last_device_node)
    metadata = published_node.component_data[ComponentType.MAMBA].metadata
    handle = metadata["replayssm_virtual_state"]
    descriptor = req_pool.replayssm_virtual_state_store.resolve(handle)
    assert descriptor.pending_len == 8
    assert descriptor.logical_seq_len == len(consumer_tokens)
    assert len(descriptor.factor_spans) == 2
    assert [span.length for span in descriptor.factor_spans] == [6, 2]

    rehit = _make_req("publish-rehit", consumer_tokens + [901])
    rehit_match = tree.match_prefix(
        MatchPrefixParams(
            key=RadixKey(rehit.origin_input_ids), req=rehit, cow_mamba=True
        )
    )
    assert len(rehit_match.device_indices) == len(consumer_tokens)
    assert rehit.mamba_logical_cursor is not None
    assert logical_pool.state_descriptor(rehit.mamba_logical_cursor) == descriptor
    req_pool.alloc([rehit])
    rehit_page = req_pool._replayssm_factor_page_by_req[int(rehit.req_pool_idx)]
    expected_d = torch.cat(
        [
            state.replayssm_d[
                :, span.page_id, :, span.offset : span.offset + span.length
            ]
            for span in descriptor.factor_spans
        ],
        dim=-2,
    )
    expected_conv = torch.cat(
        [
            state.replayssm_conv_inputs[
                :, span.page_id, :, span.offset : span.offset + span.length
            ]
            for span in descriptor.conv_recovery.input_spans
        ],
        dim=-1,
    )
    logical_pool.prepare_many([rehit.mamba_logical_cursor], [rehit_page])
    torch.testing.assert_close(
        state.replayssm_d[:, rehit_page, :, : descriptor.pending_len], expected_d
    )
    torch.testing.assert_close(
        logical_pool.conv[0][:, rehit.mamba_logical_cursor.slot_id], expected_conv
    )
    req_pool.release_replayssm_logical_cursor(rehit.mamba_logical_cursor)
    rehit.mamba_logical_cursor = None
    req_pool.free(rehit)


def test_unified_logical_publication_collision_reclaims_loser_tail():
    torch.manual_seed(53)
    tree, allocator, req_pool = _build_unified_cache(
        shared_checkpoints=True, logical_hits=True
    )
    parent_tokens = _seed_unified_logical_bundle(
        tree, allocator, req_pool, rid_prefix="collision"
    )
    first, child_tokens, _ = _prepare_unified_logical_extension(
        tree,
        allocator,
        req_pool,
        rid="collision-first",
        parent_tokens=parent_tokens,
        suffix=[801, 802],
    )
    second, second_tokens, _ = _prepare_unified_logical_extension(
        tree,
        allocator,
        req_pool,
        rid="collision-second",
        parent_tokens=parent_tokens,
        suffix=[801, 802],
    )
    assert second_tokens == child_tokens

    tree.cache_finished_req(first, is_insert=True, kv_len_to_handle=len(child_tokens))
    req_pool.free(first)
    hit = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", child_tokens))))
    node = tree.tree_core.node_by_id(hit.last_device_node)
    winner = node.component_data[ComponentType.MAMBA].metadata[
        "replayssm_virtual_state"
    ]
    store = req_pool.replayssm_virtual_state_store
    table_available = store.table.available_size()
    factor_available = req_pool.replayssm_factor_page_allocator.available_size()

    tree.cache_finished_req(second, is_insert=True, kv_len_to_handle=len(second_tokens))
    assert second.mamba_logical_cursor is None
    assert req_pool._replayssm_factor_page_by_req[int(second.req_pool_idx)] == -1
    assert store.table.available_size() == table_available
    assert req_pool.replayssm_factor_page_allocator.available_size() == (
        factor_available + 1
    )
    req_pool.free(second)

    repeated = tree.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", child_tokens)))
    )
    repeated_node = tree.tree_core.node_by_id(repeated.last_device_node)
    assert (
        repeated_node.component_data[ComponentType.MAMBA].metadata[
            "replayssm_virtual_state"
        ]
        == winner
    )
    assert store.table.is_live(winner)


def test_unified_logical_publication_table_pressure_preserves_parent():
    torch.manual_seed(59)
    tree, allocator, req_pool = _build_unified_cache(
        shared_checkpoints=True, logical_hits=True
    )
    branch_tokens = _seed_unified_logical_bundle(
        tree, allocator, req_pool, rid_prefix="pressure"
    )
    seed, endpoint_tokens, _ = _prepare_unified_logical_extension(
        tree,
        allocator,
        req_pool,
        rid="pressure-seed",
        parent_tokens=branch_tokens,
        suffix=[811, 812],
    )
    tree.cache_finished_req(seed, is_insert=True, kv_len_to_handle=len(endpoint_tokens))
    req_pool.free(seed)

    endpoint_hit = tree.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", endpoint_tokens)))
    )
    endpoint_node = tree.tree_core.node_by_id(endpoint_hit.last_device_node)
    parent_handle = endpoint_node.component_data[ComponentType.MAMBA].metadata[
        "replayssm_virtual_state"
    ]
    store = req_pool.replayssm_virtual_state_store
    parent_descriptor = store.resolve(parent_handle)
    filler_handles = []
    while store.table.available_size():
        handle = store.publish(parent_descriptor)
        assert handle is not None
        filler_handles.append(handle)

    request, rejected_tokens, _ = _prepare_unified_logical_extension(
        tree,
        allocator,
        req_pool,
        rid="pressure-rejected",
        parent_tokens=endpoint_tokens,
        suffix=[821, 822],
    )
    factor_available = req_pool.replayssm_factor_page_allocator.available_size()
    tree.cache_finished_req(
        request, is_insert=True, kv_len_to_handle=len(rejected_tokens)
    )
    assert request.mamba_logical_cursor is None
    assert req_pool._replayssm_factor_page_by_req[int(request.req_pool_idx)] == -1
    assert req_pool.replayssm_factor_page_allocator.available_size() == (
        factor_available + 1
    )
    assert store.table.available_size() == 0
    assert store.table.is_live(parent_handle)
    req_pool.free(request)

    rejected_hit = tree.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", rejected_tokens)))
    )
    assert len(rejected_hit.device_indices) == len(endpoint_tokens)
    rejected_node = tree.tree_core.node_by_id(rejected_hit.last_device_node)
    assert (
        rejected_node.component_data[ComponentType.MAMBA].metadata[
            "replayssm_virtual_state"
        ]
        == parent_handle
    )

    for handle in filler_handles:
        store.release_cache(handle)
    assert store.table.available_size() == len(filler_handles)
