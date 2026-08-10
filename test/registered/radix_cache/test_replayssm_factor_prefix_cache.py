from array import array

import pytest
import torch
from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
    recover_replayssm_factor_suffix_all_layers,
)
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req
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
    *, shared_checkpoints=False, factor_pool_size=None, logical_hits=False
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
        enable_mamba_extra_buffer=False,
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


def _build_unified_cache(*, shared_checkpoints=False):
    tree, allocator, req_pool = _build_cache(shared_checkpoints=shared_checkpoints)
    tree = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=False,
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
