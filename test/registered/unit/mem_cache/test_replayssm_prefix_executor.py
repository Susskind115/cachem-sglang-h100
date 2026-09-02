import pytest
import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.replayssm_prefix_executor import (
    ReplaySSMMixedRestoreExecutor,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMPrefixRuntime
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMReplicaTier,
    ReplaySSMRestoreCosts,
    ReplaySSMRestoreMode,
)
from sglang.srt.mem_cache.replayssm_virtual_state import (
    reconstruct_replayssm_conv_window,
)


def _compat():
    return ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )


def _node(length):
    return ReplaySSMLogicalNodeId("mixed-epoch", f"prefix-{length}", length)


class _RecomputeMiddleBlock:
    def __init__(self, temporal, conv, raw_inputs):
        self.temporal = temporal
        self.conv = conv
        self.raw_inputs = raw_inputs
        self.calls = []

    def recompute(self, *, start, end, active_slot):
        self.calls.append((start.token_length, end.token_length, active_slot))
        self.temporal[:, active_slot].add_(10)
        base = self.conv[0][:, active_slot]
        base.copy_(
            reconstruct_replayssm_conv_window(
                base_conv=base,
                raw_inputs=self.raw_inputs,
                split_offset=self.raw_inputs.shape[-1],
            )
        )


class _RecordRecomputeRuns:
    def __init__(self):
        self.calls = []

    def recompute(self, *, start, end, active_slot):
        self.calls.append((start.token_length, end.token_length, active_slot))


def test_executor_fuses_contiguous_recompute_edges_into_one_forward_run():
    block_size = 4
    active_temporal = torch.zeros(1, 2, 1, 1, 1)
    active_conv = [torch.zeros(1, 2, 1, 3)]
    allocator = ReplaySSMFactorPageAllocator(size=1)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=block_size,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active_temporal,
        active_conv=active_conv,
    )
    edges = tuple(
        ReplaySSMLogicalEdgeId(_node(start), _node(start + block_size))
        for start in range(0, 4 * block_size, block_size)
    )
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="mixed-epoch",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(block_size),
        state_replicas={},
        factor_replicas={},
    )
    assert runtime.reconcile(layout).complete
    execution = runtime.compile_restore(
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )
    recompute = _RecordRecomputeRuns()
    executor = ReplaySSMMixedRestoreExecutor(
        state_pool=runtime._state_pool,
        active_conv=active_conv,
        factor_d=torch.zeros(1, 2, 1, block_size, 1),
        factor_k=torch.zeros(1, 2, 1, block_size, 1),
        factor_g=torch.zeros(1, 2, 1, block_size),
        conv_inputs=torch.zeros(1, 2, 1, block_size),
        factor_store=runtime._factor_store,
    )
    result = executor.execute(execution, active_slot=1, recompute=recompute)
    execution.release()

    assert recompute.calls == [(0, 16, 1)]
    assert result.recompute_blocks == 4
    assert result.recompute_tokens == 16


def test_executor_coalesces_contiguous_hbm_factor_records():
    block_size = 4
    active_temporal = torch.zeros(1, 2, 1, 1, 1)
    active_conv = [torch.zeros(1, 2, 1, 3)]
    allocator = ReplaySSMFactorPageAllocator(size=3)
    factor_d = torch.zeros(1, 4, 1, block_size, 1)
    factor_k = torch.ones(1, 4, 1, block_size, 1)
    factor_g = torch.zeros(1, 4, 1, block_size)
    conv_inputs = torch.zeros(1, 4, 1, block_size)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=block_size,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active_temporal,
        active_conv=active_conv,
    )
    edges = tuple(
        ReplaySSMLogicalEdgeId(_node(start), _node(start + block_size))
        for start in range(0, 3 * block_size, block_size)
    )
    allocated_pages = []
    for index, edge in enumerate(edges, start=1):
        allocation = allocator.alloc(1, owner=f"run-{index}")
        assert allocation is not None
        page = allocation[0]
        allocated_pages.append(page)
        factor_d[:, page].fill_(index)
        conv_inputs[:, page, 0] = torch.arange(
            index * block_size, (index + 1) * block_size
        )
        span = allocator.freeze(page, owner=f"run-{index}", length=block_size)
        runtime.offer_factor_block(
            edge=edge,
            compatibility=_compat(),
            spans=(span,),
            adopt_cache_refs=True,
        )
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="mixed-epoch",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(block_size),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM}) for edge in edges},
    )
    assert runtime.reconcile(layout).complete
    execution = runtime.compile_restore(
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )
    calls = []

    def record_fold(**kwargs):
        calls.append(int(kwargs["factor_page_indices"][0]))
        _additive_factor_fold(**kwargs)

    executor = ReplaySSMMixedRestoreExecutor(
        state_pool=runtime._state_pool,
        active_conv=active_conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        factor_store=runtime._factor_store,
        factor_fold=record_fold,
    )
    result = executor.execute(
        execution,
        active_slot=1,
        recompute=_RecordRecomputeRuns(),
        dot_dtype=torch.float32,
    )
    execution.release()

    assert calls == allocated_pages
    assert result.factor_blocks == 3
    assert result.factor_tokens == 12
    assert active_conv[0][:, 1].flatten().tolist() == [13, 14, 15]

    active_temporal.fill_(7)
    active_conv[0].zero_()
    direct_execution = runtime.compile_restore(
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )
    direct_result = executor.execute(
        direct_execution,
        active_slot=1,
        recompute=_RecordRecomputeRuns(),
        dot_dtype=torch.float32,
        defer_hbm_factors=True,
    )
    direct_execution.release()

    assert calls == allocated_pages
    assert active_temporal[:, 1].item() == 0
    assert active_conv[0][:, 1].flatten().tolist() == [13, 14, 15]
    assert direct_result.factor_blocks == 3
    assert direct_result.factor_tokens == 12
    assert direct_result.direct_factor_blocks == 3
    assert direct_result.direct_factor_tokens == 12


def _additive_factor_fold(**kwargs):
    state = kwargs["checkpoint_state"]
    d_cache = kwargs["d_cache"]
    for state_index, page, offset, length in zip(
        kwargs["state_indices"].tolist(),
        kwargs["factor_page_indices"].tolist(),
        kwargs["factor_offsets"].tolist(),
        kwargs["factor_lengths"].tolist(),
    ):
        state[:, state_index].add_(
            d_cache[:, page, :, offset : offset + length].sum(dim=2).unsqueeze(-1)
        )


def test_mixed_executor_runs_factor_recompute_factor_and_recovers_conv_window():
    block_size = 4
    active_temporal = torch.zeros(1, 2, 1, 1, 1)
    active_conv = [torch.zeros(1, 2, 1, 3)]
    allocator = ReplaySSMFactorPageAllocator(size=2)
    factor_d = torch.zeros(1, 3, 1, block_size, 1)
    factor_k = torch.ones(1, 3, 1, block_size, 1)
    factor_g = torch.zeros(1, 3, 1, block_size)
    conv_inputs = torch.zeros(1, 3, 1, block_size)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=block_size,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active_temporal,
        active_conv=active_conv,
    )

    edges = tuple(
        ReplaySSMLogicalEdgeId(_node(start), _node(start + block_size))
        for start in range(0, 3 * block_size, block_size)
    )
    for page_index, (edge, factor_value, raw_start) in enumerate(
        ((edges[0], 1.0, 1), (edges[2], 3.0, 9)), start=1
    ):
        page = allocator.alloc(1, owner=f"edge-{page_index}")
        assert page is not None
        actual_page = page[0]
        factor_d[:, actual_page].fill_(factor_value)
        conv_inputs[:, actual_page, 0] = torch.arange(raw_start, raw_start + block_size)
        span = allocator.freeze(
            actual_page, owner=f"edge-{page_index}", length=block_size
        )
        runtime.offer_factor_block(
            edge=edge,
            compatibility=_compat(),
            spans=(span,),
            adopt_cache_refs=True,
        )

    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="mixed-epoch",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(block_size),
        state_replicas={},
        factor_replicas={
            edges[0]: frozenset({ReplaySSMReplicaTier.HBM}),
            edges[2]: frozenset({ReplaySSMReplicaTier.HBM}),
        },
    )
    assert runtime.reconcile(layout).complete
    execution = runtime.compile_restore(
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )
    assert [step.mode for step in execution.program.steps] == [
        ReplaySSMRestoreMode.ROOT_STATE,
        ReplaySSMRestoreMode.FOLD_FACTORS,
        ReplaySSMRestoreMode.RECOMPUTE,
        ReplaySSMRestoreMode.FOLD_FACTORS,
    ]
    recompute = _RecomputeMiddleBlock(
        active_temporal,
        active_conv,
        torch.arange(5, 9, dtype=torch.float32).reshape(1, 1, 4),
    )
    executor = ReplaySSMMixedRestoreExecutor(
        state_pool=runtime._state_pool,
        active_conv=active_conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        factor_store=runtime._factor_store,
        factor_fold=_additive_factor_fold,
    )
    result = executor.execute(execution, active_slot=1, recompute=recompute)
    execution.release()

    assert active_temporal[:, 1].item() == 26
    assert active_conv[0][:, 1].flatten().tolist() == [10, 11, 12]
    assert recompute.calls == [(4, 8, 1)]
    assert result.factor_blocks == 2
    assert result.factor_tokens == 8
    assert result.recompute_blocks == 1
    assert result.recompute_tokens == 4


def _apply_gdn_factor_reference(state, d, k, g):
    layers, _, value_heads, _, _ = state.shape
    key_heads = k.shape[1]
    for layer in range(layers):
        for value_head in range(value_heads):
            key_head = value_head // (value_heads // key_heads)
            gates = g[layer, value_head].float()
            weights = torch.exp(gates.sum() - gates.cumsum(dim=0))
            suffix = torch.einsum(
                "tv,tk,t->vk",
                d[layer, value_head].float(),
                k[layer, key_head].float(),
                weights,
            )
            state[layer, 1, value_head] = (
                state[layer, 1, value_head].float() * torch.exp(gates.sum()) + suffix
            )


class _ReferenceGDNRecompute:
    def __init__(self, *, temporal, conv, d, k, g, raw_inputs):
        self.temporal = temporal
        self.conv = conv
        self.d = d
        self.k = k
        self.g = g
        self.raw_inputs = raw_inputs

    def recompute(self, *, start, end, active_slot):
        assert active_slot == 1
        assert end.token_length > start.token_length
        _apply_gdn_factor_reference(self.temporal, self.d, self.k, self.g)
        base = self.conv[0][:, active_slot]
        base.copy_(
            reconstruct_replayssm_conv_window(
                base_conv=base,
                raw_inputs=self.raw_inputs,
                split_offset=self.raw_inputs.shape[-1],
            )
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_real_gdn_kernel_mixed_factor_recompute_factor_matches_reference():
    torch.manual_seed(41)
    device = "cuda"
    block_size = 4
    layers, slots, value_heads, key_heads = 2, 2, 4, 2
    value_dim, key_dim, conv_dim, conv_window = 24, 32, 12, 3
    active_temporal = torch.randn(
        layers,
        slots,
        value_heads,
        value_dim,
        key_dim,
        device=device,
        dtype=torch.float32,
    )
    active_conv = [
        torch.randn(
            layers,
            slots,
            conv_dim,
            conv_window,
            device=device,
            dtype=torch.float32,
        )
    ]
    expected_temporal = active_temporal.clone()
    expected_conv = active_conv[0].clone()
    expected_temporal[:, 1].zero_()
    expected_conv[:, 1].zero_()
    allocator = ReplaySSMFactorPageAllocator(size=2)
    factor_d = torch.zeros(
        layers,
        3,
        value_heads,
        block_size,
        value_dim,
        device=device,
        dtype=torch.float32,
    )
    factor_k = torch.zeros(
        layers,
        3,
        key_heads,
        block_size,
        key_dim,
        device=device,
        dtype=torch.float32,
    )
    factor_g = torch.zeros(
        layers,
        3,
        value_heads,
        block_size,
        device=device,
        dtype=torch.float32,
    )
    conv_inputs = torch.zeros(
        layers,
        3,
        conv_dim,
        block_size,
        device=device,
        dtype=torch.float32,
    )
    missing_d = (
        torch.randn(
            layers,
            value_heads,
            block_size,
            value_dim,
            device=device,
        )
        * 0.03
    )
    missing_k = (
        torch.randn(
            layers,
            key_heads,
            block_size,
            key_dim,
            device=device,
        )
        * 0.03
    )
    missing_g = -torch.rand(layers, value_heads, block_size, device=device) * 0.03
    missing_raw = torch.randn(layers, conv_dim, block_size, device=device)

    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=block_size,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=active_temporal,
        active_conv=active_conv,
    )
    edges = tuple(
        ReplaySSMLogicalEdgeId(_node(start), _node(start + block_size))
        for start in range(0, 3 * block_size, block_size)
    )
    factor_payloads = []
    for index, edge in enumerate((edges[0], edges[2])):
        allocation = allocator.alloc(1, owner=f"gpu-edge-{index}")
        assert allocation is not None
        page = allocation[0]
        factor_d[:, page].copy_(torch.randn_like(factor_d[:, page]) * 0.03)
        factor_k[:, page].copy_(torch.randn_like(factor_k[:, page]) * 0.03)
        factor_g[:, page].copy_(-torch.rand_like(factor_g[:, page]) * 0.03)
        conv_inputs[:, page].copy_(torch.randn_like(conv_inputs[:, page]))
        span = allocator.freeze(page, owner=f"gpu-edge-{index}", length=block_size)
        runtime.offer_factor_block(
            edge=edge,
            compatibility=_compat(),
            spans=(span,),
            adopt_cache_refs=True,
        )
        factor_payloads.append((page, span))

    desired = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="mixed-epoch",
        compatibility=_compat(),
        block=ReplaySSMPrefixBlockConfig(block_size),
        state_replicas={},
        factor_replicas={
            edges[0]: frozenset({ReplaySSMReplicaTier.HBM}),
            edges[2]: frozenset({ReplaySSMReplicaTier.HBM}),
        },
    )
    assert runtime.reconcile(desired).complete
    execution = runtime.compile_restore(
        root=_node(0),
        edges=edges,
        compatibility=_compat(),
        costs=ReplaySSMRestoreCosts(0.1, 1.0, 0.2, 0.5, 2.0),
    )

    first_page, _ = factor_payloads[0]
    last_page, _ = factor_payloads[1]
    _apply_gdn_factor_reference(
        expected_temporal,
        factor_d[:, first_page],
        factor_k[:, first_page],
        factor_g[:, first_page],
    )
    _apply_gdn_factor_reference(expected_temporal, missing_d, missing_k, missing_g)
    _apply_gdn_factor_reference(
        expected_temporal,
        factor_d[:, last_page],
        factor_k[:, last_page],
        factor_g[:, last_page],
    )
    for raw in (conv_inputs[:, first_page], missing_raw, conv_inputs[:, last_page]):
        expected_conv[:, 1].copy_(
            reconstruct_replayssm_conv_window(
                base_conv=expected_conv[:, 1],
                raw_inputs=raw,
                split_offset=raw.shape[-1],
            )
        )

    executor = ReplaySSMMixedRestoreExecutor(
        state_pool=runtime._state_pool,
        active_conv=active_conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        factor_store=runtime._factor_store,
    )
    result = executor.execute(
        execution,
        active_slot=1,
        recompute=_ReferenceGDNRecompute(
            temporal=active_temporal,
            conv=active_conv,
            d=missing_d,
            k=missing_k,
            g=missing_g,
            raw_inputs=missing_raw,
        ),
        dot_dtype=torch.float32,
    )
    execution.release()

    torch.testing.assert_close(
        active_temporal[:, 1], expected_temporal[:, 1], rtol=2e-4, atol=2e-4
    )
    torch.testing.assert_close(active_conv[0][:, 1], expected_conv[:, 1])
    assert result.target == _node(12)
