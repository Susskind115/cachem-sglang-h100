import pytest
import torch

from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.replayssm_prefix_dram import (
    ReplaySSMDRAMFactorPool,
    ReplaySSMDRAMStatePool,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMFactorBlockStore,
    ReplaySSMPrefixRuntime,
    ReplaySSMStateReplicaPool,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMReplicaTier,
    ReplaySSMRestoreCosts,
)


def _state_pools():
    temporal = torch.randn(2, 3, 2, 4, 4)
    conv = [torch.randn(2, 3, 6, 3)]
    hbm = ReplaySSMStateReplicaPool(
        capacity=2, active_temporal=temporal, active_conv=conv
    )
    dram = ReplaySSMDRAMStatePool(capacity=2, hbm_pool=hbm)
    return temporal, conv, hbm, dram


def _factor_pools(*, page_size=4, pages=4, block_size=8, capacity=2, device="cpu"):
    allocator = ReplaySSMFactorPageAllocator(size=pages)
    factor_d = torch.randn(1, pages + 1, 2, page_size, 3, device=device)
    factor_k = torch.randn(1, pages + 1, 1, page_size, 4, device=device)
    factor_g = torch.randn(1, pages + 1, 2, page_size, device=device)
    conv_inputs = torch.randn(1, pages + 1, 5, page_size, device=device)
    store = ReplaySSMFactorBlockStore(allocator)
    dram = ReplaySSMDRAMFactorPool(
        capacity=capacity,
        block_size=block_size,
        factor_store=store,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
    )
    return allocator, store, dram, factor_d, factor_k, factor_g, conv_inputs


def _freeze(allocator, owner, length):
    allocation = allocator.alloc(1, owner=owner)
    assert allocation is not None
    return allocator.freeze(allocation[0], owner=owner, length=length)


class _DirectTransferController:
    def __init__(self):
        self.entries = {}
        self.transfers = []
        self.fail = False

    def register_direct_pool_entry(self, entry):
        previous = self.entries.get(entry.name)
        assert previous is None or previous is entry
        self.entries[entry.name] = entry

    def transfer_registered_pool(self, entry, transfer, *, to_host, synchronize):
        assert self.entries[entry.name] is entry
        assert synchronize
        self.transfers.append((transfer, to_host))
        if self.fail:
            raise RuntimeError("injected direct transfer failure")
        callback = entry.direct_backup_fn if to_host else entry.direct_load_fn
        callback(transfer)


def test_complete_state_roundtrips_through_dram_and_restores_active_slot():
    temporal, conv, hbm, dram = _state_pools()
    expected_temporal = temporal[:, 1].clone()
    expected_conv = conv[0][:, 1].clone()
    hbm_ref = hbm.capture(1)
    assert hbm_ref is not None
    dram_ref = dram.copy_from_hbm(hbm_ref)
    assert dram_ref is not None
    hbm.release_cache(hbm_ref)
    assert hbm.available_size() == 2

    temporal[:, 2].zero_()
    conv[0][:, 2].zero_()
    dram.restore_to_active(dram_ref, active_slot=2)
    torch.testing.assert_close(temporal[:, 2], expected_temporal)
    torch.testing.assert_close(conv[0][:, 2], expected_conv)

    promoted = dram.copy_to_hbm(dram_ref)
    assert promoted is not None
    hbm_index = hbm.storage_index(promoted)
    torch.testing.assert_close(hbm.temporal[:, hbm_index], expected_temporal)
    torch.testing.assert_close(hbm.conv[0][:, hbm_index], expected_conv)
    hbm.release_cache(promoted)
    dram.release_cache(dram_ref)
    assert dram.available_size() == 2


def test_factor_block_roundtrips_through_dram_and_staging_pages():
    allocator, store, dram, factor_d, factor_k, factor_g, conv_inputs = _factor_pools()
    first = _freeze(allocator, "first", 4)
    second = _freeze(allocator, "second", 4)
    source = store.publish((first, second), adopt_cache_refs=True)
    expected_d = torch.cat(
        (factor_d[:, first.page_id], factor_d[:, second.page_id]), dim=2
    )
    expected_k = torch.cat(
        (factor_k[:, first.page_id], factor_k[:, second.page_id]), dim=2
    )
    expected_g = torch.cat(
        (factor_g[:, first.page_id], factor_g[:, second.page_id]), dim=2
    )
    expected_conv = torch.cat(
        (conv_inputs[:, first.page_id], conv_inputs[:, second.page_id]), dim=2
    )

    host = dram.copy_from_hbm(source)
    assert host is not None
    store.release_cache(source)
    assert allocator.available_size() == 4
    staged = dram.stage_to_hbm(host)
    assert staged is not None
    assert len(staged.spans) == 2
    actual_d = torch.cat(
        tuple(factor_d[:, span.page_id, :, : span.length] for span in staged.spans),
        dim=2,
    )
    actual_k = torch.cat(
        tuple(factor_k[:, span.page_id, :, : span.length] for span in staged.spans),
        dim=2,
    )
    actual_g = torch.cat(
        tuple(factor_g[:, span.page_id, :, : span.length] for span in staged.spans),
        dim=2,
    )
    actual_conv = torch.cat(
        tuple(conv_inputs[:, span.page_id, :, : span.length] for span in staged.spans),
        dim=2,
    )
    torch.testing.assert_close(actual_d, expected_d)
    torch.testing.assert_close(actual_k, expected_k)
    torch.testing.assert_close(actual_g, expected_g)
    torch.testing.assert_close(actual_conv, expected_conv)

    store.release_cache(staged)
    dram.release_cache(host)
    assert allocator.available_size() == 4
    assert dram.available_size() == 2


def test_double_buffer_session_reports_allocation_fallback_without_leaking_pages():
    allocator, store, dram, *_ = _factor_pools(pages=2)
    assert dram.begin_staging_session() is None
    assert dram.pipeline_telemetry() == {
        "sessions": 0,
        "blocks": 0,
        "fallbacks": 1,
    }
    assert allocator.available_size() == 2
    assert store.factor_allocator is allocator


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_double_buffer_reuses_pages_with_exact_factor_payloads():
    allocator, store, dram, factor_d, factor_k, factor_g, conv_inputs = (
        _factor_pools(pages=6, capacity=3, device="cuda")
    )
    hosts = []
    expected = []
    for index in range(3):
        spans = (
            _freeze(allocator, f"cuda-{index}-a", 4),
            _freeze(allocator, f"cuda-{index}-b", 4),
        )
        source = store.publish(spans, adopt_cache_refs=True)
        expected.append(
            tuple(
                torch.cat(
                    tuple(tensor[:, span.page_id] for span in spans), dim=2
                ).clone()
                for tensor in (factor_d, factor_k, factor_g, conv_inputs)
            )
        )
        host = dram.copy_from_hbm(source)
        assert host is not None
        hosts.append(host)
        store.release_cache(source)
    assert allocator.available_size() == 6

    session = dram.begin_staging_session()
    assert session is not None and session.is_async
    actual = []
    try:
        session.enqueue(hosts[0], 0)
        session.enqueue(hosts[1], 1)
        for index, host in enumerate(hosts):
            buffer_index = index % 2
            staged = session.wait(host, buffer_index)
            actual.append(
                tuple(
                    torch.cat(
                        tuple(
                            tensor[:, span.page_id, :, : span.length]
                            for span in staged.spans
                        ),
                        dim=2,
                    ).clone()
                    for tensor in (factor_d, factor_k, factor_g, conv_inputs)
                )
            )
            session.mark_consumed(buffer_index)
            if index + 2 < len(hosts):
                session.enqueue(hosts[index + 2], buffer_index)
    finally:
        session.close()
    for actual_block, expected_block in zip(actual, expected):
        for actual_tensor, expected_tensor in zip(actual_block, expected_block):
            torch.testing.assert_close(actual_tensor, expected_tensor)
    for host in hosts:
        dram.release_cache(host)
    assert allocator.available_size() == 6


def test_factor_block_uses_registered_hicache_transfer_without_flattening_pages():
    allocator, store, dram, *_ = _factor_pools()
    controller = _DirectTransferController()
    dram.attach_hicache(controller)
    dram.attach_hicache(controller)
    assert set(controller.entries) == {PoolName.REPLAYSSM_PREFIX_FACTOR}

    spans = (_freeze(allocator, "first", 4), _freeze(allocator, "second", 4))
    source = store.publish(spans, adopt_cache_refs=True)
    host = dram.copy_from_hbm(source)
    assert host is not None
    backup, to_host = controller.transfers[-1]
    assert to_host
    assert backup.host_indices.tolist() == [dram.storage_index(host)]
    assert backup.device_indices.tolist() == [span.page_id for span in spans]

    store.release_cache(source)
    dram.acquire(host)
    dram.release_cache(host)
    staged = dram.stage_to_hbm(host)
    assert staged is not None
    load, to_host = controller.transfers[-1]
    assert not to_host
    assert load.host_indices.tolist() == [dram.storage_index(host)]
    assert len(load.device_indices) == 2
    store.release_cache(staged)
    dram.release_reader(host)
    assert dram.available_size() == 2


def test_failed_hicache_transfer_does_not_publish_or_leak_reserved_replica():
    allocator, _, _, factor_d, factor_k, factor_g, conv_inputs = _factor_pools()
    temporal = torch.randn(1, 3, 2, 3, 4)
    conv = [torch.randn(1, 3, 5, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=8,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=temporal,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        dram_state_capacity=1,
        dram_factor_capacity=1,
    )
    controller = _DirectTransferController()
    assert runtime.attach_hicache(controller)
    assert set(controller.entries) == {
        PoolName.REPLAYSSM_PREFIX_STATE,
        PoolName.REPLAYSSM_PREFIX_FACTOR,
    }
    compatibility = ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )
    node = ReplaySSMLogicalNodeId("failure", "node-8", 8)
    assert (
        runtime.capture_state(node=node, compatibility=compatibility, active_slot=1)
        is not None
    )
    desired = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="failure",
        compatibility=compatibility,
        block=ReplaySSMPrefixBlockConfig(8),
        state_replicas={node: frozenset({ReplaySSMReplicaTier.DRAM})},
        factor_replicas={},
    )

    controller.fail = True
    with pytest.raises(RuntimeError, match="injected direct transfer failure"):
        runtime.reconcile(desired)
    assert runtime.snapshot().records == ()
    assert runtime._dram_state_pool.available_size() == 1

    controller.fail = False
    assert runtime.reconcile(desired).complete
    assert len(runtime.snapshot().records) == 1


def test_runtime_atomically_realizes_and_migrates_dual_tier_replicas():
    temporal = torch.randn(1, 3, 2, 3, 4)
    conv = [torch.randn(1, 3, 5, 3)]
    allocator, _, _, factor_d, factor_k, factor_g, conv_inputs = _factor_pools()
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=8,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=temporal,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        dram_state_capacity=1,
        dram_factor_capacity=1,
    )
    compatibility = ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )
    root = ReplaySSMLogicalNodeId("tiered", "root", 0)
    node = ReplaySSMLogicalNodeId("tiered", "node-8", 8)
    edge = ReplaySSMLogicalEdgeId(root, node)
    assert (
        runtime.capture_state(node=node, compatibility=compatibility, active_slot=1)
        is not None
    )
    spans = (_freeze(allocator, "block-a", 4), _freeze(allocator, "block-b", 4))
    runtime.offer_factor_block(
        edge=edge,
        compatibility=compatibility,
        spans=spans,
        adopt_cache_refs=True,
    )

    def layout(epoch, tiers):
        return ReplaySSMDesiredLayout(
            epoch=epoch,
            namespace="tiered",
            compatibility=compatibility,
            block=ReplaySSMPrefixBlockConfig(8),
            state_replicas={node: frozenset(tiers)},
            factor_replicas={edge: frozenset(tiers)},
        )

    assert runtime.reconcile(
        layout(1, {ReplaySSMReplicaTier.HBM, ReplaySSMReplicaTier.DRAM})
    ).complete
    assert {record.handle.tier for record in runtime.snapshot().records} == {
        ReplaySSMReplicaTier.HBM,
        ReplaySSMReplicaTier.DRAM,
    }
    assert len(runtime.snapshot().records) == 4

    assert runtime.reconcile(layout(2, {ReplaySSMReplicaTier.DRAM})).complete
    assert {record.handle.tier for record in runtime.snapshot().records} == {
        ReplaySSMReplicaTier.DRAM
    }
    assert allocator.available_size() == 4

    assert runtime.reconcile(layout(3, {ReplaySSMReplicaTier.HBM})).complete
    assert {record.handle.tier for record in runtime.snapshot().records} == {
        ReplaySSMReplicaTier.HBM
    }
    assert allocator.available_size() == 2

    empty = ReplaySSMDesiredLayout(
        epoch=4,
        namespace="tiered",
        compatibility=compatibility,
        block=ReplaySSMPrefixBlockConfig(8),
        state_replicas={},
        factor_replicas={},
    )
    assert runtime.reconcile(empty).complete
    assert runtime.snapshot().records == ()
    assert allocator.available_size() == 4


def test_dram_factor_restore_uses_temporary_hbm_staging_and_keeps_host_replica():
    allocator, _, _, factor_d, factor_k, factor_g, conv_inputs = _factor_pools()
    temporal = torch.zeros(1, 3, 2, 3, 4)
    conv = [torch.zeros(1, 3, 5, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=8,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=temporal,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        dram_state_capacity=1,
        dram_factor_capacity=1,
    )
    compatibility = ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )
    root = ReplaySSMLogicalNodeId("dram-restore", "root", 0)
    target = ReplaySSMLogicalNodeId("dram-restore", "target", 8)
    edge = ReplaySSMLogicalEdgeId(root, target)
    spans = (_freeze(allocator, "restore-a", 4), _freeze(allocator, "restore-b", 4))
    expected_conv = torch.cat(
        tuple(conv_inputs[:, span.page_id] for span in spans), dim=-1
    )[..., -3:]
    runtime.offer_factor_block(
        edge=edge,
        compatibility=compatibility,
        spans=spans,
        adopt_cache_refs=True,
    )
    desired = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="dram-restore",
        compatibility=compatibility,
        block=ReplaySSMPrefixBlockConfig(8),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.DRAM})},
    )
    assert runtime.reconcile(desired).complete
    assert allocator.available_size() == 4

    def fold(**kwargs):
        for state_index, page, offset, length in zip(
            kwargs["state_indices"].tolist(),
            kwargs["factor_page_indices"].tolist(),
            kwargs["factor_offsets"].tolist(),
            kwargs["factor_lengths"].tolist(),
        ):
            kwargs["checkpoint_state"][:, state_index].add_(
                kwargs["d_cache"][:, page, :, offset : offset + length].sum()
            )

    runtime._executor._factor_fold = fold
    execution = runtime.compile_restore(
        root=root,
        edges=(edge,),
        compatibility=compatibility,
        costs=ReplaySSMRestoreCosts(0.1, 0.5, 0.2, 0.4, 2.0),
    )
    result = runtime.execute_restore(
        execution,
        active_slot=1,
        recompute=object(),
    )
    measurements = runtime.drain_restore_measurements()
    execution.release()
    assert result.factor_blocks == 1
    assert len(measurements) == 1
    assert measurements[0].factor_dram_blocks == 1
    assert measurements[0].factor_hbm_blocks == 0
    assert measurements[0].actual_ms >= 0
    torch.testing.assert_close(conv[0][:, 1], expected_conv)
    assert allocator.available_size() == 4
    assert len(runtime.snapshot().records) == 1
    assert runtime.snapshot().records[0].handle.tier == ReplaySSMReplicaTier.DRAM


@pytest.mark.parametrize(
    ("enable_pipeline", "expected_sessions", "expected_fallbacks"),
    [(True, 1, 0), (False, 0, 1)],
)
def test_consecutive_dram_factors_pipeline_and_fallback_are_leak_free(
    enable_pipeline, expected_sessions, expected_fallbacks
):
    pages = 8
    allocator, _, _, factor_d, factor_k, factor_g, conv_inputs = _factor_pools(
        pages=pages
    )
    temporal = torch.zeros(1, 3, 2, 3, 4)
    conv = [torch.zeros(1, 3, 5, 3)]
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=8,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=temporal,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
        dram_state_capacity=1,
        dram_factor_capacity=3,
        enable_dram_factor_pipeline=enable_pipeline,
    )
    compatibility = ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )
    nodes = tuple(
        ReplaySSMLogicalNodeId("pipeline", f"node-{length}", length)
        for length in (0, 8, 16, 24)
    )
    edges = tuple(
        ReplaySSMLogicalEdgeId(nodes[index], nodes[index + 1])
        for index in range(3)
    )
    for index, edge in enumerate(edges, start=1):
        spans = (
            _freeze(allocator, f"pipeline-{index}-a", 4),
            _freeze(allocator, f"pipeline-{index}-b", 4),
        )
        for span in spans:
            factor_d[:, span.page_id].fill_(index)
        runtime.offer_factor_block(
            edge=edge,
            compatibility=compatibility,
            spans=spans,
            adopt_cache_refs=True,
        )
    desired = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="pipeline",
        compatibility=compatibility,
        block=ReplaySSMPrefixBlockConfig(8),
        state_replicas={},
        factor_replicas={
            edge: frozenset({ReplaySSMReplicaTier.DRAM}) for edge in edges
        },
    )
    assert runtime.reconcile(desired).complete
    assert allocator.available_size() == pages

    def fold(**kwargs):
        for state_index, page, offset, length in zip(
            kwargs["state_indices"].tolist(),
            kwargs["factor_page_indices"].tolist(),
            kwargs["factor_offsets"].tolist(),
            kwargs["factor_lengths"].tolist(),
        ):
            kwargs["checkpoint_state"][:, state_index].add_(
                kwargs["d_cache"][:, page, :, offset : offset + length].sum()
            )

    runtime._executor._factor_fold = fold
    execution = runtime.compile_restore(
        root=nodes[0],
        edges=edges,
        compatibility=compatibility,
        costs=ReplaySSMRestoreCosts(0.1, 0.5, 0.2, 0.4, 2.0),
    )
    result = runtime.execute_restore(
        execution,
        active_slot=1,
        recompute=object(),
    )
    execution.release()
    assert result.factor_blocks == 3
    assert result.factor_tokens == 24
    telemetry = runtime.telemetry()
    assert telemetry.dram_factor_pipeline_sessions == expected_sessions
    assert telemetry.dram_factor_pipeline_blocks == (3 if enable_pipeline else 0)
    assert telemetry.dram_factor_pipeline_fallbacks == expected_fallbacks
    assert allocator.available_size() == pages
