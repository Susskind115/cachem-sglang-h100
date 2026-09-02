import pytest
import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan
from sglang.srt.mem_cache.replayssm_recovery_bundle import ReplaySSMCheckpointRef
from sglang.srt.mem_cache.replayssm_virtual_state import (
    ReplaySSMConvRecoveryDescriptor,
    ReplaySSMConvRecoveryKind,
    ReplaySSMVirtualStateDescriptor,
    ReplaySSMVirtualStateStore,
    ReplaySSMVirtualStateTable,
    extend_replayssm_virtual_state,
    reconstruct_replayssm_conv_window,
    slice_replayssm_factor_spans,
    split_replayssm_virtual_state,
)


def _span(page: int, offset: int, length: int) -> ReplaySSMFactorSpan:
    return ReplaySSMFactorSpan(
        page_id=page, generation=page + 10, offset=offset, length=length
    )


def test_conv_window_recovery_is_exact_at_every_split_offset():
    base = torch.arange(2 * 5 * 3, dtype=torch.bfloat16).reshape(2, 5, 3)
    raw = (100 + torch.arange(2 * 5 * 7)).to(torch.bfloat16).reshape(2, 5, 7)
    history = torch.cat((base, raw), dim=-1)

    for split_offset in range(raw.shape[-1] + 1):
        recovered = reconstruct_replayssm_conv_window(
            base_conv=base, raw_inputs=raw, split_offset=split_offset
        )
        expected = history[..., split_offset : split_offset + base.shape[-1]]
        assert torch.equal(recovered, expected)


def test_conv_recovery_descriptor_requires_one_exact_representation():
    snapshot = ReplaySSMConvRecoveryDescriptor(
        kind=ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT,
        window_length=3,
        snapshot_slot=4,
        snapshot_generation=7,
    )
    assert snapshot.input_spans == ()

    base_window = ReplaySSMConvRecoveryDescriptor(
        kind=ReplaySSMConvRecoveryKind.BASE_WINDOW,
        window_length=3,
        base_conv_slot=2,
        base_conv_generation=9,
        base_tail_length=1,
        input_spans=(_span(5, 3, 2),),
    )
    assert base_window.base_tail_length == 1

    with pytest.raises(ValueError, match="fill the recovery window"):
        ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.BASE_WINDOW,
            window_length=3,
            base_conv_slot=2,
            base_conv_generation=9,
            base_tail_length=1,
            input_spans=(_span(5, 3, 1),),
        )


def test_virtual_state_table_maps_stable_ids_to_fixed_device_rows():
    table = ReplaySSMVirtualStateTable(capacity=2, max_factor_spans=3)
    checkpoint = ReplaySSMCheckpointRef(slot_id=6, generation=4)
    descriptor = ReplaySSMVirtualStateDescriptor(
        checkpoint=checkpoint,
        factor_spans=(_span(8, 2, 5), _span(9, 0, 4)),
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.BASE_WINDOW,
            window_length=3,
            input_spans=(_span(9, 1, 3),),
        ),
        pending_len=9,
        logical_seq_len=109,
    )
    handle = table.publish(descriptor)
    assert handle is not None
    assert table.resolve(handle) == descriptor
    assert table.ref_counts(handle) == (1, 0)

    rows = table.describe_many([handle], device="cpu")
    assert rows.checkpoint_slots.tolist() == [6]
    assert rows.factor_page_ids.tolist() == [[8, 9, 0]]
    assert rows.factor_offsets.tolist() == [[2, 0, 0]]
    assert rows.factor_lengths.tolist() == [[5, 4, 0]]
    assert rows.factor_counts.tolist() == [2]
    assert rows.conv_kinds.tolist() == [ReplaySSMConvRecoveryKind.BASE_WINDOW]
    assert rows.conv_snapshot_slots.tolist() == [0]
    assert rows.conv_base_slots.tolist() == [0]
    assert rows.conv_base_tail_lengths.tolist() == [0]
    assert rows.pending_lengths.tolist() == [9]
    assert rows.logical_seq_lengths.tolist() == [109]

    table.acquire(handle)
    table.release_cache(handle)
    assert table.is_live(handle)
    assert table.resolve(handle, allow_orphan=True) == descriptor
    table.release_reader(handle)
    assert not table.is_live(handle)

    replacement = table.publish(descriptor)
    assert replacement is not None
    assert replacement.object_id == handle.object_id
    assert replacement.generation != handle.generation
    with pytest.raises(ValueError, match="stale"):
        table.resolve(handle)


def test_virtual_state_snapshot_reports_unique_page_union_and_partial_spans():
    store = ReplaySSMVirtualStateStore(
        capacity=3,
        max_factor_spans=2,
        bundle_pool=None,
        factor_allocator=None,
    )
    checkpoint = ReplaySSMCheckpointRef(slot_id=6, generation=4)
    first = ReplaySSMVirtualStateDescriptor(
        checkpoint=checkpoint,
        factor_spans=(_span(8, 0, 7),),
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.BASE_WINDOW,
            window_length=3,
            input_spans=(_span(8, 4, 3),),
        ),
        pending_len=7,
        logical_seq_len=71,
    )
    second = ReplaySSMVirtualStateDescriptor(
        checkpoint=checkpoint,
        factor_spans=(_span(8, 0, 11), _span(9, 2, 3)),
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT,
            window_length=3,
            snapshot_slot=4,
            snapshot_generation=7,
        ),
        pending_len=14,
        logical_seq_len=78,
    )
    first_handle = store.table.publish(first)
    second_handle = store.table.publish(second)
    assert first_handle is not None and second_handle is not None
    store.table.acquire(second_handle)

    snapshot = store.table.snapshot()
    telemetry = store.physical_telemetry(factor_page_tokens=16)

    assert len(snapshot) == 2
    assert {record.handle for record in snapshot} == {first_handle, second_handle}
    assert telemetry.logical_states == 2
    assert telemetry.cache_refs == 2
    assert telemetry.reader_refs == 1
    assert telemetry.factor_span_refs == 3
    assert telemetry.shared_factor_span_refs == 1
    assert telemetry.unique_factor_pages == 2
    assert telemetry.logical_factor_tokens == 21
    assert telemetry.used_factor_slots == 14
    assert telemetry.physical_factor_slots == 32
    assert telemetry.factor_page_utilization == pytest.approx(14 / 32)
    assert telemetry.partial_span_refs == 3
    assert telemetry.multi_span_states == 1
    assert telemetry.endpoint_snapshot_states == 1
    assert telemetry.base_window_states == 1


def test_factor_chain_slice_changes_only_descriptors():
    spans = (_span(3, 4, 5), _span(7, 1, 6))
    sliced = slice_replayssm_factor_spans(spans, start=3, length=6)
    assert sliced == (_span(3, 7, 2), _span(7, 1, 4))
    assert spans == (_span(3, 4, 5), _span(7, 1, 6))


def test_virtual_state_extension_builds_multi_page_endpoint_without_copy():
    descriptor = ReplaySSMVirtualStateDescriptor(
        checkpoint=ReplaySSMCheckpointRef(slot_id=2, generation=8),
        factor_spans=(_span(3, 5, 2),),
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.BASE_WINDOW,
            window_length=3,
            base_conv_slot=3,
            base_conv_generation=13,
            base_tail_length=1,
            input_spans=(_span(3, 5, 2),),
        ),
        pending_len=2,
        logical_seq_len=102,
    )
    tail = _span(9, 2, 2)

    extended = extend_replayssm_virtual_state(descriptor, tail_span=tail)

    assert extended.factor_spans == (_span(3, 5, 2), tail)
    assert extended.pending_len == 4
    assert extended.logical_seq_len == 104
    assert extended.conv_recovery.kind == ReplaySSMConvRecoveryKind.BASE_WINDOW
    assert extended.conv_recovery.base_tail_length == 0
    assert extended.conv_recovery.input_spans == (
        _span(3, 6, 1),
        _span(9, 2, 2),
    )
    assert descriptor.factor_spans == (_span(3, 5, 2),)


@pytest.mark.parametrize(
    ("prefix_pending_len", "base_tail", "input_offset", "input_length"),
    [
        (1, 2, 0, 1),
        (2, 1, 0, 2),
        (3, 0, 0, 3),
        (6, 0, 3, 3),
        (10, 0, 7, 3),
    ],
)
def test_virtual_state_split_builds_exact_zero_copy_conv_descriptor(
    prefix_pending_len: int,
    base_tail: int,
    input_offset: int,
    input_length: int,
):
    span = _span(5, 0, 10)
    descriptor = ReplaySSMVirtualStateDescriptor(
        checkpoint=ReplaySSMCheckpointRef(slot_id=2, generation=8),
        factor_spans=(span,),
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT,
            window_length=3,
            snapshot_slot=4,
            snapshot_generation=6,
        ),
        pending_len=10,
        logical_seq_len=74,
    )
    split = split_replayssm_virtual_state(
        descriptor, prefix_pending_len=prefix_pending_len
    )

    assert split.factor_payload_copy_bytes == 0
    assert split.child is descriptor
    assert split.prefix.factor_spans == (_span(5, 0, prefix_pending_len),)
    assert split.prefix.logical_seq_len == 64 + prefix_pending_len
    assert split.prefix.conv_recovery.kind == ReplaySSMConvRecoveryKind.BASE_WINDOW
    assert split.prefix.conv_recovery.base_tail_length == base_tail
    assert split.prefix.conv_recovery.input_spans == (
        _span(5, input_offset, input_length),
    )
    assert split.prefix.conv_recovery.base_conv_slot == (5 if base_tail else None)


def test_virtual_state_split_can_publish_checkpoint_only_prefix():
    span = _span(5, 0, 1)
    descriptor = ReplaySSMVirtualStateDescriptor(
        checkpoint=ReplaySSMCheckpointRef(slot_id=2, generation=8),
        factor_spans=(span,),
        conv_recovery=ReplaySSMConvRecoveryDescriptor(
            kind=ReplaySSMConvRecoveryKind.ENDPOINT_SNAPSHOT,
            window_length=3,
            snapshot_slot=4,
            snapshot_generation=6,
        ),
        pending_len=1,
        logical_seq_len=208,
    )

    prefix = split_replayssm_virtual_state(
        descriptor, prefix_pending_len=0
    ).prefix

    assert prefix.factor_spans == ()
    assert prefix.pending_len == 0
    assert prefix.logical_seq_len == 207
    assert prefix.conv_recovery.kind == ReplaySSMConvRecoveryKind.BASE_WINDOW
    assert prefix.conv_recovery.base_conv_slot == span.page_id
    assert prefix.conv_recovery.base_conv_generation == span.generation
    assert prefix.conv_recovery.base_tail_length == 3
    assert prefix.conv_recovery.input_spans == ()


def test_conv_capture_uses_dynamic_page_and_position_metadata():
    from types import SimpleNamespace

    from sglang.srt.layers.attention.linear.gdn_backend import (
        _capture_replayssm_conv_decode,
        _capture_replayssm_conv_packed,
    )

    conv_inputs = torch.zeros(4, 5, 6)
    base_conv = torch.full((4, 5, 3), -1.0)
    layer_cache = SimpleNamespace(
        replayssm_conv_inputs=conv_inputs,
        replayssm_base_conv=base_conv,
    )
    conv_states = torch.arange(4 * 5 * 3, dtype=torch.float32).reshape(4, 5, 3)
    raw_decode = torch.arange(2 * 5, dtype=torch.float32).reshape(2, 5)
    _capture_replayssm_conv_decode(
        layer_cache=layer_cache,
        raw_mixed_qkv=raw_decode,
        page_indices=torch.tensor([1, 2], dtype=torch.int32),
        write_pos=torch.tensor([0, 2], dtype=torch.int32),
        conv_states=conv_states,
        conv_indices=torch.tensor([3, 1], dtype=torch.int32),
    )
    torch.testing.assert_close(conv_inputs[1, :, 0], raw_decode[0])
    torch.testing.assert_close(conv_inputs[2, :, 2], raw_decode[1])
    torch.testing.assert_close(base_conv[1], conv_states[3])
    assert torch.equal(base_conv[2], torch.full((5, 3), -1.0))

    raw_packed = 100 + torch.arange(4 * 5, dtype=torch.float32).reshape(4, 5)
    _capture_replayssm_conv_packed(
        layer_cache=layer_cache,
        raw_mixed_qkv=raw_packed,
        page_indices=torch.tensor([1, 3], dtype=torch.int32),
        token_indices=torch.tensor([[0, 2], [1, 3]], dtype=torch.int64),
        write_pos=torch.tensor([[1, 0], [2, 1]], dtype=torch.int32),
        conv_states=conv_states,
        conv_indices=torch.tensor([3, 2], dtype=torch.int32),
    )
    torch.testing.assert_close(conv_inputs[1, :, 1], raw_packed[0])
    torch.testing.assert_close(conv_inputs[1, :, 2], raw_packed[1])
    torch.testing.assert_close(conv_inputs[3, :, 0], raw_packed[2])
    torch.testing.assert_close(conv_inputs[3, :, 1], raw_packed[3])
    torch.testing.assert_close(base_conv[1], conv_states[3])
    torch.testing.assert_close(base_conv[3], conv_states[2])


def test_conv_capture_splits_long_prefill_across_factor_pages():
    from types import SimpleNamespace

    from sglang.srt.layers.attention.linear.gdn_backend import (
        _capture_replayssm_conv_packed,
    )

    batch_size, tokens, channels, page_tokens, window = 2, 10, 5, 6, 3
    conv_inputs = torch.zeros(5, channels, page_tokens)
    base_conv = torch.full((5, channels, window), -1.0)
    layer_cache = SimpleNamespace(
        replayssm_conv_inputs=conv_inputs,
        replayssm_base_conv=base_conv,
    )
    conv_states = torch.arange(
        3 * channels * window, dtype=torch.float32
    ).reshape(3, channels, window)
    raw_packed = 100 + torch.arange(
        batch_size * tokens * channels, dtype=torch.float32
    ).reshape(batch_size * tokens, channels)
    token_offsets = torch.arange(tokens, dtype=torch.int64)[:, None]
    token_indices = token_offsets + torch.tensor([[0, tokens]], dtype=torch.int64)
    page_indices = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)

    _capture_replayssm_conv_packed(
        layer_cache=layer_cache,
        raw_mixed_qkv=raw_packed,
        page_indices=page_indices,
        token_indices=token_indices,
        write_pos=token_offsets.expand(-1, batch_size).to(torch.int32),
        conv_states=conv_states,
        conv_indices=torch.tensor([1, 2], dtype=torch.int32),
    )

    torch.testing.assert_close(
        conv_inputs[1, :, :page_tokens], raw_packed[:page_tokens].T
    )
    torch.testing.assert_close(
        conv_inputs[2, :, : tokens - page_tokens], raw_packed[page_tokens:tokens].T
    )
    torch.testing.assert_close(
        conv_inputs[3, :, :page_tokens],
        raw_packed[tokens : tokens + page_tokens].T,
    )
    torch.testing.assert_close(
        conv_inputs[4, :, : tokens - page_tokens],
        raw_packed[tokens + page_tokens :].T,
    )
    torch.testing.assert_close(base_conv[1], conv_states[1])
    torch.testing.assert_close(base_conv[2], raw_packed[page_tokens - window : page_tokens].T)
    torch.testing.assert_close(base_conv[3], conv_states[2])
    torch.testing.assert_close(
        base_conv[4],
        raw_packed[tokens + page_tokens - window : tokens + page_tokens].T,
    )
