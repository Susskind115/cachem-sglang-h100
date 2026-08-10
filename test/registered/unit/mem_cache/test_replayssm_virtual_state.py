import pytest
import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan
from sglang.srt.mem_cache.replayssm_recovery_bundle import ReplaySSMCheckpointRef
from sglang.srt.mem_cache.replayssm_virtual_state import (
    ReplaySSMConvRecoveryDescriptor,
    ReplaySSMConvRecoveryKind,
    ReplaySSMVirtualStateDescriptor,
    ReplaySSMVirtualStateTable,
    reconstruct_replayssm_conv_window,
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
