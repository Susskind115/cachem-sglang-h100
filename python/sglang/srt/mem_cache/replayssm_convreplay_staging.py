"""Fused broadcast of one materialized ConvReplay State to active slots."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_BLOCK = 1024


@triton.jit
def _broadcast_state_to_slots_kernel(
    src,
    dst,
    dst_slots,
    src_layer_stride,
    dst_layer_stride,
    dst_slot_stride,
    ELEM_PER_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    block = tl.program_id(2).to(tl.int64)
    slot = tl.load(dst_slots + request).to(tl.int64)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < ELEM_PER_SLOT
    values = tl.load(src + layer * src_layer_stride + offsets, mask=mask)
    tl.store(
        dst + layer * dst_layer_stride + slot * dst_slot_stride + offsets,
        values,
        mask=mask,
    )


def broadcast_state_to_slots(
    destination: torch.Tensor,
    source: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Broadcast one contiguous per-layer State into multiple pool slots."""
    if source.ndim < 2 or destination.ndim != source.ndim + 1:
        raise ValueError("ConvReplay staging tensor ranks are incompatible")
    if destination.shape[0] != source.shape[0]:
        raise ValueError("ConvReplay staging layer dimensions do not match")
    if tuple(destination.shape[2:]) != tuple(source.shape[1:]):
        raise ValueError("ConvReplay staging trailing dimensions do not match")
    if slots.ndim != 1 or slots.numel() == 0:
        raise ValueError("ConvReplay staging slots must be non-empty and 1D")
    if destination.device != source.device or destination.device != slots.device:
        raise ValueError("ConvReplay staging tensors must share one device")

    if not destination.is_cuda:
        for slot in slots.tolist():
            destination[:, int(slot)].copy_(source)
        return
    if not destination.is_contiguous() or not source.is_contiguous():
        raise ValueError("ConvReplay fused staging requires contiguous tensors")

    slots = slots.to(torch.int64).contiguous()
    elements = source.numel() // source.shape[0]
    grid = (
        slots.numel(),
        source.shape[0],
        triton.cdiv(elements, _BLOCK),
    )
    _broadcast_state_to_slots_kernel[grid](
        source,
        destination,
        slots,
        source.stride(0),
        destination.stride(0),
        destination.stride(1),
        ELEM_PER_SLOT=elements,
        BLOCK=_BLOCK,
    )
