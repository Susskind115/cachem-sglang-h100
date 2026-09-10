"""Address-table access shared by paged prefix capture and restore kernels."""

import triton
import triton.language as tl


def storage_tensor(value):
    return getattr(value, "storage_tensor", value)


def page_offsets(value):
    return getattr(value, "page_offsets", None)


@triton.jit
def page_offset(table, page, stride, INDIRECT: tl.constexpr, ALIGN: tl.constexpr = 1):
    if INDIRECT:
        return tl.multiple_of(tl.load(table + tl.maximum(page, 0)).to(tl.int64), ALIGN)
    return page.to(tl.int64) * stride


@triton.jit
def copy_layers_kernel(
    src,
    dst,
    src_map,
    dst_map,
    source_slot,
    destination_slot,
    SRC_LAYER: tl.constexpr,
    SRC_SLOT: tl.constexpr,
    DST_LAYER: tl.constexpr,
    DST_SLOT: tl.constexpr,
    SRC_PAGES: tl.constexpr,
    DST_PAGES: tl.constexpr,
    SRC_MAPPED: tl.constexpr,
    DST_MAPPED: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if SRC_MAPPED:
        source = tl.load(src_map + layer * SRC_PAGES + source_slot).to(tl.int64)
    else:
        source = layer * SRC_LAYER + source_slot * SRC_SLOT
    if DST_MAPPED:
        destination = tl.load(dst_map + layer * DST_PAGES + destination_slot).to(
            tl.int64
        )
    else:
        destination = layer * DST_LAYER + destination_slot * DST_SLOT
    value = tl.load(src + source + index, index < ELEMENTS, other=0)
    tl.store(dst + destination + index, value, index < ELEMENTS)


@triton.jit
def gather_pages_kernel(
    src,
    offsets,
    pages,
    dst,
    ROW_ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    page = tl.load(pages + row).to(tl.int64)
    offset = tl.load(offsets + page).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + offset + index, index < ROW_ELEMENTS, other=0)
    tl.store(dst + row * ROW_ELEMENTS + index, value, index < ROW_ELEMENTS)


@triton.jit
def scatter_pages_kernel(
    src,
    offsets,
    pages,
    dst,
    ROW_ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    page = tl.load(pages + row).to(tl.int64)
    offset = tl.load(offsets + page).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + row * ROW_ELEMENTS + index, index < ROW_ELEMENTS, other=0)
    tl.store(dst + offset + index, value, index < ROW_ELEMENTS)


@triton.jit
def scatter_columns_kernel(
    src,
    offsets,
    pages,
    columns,
    dst,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    SRC_ROW: tl.constexpr,
    SRC_CHANNEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    page = tl.load(pages + row).to(tl.int64)
    column = tl.load(columns + row).to(tl.int64)
    offset = tl.load(offsets + page).to(tl.int64)
    channel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(
        src + row * SRC_ROW + channel * SRC_CHANNEL, channel < CHANNELS, other=0
    )
    tl.store(dst + offset + channel * WIDTH + column, value, channel < CHANNELS)


@triton.jit
def copy_tail_layers_kernel(
    src,
    offsets,
    dst,
    page,
    slot,
    tail_start,
    PAGES: tl.constexpr,
    CHANNELS: tl.constexpr,
    SOURCE_WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    DST_LAYER: tl.constexpr,
    DST_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = tl.load(offsets + layer * PAGES + page).to(tl.int64)
    channel, column = index // WINDOW, index % WINDOW
    value = tl.load(
        src + offset + channel * SOURCE_WIDTH + tail_start + column,
        channel < CHANNELS,
        other=0,
    )
    tl.store(
        dst + layer * DST_LAYER + slot * DST_SLOT + index, value, channel < CHANNELS
    )
