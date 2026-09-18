"""Fuse decode convolution-history writes without materializing gathered windows."""

import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.replayssm_paged_access import page_offset, page_offsets, storage_tensor


@triton.jit
def _capture_decode_conv(
    raw, conv, logical_conv, inputs, base, input_map, base_map,
    pages, positions, indices, logical_indices, logical_mask,
    R0:tl.constexpr,R1:tl.constexpr,C0:tl.constexpr,C1:tl.constexpr,C2:tl.constexpr,
    L0:tl.constexpr,L1:tl.constexpr,L2:tl.constexpr,
    I0:tl.constexpr,I1:tl.constexpr,I2:tl.constexpr,B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,
    WIDTH:tl.constexpr,WINDOW:tl.constexpr,LENGTH:tl.constexpr,PAGES:tl.constexpr,
    MAPPED_I:tl.constexpr,MAPPED_B:tl.constexpr,LOGICAL:tl.constexpr,BLOCK:tl.constexpr,
):
    row = tl.program_id(1)
    page = tl.minimum(tl.maximum(tl.load(pages+row).to(tl.int64),0),PAGES-1)
    position = tl.minimum(tl.maximum(tl.load(positions+row),0),LENGTH-1)
    column = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value = tl.load(raw+row*R0+column*R1,column<WIDTH,other=0)
    tl.store(inputs+page_offset(input_map,page,I0,MAPPED_I)+column*I1+position*I2,value,column<WIDTH)
    if position == 0:
        slot = tl.maximum(tl.load(indices+row).to(tl.int64),0)
        use_logical = False
        if LOGICAL:
            use_logical = tl.load(logical_mask+row)
            logical_slot = tl.load(logical_indices+row).to(tl.int64)
        for offset in range(WINDOW):
            current = tl.load(conv+slot*C0+column*C1+offset*C2,(column<WIDTH)&(~use_logical),other=0)
            if LOGICAL:
                other = tl.load(logical_conv+logical_slot*L0+column*L1+offset*L2,(column<WIDTH)&use_logical,other=0)
                current = tl.where(use_logical,other,current)
            tl.store(base+page_offset(base_map,page,B0,MAPPED_B)+column*B1+offset*B2,current,column<WIDTH)


def capture_decode_conv(*,layer_cache,raw_mixed_qkv,page_indices,write_pos,conv_states,conv_indices,
                        logical_conv_states=None,logical_conv_indices=None,logical_mask=None):
    inputs,base = layer_cache.replayssm_conv_inputs,layer_cache.replayssm_base_conv
    logical = logical_mask is not None
    if logical and (logical_conv_states is None or logical_conv_indices is None):
        raise ValueError("logical conv capture requires state and indices")
    raw = raw_mixed_qkv
    alternate = logical_conv_states if logical else conv_states
    _capture_decode_conv[(triton.cdiv(raw.shape[1],256),raw.shape[0])](
        raw,conv_states,alternate,storage_tensor(inputs),storage_tensor(base),page_offsets(inputs),page_offsets(base),
        page_indices,write_pos,conv_indices,logical_conv_indices if logical else conv_indices,
        logical_mask if logical else conv_indices,
        *raw.stride(),*conv_states.stride(),*alternate.stride(),*inputs.stride(),*base.stride(),
        WIDTH=raw.shape[1],WINDOW=base.shape[2],LENGTH=inputs.shape[2],PAGES=inputs.shape[0],
        MAPPED_I=page_offsets(inputs) is not None,MAPPED_B=page_offsets(base) is not None,LOGICAL=logical,BLOCK=256,
    )
