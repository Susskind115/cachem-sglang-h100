"""Experimental K=V=128 GDN state recurrence across Factor and suffix.

The Factor descriptors point to GPU intermediates derived by direct page reads.
The two canonical prefix segments retain their own chunk boundaries. Prefix
queries/outputs are absent; only suffix checkpoints and innovations are stored.
"""

# Adapted from sglang/kernels/ops/attention/fla/chunk_delta_h.py.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.

import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.op import exp, safe_exp


@triton.jit
def fused_factor_suffix_h(
    Source, SourceRows, Segments, SK, SW, SU, SG, Checkpoints, NewV, Final,
    PrefixDebug, H: tl.constexpr, HK: tl.constexpr, S: tl.constexpr,
    BV: tl.constexpr = 32, DEBUG: tl.constexpr = False,
):
    tile, nh = tl.program_id(0), tl.program_id(1)
    seq, head = nh // H, nh % H
    source_row = tl.load(SourceRows + seq)
    source = Source + (source_row * H + head) * 128 * 128
    p0 = tl.make_block_ptr(source, (128,128),(128,1),(tile*BV,0),(BV,64),(1,0))
    p1 = tl.make_block_ptr(source, (128,128),(128,1),(tile*BV,64),(BV,64),(1,0))
    h0 = tl.load(p0,boundary_check=(0,1)).to(tl.float32)
    h1 = tl.load(p1,boundary_check=(0,1)).to(tl.float32)
    for stage in tl.static_range(3):
        if stage < 2:
            meta = Segments + (seq*2+stage)*5
            k = tl.load(meta).to(tl.pointer_type(tl.bfloat16))
            w = tl.load(meta+1).to(tl.pointer_type(tl.bfloat16))
            u = tl.load(meta+2).to(tl.pointer_type(tl.bfloat16))
            g = tl.load(meta+3).to(tl.pointer_type(tl.float32))
            length = tl.load(meta+4).to(tl.int32)
        else:
            k = SK + seq*S*HK*128
            w = SW + seq*S*H*128
            u = SU + seq*S*H*128
            g = SG + seq*S*H
            length = S
        k += (head // (H//HK))*128
        w += head*128
        u += head*128
        g += head
        for chunk in range(tl.cdiv(length,64)):
            if stage == 2:
                hp = Checkpoints + ((seq*tl.cdiv(S,64)+chunk)*H+head)*128*128
                checkpoint_a = tl.make_block_ptr(hp,(128,128),(128,1),(tile*BV,0),(BV,64),(1,0))
                checkpoint_b = tl.make_block_ptr(hp,(128,128),(128,1),(tile*BV,64),(BV,64),(1,0))
                tl.store(checkpoint_a,h0.to(checkpoint_a.dtype.element_ty),boundary_check=(0,1))
                tl.store(checkpoint_b,h1.to(checkpoint_b.dtype.element_ty),boundary_check=(0,1))
            wp = tl.make_block_ptr(w,(length,128),(H*128,1),(chunk*64,0),(64,64),(1,0))
            bw = tl.load(wp,boundary_check=(0,1))
            delta = tl.dot(bw,tl.trans(h0).to(bw.dtype))
            wp = tl.make_block_ptr(w,(length,128),(H*128,1),(chunk*64,64),(64,64),(1,0))
            bw = tl.load(wp,boundary_check=(0,1))
            delta += tl.dot(bw,tl.trans(h1).to(bw.dtype))
            up = tl.make_block_ptr(u,(length,128),(H*128,1),(chunk*64,tile*BV),(64,BV),(1,0))
            delta = tl.load(up,boundary_check=(0,1)) - delta
            if stage == 2:
                vp = tl.make_block_ptr(NewV+(seq*S*H+head)*128,(S,128),(H*128,1),
                    (chunk*64,tile*BV),(64,BV),(1,0))
                tl.store(vp,delta.to(vp.dtype.element_ty),boundary_check=(0,1))
            last = min((chunk+1)*64,length)-1
            last_g = tl.load(g+last*H)
            gp = tl.make_block_ptr(g,(length,),(H,),(chunk*64,),(64,),(0,))
            gg = tl.load(gp,boundary_check=(0,))
            delta = delta * safe_exp(last_g-gg)[:,None]
            decay = exp(last_g)
            h0 = h0*decay
            h1 = h1*decay
            delta = delta.to(k.dtype.element_ty)
            kp = tl.make_block_ptr(k,(128,length),(1,HK*128),(0,chunk*64),(64,64),(0,1))
            kk = tl.load(kp,boundary_check=(0,1))
            h0 += tl.trans(tl.dot(kk,delta))
            kp = tl.make_block_ptr(k,(128,length),(1,HK*128),(64,chunk*64),(64,64),(0,1))
            kk = tl.load(kp,boundary_check=(0,1))
            h1 += tl.trans(tl.dot(kk,delta))
        if DEBUG and stage == 1:
            out = PrefixDebug + (seq*H+head)*128*128
            debug_a = tl.make_block_ptr(out,(128,128),(128,1),(tile*BV,0),(BV,64),(1,0))
            debug_b = tl.make_block_ptr(out,(128,128),(128,1),(tile*BV,64),(BV,64),(1,0))
            tl.store(debug_a,h0,boundary_check=(0,1))
            tl.store(debug_b,h1,boundary_check=(0,1))
    out = Final + (seq*H+head)*128*128
    a = tl.make_block_ptr(out,(128,128),(128,1),(tile*BV,0),(BV,64),(1,0))
    b = tl.make_block_ptr(out,(128,128),(128,1),(tile*BV,64),(BV,64),(1,0))
    tl.store(a,h0,boundary_check=(0,1))
    tl.store(b,h1,boundary_check=(0,1))
