"""Single-layer differential and timing probe for Factor/suffix state fusion."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import triton
from test_paged_convreplay_restore import fixture,ReplaySSMLogicalNodeId
from fused_factor_suffix_kernel import fused_factor_suffix_h
from sglang.kernels.ops.mamba.convreplay_paged_restore import paged_kv_kernel,endpoint_window_kernel
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
from sglang.srt.model_executor.gdn_convreplay_restore_graph import split_convreplay_restore_segments

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"codex_coding/results/v0.1.20.60/fused_factor_suffix_probe"


def save(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(data,indent=2)+"\n")


class Segment:
    def __init__(self,pool,parent,source,weights,bias,offset,tokens):
        self.pool,self.weights,self.bias,self.t=pool,weights,bias,tokens
        self.h=pool.spec.heads_v
        self.c=pool.spec.conv_dim
        slots=[pool.page_slot(p) for p in parent.pages]
        gates=[pool.gate_slot(p) for p in parent.pages]
        base=pool._conv_windows.window(parent.source_window)
        meta=slots+[0]*(32-len(slots))+gates+[0]*(32-len(gates))
        meta += [source.data_ptr(),base.data_ptr(),offset,tokens,source.stride(0)]
        self.meta=torch.tensor(meta,device="cuda",dtype=torch.int64)
        self.raw_k=torch.empty((1,tokens,self.h//2,128),device="cuda",dtype=torch.bfloat16)
        self.v=torch.empty((1,tokens,self.h,128),device="cuda",dtype=torch.bfloat16)
        self.raw_g=torch.empty((1,tokens,self.h),device="cuda",dtype=torch.float32)
        self.beta=torch.empty_like(self.raw_g)

    def prepare(self):
        paged_kv_kernel[(triton.cdiv(self.t,16),self.h)](
            self.pool.conv_inputs,self.pool.factor_g,self.pool.factor_beta,self.weights,self.bias,
            self.meta,self.raw_k,self.v,self.raw_g,self.beta,
            P=32,LAYERS=1,H=self.h,D=128,C=self.c,WINDOW=3,T=self.t,BT=16,BD=128,num_warps=4)
        self.k=l2norm_fwd(self.raw_k)
        self.g=chunk_local_cumsum(self.raw_g,chunk_size=64)
        self.w,self.u,_=chunk_gated_delta_rule_fwd_intra(k=self.k,v=self.v,g=self.g,beta=self.beta)


class Case:
    def __init__(self,pool,parent,source,weights,bias,length,suffix,batch,sharing):
        self.pool,self.parent,self.source,self.weights,self.bias=pool,parent,source,weights,bias
        self.b,self.s,self.h,self.c=batch,suffix,pool.spec.heads_v,pool.spec.conv_dim
        self.ends=[length]*batch if sharing!="distinct" else list(range(length-batch+1,length+1))
        self.unique=sorted(set(self.ends))
        self.segments={}
        self.paths={}
        for end in self.unique:
            offset=0
            self.paths[end]=[]
            for t in split_convreplay_restore_segments(end):
                key=offset,t
                if key not in self.segments:
                    self.segments[key]=Segment(pool,parent,source,weights,bias,offset,t)
                self.paths[end].append(self.segments[key])
                offset+=t
        self.to_unique=torch.tensor([self.unique.index(e) for e in self.ends],device="cuda",dtype=torch.int64)
        assert source.shape[0]==1 or (sharing=="distinct" and source.shape[0]==batch)
        self.source_rows=(torch.zeros(batch,device="cuda",dtype=torch.int32) if source.shape[0]==1
                          else torch.arange(batch,device="cuda",dtype=torch.int32))
        self.indices=torch.arange(batch,device="cuda",dtype=torch.int32)
        self.prefix_indices=[torch.tensor([i],device="cuda",dtype=torch.int32) for i in range(len(self.unique))]
        self.end_windows=torch.empty((len(self.unique),self.c,3),device="cuda",dtype=torch.bfloat16)
        self.windows=torch.empty((batch,self.c,3),device="cuda",dtype=torch.bfloat16)
        self.starts=torch.arange(0,(batch+1)*suffix,suffix,device="cuda",dtype=torch.int32)
        self.has_initial=torch.ones(batch,device="cuda",dtype=torch.bool)
        self.raw_suffix=torch.randn(batch*suffix,self.c,device="cuda",dtype=torch.bfloat16)*.1
        self.raw_g=-torch.rand(batch,suffix,self.h,device="cuda")*.02
        self.beta=torch.sigmoid(torch.randn(batch,suffix,self.h,device="cuda"))
        self.prefix_states=torch.empty(len(self.unique),self.h,128,128,device="cuda",dtype=torch.float32)
        self.active=torch.empty(batch,self.h,128,128,device="cuda",dtype=torch.float32)
        self.final=torch.empty_like(self.active)
        self.prefix_debug=torch.empty_like(self.active)
        self.checkpoints=torch.empty(batch,triton.cdiv(suffix,64),self.h,128,128,device="cuda",dtype=torch.bfloat16)
        self.new_v=torch.empty(batch,suffix,self.h,128,device="cuda",dtype=torch.bfloat16)
        self.prepare_graph=self.capture(self.prepare)
        descriptions=[]
        for end in self.ends:
            stages=self.paths[end]
            for i in range(2):
                segment=stages[min(i,len(stages)-1)]
                descriptions.append([segment.k.data_ptr(),segment.w.data_ptr(),segment.u.data_ptr(),segment.g.data_ptr(),
                                     segment.t if i<len(stages) else 0])
        self.descriptors=torch.tensor(descriptions,device="cuda",dtype=torch.int64).reshape(batch,2,5)
        self.reference_graph=self.capture(self.reference)
        self.fused_graph=self.capture(self.fused)
        self.captured_fused_output=self.fused_output

    @staticmethod
    def capture(fn):
        for _ in range(2):
            fn()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        return graph

    def prepare(self):
        for segment in self.segments.values():
            segment.prepare()
        for i,end in enumerate(self.unique):
            segment=self.paths[end][-1]
            endpoint_window_kernel[(triton.cdiv(self.c*3,256),1)](
                self.pool.conv_inputs,segment.meta,self.end_windows[i],P=32,LAYERS=1,C=self.c,
                WINDOW=3,T=segment.t,BLOCK=256)
        torch.index_select(self.end_windows,0,self.to_unique,out=self.windows)
        convolved=causal_conv1d_fn(self.raw_suffix.T,self.weights[0],self.bias[0],self.windows,
            self.starts,[self.s]*self.b,cache_indices=self.indices,has_initial_state=self.has_initial,activation="silu").T
        q,k,v=fused_qkv_split_gdn_prefill(convolved,self.h//2,self.h//2,self.h,128,128,128)
        self.q=l2norm_fwd(q.reshape(self.b,self.s,self.h//2,128))
        self.k=l2norm_fwd(k.reshape(self.b,self.s,self.h//2,128))
        self.v=v.reshape(self.b,self.s,self.h,128)
        self.g=chunk_local_cumsum(self.raw_g,chunk_size=64)
        self.w,self.u,_=chunk_gated_delta_rule_fwd_intra(k=self.k,v=self.v,g=self.g,beta=self.beta)

    def reference(self):
        self.prefix_states.copy_(self.source.expand(len(self.unique),-1,-1,-1))
        for i,end in enumerate(self.unique):
            for segment in self.paths[end]:
                chunk_gated_delta_rule_fwd_h(k=segment.k,w=segment.w,u=segment.u,g=segment.g,
                    initial_state=self.prefix_states,initial_state_indices=self.prefix_indices[i],
                    save_new_value=False,update_state=True)
        torch.index_select(self.prefix_states,0,self.to_unique,out=self.active)
        h,v=chunk_gated_delta_rule_fwd_h(k=self.k,w=self.w,u=self.u,g=self.g,
            initial_state=self.active,initial_state_indices=self.indices,save_new_value=True,update_state=True)
        self.reference_output=chunk_fwd_o(self.q,self.k,v,h,self.g,scale=128**-.5)

    def fused(self,debug=False):
        compiled=fused_factor_suffix_h[(4,self.b*self.h)](
            self.source,self.source_rows,self.descriptors,self.k,self.w,self.u,self.g,
            self.checkpoints,self.new_v,self.final,self.prefix_debug,
            H=self.h,HK=self.h//2,S=self.s,BV=32,DEBUG=debug,num_warps=4,num_stages=2)
        if not debug:
            self.kernel_resources=dict(registers=compiled.n_regs,spills=compiled.n_spills,
                                       shared_bytes=compiled.metadata.shared)
        self.fused_output=chunk_fwd_o(self.q,self.k,self.new_v,self.checkpoints,self.g,scale=128**-.5)

    def verify(self,current_library,views):
        self.prepare_graph.replay()
        self.reference_graph.replay()
        self.fused(debug=True)
        torch.cuda.synchronize()
        torch.testing.assert_close(self.final,self.active,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(self.fused_output,self.reference_output,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(self.prefix_debug,self.prefix_states.index_select(0,self.to_unique),rtol=1e-5,atol=1e-6)
        for i,end in enumerate(self.unique):
            if end not in views:
                views[end]=self.pool.publish_view(self.parent,ReplaySSMLogicalNodeId("probe",f"fused-{end}",896+end))
            source_index=i if self.source.shape[0]>1 else 0
            state,_=current_library.restore(self.source[source_index:source_index+1],views[end])
            torch.testing.assert_close(self.prefix_states[i:i+1],state,rtol=1e-5,atol=1e-6)
        self.fused_graph.replay()
        torch.testing.assert_close(self.final,self.active,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(self.captured_fused_output,self.reference_output,rtol=1e-5,atol=1e-6)
        saved=self.raw_suffix.clone()
        self.raw_suffix.add_(.01)
        self.prepare_graph.replay()
        self.reference_graph.replay()
        self.fused_graph.replay()
        torch.testing.assert_close(self.final,self.active,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(self.captured_fused_output,self.reference_output,rtol=1e-5,atol=1e-6)
        self.raw_suffix.copy_(saved)
        self.prepare_graph.replay()
        self.reference_graph.replay()
        self.fused_graph.replay()
        return dict(state_max_error=float((self.final-self.active).abs().max()),
            output_max_error=float((self.captured_fused_output-self.reference_output).abs().max()))

    def time(self,repeats=80):
        values={name:[] for name in ("reference_core","fused_core","reference_total","fused_total")}
        for turn in range(5):
            order=list(values)
            if turn%2:
                order.reverse()
            for name in order:
                torch.cuda.synchronize()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(repeats):
                    if name.endswith("total"):
                        self.prepare_graph.replay()
                    (self.reference_graph if name.startswith("reference") else self.fused_graph).replay()
                end.record()
                end.synchronize()
                values[name].append(start.elapsed_time(end)*1000/repeats)
        return {name:dict(median_us=statistics.median(v),samples_us=v) for name,v in values.items()}


def main(args):
    assert torch.cuda.is_available()
    pool,parent,source,old,current=fixture(True,torch.float32,layers=1,heads=8)
    weights,bias=old.conv_weights,old.conv_bias
    before=source.clone()
    results=[]
    configurations=[(length,suffix,batch,sharing) for length in (16,48,64,100,112)
        for suffix in (16,64) for batch,sharing in ((1,"single"),(4,"shared"),(8,"shared"),(4,"distinct"),(8,"distinct"))]
    if args.smoke:
        configurations=configurations[:5]
    views={}
    for index,(length,suffix,batch,sharing) in enumerate(configurations):
        case=Case(pool,parent,source,weights,bias,length,suffix,batch,sharing)
        numerical=case.verify(current,views)
        torch.testing.assert_close(source,before,rtol=0,atol=0)
        timing=case.time(repeats=20 if args.smoke else 80)
        row=dict(length=length,suffix=suffix,batch=batch,sharing=sharing,endpoints=case.ends,
            numerical=numerical,timing=timing,kernel_resources=case.kernel_resources,
            core_speedup=timing["reference_core"]["median_us"]/timing["fused_core"]["median_us"],
            total_speedup=timing["reference_total"]["median_us"]/timing["fused_total"]["median_us"])
        results.append(row)
        save("smoke.json" if args.smoke else "results.json",dict(status="running",cases=results))
        print(json.dumps({k:v for k,v in row.items() if k!="timing"}),flush=True)
    save("smoke.json" if args.smoke else "results.json",dict(status="completed",cases=results,
        limits=["One GDN layer, synthetic BF16 inputs, production per-rank heads/dimensions, GPU4.",
            "Factor preprocessing uses direct page reads and is identical in both paths; prepared K/W/U remain temporary tensors.",
            "Reference restores once per distinct endpoint. Fused path currently repeats prefix recurrence per consumer.",
            "Canonical Factor segments and suffix chunks remain separate; no prefix output is computed.",
            "Core timing excludes shared preprocessing; total includes it. Both are captured graph device intervals.",
            "Metadata, host scheduling, cross-layer grouping and the full model are not benchmarked here."]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args())
