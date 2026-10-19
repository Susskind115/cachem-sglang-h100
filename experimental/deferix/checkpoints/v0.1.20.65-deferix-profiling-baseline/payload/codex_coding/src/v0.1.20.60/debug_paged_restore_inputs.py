"""Identify arithmetic differences before changing the paged restore kernel."""

import json
import argparse
import torch
from test_paged_convreplay_restore import fixture,ReplaySSMLogicalNodeId
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

parser=argparse.ArgumentParser()
parser.add_argument("--layers",type=int,default=2)
parser.add_argument("--heads",type=int,default=4)
parser.add_argument("--length",type=int,default=1)
args=parser.parse_args()
pool,parent,source,old,new=fixture(False,torch.bfloat16,layers=args.layers,heads=args.heads)
ref=pool.publish_view(parent,ReplaySSMLogicalNodeId("probe","one",896+args.length))
payload=pool.gather(ref)
new.restore(source,ref)
out=[]
for layer in range(pool.spec.layers):
    value=causal_conv1d_fn(payload.conv_inputs[layer].contiguous(),old.conv_weights[layer],
        old.conv_bias[layer],payload.base_conv[layer].unsqueeze(0).clone(),
        torch.tensor([0,args.length],device="cuda",dtype=torch.int32),[args.length],
        cache_indices=torch.tensor([0],device="cuda",dtype=torch.int32),
        has_initial_state=torch.tensor([True],device="cuda"),activation="silu")
    out.append(value)
mixed=torch.stack(out).transpose(1,2)
d=pool.spec.heads_v//2*128
k=l2norm_fwd(mixed[:,:,d:2*d].contiguous().reshape(pool.spec.layers,args.length,pool.spec.heads_v//2,128))
v=mixed[:,:,2*d:].contiguous().reshape(pool.spec.layers,args.length,pool.spec.heads_v,128)
history=torch.cat((payload.base_conv,payload.conv_inputs),dim=-1)
variants={}
for mode in ("float_product","bf16_product"):
    acc=old.conv_bias.float().clone()
    for t in range(4):
        x,w=history[:,:,t],old.conv_weights[:,:,t]
        product=x.float()*w.float() if mode=="float_product" else (x*w).float()
        acc=acc+product
    result=(acc/(1+torch.exp(-acc))).bfloat16()
    variants[mode]=dict(equal=bool(torch.equal(result,mixed[:,0])),
        mismatch=int((result!=mixed[:,0]).sum()),max_error=float((result.float()-mixed[:,0].float()).abs().max()))
print(json.dumps(dict(k_max=float((k-new.graphs[args.length].normalized_k).abs().max()),v_max=float((v-new.graphs[args.length].v).abs().max()),
    k_mismatch=int((k!=new.graphs[args.length].normalized_k).sum()),v_mismatch=int((v!=new.graphs[args.length].v).sum()),
    convolution_variants=variants),indent=2))
