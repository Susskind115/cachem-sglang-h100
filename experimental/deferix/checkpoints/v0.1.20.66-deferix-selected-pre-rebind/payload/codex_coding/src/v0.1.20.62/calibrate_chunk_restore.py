"""Measure whole restore chains plus exactly one transfer, not per-segment sums."""

import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch
from benchmark_long_token_restore import make_payload, slots_for_length
from long_token_restore import LongTokenRestoreLibrary
from factor_restore_segments import BUCKETS, restore_segments
from calibrate_factor_aware_restore import sample_call
from sglang.srt.model_executor.convreplay_transfer_graph import ConvReplayTransferGraph


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'codex_coding/results/v0.1.20.62/chunk_restore_cost'


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    pool, weights, bias, source, base = make_payload(layers=30, heads=8, capacity=32768)
    source.zero_()
    base.zero_()
    library = LongTokenRestoreLibrary(pool,weights,bias,8192)
    library.warm()
    spec = pool.spec
    physical_storage = torch.randn(30,2,8,128,128,device=pool.device)*0.1
    physical_conv_storage = torch.randn(30,2,spec.conv_dim,3,device=pool.device,dtype=torch.bfloat16)*0.1
    active = torch.empty_like(physical_storage)
    active_conv = torch.empty_like(physical_conv_storage)
    active[:,0].fill_(-17)
    active_conv[:,0].fill_(-23)
    physical, physical_conv = physical_storage[:,1], physical_conv_storage[:,1]
    gpu_slots = torch.tensor([1],device=pool.device,dtype=torch.int64)
    transfer = ConvReplayTransferGraph(active,active_conv)
    lengths = [0,*BUCKETS,*[8192+b for b in BUCKETS]]
    holdouts = [8191,8193,14957]
    all_lengths = lengths+holdouts
    slots = {n:slots_for_length(n,32768) for n in all_lengths if n}

    def call(n):
        temporal, conv = library.restore(source,base,slots[n]) if n else (physical,physical_conv)
        transfer.copy(temporal,conv,active,active_conv,[0],gpu_slots)
        return temporal, conv

    for n in all_lengths:
        for _ in range(2):
            temporal,conv = call(n)
        torch.cuda.synchronize()
        assert torch.equal(temporal,active[:,1]) and torch.equal(conv,active_conv[:,1])
        assert torch.isfinite(temporal).all()
        assert (active[:,0]==-17).all() and (active_conv[:,0]==-23).all()
    samples = {n:[] for n in all_lengths}
    for round_id in range(3):
        for n in all_lengths if round_id%2==0 else reversed(all_lengths):
            for repeat in range(10):
                samples[n].append(sample_call(lambda:call(n),round_id,repeat))
    medians = {n:statistics.median(s['cuda_event_span_ms'] for s in values) for n,values in samples.items()}
    chain = {','.join(str(b) for _,_,b in restore_segments(n)):medians[n] for n in lengths if n}
    curve = dict(schema_version=1,segment_tokens=8192,max_restore_tokens=16384,
        restore_buckets=list(BUCKETS),physical_state_ms=medians[0],chain_ms=chain,
        provenance=dict(model_geometry='Qwen3.5-35B-A3B TP4 single rank surrogate',
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),device=torch.cuda.get_device_name(),
            layers=30,heads_v=8,head_dim=128,capacity_tokens=32768,seed=62062,
            measurement='Whole chain restore including metadata uploads, alias handling, submission gaps, and ONE final transfer; CUDA-event milliseconds.',
            repetitions=30,graph_count=len(library.graphs),
            source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                Path(__file__),Path(__file__).with_name('long_token_restore.py'),
                Path(__file__).with_name('factor_restore_segments.py'))}))
    validation = []
    for n in holdouts:
        predicted = chain[','.join(str(b) for _,_,b in restore_segments(n))]
        validation.append(dict(tokens=n,predicted_ms=predicted,measured_ms=medians[n],
                               relative_error_percent=100*(predicted-medians[n])/medians[n]))
    (OUT/'restore_cost.json').write_text(json.dumps(curve,indent=2)+'\n')
    (OUT/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    (OUT/'validation.json').write_text(json.dumps(dict(status='passed_transfer_and_finite',
        holdouts=validation,graph_count=len(library.graphs),full_model_precision_aligned=False),indent=2)+'\n')
    print(json.dumps(dict(chain_ms=chain,physical_state_ms=medians[0],holdouts=validation),indent=2))


if __name__=='__main__':
    main()
