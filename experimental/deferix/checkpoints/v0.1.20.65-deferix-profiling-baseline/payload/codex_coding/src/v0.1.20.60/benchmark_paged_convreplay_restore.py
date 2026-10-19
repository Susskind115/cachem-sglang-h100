"""Paired old/paged restore timing on the production TP4 tensor geometry."""

import json
from pathlib import Path
import statistics
import time

import torch
from test_paged_convreplay_restore import fixture,ReplaySSMLogicalNodeId

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"codex_coding/results/v0.1.20.60/paged_restore_development"


def main():
    pool,parent,source,old,new=fixture(True,torch.bfloat16,layers=30,heads=8)
    rows=[]
    for length in (1,16,48,64,100,112,128,256,272):
        ref=parent if length==272 else pool.publish_view(parent,
            ReplaySSMLogicalNodeId("probe",f"perf-{length}",896+length))
        expected,ec=old.restore(source_state=source,payload=pool.gather(ref))
        expected,ec=expected.clone(),ec.clone()
        actual,ac=new.restore(source,ref)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(ac,ec,rtol=0,atol=0)
        difference=float((actual-expected).abs().max())
        samples={lane:[] for lane in ("old","paged")}
        for repetition in range(20):
            for lane in (("old","paged") if repetition%2==0 else ("paged","old")):
                torch.cuda.synchronize()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                began=time.perf_counter()
                if lane=="old":
                    old.restore(source_state=source,payload=pool.gather(ref))
                else:
                    new.restore(source,ref)
                end.record()
                end.synchronize()
                samples[lane].append(dict(wall_ms=(time.perf_counter()-began)*1000,gpu_interval_ms=start.elapsed_time(end)))
        rows.append(dict(length=length,max_state_error=difference,
            timing={lane:dict(wall_median_ms=statistics.median(r["wall_ms"] for r in values),
                gpu_interval_median_ms=statistics.median(r["gpu_interval_ms"] for r in values),samples=values)
                for lane,values in samples.items()}))
        print(json.dumps({"length":length,"state_error":difference,
            **{lane:rows[-1]["timing"][lane]["wall_median_ms"] for lane in samples}}),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"microbenchmark.json").write_text(json.dumps(dict(rows=rows,layers=30,heads_v=8,head_dim=128,
        limitations=["Synthetic BF16 payload, real per-rank model geometry, GPU4.",
            "Library timings include metadata and page preparation but exclude runtime routing and active-slot broadcast.",
            "GPU events include CPU launch gaps."]),indent=2)+"\n")


if __name__=="__main__":
    main()
