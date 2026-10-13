"""Separate request stages, GPU activity unions and host graph-break ranges."""

from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import statistics

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"codex_coding/results/v0.1.20.60/ab_budget_breakdown_20260927"
ORIGINAL = ROOT/"codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/summary.json"


def merge(intervals):
    result = []
    for a,b in sorted(intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1] = result[-1][0], max(b,result[-1][1])
        else:
            result.append((a,b))
    return result


def duration(intervals):
    return sum(b-a for a,b in merge(intervals))/1e6


def intersection(a,b):
    a,b = merge(a),merge(b)
    i=j=0
    result=[]
    while i<len(a) and j<len(b):
        lo,hi=max(a[i][0],b[j][0]),min(a[i][1],b[j][1])
        if hi>lo:
            result.append((lo,hi))
        if a[i][1]<b[j][1]:
            i+=1
        else:
            j+=1
    return result


def category(name):
    value=name.lower()
    if any(p in value for p in ("all_reduce","allreduce","nccl")):
        return "collective_including_wait"
    if "moe" in value or "router" in value:
        return "moe"
    if any(p in value for p in ("chunk_","causal_conv","paged_kv","l2norm","gdn","endpoint_window")):
        return "gdn_and_factor"
    if any(p in value for p in ("gemm","gemv","matmul")):
        return "dense_gemm"
    if "attention" in value or "flash" in value and "norm" not in value:
        return "attention"
    return "other"


class Index:
    def __init__(self,rows):
        self.rows=sorted(rows,key=lambda r:r[0])
        self.starts=[r[0] for r in self.rows]

    def inside(self,a,b):
        return [r for r in self.rows[bisect_left(self.starts,a):bisect_left(self.starts,b)] if r[1]<=b]


def analyze_trace(path):
    connection=sqlite3.connect(path)
    names=dict(connection.execute("SELECT id,value FROM StringIds"))
    tables={r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    nvtx=defaultdict(list)
    requests=[]
    for a,b,label,textid,tid in connection.execute("SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"):
        label=label or names.get(textid,"")
        pid=tid & ~((1<<24)-1)
        nvtx[pid].append((a,b,label))
        if label.startswith("REQUEST/qc_trace_"):
            requests.append((a,b,label.split("/",1)[1],pid))
    kernels=defaultdict(list)
    for a,b,pid,device,name,node in connection.execute("SELECT start,end,globalPid,deviceId,shortName,graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        kernels[pid].append((a,b,names[name],device,bool(node)))
    memory=defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY","CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables:
            for a,b,pid,amount in connection.execute(f"SELECT start,end,globalPid,bytes FROM {table}"):
                memory[pid].append((a,b,table,amount))
    apis=defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for a,b,tid,name in connection.execute(f"SELECT start,end,globalTid,nameId FROM {table}"):
                apis[tid & ~((1<<24)-1)].append((a,b,names[name]))
    connection.close()
    indices={kind:{pid:Index(rows) for pid,rows in records.items()} for kind,records in
             (("nvtx",nvtx),("kernel",kernels),("memory",memory),("api",apis))}
    rows=[]
    for a,b,rid,pid in requests:
        selected={kind:records.get(pid,Index([])).inside(a,b) for kind,records in indices.items()}
        ks,ms,ns,calls=(selected[k] for k in ("kernel","memory","nvtx","api"))
        assert ks,(path,rid,pid)
        active=merge([(r[0],r[1]) for r in ks+ms])
        gaps=[(x[1],y[0]) for x,y in zip(active,active[1:]) if x[1]<y[0]]
        breaks=[r for r in ns if r[2].startswith("EAGER_BREAK/")]
        graph=[r for r in ns if r[2].startswith("GRAPH_SEGMENT/")]
        restore=[r for r in ns if r[2].startswith("RESTORE/")]
        forward=[r for r in ns if r[2].startswith("FORWARD/")]
        by_category=defaultdict(list)
        by_kernel=defaultdict(list)
        for start,end,name,device,node in ks:
            by_category[category(name)].append((start,end))
            by_kernel[name].append((start,end))
        comm=by_category.get("collective_including_wait",[])
        noncomm=[(r[0],r[1]) for r in ks if category(r[2])!="collective_including_wait"]
        break_intervals=[r[:2] for r in breaks]
        sync=[r for r in calls if "Synchronize" in r[2]]
        launch=[r for r in calls if "Launch" in r[2]]
        api_intervals=[r[:2] for r in calls]
        by_break=defaultdict(list)
        for start,end,name in breaks:
            by_break[name.split("/",2)[-1]].append((start,end))
        rows.append(dict(rid=rid,pid=pid,device=ks[0][3],request_window_ms=(b-a)/1e6,
            gpu_envelope_ms=(active[-1][1]-active[0][0])/1e6,
            kernel_union_ms=duration([r[:2] for r in ks]),kernel_sum_ms=sum(r[1]-r[0] for r in ks)/1e6,
            collective_union_ms=duration(comm),noncollective_kernel_union_ms=duration(noncomm),
            memory_union_ms=duration([r[:2] for r in ms]),gpu_activity_union_ms=duration(active),
            gpu_idle_between_activities_ms=duration(gaps),gpu_idle_during_eager_break_ms=duration(intersection(gaps,break_intervals)),
            kernel_count=len(ks),graph_kernel_count=sum(r[4] for r in ks),
            eager_break_count=len(breaks),graph_segment_count=len(graph),
            eager_break_host_ms=duration(break_intervals),graph_submit_host_ms=duration([r[:2] for r in graph]),
            restore_host_ms=duration([r[:2] for r in restore]),forward_host_ms=duration([r[:2] for r in forward]),
            cuda_api_host_union_ms=duration(api_intervals),cuda_sync_host_ms=duration([r[:2] for r in sync]),
            cuda_launch_host_ms=duration([r[:2] for r in launch]),
            eager_break_non_cuda_host_ms=duration(break_intervals)-duration(intersection(break_intervals,api_intervals)),
            kernel_categories_ms={k:duration(v) for k,v in by_category.items()},
            break_categories_host_ms={k:duration(v) for k,v in by_break.items()},
            top_kernels=[dict(name=k,count=len(v),sum_ms=sum(b-a for a,b in v)/1e6)
                         for k,v in sorted(by_kernel.items(),key=lambda kv:-sum(b-a for a,b in kv[1]))[:12]]))
    assert len(rows)==128,(path,len(rows))
    return rows


def main():
    original=json.loads(ORIGINAL.read_text())
    summary=dict(status="completed",original_request_stages={},profiled={},sampling={})
    for budget,item in original["budgets"].items():
        for lane,r in item["lanes"].items():
            ttft,queue,forward=r["ttft_ms"]["mean"],r["queue_ms"]["mean"],r["forward_ms"]["mean"]
            summary["original_request_stages"][lane]=dict(ttft_ms=ttft,queue_ms=queue,
                forward_including_host_and_wait_ms=forward,other_stages_and_transport_ms=ttft-queue-forward)
    all_rows=[]
    for budget in (10,16):
        folder=OUT/f"budget{budget}"
        status=folder/"status.json"
        if not status.exists() or json.loads(status.read_text())["status"]!="completed":
            summary["status"]="incomplete"
            continue
        log=(folder/"server/server.log").read_text(errors="replace")
        meta={rid:dict(raw=int(raw),batch=int(batch),graph=graph=="True",bucket=int(bucket))
              for rid,raw,batch,graph,bucket in re.findall(r"TP0\] AB_TRACE_META rid=(\S+) raw=(\d+) batch=(\d+) graph=(\S+) bucket=(\d+)",log)}
        for phase in range(2):
            path=folder/f"trace.{phase+1}.sqlite"
            rows=analyze_trace(path)
            for row in rows:
                row.update(meta[row["rid"]])
            all_rows.extend(rows)
            samples=json.loads((folder/f"phase{phase}_samples.json").read_text())
            lane=samples[0]["lane"]
            summary["sampling"][lane]={mode:statistics.mean(r["ttft_ms"] for r in samples if r["mode"]==mode)
                                      for mode in ("plain_before","trace","plain_after")}
            # First average ranks per request, then requests; never sum TP ranks.
            grouped=defaultdict(list)
            for row in rows:
                grouped[row["rid"]].append(row)
            assert len(grouped)==32 and all(len(v)==4 for v in grouped.values())
            numeric=[k for k,v in rows[0].items() if isinstance(v,(float,int)) and k not in ("pid","device","batch","graph","raw","bucket")]
            aggregate={key:statistics.mean(statistics.mean(r[key] for r in rs) for rs in grouped.values()) for key in numeric}
            aggregate["requests"]=32
            aggregate["mean_raw_tokens"]=statistics.mean(rs[0]["raw"] for rs in grouped.values())
            for key in ("kernel_categories_ms","break_categories_host_ms"):
                categories={k for r in rows for k in r[key]}
                aggregate[key]={k:statistics.mean(statistics.mean(r[key].get(k,0) for r in rs) for rs in grouped.values()) for k in categories}
            summary["profiled"][lane]=aggregate
    summary["limits"]=[
        "Original stages are unprofiled 1600-request means. Other stages include frontend/IPC/transport, not proven pure CPU computation.",
        "Profile covers32 paired representative requests per lane, four ranks; reported kernel metrics average ranks rather than summing them.",
        "Nsight node tracing and NVTX add overhead. Sampling reports that overhead; trace wall times must not replace original TTFT.",
        "GPU kernel intervals include collectives that can wait for other ranks; noncollective activity is reported separately.",
        "GPU gaps can include CPU submission, synchronization and dependencies; overlap with eager calls is evidence, not a CPU-utilization measurement.",
        "Host API and eager durations overlap GPU work and each other; do not add them as independent latency components.",
        "Planner/installation remain outside this warmed fixed-layout request path.",
    ]
    (OUT/"request_rank_breakdown.json").write_text(json.dumps(all_rows,indent=2)+"\n")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for lane,row in summary["profiled"].items():
        print(lane,json.dumps(row),flush=True)
    print("sampling",json.dumps(summary["sampling"]))


if __name__=="__main__":
    main()
