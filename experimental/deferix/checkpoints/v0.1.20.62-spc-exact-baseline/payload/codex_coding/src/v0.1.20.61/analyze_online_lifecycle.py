"""Non-overlapping host attribution and sampled GPU timeline analysis."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
import statistics
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"codex_coding/src/v0.1.20.60"))
from analyze_ab_budget_breakdown import duration, merge, category, intersection


def stats(values):
    values=sorted(values)
    if not values:
        return dict(n=0)
    return dict(n=len(values),mean=statistics.mean(values),p50=statistics.median(values),
                p99=values[round(.99*(len(values)-1))],max=max(values))


def cpu_category(name):
    if name in ("family_options","state_skeleton","factor_geometry","global_dp","build_runtime_plan"):
        return "planner"
    if name in ("observer_planner","family_observation","histogram_update","inventory"):
        return "observe_inventory"
    if name in ("capture_prepare","capture_publish","capture_restored","state_copy_publish",
                "factor_scatter_publish","install_admission","finish_installs"):
        return "capture_install"
    if name.startswith(("state_","factor_")) and name not in ("factor_restore","state_copy_publish"):
        return "transition"
    if name in ("restore","factor_restore","release_lease"):
        return "restore"
    if name in ("tree_match","tree_bind","cache_finish"):
        return "tree"
    if name in ("forward","gdn_metadata","fa_metadata","lm_head_host"):
        return "forward_host"
    if name=="result_process":
        return "result_host_including_gpu_wait"
    return "scheduler_other"


def load_events(folder):
    path=folder/"events_rank0.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def analyze_host(folder):
    requests=json.loads((folder/"requests.json").read_text())
    log=(folder/"server/server.log").read_text(errors="replace")
    n=len(requests)
    timing={rid:(float(q),float(f)) for rid,q,f in re.findall(
        r"TP0\] ReqTimeStats\(rid=(life_[^,]+),.*?queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms",log)}
    assert len(timing)==n,(folder,len(timing),n)
    events=load_events(folder)
    final=next((row["snapshot"] for row in reversed(events) if row["kind"]=="stop"),{})
    asynchronous="--convreplay-online-async-planner" in json.loads((folder/"server/launch.json").read_text())["argv"]
    event_pattern="deferred observation" if asynchronous else "(?:online plan|deferred observation)"
    planner=[float(v) for v in re.findall(r"TP0\] ConvReplay "+event_pattern+r".*?planner_cpu_ms=([\d.]+)",log)]
    measured=dict(ttft_ms=stats([r["ttft_ms"] for r in requests]),
        queue_ms=stats([timing[r["rid"]][0] for r in requests]),
        forward_stage_ms=stats([timing[r["rid"]][1] for r in requests]),
        residual_ms=stats([r["ttft_ms"]-sum(timing[r["rid"]]) for r in requests]),
        active_tokens=stats([r["prompt_tokens"]-r["cached_tokens"] for r in requests]),
        cached_tokens=stats([r["cached_tokens"] for r in requests]),send_lag_ms=stats([r["send_lag_ms"] for r in requests]),
        planner_logged_wall_ms=stats(planner),final_snapshot=final,
        lifecycle_actions=dict(Counter(re.findall(r"TP0\] ConvReplay (State|Factor) lifecycle action=(\w+)",log))))
    measured["lifecycle_actions"]={f"{k[0]}_{k[1]}":v for k,v in measured["lifecycle_actions"].items()}
    measured["plans_with_factors"]=len(re.findall(r"TP0\] ConvReplay online plan.*factor_groups=[1-9]",log))
    measured["logical_route_records"]=len(re.findall(r"TP0\] ConvReplay tree logical State route",log))
    if asynchronous:
        records=re.findall(r"TP(\d+)\] ConvReplay async result revision=(\d+) accepted=(True|False) age_requests=(\d+) solve_ms=([\d.]+) cpu_ms=([\d.]+)",log)
        signatures={rank:[r[1:4] for r in records if r[0]==rank] for rank in ("0","1","2","3")}
        assert signatures["0"] and all(v==signatures["0"] for v in signatures.values()),signatures
        layouts={rank:re.findall(r"TP"+rank+r"\] ConvReplay budget snapshot.*?plans=(.*)",log) for rank in signatures}
        assert all(v==layouts["0"] for v in layouts.values()),"TP plans differ"
        selected=[r for r in records if r[0]=="0"]
        measured["async"]=dict(tp_versions_and_layouts_match=True,results=len(selected),
            age_requests=stats([int(r[3]) for r in selected]),
            solve_ms=stats([float(r[4]) for r in selected]),cpu_ms=stats([float(r[5]) for r in selected]),
            poll_apply_ms_per_request=final.get("async_stats",{}).get("main_ms",0)/n)
    measured["arrival_phases"]={name:dict(ttft_ms=stats([r["ttft_ms"] for r in requests[start:end]]),
        active_tokens=stats([r["prompt_tokens"]-r["cached_tokens"] for r in requests[start:end]]))
        for name,start,end in (("first128",0,128),("middle",128,n-128),("last128",n-128,n))}
    spans=[r for r in events if r["kind"]=="span" and (not r["rids"] or any(x.startswith("life_") for x in r["rids"]))]
    stages=defaultdict(list)
    for row in spans:
        stages[row["name"]].append(row)
    measured["host_stages"]={name:dict(calls=len(rows),inclusive_cpu_total_ms=sum(r["cpu_ms"] for r in rows),
        exclusive_cpu_ms_per_request=sum(r["self_cpu_ms"] for r in rows)/n,
        inclusive_cpu_ms_per_call=statistics.mean(r["cpu_ms"] for r in rows),
        wall_ms_per_call=statistics.mean((r["end_ns"]-r["start_ns"])/1e6 for r in rows)) for name,rows in stages.items()}
    covered=Counter()
    for row in spans:
        covered[cpu_category(row["name"])]+=row["self_cpu_ms"]/n
    measured["exclusive_cpu_ms_per_request"]=dict(covered)
    observations=stages.get("observer_planner",[])
    measured["refresh_cpu_ms"]=stats([r["cpu_ms"] for r in observations if r["detail"]["plans"] is not None])
    measured["deferred_cpu_ms"]=stats([r["cpu_ms"] for r in observations if r["detail"]["plans"] is None])
    forwards=stages.get("forward",[])
    measured["batches"]=dict(count=len(forwards),sizes=dict(Counter(r["detail"]["batch"] for r in forwards)),
        graph=sum(r["detail"]["graph"] for r in forwards),state_intents=sum(r["detail"]["state_intents"] for r in forwards),
        raw_tokens=stats([r["detail"]["raw_tokens"] for r in forwards]),
        buckets=dict(Counter(r["detail"]["bucket"] for r in forwards)))
    byrid=defaultdict(lambda:defaultdict(list))
    for row in spans:
        for rid in row["rids"]:
            byrid[rid][row["name"]].append(row)
    paths=[]
    for request in requests:
        rs=byrid[request["rid"]]
        if not rs["scheduler_receive"] or not rs["scheduler_run"]:
            continue
        recv=min(r["start_ns"] for r in rs["scheduler_receive"])/1e9
        start=min(r["start_ns"] for r in rs["scheduler_run"])/1e9
        end=max(r["end_ns"] for r in rs["scheduler_run"])/1e9
        paths.append(dict(rid=request["rid"],ingress_ms=(recv-request["client_sent_monotonic_s"])*1000,
            scheduler_before_run_ms=(start-recv)*1000,run_ms=(end-start)*1000,
            after_run_to_token_ms=(request["client_first_token_monotonic_s"]-end)*1000))
    measured["request_path_ms"]={key:stats([r[key] for r in paths]) for key in
        ("ingress_ms","scheduler_before_run_ms","run_ms","after_run_to_token_ms")}
    origin=min(r["client_sent_monotonic_s"] for r in requests)*1e9
    chrome=[dict(name=r["name"],cat=cpu_category(r["name"]),ph="X",pid=0,tid=0,
        ts=(r["start_ns"]-origin)/1000,dur=(r["end_ns"]-r["start_ns"])/1000,
        args=dict(rids=r["rids"],cpu_ms=r["cpu_ms"],self_cpu_ms=r["self_cpu_ms"],detail=r.get("detail"))) for r in spans]
    chrome.extend(dict(name=r["rid"],cat="client",ph="X",pid=1,tid=r["family"],
        ts=r["client_sent_monotonic_s"]*1e6-origin/1000,dur=r["ttft_ms"]*1000,
        args=dict(active_tokens=r["prompt_tokens"]-r["cached_tokens"])) for r in requests)
    (folder/"timeline.json").write_text(json.dumps(dict(traceEvents=chrome)))
    return measured,requests,events


def analyze_gpu(path):
    db=sqlite3.connect(path)
    names=dict(db.execute("SELECT id,value FROM StringIds"))
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    ranks=defaultdict(list)
    for a,b,pid,name in db.execute("SELECT start,end,globalPid,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        ranks[pid].append((a,b,names[name]))
    memories=defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY","CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables:
            for a,b,pid in db.execute(f"SELECT start,end,globalPid FROM {table}"):
                memories[pid].append((a,b))
    scopes=defaultdict(list)
    for a,b,label,labelid,tid in db.execute("SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"):
        label=label or names.get(labelid,"")
        if label.startswith("LIFE/"):
            scopes[tid & ~((1<<24)-1)].append((a,b,label.split("/")[1]))
    api_sync=defaultdict(list)
    api_copy=defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for a,b,tid,name in db.execute(f"SELECT start,end,globalTid,nameId FROM {table}"):
                if "Synchronize" in names[name]:
                    api_sync[tid & ~((1<<24)-1)].append((a,b))
                if "Memcpy" in names[name]:
                    api_copy[tid & ~((1<<24)-1)].append((a,b))
    perrank=[]
    for pid,kernels in ranks.items():
        # Limit gap accounting to forward windows; offered-load idle is not GPU overhead.
        windows=[(a,b) for a,b,name in scopes[pid] if name=="scheduler_run"]
        bycat=defaultdict(list)
        for a,b,name in kernels:
            bycat[category(name)].append((a,b))
        selected=[]
        for a,b in windows:
            inside=[(x,y) for x,y,_ in kernels if a<=x and y<=b]
            inside.extend((x,y) for x,y in memories[pid] if a<=x and y<=b)
            if inside:
                united=merge(inside)
                envelope=(united[-1][1]-united[0][0])/1e6
                selected.append(dict(envelope_ms=envelope,active_ms=duration(united),
                                     gap_ms=envelope-duration(united)))
        planning=[(a,b) for a,b,name in scopes[pid] if name=="observer_planner"]
        activity=[k[:2] for k in kernels]+memories[pid]
        planning_wall=duration(planning)
        planning_gpu=duration(intersection(planning,activity))
        result_spans=[(a,b) for a,b,name in scopes[pid] if name=="result_process"]
        perrank.append(dict(kernels=len(kernels),kernel_union_ms=duration([k[:2] for k in kernels]),
            planner_wall_ms=planning_wall,gpu_active_during_planner_ms=planning_gpu,
            gpu_inactive_during_planner_ms=planning_wall-planning_gpu,
            result_host_wall_ms=duration(result_spans),
            result_sync_api_ms=duration(intersection(result_spans,api_sync[pid])),
            result_memcpy_api_host_ms=duration(intersection(result_spans,api_copy[pid])),
            categories_ms={k:duration(v) for k,v in bycat.items()},
            complete_host_run_windows=len(selected),within_host_run_ms={key:stats([r[key] for r in selected])
                for key in ("envelope_ms","active_ms","gap_ms")},
            special_kernels={name:dict(calls=sum(k[2]==name for k in kernels),
                total_ms=sum(k[1]-k[0] for k in kernels if k[2]==name)/1e6)
                for name in ("_capture_conv_and_base","_capture_gates","_capture_flattened_state","_copy_pair")}))
    db.close()
    return dict(path=str(path),ranks=len(perrank),per_rank=perrank,
        kernel_union_ms_rank_mean=statistics.mean(r["kernel_union_ms"] for r in perrank),
        categories_total_ms_rank_mean={k:statistics.mean(r["categories_ms"].get(k,0) for r in perrank)
            for k in {k for r in perrank for k in r["categories_ms"]}},
        limits="Only first/final sampled windows. Host-run-contained kernels can omit asynchronous tails; no idle-between-arrivals attribution.")


def plot(out,all_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(14,9),layout="constrained")
    for col,lane in enumerate(("state","factor")):
        plain=all_data.get(lane+"_plain")
        profile=all_data.get(lane+"_clock",all_data.get(lane+"_profile"))
        if plain:
            report,reqs,_=plain
            axes[0,col].plot(range(len(reqs)),[r["ttft_ms"] for r in reqs],lw=.7,color="#197278")
            axes[0,col].set_title(lane+": unprofiled online TTFT")
            axes[0,col].set_ylabel("TTFT (ms)")
            axes[1,col].plot(range(len(reqs)),[r["prompt_tokens"]-r["cached_tokens"] for r in reqs],lw=.7,color="#be5046")
            axes[1,col].set_ylabel("Active tokens/request")
        if profile:
            report,reqs,events=profile
            bybin=defaultdict(Counter)
            for row in events:
                if row["kind"]!="span":
                    continue
                ids=[int(r.rsplit("_",1)[1]) for r in row["rids"] if r.startswith("life_")]
                if ids:
                    bybin[min(ids)//64][cpu_category(row["name"])]+=row["self_cpu_ms"]
            cats=sorted({k for count in bybin.values() for k in count})
            bins=sorted(bybin)
            base=[0.0]*len(bins)
            for cat in cats:
                vals=[bybin[b][cat]/min(64,len(reqs)-b*64) for b in bins]
                axes[2,col].bar([b*64 for b in bins],vals,bottom=base,width=55,label=cat)
                base=[a+b for a,b in zip(base,vals)]
            axes[2,col].set_ylabel("Instrumented CPU ms/request")
        for ax in axes[:,col]:
            ax.set_xlabel("Arrival index")
            ax.grid(axis="y",alpha=.2)
    if axes[2,1].get_legend_handles_labels()[0]:
        axes[2,1].legend(fontsize=7,ncol=2)
    fig.savefig(out/"online_timeline.png",dpi=160)
    plt.close(fig)


def plot_gpu_windows(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(13,5),layout="constrained")
    for ax,lane in zip(axes,("state","factor")):
        path=out/f"{lane}_profile/trace.1.sqlite"
        if not path.exists():
            continue
        db=sqlite3.connect(path)
        names=dict(db.execute("SELECT id,value FROM StringIds"))
        pid=db.execute("SELECT min(globalPid) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
        kernels=list(db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=?",(pid,)))
        scopes=[]
        for a,b,label,labelid in db.execute(
            "SELECT start,end,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL AND (globalTid & -16777216)=?",(pid,)):
            label=label or names.get(labelid,"")
            if label.startswith("LIFE/observer_planner/"):
                scopes.append((a,b))
        db.close()
        if not scopes:
            continue
        longest=max(scopes,key=lambda r:r[1]-r[0])
        origin=longest[0]-50_000_000
        end=longest[1]+200_000_000
        for intervals,y,color in ((scopes,1,"#be5046"),(kernels,0,"#197278")):
            pieces=merge([(max(a,origin),min(b,end)) for a,b in intervals if b>origin and a<end])
            ax.broken_barh([((a-origin)/1e6,(b-a)/1e6) for a,b in pieces],(y-.25,.5),facecolors=color)
        ax.set_yticks([0,1],["GPU kernels","CPU observer + planner"])
        ax.set_xlim(0,(end-origin)/1e6)
        ax.set_xlabel("Time in sampled window (ms)")
        ax.set_title(f"{lane}: longest cold-window planner call {(longest[1]-longest[0])/1e6:.1f} ms (Nsight instrumented)")
        ax.grid(axis="x",alpha=.2)
    fig.savefig(out/"gpu_planner_timeline.png",dpi=160)
    plt.close(fig)


def main(args):
    out=ROOT/"codex_coding/results/v0.1.20.61"/args.output_tag
    report=dict(scope=json.loads((out/"contract.json").read_text()),lanes={},gpu={},limits=[
        "Plain and instrumented lanes use fresh processes and identical arrivals, but batching may differ.",
        "CPU times are rank0, exclusive between instrumented scopes; uninstrumented scheduler gaps are not included.",
        "Nsight samples first/final windows. CPU and GPU overlap and must not be summed.",
        "Planner wall log includes inventory, is not thread CPU. First cold compilation is not removed.",
        "Result-processing host time includes CUDA synchronization/busy waits, not pure scheduler work.",
        "Zero selected Factor plans means installation and Factor restore paths are unexercised, not proven free.",
    ])
    all_data={}
    for name in ("state_plain","factor_plain","state_profile","factor_profile","state_clock","factor_clock"):
        folder=out/name
        if not (folder/"requests.json").exists():
            continue
        all_data[name]=analyze_host(folder)
        report["lanes"][name]=all_data[name][0]
        if args.gpu:
            for trace in sorted(folder.glob("trace.*.sqlite")):
                report["gpu"][f"{name}/{trace.name}"]=analyze_gpu(trace)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    plot(out,all_data)
    if args.gpu:
        plot_gpu_windows(out)
    for name,row in report["lanes"].items():
        print(name,json.dumps({k:row[k] for k in ("ttft_ms","queue_ms","forward_stage_ms","active_tokens","final_snapshot","exclusive_cpu_ms_per_request")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-tag",default="online_lifecycle")
    parser.add_argument("--gpu",action="store_true")
    main(parser.parse_args())
