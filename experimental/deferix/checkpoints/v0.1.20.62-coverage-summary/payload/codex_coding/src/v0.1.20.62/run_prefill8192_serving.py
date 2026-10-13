"""Frozen tail8 comparison: graph cap4096 ->8192 ->8192 ->4096."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from types import FunctionType

import run_whole_tail_stability as previous
import analyze_whole_common_serving as analysis
import analyze_tail_reclaim_overhead as overhead

HERE, ROOT, RESULTS = previous.HERE, previous.ROOT, previous.RESULTS
read, sha, save = previous.read, previous.sha, previous.save
HISTORY = RESULTS / "whole_tail_stability_r1"
ADOPTION = RESULTS / "tail8_default_adoption"
LAUNCHER = previous.LAUNCHER
ENGINE_FILE = ROOT / "main_lib/sglang/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py"
SOURCE_FILES = ("run_prefill8192_serving.py", "test_prefill8192_launch.py", "test_prefill8192_graph.py", "test_prefill8192_serving.py")


def lanes():
    return [dict(arm=f"full_factor_prefill_{i}_{cap}", policy="tail8", graph_cap=cap,
                 round=i//2+1, port=31500+i*10) for i,cap in enumerate((4096,8192,8192,4096))]


def template(old, sources, lane):
    receipt = deepcopy(old["launch_templates"]["full_factor_stability_1_tail8"])
    argv = receipt["argv"]
    argv[argv.index("--port")+1] = str(lane["port"])
    begin = argv.index("--cuda-graph-bs-prefill")+1
    end = begin
    while end < len(argv) and not argv[end].startswith("--"):
        end += 1
    assert list(map(int,argv[begin:end])) == [16,32,64,128,256,512,1024,2048,4096]
    if lane["graph_cap"] == 8192:
        argv.insert(end,"8192")
    argv.extend(["--prefill-graph-cap",str(lane["graph_cap"])])
    receipt["experiment_sources"] = sources
    return receipt


def engine_record():
    git = previous.common.git
    names = git("diff","--name-only","HEAD").splitlines()
    assert names == [str(ENGINE_FILE.relative_to(ROOT/"main_lib/sglang"))], names
    assert not git("ls-files","--others","--exclude-standard")
    diff = git("diff","--binary","HEAD")
    return dict(engine_head=git("rev-parse","HEAD").strip(),engine_tracked_diff=diff,
                engine_tracked_diff_sha256=hashlib.sha256(diff.encode()).hexdigest())


def verify(base, live=True):
    config, old = read(base/"configuration.json"), read(HISTORY/"configuration.json")
    assert config["reference_sha256"] == sha(HISTORY/"configuration.json")
    assert config["lanes"] == lanes() and config["serial_order"] == [l["arm"] for l in lanes()]
    for field in ("model","tp","gpus","requests","rate","arrival_seed","input","input_sha256",
                  "prefill_cost","restore_cost","lane_timeout_seconds"):
        assert config[field] == old[field], field
    assert sha(Path(config["input"])) == config["input_sha256"]
    assert (base/"arrival_contract.json").read_bytes() == (HISTORY/"arrival_contract.json").read_bytes()
    manifest=read(base/"source_manifest.json")
    assert set(manifest) == set(config["source_hashes"])
    for path,entry in manifest.items():
        assert sha(base/entry["snapshot"]) == entry["sha256"] == config["source_hashes"][path]
        if live:
            assert sha(Path(path)) == entry["sha256"], path
    for lane in lanes():
        assert config["launch_templates"][lane["arm"]] == template(old,config["source_hashes"],lane)
        assert config["methods"][lane["arm"]] == dict(old["methods"]["full_factor_stability_1_tail8"],
                                                     prefill_graph_cap=lane["graph_cap"])
    if live:
        assert all(config[k] == v for k,v in engine_record().items()), "Engine changed after freeze"
    jobs=read(Path(config["input"]))["jobs"]
    offsets=read(base/"arrival_contract.json")["offsets"]
    assert len(jobs) == len(offsets) == 132
    return config,jobs,offsets


def prepare(base):
    if base.exists():
        raise FileExistsError(base)
    old=read(HISTORY/"configuration.json")
    adopted=read(ADOPTION/"source_manifest.json")
    paths=set(adopted)|{str(HERE/name) for name in SOURCE_FILES}|{str(ENGINE_FILE)}
    payloads={p:Path(p).read_bytes() for p in sorted(paths)}
    hashes={p:hashlib.sha256(data).hexdigest() for p,data in payloads.items()}
    changed={p:dict(before=entry["sha256"],after=hashes[p]) for p,entry in adopted.items() if entry["sha256"]!=hashes[p]}
    assert set(changed) <= {str(LAUNCHER),str(ENGINE_FILE)}, changed
    record=engine_record()
    assert record["engine_head"] == old["engine_head"]
    order=lanes()
    config=deepcopy(old)
    for field in ("decision_contract","prefill_graph_max_tokens"):
        config.pop(field,None)
    config.update(record)
    config.update(name=base.name,phase="plain",lanes=order,rounds=2,
        reference=str(HISTORY),reference_sha256=sha(HISTORY/"configuration.json"),
        source_hashes=hashes,changed_from_adopted_default=changed,
        methods={l["arm"]:dict(old["methods"]["full_factor_stability_1_tail8"],prefill_graph_cap=l["graph_cap"]) for l in order},
        launch_templates={l["arm"]:template(old,hashes,l) for l in order},
        serial_order=[l["arm"] for l in order],selected_arms=[l["arm"] for l in order],
        ports={l["arm"]:l["port"] for l in order},
        experiment_contract=dict(primary="same-source graph cap4096/8192 two reversed-order pairs",
            effective_bucket_check="8192 in actual startup and every measured batch above4096 replays graph",
            unchanged="tail8, memory pool quotas, planner/calibration, chunk8192,9 warmups then flush, seed25402/42",
            limitations=["Extra graph capture/working memory is measured separately from the fixed State/Factor budget.",
                         "Planner cost calibration remains fixed to isolate execution; not claimed optimal for the expanded graph path.",
                         "Two rounds are not significance or numerical certification."]))
    base.mkdir(parents=True)
    (base/"source_snapshots").mkdir()
    manifest={}
    for p,data in payloads.items():
        relative="source_snapshots/"+hashes[p]
        if not (base/relative).exists():
            (base/relative).write_bytes(data)
        manifest[p]=dict(snapshot=relative,sha256=hashes[p])
    save(base/"configuration.json",config)
    save(base/"source_manifest.json",manifest)
    (base/"arrival_contract.json").write_bytes((HISTORY/"arrival_contract.json").read_bytes())
    verify(base)
    print("PREPARED",base,flush=True)


def batches(log):
    active,skip=False,False
    rows=[]
    for line in log.splitlines():
        if "TP0] ReqTimeStats(rid=control_start," in line:
            active,skip=True,True
        if "TP0] ReqTimeStats(rid=control_stop," in line:
            break
        match=re.search(r"TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+).*cuda graph: (True|False)",line)
        if active and match:
            count,tokens=int(match[1]),int(match[2])
            if skip:
                assert (count,tokens)==(1,32)
                skip=False
            else:
                rows.append(dict(batch=count,tokens=tokens,graph=match[3]=="True"))
    assert active and rows and not skip
    return rows


def validate_lane(base,config,lane,jobs,offsets):
    result=previous.validate_lane(base,config,lane,jobs,offsets)
    path=Path(result["run"]["path"])
    log=(path/"server/server.log").read_text()
    lists=re.findall(r"cuda_graph_bs_prefill=\[([0-9, ]+)\]",log)
    assert lists and all(max(map(int,value.split(",")))==lane["graph_cap"] for value in lists)
    rows=batches(log)
    large=[r for r in rows if r["tokens"]>4096]
    assert large, "No large business batch exercised"
    assert all(r["graph"]==(lane["graph_cap"]==8192) for r in large), large
    assert sum(r["tokens"] for r in rows)==result["run"]["metrics"]["active_token_total"]
    result.update(graph_cap=lane["graph_cap"],graph_batches=rows,large_batches=large)
    return result


# Reuse the validated serial service lifecycle; only the contract/validation differ.
run=FunctionType(previous.run.__code__,dict(previous.__dict__,verify=verify,validate_lane=validate_lane,LAUNCHER=LAUNCHER))


def summarize(base):
    config,jobs,offsets=verify(base,live=False)
    pairs=[]
    detail=[]
    for lane in lanes():
        result=validate_lane(base,config,lane,jobs,offsets)
        folder=base/"rate8"/(lane["arm"]+"_r1")
        saved=read(folder/"stability_validation.json")
        assert saved["run"]["metrics"]==result["run"]["metrics"]
        run=result["run"]
        rows=read(Path(run["path"])/"requests.json")
        pairs.append((dict(run,graph_cap=lane["graph_cap"],round=lane["round"]),rows))
        detail.append(dict(arm=lane["arm"],graph_cap=lane["graph_cap"],round=lane["round"],
            metrics=run["metrics"],large_batches=result["large_batches"],
            graph_summary=dict(batches=len(result["graph_batches"]),replayed=sum(r["graph"] for r in result["graph_batches"])),
            coarse=overhead.measure(base,lane["arm"].removeprefix("full_factor_")),
            memory={edge:[{k:s.get(k) for k in ("rank","torch_allocated_bytes","torch_reserved_bytes","torch_peak_allocated_bytes","other_allocated_bytes")} for s in snaps] for edge,snaps in run["memory"].items()},
            evidence_sha256=run["evidence_sha256"]))
    aggregates={str(cap):analysis.pooled([p for p in pairs if p[0]["graph_cap"]==cap]) for cap in (4096,8192)}
    comparisons=[]
    outputs={}
    for index in (1,2):
        group={p[0]["graph_cap"]:p for p in pairs if p[0]["round"]==index}
        comparisons.append(dict(round=index,improvement=analysis.raw.improvement(group[4096][0]["metrics"],group[8192][0]["metrics"])))
        outputs[f"round{index}"]=analysis.mismatches(group[4096][1],group[8192][1])
    history,_=analysis.historical()
    latest=read(HISTORY/"analysis/summary.json")
    history["previous adopted tail8"]=dict(metrics=latest["aggregates"]["tail8"],evidence_sha256={str(HISTORY/"analysis/summary.json"):sha(HISTORY/"analysis/summary.json")})
    summary=dict(status="complete",configuration=config,runs=detail,aggregates=aggregates,
        round_comparisons=comparisons,output_token_mismatches=outputs,historical=history,
        improvements={str(cap):{name:analysis.raw.improvement(h["metrics"],aggregates[str(cap)]) for name,h in history.items()} for cap in (4096,8192)},
        paired_improvement=analysis.raw.improvement(aggregates["4096"],aggregates["8192"]),precision_certified=False)
    output=base/"analysis"
    output.mkdir(exist_ok=False)
    save(output/"summary.json",summary)
    print("ANALYSIS",output/"summary.json",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="prefill8192_serving_r1")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only",action="store_true")
    mode.add_argument("--run-prepared",action="store_true")
    mode.add_argument("--analyze",action="store_true")
    args=parser.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in (".",".."):
        raise ValueError("Invalid tag")
    base=RESULTS/args.tag
    if args.prepare_only:
        prepare(base)
    elif args.run_prepared:
        asyncio.run(run(base))
        summarize(base)
    else:
        summarize(base)
