"""Five independent real-batch snapshots with eager/8k/6k+8k paired replays."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket
import statistics
import subprocess
import sys

from batch_bucket_contract import MODES, ORDERS, REPEATS, WARMUPS, validate_samples

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
RESULTS=ROOT/"codex_coding/results/v0.1.20.62"
HISTORY=RESULTS/"prefill8192_serving_r1"
LAUNCH=HERE/"launch_batch_bucket_probe.py"
CASES=("b1_5981","b2_5038","b4_7821","b1_8192","b2_8192")
SHAPES=((1,5981),(2,5038),(4,7821),(1,8192),(2,8192))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def engine():
    root=ROOT/"main_lib/sglang"
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    diff=subprocess.check_output(["git","diff","--binary","HEAD"],cwd=root)
    return dict(head=head,diff=diff.decode(),diff_sha256=hashlib.sha256(diff).hexdigest())


def prepare(base):
    if base.exists():
        raise FileExistsError(base)
    old=read(HISTORY/"configuration.json")
    paths=set(old["source_hashes"])|{str(HERE/n) for n in
        ("batch_bucket_probe.py","launch_batch_bucket_probe.py","run_batch_bucket_probe.py",
         "test_batch_bucket_probe.py","test_prefill6144_graph.py","batch_bucket_contract.py",
         "test_full_factor_eager_capture.py")}
    payload={p:Path(p).read_bytes() for p in sorted(paths)}
    hashes={p:hashlib.sha256(v).hexdigest() for p,v in payload.items()}
    allowed={str(ROOT/"main_lib/sglang/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py"),
             str(HERE.parent/"v0.1.20.61/launch_full_factor.py")}
    changed={p:dict(old=d,current=hashes[p]) for p,d in old["source_hashes"].items() if hashes[p]!=d}
    assert set(changed)<=allowed,changed
    jobs=read(Path(old["input"]))["jobs"]
    assert len(jobs)==132 and sha(Path(old["input"]))==old["input_sha256"]
    templates={}
    for i,case in enumerate(CASES):
        value=deepcopy(old["launch_templates"]["full_factor_prefill_1_8192"])
        argv=value["argv"]
        argv[1]=str(LAUNCH)
        argv[argv.index("--port")+1]=str(31600+i*10)
        index=argv.index("--cuda-graph-bs-prefill")
        index=argv.index("8192",index)
        argv.insert(index,"6144")
        argv.extend(["--batch-probe-case",case])
        value["experiment_sources"]=hashes
        templates[case]=value
    config=dict(reference=str(HISTORY),reference_sha256=sha(HISTORY/"configuration.json"),
        model=old["model"],tp=old["tp"],gpus=old["gpus"],input=old["input"],input_sha256=old["input_sha256"],
        prefill_cost=old["prefill_cost"],restore_cost=old["restore_cost"],arrival_seed=25402,server_seed=42,
        cases=list(CASES),shapes=list(map(list,SHAPES)),requests=132,rate=8,
        launch_templates=templates,sources=hashes,changed_sources=changed,engine=engine(),
        contract=dict(per_case_fresh_server=True,modes=list(MODES),
            warmups=WARMUPS,rounds=len(ORDERS),repeats=REPEATS,online_ttft_valid=False,
            snapshot_scope="post-restore caches, full KV, Factor payload and batch metadata",
            scope="repeat execute() only, restore and publication remain outside timing",
            eager_capture="online FullFactor capture; probe counts calls without adding capture work",
            kernel_profile="one separate torch-profiler iteration per mode; all ranks participate, rank0 trace exported"))
    base.mkdir(parents=True)
    (base/"source_snapshots").mkdir()
    manifest={}
    for p,data in payload.items():
        rel="source_snapshots/"+hashes[p]
        if not (base/rel).exists():
            (base/rel).write_bytes(data)
        manifest[p]=dict(sha256=hashes[p],snapshot=rel)
    save(base/"configuration.json",config)
    save(base/"source_manifest.json",manifest)
    (base/"arrival_contract.json").write_bytes((HISTORY/"arrival_contract.json").read_bytes())
    print("PREPARED",base,flush=True)


def verify(base):
    config=read(base/"configuration.json")
    assert config["engine"]==engine(),"Engine drift"
    assert all(sha(Path(p))==h for p,h in config["sources"].items()),"Source drift"
    assert config["cases"]==list(CASES) and config["shapes"]==list(map(list,SHAPES))
    assert sha(Path(config["input"]))==config["input_sha256"]
    return config


async def run(base):
    import run_factor_reclaim_minimal as driver
    config=verify(base)
    jobs=read(Path(config["input"]))["jobs"]
    offsets=read(base/"arrival_contract.json")["offsets"]
    serving,runner=driver.serving,driver.serving.runner
    save(base/"run_started.json",dict(cases=config["cases"],online_ttft_valid=False))
    old_template,old_active=serving.template,serving.ACTIVE_METHOD
    old_launch,old_send,old_out=runner.launch,runner.h.runner.send,runner.OUT
    serving.CHUNK_SIZE=8192
    serving.PREFILL_COST,serving.RESTORE_COST=Path(config["prefill_cost"]),Path(config["restore_cost"])
    serving.SOURCE_HASHES=config["sources"]
    serving.template=lambda key:deepcopy(config["launch_templates"][key])
    try:
        for i,case in enumerate(CASES):
            verify(base)
            idle=await driver.idle()
            port=31600+i*10
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",port))
            folder=base/case
            folder.mkdir(exist_ok=False)
            save(folder/"gpu_before.json",idle)
            serving.ACTIVE_METHOD=case
            serving.TEMPLATES[case]=LAUNCH

            async def send(session,job,rid,*pos,**kwargs):
                if rid in ("warmup_lifecycle","control_start","control_stop"):
                    job=serving.baseline.control_job(jobs)
                result=await old_send(session,job,rid,*pos,**kwargs)
                if rid=="warmup_lifecycle":
                    await serving.warm.prime(session,folder/"execution_warmup.json")
                if rid.startswith("life_state_"):
                    result["source_original_index"]=job["source_original_index"]
                return result

            runner.launch,runner.h.runner.send,runner.OUT=serving.launch,send,folder
            print("BEGIN",case,flush=True)
            try:
                await asyncio.wait_for(runner.run("state",False,argparse.Namespace(requests=132,rate=8,
                    only="plain",port_base=port),jobs,offsets),1800)
                reports=[read(folder/"state_plain"/f"probe_rank{rank}.json") for rank in range(4)]
                for rank,report in enumerate(reports):
                    assert report["status"]=="completed" and report["rank"]==rank
                    assert (report["batch"],report["tokens"])==SHAPES[i]
                    assert report["final_cache_restore_equal"]
                    assert report["rounds"]==config["contract"]["rounds"]
                    assert report["repeats_per_mode_per_round"]==config["contract"]["repeats"]
                    validate_samples(report)
                    assert report["rids"]==reports[0]["rids"]
                    assert report["lengths"]==reports[0]["lengths"] and report["prefixes"]==reports[0]["prefixes"]
                    assert report["input_sha256"]==reports[0]["input_sha256"]
                    for row in report["rows"]:
                        expected=0 if row["mode"]=="eager" else 6144 if row["mode"]=="graph6_8" and report["tokens"]<=6144 else 8192
                        assert row["bucket"]==expected
                save(folder/"validation.json",dict(status="snapshot_and_shape_contract_passed",case=case,
                    rank_reports=4,online_ttft_valid=False,numerical_equivalence_certified=False,
                    numeric_error_evidence=[f"state_plain/probe_rank{rank}.json" for rank in range(4)]))
                print("DONE",case,flush=True)
            except BaseException as error:
                save(folder/"failure.json",dict(error=repr(error)))
                raise
            finally:
                runner.launch,runner.h.runner.send,runner.OUT=old_launch,old_send,old_out
                save(folder/"gpu_after.json",serving.gpu_snapshot())
    finally:
        serving.template,serving.ACTIVE_METHOD=old_template,old_active
        runner.launch,runner.h.runner.send,runner.OUT=old_launch,old_send,old_out
    summarize(base)


def summarize(base):
    config=read(base/"configuration.json")
    result=dict(configuration=config,cases={},online_ttft_valid=False,
                definitions=dict(gpu_stream_ms="CUDA event elapsed, includes submission gaps",
                    forward_wall_ms="host start through CUDA end-event completion",
                    cpu_submit_ms="calling thread CPU consumed during execute submission",
                    kernel_busy_union_ms="union of CUDA kernel activity from a separate profiled iteration"))
    for case in CASES:
        folder=base/case/"state_plain"
        reports=[read(folder/f"probe_rank{rank}.json") for rank in range(4)]
        for report in reports:
            validate_samples(report)
        rank0=reports[0]
        modes={}
        for mode in ("eager","graph8","graph6_8"):
            samples=[]
            for index,row in enumerate(rank0["rows"]):
                if row["mode"]!=mode:
                    continue
                peers=[r["rows"][index] for r in reports]
                assert all((p["mode"],p["round"],p["repeat"])==(mode,row["round"],row["repeat"]) for p in peers)
                samples.append({k:max(p[k] for p in peers) for k in
                    ("cpu_submit_ms","submit_wall_ms","gpu_stream_ms","forward_wall_ms")})
            modes[mode]={key:dict(median=statistics.median(s[key] for s in samples),
                minimum=min(s[key] for s in samples),maximum=max(s[key] for s in samples)) for key in samples[0]}
            modes[mode]["samples"]=len(samples)
            modes[mode]["rank0_kernel_profile"]=rank0["kernel_profiles"].get(mode)
            modes[mode]["rank0_correctness"]=rank0["correctness"][mode]
        result["cases"][case]=dict(shape=[rank0["batch"],rank0["tokens"]],lengths=rank0["lengths"],
            prefixes=rank0["prefixes"],rids=rank0["rids"],modes=modes,
            native_eager_capture_check=rank0["native_eager_capture_check"],capture_stats=rank0["capture_stats"],
            evidence_sha256={str(p):sha(p) for p in folder.glob("probe_rank*.json")})
    output=base/"analysis"
    output.mkdir(exist_ok=False)
    save(output/"summary.json",result)
    lines=["# Fixed Real Batch Bucket Comparison","","Medians use the slowest TP rank per paired sample; sample counts are read from each report. Online TTFT from these paused diagnostic runs is not performance evidence.","",
        "| Case | Mode | Samples | CPU submit ms | GPU stream ms | Forward wall ms | Profile kernel busy ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for case,data in result["cases"].items():
        for mode,m in data["modes"].items():
            kernel=m["rank0_kernel_profile"]["kernel_busy_union_ms"]
            lines.append(f"| {case} | {mode} | {m['samples']} | {m['cpu_submit_ms']['median']:.3f} | {m['gpu_stream_ms']['median']:.3f} | {m['forward_wall_ms']['median']:.3f} | {kernel:.3f} |")
    (output/"comparison.md").write_text("\n".join(lines)+"\n")
    print("ANALYSIS",output/"summary.json",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="batch_bucket_probe_r3")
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
    else:
        summarize(base)
