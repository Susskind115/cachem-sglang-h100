"""One ordinary online run to accept the default Full Factor graph configuration."""

import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import run_batch_bucket_probe as paired
from analyze_toolmind_four_family import validate_row
from analyze_toolmind_branch_serving import metrics
from run_prefill8192_serving import batches

HERE, RESULTS = paired.HERE, paired.RESULTS
BUCKETS = [16,32,64,128,256,512,1024,2048,4096,6144,8192]


def remove_option(argv, name, multiple=False):
    if name not in argv:
        return
    start = argv.index(name)
    end = start + 2
    if multiple:
        end = start + 1
        while end < len(argv) and not argv[end].startswith("--"):
            end += 1
    del argv[start:end]


def validate(base, jobs, offsets):
    lane = base / "state_plain"
    assert paired.read(lane/"status.json") == dict(status="completed",requests=132)
    rows = paired.read(lane/"requests.json")
    journal = [json.loads(line) for line in (lane/"requests.jsonl").read_text().splitlines()]
    assert len(rows) == len(journal) == len(jobs) == 132
    assert sorted(row["original_index"] for row in journal) == list(range(132))
    for row, job, offset in zip(rows,jobs,offsets):
        validate_row(row,job,offset)
    warmup = paired.read(base/"execution_warmup.json")
    assert len(warmup["rows"]) == 9
    snapshots = {}
    for rank in range(4):
        for edge in ("start","stop"):
            snap = paired.read(lane/f"memory_rank{rank}_{edge}.json")
            assert snap["rank"] == rank and snap["method"] == "full_factor"
            assert snap["state_capacity"] == 16 and snap["kv_token_capacity"] == 524288
            assert snap["full_factor"]["capacity_tokens"] == 32768
            assert snap["shared_storage"]["same_raw_and_state_storage"]
            assert snap["shared_storage"]["ownership"]["reader_refs"] == 0
            assert snap["full_factor"]["chunk_continuations"] == 0
            assert snap["full_factor"]["request_views"] == 0
            assert snap["full_factor"]["deferred_retire_records"] == 0
            assert snap["full_factor"]["used_tokens"] // 16 == snap["full_factor"]["allocated_pages"]
            assert snap["full_factor"]["allocated_pages"] == snap["shared_storage"]["ownership"]["factor_pages"]
            assert snap["full_factor"]["allocated_pages"] <= 2048
            ar = snap["custom_all_reduce_v2"]
            assert ar["class"] == "CustomAllReduceV2" and ar["disabled"] is False
            assert ar["max_pull_size"] == 32*1024*1024
            assert ar["max_push_size"] == 1024*1024
            assert ar["graph_inputs_registered"] > 0
            assert all(ar["config"][mode]["two_shot_pull_threshold"] == 32*1024*1024 for mode in ("eager","graph"))
            graph = snap["prefill_graph"]
            assert graph["buckets"] == BUCKETS
            assert sorted(shape["size"] for shape in graph["shapes"]) == BUCKETS
            assert all(shape["variant_label"] is None for shape in graph["shapes"])
            if edge == "stop":
                assert snap["full_factor"]["captured_tokens"] > 0
                assert snap["full_factor"]["restored_requests"] > 0
            snapshots[f"rank{rank}_{edge}"] = snap
    log = (lane/"server/server.log").read_text()
    forward_batches = batches(log)
    large = [row for row in forward_batches if row["tokens"] > 4096]
    assert large and all(row["graph"] for row in large)
    bucket_counts = Counter(min(b for b in BUCKETS if b >= row["tokens"])
                            for row in forward_batches if row["graph"])
    assert bucket_counts[6144] > 0 and bucket_counts[8192] > 0
    assert not list(lane.glob("*probe_rank*.json")) and not list(lane.glob("collective_rank*.json"))
    current = metrics(rows)
    previous_path = RESULTS/"prefill8192_serving_r1/analysis/summary.json"
    previous = paired.read(previous_path)
    spc = previous["historical"]["SPC State-only (historical)"]
    references = {
        "SPC State-only (historical, one run)": spc["metrics"],
        "Previous Deferix 8K (historical, two runs)": previous["aggregates"]["8192"],
    }
    improvements = {name:dict(
        mean_ttft_pct=100*(1-current["ttft_ms"]["mean"]/ref["ttft_ms"]["mean"]),
        goodput_pct=100*(current["slo_goodput_rps"]/ref["slo_goodput_rps"]-1))
        for name,ref in references.items()}
    result = dict(status="passed",requests=132,rate=8,model="Qwen3.5-35B-A3B",tp=4,
        current=current,historical=references,descriptive_changes=improvements,
        history_evidence={str(previous_path):paired.sha(previous_path),**spc["evidence_sha256"]},
        graph_batches=forward_batches,bucket_counts=dict(bucket_counts),
        runtime_snapshots=snapshots,normal_entrypoint=True,benchmark_variants=False,
        limits=["One online acceptance run; historical comparisons are descriptive, not paired causal speedup evidence.",
                "Model, workload, arrivals and dominant capacity match the historical experiment; implementation and graph policy changed.",
                "One output token per request; this is not a long-generation accuracy certification.",
                "Bucket counts are inferred from real graph batch lengths and the validated captured bucket set."])
    output = base/"analysis"
    output.mkdir(exist_ok=False)
    paired.save(output/"summary.json",result)
    lines = ["# Ordinary Serving Acceptance", "", "Qwen3.5-35B-A3B, TP4 GPUs4-7; ToolMind four-family132, random frozen arrival order,8 req/s. State16 + Factor32768, KV524288, chunk8192. Nine execution warmups then cache flush.",
        "", "132/132 streaming requests completed. All four ranks have active V2 with32MiB pull workspace and eager/graph admission, registered graph inputs, one graph per bucket, zero reader references and zero chunk continuations at the end.",
        "", "| System | Measurement | Mean TTFT ms | P50 ms | P99 ms | SLO goodput req/s |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, measured, data in [(name,"historical",ref) for name,ref in references.items()] + [("Deferix AR32 + 6K/8K","current, one run",current)]:
        times=data["ttft_ms"]
        lines.append(f"| {name} | {measured} | {times['mean']:.3f} | {times['p50']:.3f} | {times['p99']:.3f} | {data['slo_goodput_rps']:.3f} |")
    lines += ["", "SLO: TTFT<=500ms; goodput denominator is first client send to last client finish.",
              "", "Graph bucket counts: " + json.dumps(dict(bucket_counts),sort_keys=True), "",
              *[f"- {limit}" for limit in result["limits"]]]
    (output/"summary.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(dict(status="passed",metrics=current,bucket_counts=dict(bucket_counts))),flush=True)


async def main(args):
    import run_factor_reclaim_minimal as driver
    base = RESULTS/args.tag
    base.mkdir(exist_ok=False)
    old = paired.read(RESULTS/"batch_bucket_probe_r3/configuration.json")
    template = deepcopy(old["launch_templates"]["b1_5981"])
    template["argv"][1] = str(HERE/"launch_reclaim_strategy_confirmation.py")
    template["argv"][template["argv"].index("--port")+1] = "31900"
    remove_option(template["argv"],"--batch-probe-case")
    remove_option(template["argv"],"--cuda-graph-bs-prefill",multiple=True)
    # Exercise launcher defaults, without manually configuring communication.
    for key in list(template["environment"]):
        if "CUSTOM_ALL_REDUCE" in key or key == "SGLANG_USE_JIT_ALL_REDUCE":
            del template["environment"][key]
    paths = set(old["sources"]) | {str(HERE/name) for name in
        ("run_custom_ar32_serving_acceptance.py","custom_ar32_config.py","launch_reclaim_strategy_confirmation.py")}
    sources = {path:paired.sha(Path(path)) for path in paths}
    config = dict(model=old["model"],tp=old["tp"],gpus=old["gpus"],requests=132,rate=8,
        input=old["input"],input_sha256=old["input_sha256"],arrival_seed=25402,server_seed=42,
        template=template,sources=sources,engine=paired.engine(),normal_entrypoint=True,
        purpose="default-launch integration acceptance; no paused/repeated forward benchmark")
    paired.save(base/"configuration.json",config)
    snapshot=base/"sources"
    snapshot.mkdir()
    for path,digest in sources.items():
        target=snapshot/digest
        if not target.exists():
            target.write_bytes(Path(path).read_bytes())
    jobs=paired.read(Path(old["input"]))["jobs"]
    assert len(jobs)==132 and paired.sha(Path(old["input"]))==old["input_sha256"]
    arrival=RESULTS/"batch_bucket_probe_r3/arrival_contract.json"
    (base/"arrival_contract.json").write_bytes(arrival.read_bytes())
    offsets=paired.read(arrival)["offsets"]
    serving,runner=driver.serving,driver.serving.runner
    paired.save(base/"gpu_before.json",await driver.idle())
    serving.CHUNK_SIZE=8192
    serving.PREFILL_COST,serving.RESTORE_COST=Path(old["prefill_cost"]),Path(old["restore_cost"])
    serving.SOURCE_HASHES=sources
    serving.template=lambda key:deepcopy(template)
    serving.ACTIVE_METHOD="full_factor"
    serving.TEMPLATES["full_factor"]=HERE/"launch_reclaim_strategy_confirmation.py"
    old_send=runner.h.runner.send
    async def send(session,job,rid,*pos,**kwargs):
        if rid in ("warmup_lifecycle","control_start","control_stop"):
            job=serving.baseline.control_job(jobs)
        result=await old_send(session,job,rid,*pos,**kwargs)
        if rid=="warmup_lifecycle":
            await serving.warm.prime(session,base/"execution_warmup.json")
        if rid.startswith("life_state_"):
            result["source_original_index"]=job["source_original_index"]
        return result
    runner.launch,runner.h.runner.send,runner.OUT=serving.launch,send,base
    try:
        await asyncio.wait_for(runner.run("state",False,argparse.Namespace(requests=132,rate=8,
            only="plain",port_base=31900),jobs,offsets),1800)
    finally:
        paired.save(base/"gpu_after.json",serving.gpu_snapshot())
    validate(base,jobs,offsets)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="custom_ar32_serving_acceptance_r1")
    args=parser.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in (".",".."):
        raise ValueError("Invalid tag")
    asyncio.run(main(args))
