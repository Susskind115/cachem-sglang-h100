"""Serial same-process, same-core ABBA replay of captured real CPU snapshots."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from audit_snapshot_cpu_inputs import load, digest


def distribution(values):
    return dict(n=len(values),mean=statistics.mean(values),median=statistics.median(values),
                minimum=min(values),maximum=max(values))


def time_call(function, *args):
    """Stop both clocks before the caller can release a predecessor output."""
    started, cpu = time.perf_counter_ns(), time.thread_time_ns()
    output = function(*args)
    stopped, cpu_stopped = time.perf_counter_ns(), time.thread_time_ns()
    return output, (stopped-started)/1e6, (cpu_stopped-cpu)/1e6


def host_evidence(cpu):
    stat = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line.split()[0] != "cpu":
            key,*values = line.split()
            stat[key] = list(map(int,values))
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    frequency_path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    return dict(time_ns=time.perf_counter_ns(),process_cpu_s=time.process_time(),
        affinity=sorted(os.sched_getaffinity(0)),cpu=cpu,thread_siblings=topology,
        frequency_khz=frequency_path.read_text().strip() if frequency_path.exists() else None,
        schedstats_enabled=Path("/proc/sys/kernel/sched_schedstats").read_text().strip(),
        cpu_stat=stat,clock_ticks=os.sysconf("SC_CLK_TCK"))


def main(args):
    assert args.cpu in os.sched_getaffinity(0)
    assert args.rounds >= 3
    args.output.mkdir(parents=True,exist_ok=False)
    original_affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0,{args.cpu})
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    source = Path(__file__).resolve()
    source_paths = {p.name:str(p) for p in (
        source,source.with_name("snapshot_cpu_replay.py"),
        source.with_name("tree_factor_facts.py"),source.with_name("factor_reclaim_value.py"),
        source.with_name("snapshot_cpu_capture.py"),source.with_name("audit_snapshot_cpu_inputs.py"),
        source.with_name("tree_factor_cache.py"),source.parent.parent/"v0.1.20.61/full_factor_cache.py")}
    source_hashes = {name:hashlib.sha256(Path(path).read_bytes()).hexdigest()
                     for name,path in source_paths.items()}
    from snapshot_cpu_replay import reconstruct,execute,reset,verify,semantic_snapshot
    from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
    from factor_reclaim_value import _identity
    import tree_factor_facts
    import torch

    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    previous_switch = tree_factor_facts.use_record_fact_cache
    try:
        payloads = load(args.capture_dir)
        verification = []
        for payload in payloads:
            for capsule in payload["snapshots"]:
                context = reconstruct(capsule)
                verification.append(dict(rank=payload["rank"],index=capsule["index"],**verify(context)))
            for row in payload["hashes"]:
                function = _identity if row["function"] == "valuation_identity" else _token_prefix_identity
                assert function(row["tokens"]) == row["output"]
        contexts = [reconstruct(c) for c in payloads[0]["snapshots"]]
        assert contexts
        gc.collect()
        before = host_evidence(args.cpu)
        measurements = []
        for context in contexts:
            tree_factor_facts.use_record_fact_cache = True
            context.adapter.store.valuation_facts()
            row = dict(index=context.capsule["index"],records=len(context.capsule["records"]),
                       input_cpu_rank=0,operations={})
            for operation in ("facts", "capture"):
                samples = {"off":[],"on_warm":[]}
                raw = []
                for round_id in range(args.rounds):
                    for enabled in (False,True,True,False):
                        reset(context)
                        tree_factor_facts.use_record_fact_cache = enabled
                        function = context.adapter.store.valuation_facts if operation == "facts" else lambda:execute(context)
                        output,wall,cpu_ms = time_call(function)
                        assert output is not None
                        key = "on_warm" if enabled else "off"
                        samples[key].append(wall)
                        raw.append(dict(round=round_id,mode=key,wall_ms=wall,cpu_ms=cpu_ms))
                        del output
                row["operations"][operation] = dict(raw=raw,**{k:distribution(v) for k,v in samples.items()})
            cold = []
            cold_raw = []
            for round_id in range(args.rounds):
                for record in context.adapter.store.records.values():
                    if hasattr(record,"_tree_fact_static_cache"):
                        del record._tree_fact_static_cache
                reset(context)
                tree_factor_facts.use_record_fact_cache = True
                output,wall,cpu_ms = time_call(execute,context)
                cold.append(wall)
                cold_raw.append(dict(round=round_id,mode="on_cold",wall_ms=wall,cpu_ms=cpu_ms))
                if round_id == args.rounds-1:
                    assert semantic_snapshot(output) == context.capsule["expected"]
                del output
            row["capture_on_cold"] = dict(distribution(cold),raw=cold_raw,
                cpu_timing=distribution([sample["cpu_ms"] for sample in cold_raw]))
            measurements.append(row)
        all_hashes = sorted(payloads[0]["hashes"],key=lambda row:(len(row["tokens"]),row["index"]))
        hash_rows = []
        for index in sorted({0,len(all_hashes)//2,len(all_hashes)-1}):
            entry = all_hashes[index]
            function = _identity if entry["function"] == "valuation_identity" else _token_prefix_identity
            samples = []
            for sample_id in range(args.rounds*4):
                output,wall,cpu_ms = time_call(function,entry["tokens"])
                samples.append(wall)
                if sample_id == args.rounds*4-1:
                    assert output == entry["output"]
                del output
            hash_rows.append(dict(index=entry["index"],tokens=len(entry["tokens"]),function=entry["function"],
                                  timing=distribution(samples)))
        after = host_evidence(args.cpu)
        assert after["affinity"] == before["affinity"] == [args.cpu]
        assert not torch.cuda.is_initialized()
        assert source_hashes == {name:hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                 for name,path in source_paths.items()}, "Replay sources changed during benchmark"
        totals = {operation:{mode:sum(row["operations"][operation][mode]["median"] for row in measurements)
                             for mode in ("off","on_warm")} for operation in ("facts","capture")}
        for row in totals.values():
            row["median_sum_reduction_pct"] = (1-row["on_warm"]/row["off"])*100
        busy = lambda sample:sum(sample["cpu_stat"][f"cpu{args.cpu}"][:8])-sum(sample["cpu_stat"][f"cpu{args.cpu}"][3:5])
        result = dict(capture_dir=str(args.capture_dir),cpu=args.cpu,rounds=args.rounds,order="OFF ON ON OFF",
            verification=verification,measurements=measurements,hash_measurements=hash_rows,totals=totals,
            cold_capture_median_sum_ms=sum(r["capture_on_cold"]["median"] for r in measurements),
            before=before,after=after,process_cpu_s=after["process_cpu_s"]-before["process_cpu_s"],
            selected_cpu_busy_s=(busy(after)-busy(before))/before["clock_ticks"],
            gc_policy=dict(enabled=gc.isenabled(),thresholds=gc.get_threshold(),
                           attribution="Collections inside timed calls are included; events are not recorded."),
            commands=sys.argv,python=sys.executable,
            source_hashes=source_hashes,source_paths=source_paths,source_hashes_stable=True,
            scope=dict(
                facts="Tree valuation facts construction with fixed CPU inputs.",
                capture="_capture valuation with a frozen READY inventory producer; not complete live snapshot producer cost.",
                aggregation="Sum of per-capsule medians; not measured sequence latency.",
                timing="Function invocation including internal teardown; caller output release occurs after both clocks stop.",
                cold="Record memo absent on entry; interpreter/allocator/hardware caches remain warm. Descriptive unpaired samples after ABBA.",
                timed_input_rank=payloads[0]["rank"],capsules=len(contexts),
                online_timing="Excluded from performance conclusions because input capture perturbs online execution."),
            limits=["Fixed CPU snapshot inputs on one core; not online TTFT or State-only performance.",
                    "Setup, reset, static-cache prewarm, serialization and equality checks excluded from timers.",
                    "Caller output release excluded; internal function teardown and any in-call GC included.",
                    "Warm ON isolates reuse; cold ON separately includes memo creation. OFF bypasses retained memo.",
                    "Cold ON is descriptive and unpaired, measured after warm ABBA; only the record memo is cold.",
                    "Capture measures valuation with a frozen READY inventory producer, not complete live snapshot producer cost.",
                    "Totals sum per-capsule medians, not measured sequence latency.",
                    "Input capture perturbs online execution; online timing is excluded from performance conclusions.",
                    "Facts timer is nested inside capture conceptually; totals must not be added.",
                    "One core only; no core-swap experiment or CPU-frequency/IPC cause established.",
                    "No subagent or background analysis tasks were active during measurement; OS-wide exclusivity is not guaranteed."])
        (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
        lines = ["# Fixed-input CPU replay", "",f"Core {args.cpu}; {args.rounds} ABBA rounds per capsule; all {len(verification)} rank/capsule pairs match their online output in OFF and ON.","",
            "Times below sum per-capsule medians for the req84 capsules; not measured sequence latency or TTFT.",
            "Capture is _capture valuation with a frozen READY inventory producer; not complete live snapshot producer cost.","",
            "| Operation | OFF ms | Warm ON ms | Reduction % |", "|---|---:|---:|---:|"]
        lines += [f"| {operation} | {row['off']:.3f} | {row['on_warm']:.3f} | {row['median_sum_reduction_pct']:.2f} |" for operation,row in totals.items()]
        lines += ["",f"Cold ON capture median sum (descriptive, unpaired): {result['cold_capture_median_sum_ms']:.3f}ms.",
            f"Benchmark block process CPU {result['process_cpu_s']:.3f}s; selected-core busy counter delta {result['selected_cpu_busy_s']:.3f}s (OS tick resolution).", "",*result["limits"]]
        (args.output/"summary.md").write_text("\n".join(lines)+"\n")
        print("\n".join(lines))
    finally:
        tree_factor_facts.use_record_fact_cache = previous_switch
        os.sched_setaffinity(0,original_affinity)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cpu",type=int,default=40)
    parser.add_argument("--rounds",type=int,default=10)
    main(parser.parse_args())
