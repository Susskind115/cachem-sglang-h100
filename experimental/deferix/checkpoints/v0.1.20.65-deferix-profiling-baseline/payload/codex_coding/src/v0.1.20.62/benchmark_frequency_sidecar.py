"""Measure external observer disturbance on fixed real valuation inputs."""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def summary(values):
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values))


def main(args):
    allowed = os.sched_getaffinity(0)
    assert {args.cpu, args.observer_cpu} <= allowed and args.cpu != args.observer_cpu
    args.output.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, {args.cpu})
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from benchmark_snapshot_cpu_cross import frozen_inputs, input_hashes, source_hashes, representative_hashes
    from snapshot_cpu_replay import reconstruct, execute, reset, verify
    from factor_reclaim_value import _identity
    from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
    import tree_factor_facts
    import torch

    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    previous = tree_factor_facts.use_record_fact_cache
    observer = None
    stop_file = None
    try:
        payload = frozen_inputs(args.capture_dir)
        contexts = [reconstruct(c) for c in payload["snapshots"]]
        verification = [verify(context) for context in contexts]
        control = representative_hashes(payload)[-1]
        hash_function = _identity if control["function"] == "valuation_identity" else _token_prefix_identity
        sources = source_hashes()
        sidecar = HERE / "cpu_frequency_sidecar.py"
        sources[str(sidecar)] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
        save(args.output / "contract.json", dict(
            worker_cpu=args.cpu, observer_cpu=args.observer_cpu,
            original_affinity=sorted(allowed), rounds=args.rounds, cycles=args.cycles,
            observer_order=[False, True, True, False], interval_s=0.2,
            inputs=input_hashes(args.capture_dir), sources=sources, verification=verification,
            scope="CPU-only real valuation replay with frozen READY producer; not TTFT",
            limits=["No hardware-counter permissions. Sidecar uses driver frequency estimates.",
                    "Observer runs on another core but can still issue target-core callbacks.",
                    "Fixed warm inputs and200ms prewarm do not reproduce online idle/batch behavior.",
                    "OS-wide core exclusivity is not established; no frequency/governor changes."]
        ))
        samples, blocks = [], []
        for repeat in range(args.rounds):
            for position, enabled in enumerate((False, True, True, False)):
                block_id = repeat * 4 + position
                folder = args.output / f"block{block_id:02d}"
                folder.mkdir()
                ready, stop_file = folder / "ready", folder / "stop"
                command = None
                if enabled:
                    command = ["taskset", "-c", str(args.observer_cpu), sys.executable, "-B", str(sidecar),
                        "--cpus", str(args.cpu), "--observer-cpu", str(args.observer_cpu),
                        "--interval", "0.2", "--duration", "30", "--output", str(folder / "observer"),
                        "--ready-file", str(ready), "--stop-file", str(stop_file)]
                    with (folder / "observer.log").open("w") as log:
                        observer = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    deadline = time.monotonic() + 10
                    while not ready.exists():
                        if observer.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError(f"Observer failed readiness: {folder}")
                        time.sleep(0.01)
                gc.collect()
                tree_factor_facts.use_record_fact_cache = True
                warm_until = time.perf_counter() + 0.2
                while time.perf_counter() < warm_until:
                    for context in contexts:
                        reset(context)
                        execute(context)
                started = time.perf_counter_ns()
                gc_before = gc.get_stats()
                for cycle in range(args.cycles):
                    order = (False, True, True, False) if cycle % 2 == 0 else (True, False, False, True)
                    for cached in order:
                        tree_factor_facts.use_record_fact_cache = cached
                        for index, context in enumerate(contexts):
                            reset(context)
                            start, cpu_start = time.perf_counter_ns(), time.thread_time_ns()
                            value = execute(context)
                            end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
                            samples.append(dict(block=block_id, observer=enabled, repeat=repeat, cycle=cycle,
                                cached=cached, operation="capture", input=index,
                                start_ns=start, end_ns=end, wall_ms=(end-start)/1e6,
                                cpu_ms=(cpu_end-cpu_start)/1e6))
                            del value
                        start, cpu_start = time.perf_counter_ns(), time.thread_time_ns()
                        value = hash_function(control["tokens"])
                        end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
                        samples.append(dict(block=block_id, observer=enabled, repeat=repeat, cycle=cycle,
                            cached=cached, operation="hash", input=control["index"],
                            start_ns=start, end_ns=end, wall_ms=(end-start)/1e6,
                            cpu_ms=(cpu_end-cpu_start)/1e6))
                        assert value == control["output"]
                ended = time.perf_counter_ns()
                block = dict(id=block_id, observer=enabled, repeat=repeat, position=position,
                             start_ns=started, end_ns=ended, command=command,
                             gc_before=gc_before, gc_after=gc.get_stats(),
                             affinity=sorted(os.sched_getaffinity(0)))
                if observer is not None:
                    stop_file.touch()
                    code = observer.wait(timeout=10)
                    observer = None
                    assert code == 0, f"Observer failed: {folder}"
                assert block["affinity"] == [args.cpu]
                blocks.append(block)
                save(folder / "timing.json", block)
                raw = [row for row in samples if row["block"] == block_id]
                with (folder / "raw.jsonl").open("w") as stream:
                    stream.writelines(json.dumps(row) + "\n" for row in raw)
                print(f"Completed block{block_id}: external observer={enabled}", flush=True)
        after_verification = [verify(context) for context in contexts]
        assert verification == after_verification
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected
                   for p, expected in sources.items())
        totals = []
        for block in blocks:
            cells = defaultdict(list)
            for row in samples:
                if row["block"] == block["id"]:
                    cells[row["operation"], row["cached"], row["input"]].append(row["wall_ms"])
            off, on = (sum(statistics.median(v) for (op, c, _), v in cells.items()
                           if op == "capture" and c == cached) for cached in (False, True))
            totals.append(dict(block=block["id"], observer=block["observer"],
                off_ms=off, on_ms=on, cache_reduction_pct=100 * (1-on/off),
                hash_ms=statistics.median([row["wall_ms"] for row in samples
                    if row["block"] == block["id"] and row["operation"] == "hash"])))
        pooled = {str(enabled): {key: summary([r[key] for r in totals if r["observer"] == enabled])
                  for key in ("off_ms", "on_ms", "cache_reduction_pct", "hash_ms")}
                  for enabled in (False, True)}
        result = dict(status="complete", blocks=blocks, per_block=totals, pooled=pooled,
                      sources_unchanged=True, equality_verified=True,
                      interpretation="Per-block sums of per-input medians; not end-to-end sequence latency")
        save(args.output / "summary.json", result)
        print(json.dumps(dict(pooled=pooled), indent=2), flush=True)
    finally:
        if observer is not None:
            if stop_file is not None:
                stop_file.touch()
            try:
                observer.wait(timeout=10)
            except subprocess.TimeoutExpired:
                observer.terminate()
                observer.wait(timeout=10)
        tree_factor_facts.use_record_fact_cache = previous
        os.sched_setaffinity(0, allowed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, default=ROOT / "codex_coding/results/v0.1.20.62/cpu_inputs_req84_r2/state_plain/cpu_inputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=40)
    parser.add_argument("--observer-cpu", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=10)
    main(parser.parse_args())
