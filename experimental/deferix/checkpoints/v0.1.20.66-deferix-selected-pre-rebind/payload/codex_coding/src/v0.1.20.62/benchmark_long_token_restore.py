"""Fixed-geometry old segmented versus long single-graph restore microbenchmark.

Run from a Python environment with SGLang/Triton installed on one allocated GPU:
    python codex_coding/src/v0.1.20.62/benchmark_long_token_restore.py
The output is created exclusively; an existing measurement is never replaced.
"""

import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v0.1.20.61"))

from token_restore_probe import TokenRestoreLibrary  # noqa: E402
from long_token_restore import LongTokenRestoreLibrary  # noqa: E402
from sglang.srt.mem_cache.replayssm_convreplay_factor import (  # noqa: E402
    ReplaySSMConvReplayTensorSpec,
)


OUTPUT = (
    HERE.parents[1]
    / "results/v0.1.20.62/long_restore_graphs/micro.json"
)
SEED = 62062
LENGTHS = (16, 35, 64, 100, 256, 512, 935, 1024, 2048, 4096, 8192)
ROUNDS = 3
REPEATS = 10
CAPACITY = 16384
BUCKETS = tuple(1 << power for power in range(4, 14))


def make_payload(layers, heads, capacity=CAPACITY):
    """Synthetic, deterministic data with the production per-rank D=128 geometry."""
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    spec = ReplaySSMConvReplayTensorSpec(
        layers, 2 * heads * 128, heads, beta_dtype=torch.float32
    )
    pool = SimpleNamespace(
        spec=spec,
        device=device,
        conv_inputs=torch.empty(
            layers, spec.conv_dim, capacity, device=device, dtype=torch.bfloat16
        ).normal_(0, 0.1),
        factor_g=torch.full(
            (layers, heads, capacity), -0.01, device=device, dtype=torch.float32
        ),
        factor_beta=torch.full(
            (layers, heads, capacity), 0.1, device=device, dtype=torch.float32
        ),
    )
    weights = torch.empty(
        layers, spec.conv_dim, 4, device=device, dtype=torch.bfloat16
    ).normal_(0, 0.1)
    bias = torch.empty(
        layers, spec.conv_dim, device=device, dtype=torch.bfloat16
    ).normal_(0, 0.01)
    source = torch.empty(layers, heads, 128, 128, device=device).normal_(0, 0.1)
    base = torch.empty(
        layers, spec.conv_dim, 3, device=device, dtype=torch.bfloat16
    ).normal_(0, 0.1)
    return pool, weights, bias, source, base


def slots_for_length(length, capacity=CAPACITY):
    # A fixed permutation prefix preserves the payload when the length changes.
    return [(7 * index + 13) % capacity for index in range(length)]


def memory_snapshot():
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def warm_library(library):
    torch.cuda.synchronize()
    before = memory_snapshot()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    library.warm()
    torch.cuda.synchronize()
    after = memory_snapshot()
    return {
        "warmup_wall_s": time.perf_counter() - began,
        "graph_count": len(library.graphs),
        "graph_lengths": sorted(library.graphs),
        "allocated_delta_bytes": after["allocated_bytes"] - before["allocated_bytes"],
        "reserved_delta_bytes": after["reserved_bytes"] - before["reserved_bytes"],
        "baseline": before,
        "after_warmup": after,
    }


def numeric_error(actual, expected):
    diff = (actual.float() - expected.float()).abs()
    scale = expected.float().abs().amax().clamp_min(1e-12)
    return {
        "max_abs": diff.amax().item(),
        "mean_abs": diff.mean().item(),
        "max_abs_over_reference_max": (diff.amax() / scale).item(),
        "actual_finite": bool(torch.isfinite(actual).all().item()),
        "reference_finite": bool(torch.isfinite(expected).all().item()),
    }


def time_call(fn):
    torch.cuda.synchronize()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    began = time.perf_counter()
    cpu_began = time.thread_time()
    fn()
    cpu_submitted = time.thread_time()
    submitted = time.perf_counter()
    last.record()
    last.synchronize()
    finished = time.perf_counter()
    return {
        "cpu_submit_ms": (cpu_submitted - cpu_began) * 1000,
        "host_submit_ms": (submitted - began) * 1000,
        "host_wall_ms": (finished - began) * 1000,
        "cuda_event_span_ms": first.elapsed_time(last),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to replace existing measurement: {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires an allocated CUDA device")
    torch.set_num_threads(1)
    pool, weights, bias, source, base = make_payload(layers=30, heads=8)
    old = TokenRestoreLibrary(pool, weights, bias, max_tokens=8192)
    old_warm = warm_library(old)
    new = LongTokenRestoreLibrary(pool, weights, bias, max_tokens=8192)
    new_warm = warm_library(new)
    if tuple(sorted(new.graphs)) != BUCKETS:
        raise AssertionError(f"Expected all long buckets, got {sorted(new.graphs)}")

    rows = []
    for length in LENGTHS:
        slots = slots_for_length(length)
        old_state, old_conv = old.restore(source, base, slots)
        torch.cuda.synchronize()
        old_state, old_conv = old_state.clone(), old_conv.clone()
        new_state, new_conv = new.restore(source, base, slots)
        torch.cuda.synchronize()
        state_error = numeric_error(new_state, old_state)
        conv_error = numeric_error(new_conv, old_conv)
        if not state_error["actual_finite"] or not conv_error["actual_finite"]:
            raise AssertionError(f"Non-finite result for length={length}")
        samples = {"old_segmented": [], "new_single_graph": []}
        funcs = {
            "old_segmented": lambda: old.restore(source, base, slots),
            "new_single_graph": lambda: new.restore(source, base, slots),
        }
        for round_index in range(ROUNDS):
            order = ("old_segmented", "new_single_graph")
            if round_index % 2:
                order = order[::-1]
            for lane in order:
                for _ in range(REPEATS):
                    samples[lane].append(
                        {"round": round_index, **time_call(funcs[lane])}
                    )
        timing = {
            lane: {
                "samples": data,
                "median_cpu_submit_ms": statistics.median(
                    entry["cpu_submit_ms"] for entry in data
                ),
                "median_host_submit_ms": statistics.median(
                    entry["host_submit_ms"] for entry in data
                ),
                "median_host_wall_ms": statistics.median(
                    entry["host_wall_ms"] for entry in data
                ),
                "median_cuda_event_span_ms": statistics.median(
                    entry["cuda_event_span_ms"] for entry in data
                ),
            }
            for lane, data in samples.items()
        }
        row = {
            "length": length,
            "new_bucket": next(bucket for bucket in BUCKETS if bucket >= length),
            "reference": "old segmented into <=256-token exact graphs",
            "state_error": state_error,
            "conv_error": conv_error,
            "timing": timing,
        }
        rows.append(row)
        print(
            json.dumps(
                {
                    "length": length,
                    "state_error": state_error,
                    "conv_error": conv_error,
                    "medians_ms": {
                        lane: {
                            metric: value
                            for metric, value in stats.items()
                            if metric.startswith("median_")
                        }
                        for lane, stats in timing.items()
                    },
                }
            ),
            flush=True,
        )

    result = {
        "device": torch.cuda.get_device_name(0),
        "seed": SEED,
        "geometry": {
            "layers": 30,
            "heads_v": 8,
            "head_dim": 128,
            "conv_dim": 2048,
            "conv_window": 3,
            "capacity": CAPACITY,
        },
        "lengths": LENGTHS,
        "rounds": ROUNDS,
        "repeats_per_round_per_lane": REPEATS,
        "warmup": {"old_segmented": old_warm, "new_single_graph": new_warm},
        "end_memory": memory_snapshot(),
        "rows": rows,
        "limitations": [
            "Synthetic fixed-seed payload; no online routing or service contention.",
            "Warmup memory deltas include graph buffers and library metadata; reserved bytes include allocator caching.",
            "CPU submit uses thread_time (active calling-thread CPU); host submit uses perf_counter until restore returns.",
            "Host wall includes synchronization; CUDA event spans include CPU launch gaps and are not kernel-only timings.",
            "Numerical differences include old <=256 segmentation versus new padded single-graph execution.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
