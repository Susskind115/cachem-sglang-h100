"""Calibrate B1 Full Factor cost to a usable active State on one allocated GPU.

Run with CUDA_VISIBLE_DEVICES assigned by the caller, for example:
    CUDA_VISIBLE_DEVICES=4 python codex_coding/src/v0.1.20.62/calibrate_factor_aware_restore.py \
        --output codex_coding/results/v0.1.20.62/factor_aware_restore.json

The output is written exclusively; this is a single-rank synthetic surrogate,
not an online serving or kernel-only measurement.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LENGTHS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
ROUNDS = 3
REPEATS = 10
LAYERS = 30
HEADS = 8
MAX_TOKENS = 8192
ACTIVE_SLOT = 1
ROWS = (0,)
WARM_CALLS = 2
GUARD_SLOT = 0
GUARD_STATE = -17.0
GUARD_CONV = -23.0


def tensor_layout(tensor):
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
    }


def source_hashes():
    paths = (
        HERE / "calibrate_factor_aware_restore.py",
        HERE / "benchmark_long_token_restore.py",
        HERE / "long_token_restore.py",
        HERE.parent / "v0.1.20.61/full_factor_cache.py",
        ROOT / "main_lib/sglang/python/sglang/srt/model_executor/convreplay_transfer_graph.py",
    )
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def sample_call(fn, round_index, repeat_index):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    host_start = time.perf_counter()
    cpu_start = time.thread_time()
    fn()
    cpu_ms = (time.thread_time() - cpu_start) * 1000
    host_submit_ms = (time.perf_counter() - host_start) * 1000
    end.record()
    end.synchronize()
    return {
        "round": round_index,
        "repeat": repeat_index,
        "cuda_event_span_ms": start.elapsed_time(end),
        "cpu_submit_ms": cpu_ms,
        "host_submit_ms": host_submit_ms,
    }


def median_event(samples):
    return statistics.median(sample["cuda_event_span_ms"] for sample in samples)


def median_cpu(samples):
    return statistics.median(sample["cpu_submit_ms"] for sample in samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing measurement: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("An allocated CUDA device is required")

    sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
    from benchmark_long_token_restore import (
        BUCKETS,
        CAPACITY,
        SEED,
        make_payload,
        slots_for_length,
    )
    from long_token_restore import LongTokenRestoreLibrary
    from sglang.srt.model_executor.convreplay_transfer_graph import (
        ConvReplayTransferGraph,
    )

    if tuple(BUCKETS) != LENGTHS:
        raise RuntimeError(f"Restore buckets changed: {BUCKETS}")
    torch.set_num_threads(1)
    started_utc = datetime.now(timezone.utc).isoformat()
    pool, weights, bias, zero_state, zero_conv = make_payload(
        layers=LAYERS, heads=HEADS
    )
    zero_state.zero_()
    zero_conv.zero_()
    spec = pool.spec

    # The physical source is a per-slot view, as in the State replica pool.
    physical_temporal_storage = torch.empty(
        (LAYERS, 2, HEADS, spec.head_dim, spec.head_dim),
        device=pool.device, dtype=torch.float32,
    ).normal_(0, 0.1)
    physical_conv_storage = torch.empty(
        (LAYERS, 2, spec.conv_dim, spec.conv_window),
        device=pool.device, dtype=torch.bfloat16,
    ).normal_(0, 0.1)
    physical_state = physical_temporal_storage[:, 1]
    physical_conv = physical_conv_storage[:, 1]

    active_state = torch.empty_like(physical_temporal_storage)
    active_conv = torch.empty_like(physical_conv_storage)
    active_state[:, GUARD_SLOT].fill_(GUARD_STATE)
    active_conv[:, GUARD_SLOT].fill_(GUARD_CONV)
    gpu_slots = torch.tensor([ACTIVE_SLOT], device=pool.device, dtype=torch.int64)
    transfer = ConvReplayTransferGraph(active_state, active_conv)
    library = LongTokenRestoreLibrary(pool, weights, bias, max_tokens=MAX_TOKENS)
    library.warm()
    if tuple(sorted(library.graphs)) != LENGTHS:
        raise RuntimeError(f"Missing prewarmed restore buckets: {sorted(library.graphs)}")

    slots_by_length = {length: slots_for_length(length, CAPACITY) for length in LENGTHS}

    def physical_copy():
        transfer.copy(
            physical_state, physical_conv, active_state, active_conv, ROWS, gpu_slots
        )

    def recover_and_copy(slots):
        # Pass the graph's returned output pointers directly to the online copy API.
        state, conv = library.restore(zero_state, zero_conv, slots)
        transfer.copy(state, conv, active_state, active_conv, ROWS, gpu_slots)

    calls = {length: (lambda slots=slots_by_length[length]: recover_and_copy(slots))
             for length in LENGTHS}
    for _ in range(WARM_CALLS):
        physical_copy()
        for length in LENGTHS:
            calls[length]()
    torch.cuda.synchronize(pool.device)

    def verify_transfer(state, conv, label):
        torch.cuda.synchronize(pool.device)
        metadata = transfer.graphs[1][0][0].tolist()
        expected = {
            0: state.data_ptr(), 1: active_state.data_ptr(),
            5: conv.data_ptr(), 6: active_conv.data_ptr(),
            10: ROWS[0], 11: gpu_slots.data_ptr(),
        }
        if any(metadata[index] != value for index, value in expected.items()):
            raise AssertionError(f"{label}: transfer metadata did not use the source/destination pointers")
        if not torch.equal(active_state[:, ACTIVE_SLOT], state):
            raise AssertionError(f"{label}: transferred temporal State differs from source")
        if not torch.equal(active_conv[:, ACTIVE_SLOT], conv):
            raise AssertionError(f"{label}: transferred conv State differs from source")
        if not bool(torch.all(active_state[:, GUARD_SLOT] == GUARD_STATE).item()):
            raise AssertionError(f"{label}: transfer overwrote the other temporal slot")
        if not bool(torch.all(active_conv[:, GUARD_SLOT] == GUARD_CONV).item()):
            raise AssertionError(f"{label}: transfer overwrote the other conv slot")
        return {"temporal_ptr": state.data_ptr(), "conv_ptr": conv.data_ptr()}

    def poison_destination():
        active_state[:, ACTIVE_SLOT].fill_(float("nan"))
        active_conv[:, ACTIVE_SLOT].fill_(float("nan"))

    poison_destination()
    physical_copy()
    verified_sources = {"physical_state": verify_transfer(
        physical_state, physical_conv, "len0"
    ), "restore": {}}
    for length in LENGTHS:
        poison_destination()
        state, conv = library.restore(zero_state, zero_conv, slots_by_length[length])
        graph = library.graphs[length]
        if state.data_ptr() != graph.state.data_ptr() or conv.data_ptr() != graph.conv.data_ptr():
            raise AssertionError(f"length={length}: restore returned unexpected output pointers")
        transfer.copy(state, conv, active_state, active_conv, ROWS, gpu_slots)
        verified_sources["restore"][str(length)] = verify_transfer(
            state, conv, f"length={length}"
        )

    samples = {"physical_state": [], "restore": {str(n): [] for n in LENGTHS}}
    for round_index in range(ROUNDS):
        order = (0, *LENGTHS) if round_index % 2 == 0 else (*reversed(LENGTHS), 0)
        for length in order:
            lane = samples["physical_state"] if length == 0 else samples["restore"][str(length)]
            fn = physical_copy if length == 0 else calls[length]
            for repeat_index in range(REPEATS):
                lane.append(sample_call(fn, round_index, repeat_index))

    device_properties = torch.cuda.get_device_properties(pool.device)
    result = {
        "restore_ms": {
            str(length): median_event(samples["restore"][str(length)])
            for length in LENGTHS
        },
        "physical_state_ms": median_event(samples["physical_state"]),
        "provenance": {
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "device": {
                "name": device_properties.name,
                "index": pool.device.index,
                "compute_capability": [device_properties.major, device_properties.minor],
                "total_memory_bytes": device_properties.total_memory,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
            },
            "geometry": {
                "layers": LAYERS,
                "heads_v": HEADS,
                "head_dim": spec.head_dim,
                "conv_dim": spec.conv_dim,
                "conv_window": spec.conv_window,
                "factor_capacity_tokens": CAPACITY,
                "max_restore_tokens": MAX_TOKENS,
                "batch_rows": list(ROWS),
                "active_slot": ACTIVE_SLOT,
                "gpu_slots": [ACTIVE_SLOT],
                "seed": SEED,
            },
            "tensor_layouts": {
                "factor_conv_inputs": tensor_layout(pool.conv_inputs),
                "factor_g": tensor_layout(pool.factor_g),
                "factor_beta": tensor_layout(pool.factor_beta),
                "zero_state": tensor_layout(zero_state),
                "zero_conv": tensor_layout(zero_conv),
                "physical_state": tensor_layout(physical_state),
                "physical_conv": tensor_layout(physical_conv),
                "active_state": tensor_layout(active_state),
                "active_conv": tensor_layout(active_conv),
                "restore_state_output": tensor_layout(library.graphs[MAX_TOKENS].state),
                "restore_conv_output": tensor_layout(library.graphs[MAX_TOKENS].conv),
            },
            "source_sha256": source_hashes(),
            "pre_sample_verification": {
                "exact_transfer": "torch.equal of both active-slot components against source after each transfer",
                "other_slot_guard": [GUARD_SLOT, GUARD_STATE, GUARD_CONV],
                "transfer_metadata": "source/destination pointers, row and GPU slot pointer checked for every lane",
                "source_pointers": verified_sources,
            },
            "cpu_submit_medians_ms": {
                "physical_state": median_cpu(samples["physical_state"]),
                "restore": {
                    str(length): median_cpu(samples["restore"][str(length)])
                    for length in LENGTHS
                },
            },
            "measurement": {
                "lengths": list(LENGTHS),
                "rounds": ROUNDS,
                "repeats_per_round": REPEATS,
                "warm_calls_per_lane": WARM_CALLS,
                "aggregation": "median of all 30 CUDA-event spans per lane, milliseconds",
                "physical_state_ms": "len0: physical State view -> active slot via transfer.copy",
                "restore_ms": "positive length: one LongTokenRestoreLibrary.restore replay -> same transfer.copy to active slot",
                "cpu_submit_ms": "calling-thread time around the two-call path (one call for len0)",
                "event_span_ms": "events on the current stream around host submission; synchronize only the end event per timed sample",
                "round_order": "len0 then ascending in rounds 0/2; descending then len0 in round 1",
            },
            "limitations": [
                "B1 single-rank synthetic surrogate for Qwen3.5-35B TP4 geometry; no online routing, planner, model forward or contention.",
                "Physical len0 uses a strided per-slot State source; positive restores use the warmed graph's returned source pointers without cloning.",
                "Input Factor slots and values are fixed-seed synthetic data, not serving cache contents.",
                "CUDA event span includes host launch gaps and transfer metadata upload; it is not kernel-only time.",
                "CPU submit is thread_time, excludes waiting for the end event; no extrapolation or smoothing is applied.",
            ],
        },
        "samples": samples,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
