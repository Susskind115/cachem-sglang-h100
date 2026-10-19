"""A/B restore ablations at the actual TP4 per-rank Qwen3.5-35B geometry."""

import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import torch

from token_restore_probe import TokenGraph
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayTensorSpec,
    ReplaySSMConvReplayGatheredPayload,
)
from sglang.srt.model_executor import gdn_convreplay_restore_graph as old
from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.61/full_factor_restore_probe"


def state_only_restore(
    *,
    source_state,
    destination_state,
    conv_inputs,
    base_conv,
    factor_g,
    factor_beta,
    conv_weights,
    conv_bias,
    group_size=16,
):
    layers, heads, d, _ = source_state.shape
    tokens = conv_inputs.shape[-1]
    query, index, initial = old._conv_metadata(conv_inputs.device, tokens)
    destination_state.copy_(source_state)
    for start in range(0, layers, group_size):
        end = min(layers, start + group_size)
        parts = [
            old.causal_conv1d_fn(
                conv_inputs[layer].contiguous(),
                conv_weights[layer],
                conv_bias[layer],
                base_conv[layer].unsqueeze(0).clone(),
                query,
                [tokens],
                cache_indices=index,
                has_initial_state=initial,
                activation="silu",
            )
            for layer in range(start, end)
        ]
        convolved = torch.stack(parts)
        mixed = convolved.transpose(1, 2).reshape(
            (end - start) * tokens, convolved.shape[1]
        )
        _, k, v = old.fused_qkv_split_gdn_prefill(
            mixed, heads // 2, heads // 2, heads, d, d, d
        )
        k = old.l2norm_fwd(k.view(end - start, tokens, heads // 2, d))
        v = v.view(end - start, tokens, heads, d)
        g = chunk_local_cumsum(
            factor_g[start:end].transpose(1, 2).contiguous(), chunk_size=64
        )
        beta = factor_beta[start:end].transpose(1, 2).contiguous()
        w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta)
        chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=destination_state[start:end],
            initial_state_indices=old._state_indices(source_state.device, layers)[
                : end - start
            ],
            save_new_value=False,
            update_state=True,
        )


def segments(length):
    result = []
    for offset in range(0, length, 256):
        result.extend(old.split_convreplay_restore_segments(min(256, length - offset)))
    return result


def measure(fn, repeats):
    cpu, wall, event = [], [], []
    for _ in range(repeats):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        c, t = time.thread_time(), time.perf_counter()
        fn()
        cpu.append((time.thread_time() - c) * 1000)
        wall.append((time.perf_counter() - t) * 1000)
        b.record()
        b.synchronize()
        event.append(a.elapsed_time(b))
    return dict(
        cpu_ms=statistics.median(cpu),
        host_wall_ms=statistics.median(wall),
        cuda_event_span_ms=statistics.median(event),
    )


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(61630)
    torch.set_num_threads(1)
    spec = ReplaySSMConvReplayTensorSpec(30, 2048, 8, beta_dtype=torch.float32)
    device = torch.device("cuda:0")
    cap = 32768
    pool = SimpleNamespace(
        spec=spec,
        device=device,
        conv_inputs=torch.randn(
            spec.layers, spec.conv_dim, cap, device=device, dtype=torch.bfloat16
        )
        * 0.1,
        factor_g=torch.full((spec.layers, spec.heads_v, cap), -0.01, device=device),
        factor_beta=torch.full((spec.layers, spec.heads_v, cap), 0.1, device=device),
    )
    source = torch.randn(spec.layers, spec.heads_v, 128, 128, device=device) * 0.1
    before = source.clone()
    base = (
        torch.randn(spec.layers, spec.conv_dim, 3, device=device, dtype=torch.bfloat16)
        * 0.1
    )
    weights = (
        torch.randn(spec.layers, spec.conv_dim, 4, device=device, dtype=torch.bfloat16)
        * 0.1
    )
    bias = (
        torch.randn(spec.layers, spec.conv_dim, device=device, dtype=torch.bfloat16)
        * 0.01
    )
    lengths = (16, 64, 100, 256, 512, 935)
    warm = sorted({s for length in lengths for s in segments(length)})
    full = old.ReplaySSMConvReplayRestoreGraphLibrary(
        spec=spec, conv_weights=weights, conv_bias=bias
    )
    full.warm(tuple(warm))
    original = old.run_grouped_convreplay_restore
    old.run_grouped_convreplay_restore = state_only_restore
    state = old.ReplaySSMConvReplayRestoreGraphLibrary(
        spec=spec, conv_weights=weights, conv_bias=bias
    )
    try:
        state.warm(tuple(warm))
    finally:
        old.run_grouped_convreplay_restore = original
    slot_buffer = torch.zeros(1024, device=device, dtype=torch.int64)
    direct = {
        t: TokenGraph(pool, weights, bias, t, slot_buffer)
        for t in sorted(set(warm) | set(lengths))
    }
    rows = []
    operations = []
    failures = []
    for length in lengths:
        # Four contiguous fragments model a shared trunk and appended branch pieces.
        slots = [(i // 256) * 4096 + i % 256 for i in range(length)]
        ids = torch.tensor(slots, device=device, dtype=torch.int64)
        host_slots = torch.tensor(slots, dtype=torch.int64, pin_memory=True)

        def gather(ids=ids, length=length):
            return ReplaySSMConvReplayGatheredPayload(
                pool.conv_inputs.index_select(2, ids),
                base,
                pool.factor_g.index_select(2, ids),
                pool.factor_beta.index_select(2, ids),
                length,
            )

        payload = gather()

        def grouped(library, payload):
            temporal, conv = source, base
            cursor = 0
            while cursor < payload.token_length:
                end = min(cursor + 256, payload.token_length)
                window = (
                    base
                    if cursor == 0
                    else payload.conv_inputs[:, :, cursor - 3 : cursor]
                )
                part = ReplaySSMConvReplayGatheredPayload(
                    payload.conv_inputs[:, :, cursor:end],
                    window,
                    payload.factor_g[:, :, cursor:end],
                    payload.factor_beta[:, :, cursor:end],
                    end - cursor,
                )
                temporal, conv = library.restore(source_state=temporal, payload=part)
                cursor = end
            return temporal, conv

        def indirect(one_graph=False, length=length, host_slots=host_slots):
            slot_buffer[:length].copy_(host_slots, non_blocking=True)
            temporal = source
            offset = 0
            for t in [length] if one_graph else segments(length):
                temporal, conv = direct[t].replay_token(temporal, base, offset)
                offset += t
            return temporal, conv

        cases = {
            "full_gather": lambda gather=gather: grouped(full, gather()),
            "state_only_gather": lambda gather=gather: grouped(state, gather()),
            "state_only_pregathered": lambda payload=payload: grouped(state, payload),
            "direct_segmented": indirect,
            "direct_one_graph": lambda indirect=indirect: indirect(True),
        }
        expected = grouped(full, payload)
        expected = tuple(t.clone() for t in expected)
        errors = {}
        for name, fn in list(cases.items()):
            actual = fn()
            torch.cuda.synchronize()
            errors[name] = float((actual[0] - expected[0]).abs().max())
            try:
                torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
            except AssertionError as exc:
                failure = dict(
                    tokens=length,
                    variant=name,
                    max_abs_state_error=errors[name],
                    error=str(exc),
                )
                failures.append(failure)
                (OUT / "differential_failures.json").write_text(
                    json.dumps(failures, indent=2) + "\n"
                )
                print(json.dumps(failure), flush=True)
                if name != "direct_one_graph":
                    raise
                del cases[name]
        torch.testing.assert_close(source, before, rtol=0, atol=0)
        for fn in cases.values():
            for _ in range(4):
                fn()
        torch.cuda.synchronize()
        timings = {name: [] for name in cases}
        for turn in range(3):
            order = list(cases) if turn % 2 == 0 else list(reversed(cases))
            for name in order:
                timings[name].append(measure(cases[name], args.repeats))
        row = dict(
            tokens=length,
            segments=segments(length),
            state_errors=errors,
            timings={
                name: {k: statistics.median(r[k] for r in values) for k in values[0]}
                for name, values in timings.items()
            },
            gather_only=measure(gather, args.repeats),
        )
        rows.append(row)
        (
            OUT / ("profile_partial.json" if args.profile else "plain_partial.json")
        ).write_text(json.dumps(rows, indent=2) + "\n")
        operations.append((length, cases))
        print(json.dumps(row), flush=True)
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for length, cases in operations:
            for name, fn in cases.items():
                for repeat in range(3):
                    with torch.cuda.nvtx.range(f"RESTORE/{length}/{name}/{repeat}"):
                        fn()
                        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    report = dict(
        rows=rows,
        differential_failures=failures,
        shape=dict(
            layers=30, heads_per_rank=8, head_dim=128, conv_dim=2048, arena_tokens=cap
        ),
        limits=[
            "Single A100 rank at TP4 geometry, no inter-rank communication or online planning.",
            "Warm synthetic payloads; timings are not measured end-to-end serving improvements.",
            "CUDA-event spans include submission gaps; use Nsight kernel unions for pure GPU attribution.",
            "Direct path combines removal of gather, fused K/V preprocessing and all-layer batching.",
            "Pre-gathered mode is diagnostic only and excludes actual gather cost.",
        ],
    )
    (OUT / ("profile_run.json" if args.profile else "plain.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--profile", action="store_true")
    main(parser.parse_args())
