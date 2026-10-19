"""Compare cross-layer restore with fused and endpoint-aware GDN execution.

Synthetic per-layer inputs preserve sequential suffix execution but omit the
transformer blocks between GDN layers. Timings are device intervals, not TTFT.
"""

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import torch
import triton

from probe_fused_factor_suffix import (
    Case, fixture, ReplaySSMLogicalNodeId, paged_kv_kernel,
    endpoint_window_kernel, causal_conv1d_fn, fused_qkv_split_gdn_prefill,
    l2norm_fwd, chunk_local_cumsum, chunk_gated_delta_rule_fwd_intra,
    chunk_gated_delta_rule_fwd_h, chunk_fwd_o,
    split_convreplay_restore_segments, fused_factor_suffix_h,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.60/multilayer_factor_suffix_probe"


class LayerSegment:
    def __init__(self, pool, parent, source, weights, bias, offset, tokens):
        self.pool, self.weights, self.bias = pool, weights, bias
        self.l, self.h, self.c, self.t = (
            pool.spec.layers, pool.spec.heads_v, pool.spec.conv_dim, tokens
        )
        slots = [pool.page_slot(p) for p in parent.pages]
        gates = [pool.gate_slot(p) for p in parent.pages]
        base = pool._conv_windows.window(parent.source_window)
        meta = slots + [0] * (32 - len(slots)) + gates + [0] * (32 - len(gates))
        meta += [source.data_ptr(), base.data_ptr(), offset, tokens, source.stride(0)]
        self.meta = torch.tensor(meta, device="cuda", dtype=torch.int64)
        self.raw_k = torch.empty((self.l, tokens, self.h // 2, 128),
                                 device="cuda", dtype=torch.bfloat16)
        self.v = torch.empty((self.l, tokens, self.h, 128),
                            device="cuda", dtype=torch.bfloat16)
        self.raw_g = torch.empty((self.l, tokens, self.h), device="cuda")
        self.beta = torch.empty_like(self.raw_g)

    def prepare(self):
        paged_kv_kernel[(triton.cdiv(self.t, 16), self.l * self.h)](
            self.pool.conv_inputs, self.pool.factor_g, self.pool.factor_beta,
            self.weights, self.bias, self.meta, self.raw_k, self.v,
            self.raw_g, self.beta, P=32, LAYERS=self.l, H=self.h, D=128,
            C=self.c, WINDOW=3, T=self.t, BT=16, BD=128, num_warps=4,
        )
        self.k = l2norm_fwd(self.raw_k)
        self.g = chunk_local_cumsum(self.raw_g, chunk_size=64)
        self.w, self.u, _ = chunk_gated_delta_rule_fwd_intra(
            k=self.k, v=self.v, g=self.g, beta=self.beta
        )


class MultilayerCase:
    def __init__(self, pool, parent, source, weights, bias, length, suffix, batch, sharing):
        self.pool, self.parent, self.source = pool, parent, source
        self.weights, self.bias = weights, bias
        self.l, self.h, self.c = pool.spec.layers, pool.spec.heads_v, pool.spec.conv_dim
        self.s, self.b = suffix, batch
        if sharing == "distinct":
            self.ends = list(range(length - batch + 1, length + 1))
        elif sharing == "mixed":
            self.ends = [length] * (batch // 2) + list(range(length - batch // 2, length))
        else:
            self.ends = [length] * batch
        counts = Counter(self.ends)
        self.unique = sorted(counts)
        self.shared = [end for end in self.unique if counts[end] > 1]
        self.paths, self.segments = {}, {}
        for end in self.unique:
            self.paths[end] = []
            offset = 0
            for tokens in split_convreplay_restore_segments(end):
                key = offset, tokens
                if key not in self.segments:
                    self.segments[key] = LayerSegment(
                        pool, parent, source, weights, bias, offset, tokens
                    )
                self.paths[end].append(self.segments[key])
                offset += tokens
        self.layer_indices = torch.arange(self.l, device="cuda", dtype=torch.int32)
        self.req_indices = torch.arange(batch, device="cuda", dtype=torch.int32)
        self.to_unique = torch.tensor([self.unique.index(e) for e in self.ends],
                                      device="cuda", dtype=torch.int64)
        self.starts = torch.arange(0, (batch + 1) * suffix, suffix,
                                   device="cuda", dtype=torch.int32)
        self.has_initial = torch.ones(batch, device="cuda", dtype=torch.bool)
        self.end_windows = torch.empty((self.l, len(self.unique), self.c, 3),
                                       device="cuda", dtype=torch.bfloat16)
        self.windows = torch.empty((self.l, batch, self.c, 3),
                                   device="cuda", dtype=torch.bfloat16)
        self.raw_suffix = torch.randn(self.l, batch * suffix, self.c,
                                      device="cuda", dtype=torch.bfloat16) * .1
        self.raw_g = -torch.rand(self.l, batch, suffix, self.h, device="cuda") * .03
        self.beta = torch.sigmoid(torch.randn_like(self.raw_g))
        shape = (self.l, batch, self.h, 128, 128)
        self.active = torch.empty(shape, device="cuda")
        self.final = torch.empty_like(self.active)
        self.bank = torch.empty((self.l, len(self.unique), self.h, 128, 128), device="cuda")
        self.hybrid_bank = torch.empty((self.l, 1 + len(self.shared), self.h, 128, 128),
                                       device="cuda")
        self.hybrid_bank[:, 0].copy_(source)
        self.prefix_debug = torch.empty_like(self.active)
        self.checkpoints = torch.empty((self.l, batch, triton.cdiv(suffix, 64),
                                        self.h, 128, 128), device="cuda", dtype=torch.bfloat16)
        self.new_v = torch.empty((self.l, batch, suffix, self.h, 128),
                                 device="cuda", dtype=torch.bfloat16)
        self.prefix_graph = Case.capture(self.prepare_prefix)
        self.descriptors = {}
        self.rows = {}
        for mode in ("fused", "hybrid"):
            descriptors = []
            rows = []
            for end in self.ends:
                restored = mode == "hybrid" and end in self.shared
                rows.append(1 + self.shared.index(end) if restored else 0)
            for layer in range(self.l):
                layer_meta = []
                for end in self.ends:
                    stages = self.paths[end]
                    restored = mode == "hybrid" and end in self.shared
                    for i in range(2):
                        seg = stages[min(i, len(stages) - 1)]
                        layer_meta.append([seg.k[layer].data_ptr(), seg.w[layer].data_ptr(),
                                           seg.u[layer].data_ptr(), seg.g[layer].data_ptr(),
                                           seg.t if i < len(stages) and not restored else 0])
                descriptors.append(layer_meta)
            self.descriptors[mode] = torch.tensor(descriptors, device="cuda", dtype=torch.int64).reshape(self.l, batch, 2, 5)
            self.rows[mode] = torch.tensor(rows, device="cuda", dtype=torch.int32)
        self.outputs, self.resources, self.graphs = {}, {}, {}
        self.graphs["reference"] = Case.capture(lambda: self.execute("reference"))
        # Capture records operations without populating newly allocated outputs.
        self.prefix_graph.replay()
        self.graphs["reference"].replay()
        self.resident = self.bank.index_select(1, self.to_unique).clone()
        self.graphs["fused"] = Case.capture(lambda: self.execute("fused"))
        # Uniform batches retain the corresponding existing execution path.
        if len(self.shared) == len(self.unique):
            self.hybrid_choice = "reference"
            self.graphs["hybrid"] = self.graphs["reference"]
        elif not self.shared:
            self.hybrid_choice = "fused"
            self.graphs["hybrid"] = self.graphs["fused"]
        else:
            self.hybrid_choice = "mixed"
            self.graphs["hybrid"] = Case.capture(lambda: self.execute("hybrid"))
        self.graphs["physical"] = Case.capture(lambda: self.execute("physical"))

    def prepare_prefix(self):
        for segment in self.segments.values():
            segment.prepare()
        for i, end in enumerate(self.unique):
            seg = self.paths[end][-1]
            # The kernel writes contiguous layers; copying a view would add work.
            window = torch.empty((self.l, self.c, 3), device="cuda", dtype=torch.bfloat16)
            endpoint_window_kernel[(triton.cdiv(self.c * 3, 256), self.l)](
                self.pool.conv_inputs, seg.meta, window, P=32, LAYERS=self.l,
                C=self.c, WINDOW=3, T=seg.t, BLOCK=256,
            )
            self.end_windows[:, i].copy_(window)
        torch.index_select(self.end_windows, 1, self.to_unique, out=self.windows)

    def restore(self, target, end):
        target.copy_(self.source)
        for seg in self.paths[end]:
            chunk_gated_delta_rule_fwd_h(
                k=seg.k, w=seg.w, u=seg.u, g=seg.g,
                initial_state=target, initial_state_indices=self.layer_indices,
                save_new_value=False, update_state=True,
            )

    def prepare_suffix(self, layer):
        convolved = causal_conv1d_fn(
            self.raw_suffix[layer].T, self.weights[layer], self.bias[layer],
            self.windows[layer], self.starts, [self.s] * self.b,
            cache_indices=self.req_indices, has_initial_state=self.has_initial,
            activation="silu",
        ).T
        q, k, v = fused_qkv_split_gdn_prefill(
            convolved, self.h // 2, self.h // 2, self.h, 128, 128, 128
        )
        q = l2norm_fwd(q.reshape(self.b, self.s, self.h // 2, 128))
        k = l2norm_fwd(k.reshape(self.b, self.s, self.h // 2, 128))
        g = chunk_local_cumsum(self.raw_g[layer], chunk_size=64)
        w, u, _ = chunk_gated_delta_rule_fwd_intra(
            k=k, v=v.reshape(self.b, self.s, self.h, 128), g=g, beta=self.beta[layer]
        )
        return q, k, w, u, g

    def execute(self, mode):
        if mode == "reference":
            for i, end in enumerate(self.unique):
                self.restore(self.bank[:, i], end)
            torch.index_select(self.bank, 1, self.to_unique, out=self.active)
        elif mode == "hybrid":
            for i, end in enumerate(self.shared):
                self.restore(self.hybrid_bank[:, i + 1], end)
        elif mode == "physical":
            self.active.copy_(self.resident)
        outputs = []
        for layer in range(self.l):
            q, k, w, u, g = self.prepare_suffix(layer)
            if mode in ("reference", "physical"):
                h, v = chunk_gated_delta_rule_fwd_h(
                    k=k, w=w, u=u, g=g, initial_state=self.active[layer],
                    initial_state_indices=self.req_indices, save_new_value=True, update_state=True,
                )
            else:
                source = self.hybrid_bank[layer] if mode == "hybrid" else self.source[layer:layer + 1]
                compiled = fused_factor_suffix_h[(4, self.b * self.h)](
                    source, self.rows[mode], self.descriptors[mode][layer],
                    k, w, u, g, self.checkpoints[layer], self.new_v[layer],
                    self.final[layer], self.prefix_debug[layer],
                    H=self.h, HK=self.h // 2, S=self.s, BV=32, DEBUG=False,
                    num_warps=4, num_stages=2,
                )
                self.resources[mode] = dict(registers=compiled.n_regs, spills=compiled.n_spills)
                h, v = self.checkpoints[layer], self.new_v[layer]
            outputs.append(chunk_fwd_o(q, k, v, h, g, scale=128 ** -.5))
        self.outputs[mode] = outputs

    def verify(self, library, views):
        before = self.source.clone()
        self.prefix_graph.replay()
        self.graphs["reference"].replay()
        expected_state = self.active.clone()
        expected_outputs = [x.clone() for x in self.outputs["reference"]]
        for i, end in enumerate(self.unique):
            if end not in views:
                views[end] = self.pool.publish_view(
                    self.parent, ReplaySSMLogicalNodeId("probe", f"multilayer-{end}", 896 + end)
                )
            actual, _ = library.restore(self.source, views[end])
            torch.testing.assert_close(self.bank[:, i], actual, rtol=1e-5, atol=1e-6)
        errors = {}
        for mode in ("fused", "hybrid", "physical"):
            # Restore conv history overwritten by the preceding suffix graph.
            self.prefix_graph.replay()
            self.graphs[mode].replay()
            effective = self.hybrid_choice if mode == "hybrid" and self.hybrid_choice != "mixed" else mode
            state = self.active if effective in ("reference", "physical") else self.final
            print(json.dumps(dict(validation_mode=mode, layers=self.l,
                                  state_error=float((state - expected_state).abs().max()),
                                  source_error=float((self.source - before).abs().max()))), flush=True)
            torch.testing.assert_close(state, expected_state, rtol=1e-5, atol=1e-6)
            for actual, expected in zip(self.outputs[effective], expected_outputs):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            errors[mode] = dict(state_max_error=float((state - expected_state).abs().max()),
                               output_max_error=max(float((a - b).abs().max()) for a, b in zip(self.outputs[effective], expected_outputs)))
        torch.testing.assert_close(self.source, before, rtol=0, atol=0)
        torch.testing.assert_close(self.hybrid_bank[:, 0], before, rtol=0, atol=0)
        return errors

    def measure(self, repeats, rounds):
        # Suffix convolution updates its private history in place. Resetting it is
        # equally required by every path, including the resident-State floor.
        self.saved_windows = self.windows.clone()
        self.window_reset_graph = Case.capture(lambda: self.windows.copy_(self.saved_windows))
        samples = {name: [] for name in ("prefix_prepare", "reference", "fused", "hybrid", "physical")}
        for turn in range(rounds):
            names = list(samples)
            if turn % 2:
                names.reverse()
            for name in names:
                torch.cuda.synchronize()
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(repeats):
                    if name != "physical":
                        self.prefix_graph.replay()
                    else:
                        self.window_reset_graph.replay()
                    if name != "prefix_prepare":
                        self.graphs[name].replay()
                stop.record()
                stop.synchronize()
                samples[name].append(start.elapsed_time(stop) * 1000 / repeats)
        return {name: dict(median_us=statistics.median(xs), samples_us=xs) for name, xs in samples.items()}


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    model_config = json.loads(Path("/home/wuhang/models/Qwen3.5-35B-A3B/config.json").read_text())["text_config"]
    layers = [1, 8, model_config["layer_types"].count("linear_attention")]
    if args.smoke:
        layers = [2]
    report = dict(status="running", gpu=torch.cuda.get_device_name(), seed=602600,
                  model="Qwen3.5-35B-A3B", tensor_parallel_shape=4,
                  engine_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip(),
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 (Path(__file__), Path(__file__).with_name("fused_factor_suffix_kernel.py"))},
                  cases=[], limits=[
                      "Synthetic independent inputs at each layer; sequential suffix kernels, no MoE/attention/TP communication or host lifecycle.",
                      "Cross-layer Factor preprocessing and restore are retained, layers are batched as independent sequences.",
                      "Timing includes prefix preparation, restoration where applicable, sequential suffix preparation/H/O and conv-history setup.",
                      "Shared means same source and exact endpoint. Mixed has four consumers of one endpoint and four singleton endpoints.",
                      "Physical is a pre-resident endpoint State/conv reference, not a memory-budget-equivalent planner.",
                      "CUDA graphs use fixed synthetic shapes and prebuilt metadata; these are GPU component times, not serving TTFT.",
                  ])
    output = OUT / ("smoke.json" if args.smoke else "results.json")
    for layer_count in layers:
        pool, parent, source, old, library = fixture(True, torch.float32, layers=layer_count, heads=8)
        for page in parent.pages:
            slot = pool.gate_slot(page)
            pool.factor_g[slot].copy_(-torch.rand_like(pool.factor_g[slot]) * .03)
            pool.factor_beta[slot].copy_(torch.sigmoid(torch.randn_like(pool.factor_beta[slot])))
        views = {}
        suffixes = [16, 64] if layer_count == 30 else [64]
        lengths = [112] if args.smoke else [48, 112]
        for length in lengths:
            for suffix in suffixes:
                for batch, sharing in ((1, "single"), (8, "shared"), (8, "distinct"), (8, "mixed")):
                    case = MultilayerCase(pool, parent, source, old.conv_weights, old.conv_bias,
                                         length, suffix, batch, sharing)
                    errors = case.verify(library, views)
                    # Refresh the windows before taking the immutable physical history.
                    case.prefix_graph.replay()
                    timings = case.measure(repeats=10 if args.smoke else args.repeats,
                                           rounds=3 if args.smoke else args.rounds)
                    row = dict(layers=layer_count, length=length, suffix=suffix, batch=batch,
                               sharing=sharing, endpoints=case.ends, hybrid_choice=case.hybrid_choice,
                               errors=errors, timing=timings, resources=case.resources)
                    row["hybrid_speedup"] = timings["reference"]["median_us"] / timings["hybrid"]["median_us"]
                    report["cases"].append(row)
                    output.write_text(json.dumps(report, indent=2) + "\n")
                    print(json.dumps({k: v for k, v in row.items() if k not in ("errors", "resources", "timing")}
                                     | {"time_us": {k: round(v["median_us"], 2) for k, v in timings.items()}}), flush=True)
                    del case
                    gc.collect()
        del pool, parent, source, old, library, views
        gc.collect()
        torch.cuda.empty_cache()
    report["status"] = "completed"
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=5)
    main(parser.parse_args())
