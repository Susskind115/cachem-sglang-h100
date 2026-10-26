"""Share a transient cross-layer prefix State before per-request fused tails.

All consumers in this experiment reference the same source State and Factor
page chain. Shared lengths preserve the original numerical chunk boundaries.
No persistent State is installed and no planner decision is changed.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import torch
import triton

from probe_multilayer_factor_suffix import (
    MultilayerCase, LayerSegment, Case, fixture, endpoint_window_kernel,
    chunk_gated_delta_rule_fwd_h, fused_factor_suffix_h, chunk_fwd_o,
    split_convreplay_restore_segments,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.60/common_prefix_factor_suffix_probe"


def chunk_boundaries(end):
    offset = 0
    boundaries = set()
    for length in split_convreplay_restore_segments(end):
        boundaries.update(offset + min(i + 64, length) for i in range(0, length, 64))
        offset += length
    return boundaries


def common_cuts(ends):
    return sorted(set.intersection(*(chunk_boundaries(end) for end in ends)))


class CommonPrefixVariant:
    def __init__(self, base, cut):
        assert cut in common_cuts(base.ends)
        self.base, self.cut = base, cut
        self.common = torch.empty_like(base.source)
        self.segments, self.paths = {}, {}

        def segment(offset, tokens):
            key = offset, tokens
            if key not in self.segments:
                self.segments[key] = LayerSegment(
                    base.pool, base.parent, base.source, base.weights,
                    base.bias, offset, tokens,
                )
            return self.segments[key]

        # All tested common cuts are a complete canonical segment or a sequence
        # of complete 64-token chunks, so the same FP32/BF16 ordering is kept.
        assert cut <= 256
        self.shared = segment(0, cut)
        for end in base.unique:
            self.paths[end] = []
            offset = 0
            for length in split_convreplay_restore_segments(end):
                stop = offset + length
                if stop > cut:
                    start = max(offset, cut)
                    self.paths[end].append(segment(start, stop - start))
                offset = stop
            assert len(self.paths[end]) <= 2
        self.rows = torch.zeros(base.b, device="cuda", dtype=torch.int32)
        self.final = torch.empty_like(base.active)
        self.checkpoints = torch.empty_like(base.checkpoints)
        self.new_v = torch.empty_like(base.new_v)
        self.prefix_graph = Case.capture(self.prepare)
        meta = []
        for layer in range(base.l):
            layer_meta = []
            for end in base.ends:
                stages = self.paths[end]
                for i in range(2):
                    seg = stages[i] if i < len(stages) else self.shared
                    layer_meta.append([
                        seg.k[layer].data_ptr(), seg.w[layer].data_ptr(),
                        seg.u[layer].data_ptr(), seg.g[layer].data_ptr(),
                        seg.t if i < len(stages) else 0,
                    ])
            meta.append(layer_meta)
        self.descriptors = torch.tensor(meta, device="cuda", dtype=torch.int64).reshape(base.l, base.b, 2, 5)
        self.prefix_graph.replay()
        self.execute_graph = Case.capture(self.execute)

    def prepare(self):
        base = self.base
        for seg in self.segments.values():
            seg.prepare()
        for i, end in enumerate(base.unique):
            seg = self.paths[end][-1] if self.paths[end] else self.shared
            window = torch.empty((base.l, base.c, 3), device="cuda", dtype=torch.bfloat16)
            endpoint_window_kernel[(triton.cdiv(base.c * 3, 256), base.l)](
                base.pool.conv_inputs, seg.meta, window, P=32, LAYERS=base.l,
                C=base.c, WINDOW=3, T=seg.t, BLOCK=256,
            )
            base.end_windows[:, i].copy_(window)
        torch.index_select(base.end_windows, 1, base.to_unique, out=base.windows)

    def execute(self):
        base, seg = self.base, self.shared
        self.common.copy_(base.source)
        chunk_gated_delta_rule_fwd_h(
            k=seg.k, w=seg.w, u=seg.u, g=seg.g, initial_state=self.common,
            initial_state_indices=base.layer_indices, save_new_value=False, update_state=True,
        )
        self.outputs = []
        for layer in range(base.l):
            q, k, w, u, g = base.prepare_suffix(layer)
            compiled = fused_factor_suffix_h[(4, base.b * base.h)](
                self.common[layer:layer + 1], self.rows, self.descriptors[layer],
                k, w, u, g, self.checkpoints[layer], self.new_v[layer], self.final[layer],
                base.prefix_debug[layer], H=base.h, HK=base.h // 2, S=base.s,
                BV=32, DEBUG=False, num_warps=4, num_stages=2,
            )
            self.resources = dict(registers=compiled.n_regs, spills=compiled.n_spills)
            self.outputs.append(chunk_fwd_o(q, k, self.new_v[layer], self.checkpoints[layer], g, scale=128 ** -.5))

    def replay(self):
        self.prefix_graph.replay()
        self.execute_graph.replay()

    def verify(self, perturb=False):
        base = self.base
        before = base.source.clone()
        if perturb:
            saved_suffix = base.raw_suffix.clone()
            base.raw_suffix.add_(.01)
        base.prefix_graph.replay()
        base.graphs["reference"].replay()
        expected = base.active.clone()
        expected_outputs = [v.clone() for v in base.outputs["reference"]]
        expected_windows = base.windows.clone()
        self.replay()
        torch.testing.assert_close(self.final, expected, rtol=1e-5, atol=1e-6)
        for value, ref in zip(self.outputs, expected_outputs):
            torch.testing.assert_close(value, ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(base.windows, expected_windows, rtol=0, atol=0)
        torch.testing.assert_close(base.source, before, rtol=0, atol=0)
        error = dict(state_max_error=float((self.final - expected).abs().max()),
                     output_max_error=max(float((a - b).abs().max()) for a, b in zip(self.outputs, expected_outputs)),
                     source_unchanged=True, convolution_windows_match=True)
        if perturb:
            base.raw_suffix.copy_(saved_suffix)
        return error


def time_variants(base, variants, repeats, rounds):
    base.prefix_graph.replay()
    windows = base.windows.clone()
    reset = Case.capture(lambda: base.windows.copy_(windows))

    def replay(name):
        if name.startswith("common_"):
            variants[int(name.split("_")[1])].replay()
        elif name.startswith("prepare_common_"):
            variants[int(name.rsplit("_", 1)[1])].prefix_graph.replay()
        elif name == "prepare_reference":
            base.prefix_graph.replay()
        elif name == "physical":
            reset.replay()
            base.graphs[name].replay()
        else:
            base.prefix_graph.replay()
            base.graphs[name].replay()

    names = ["reference", "fused", "hybrid", "physical", "prepare_reference"]
    names += [f"common_{cut}" for cut in variants]
    names += [f"prepare_common_{cut}" for cut in variants]
    samples = {name: [] for name in names}
    for name in names:
        for _ in range(3):
            replay(name)
    for turn in range(rounds):
        # Rotate as well as reverse to reduce correlation with clock drift.
        order = names[turn % len(names):] + names[:turn % len(names)]
        if turn % 2:
            order.reverse()
        for name in order:
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                replay(name)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / repeats)
    return {name: dict(median_us=statistics.median(xs), samples_us=xs) for name, xs in samples.items()}


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), Path(__file__).with_name("probe_multilayer_factor_suffix.py"),
             Path(__file__).with_name("fused_factor_suffix_kernel.py")]
    report = dict(status="running", seed=602600, gpu=torch.cuda.get_device_name(),
                  engine_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip(),
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, cases=[],
                  limits=[
                      "Synthetic single-device per-rank TP4 shape: eight value heads, head dimension128; not full-model serving or TTFT.",
                      "All consumers reference the same physical source State and Factor page chain; unrelated prefixes must not share.",
                      "Cross-layer common restoration is timed each replay; no warm resident common-State shortcut.",
                      "Only intersections of existing 64-token chunk and canonical segment boundaries are scanned, preserving arithmetic order.",
                      "Common State is transient GPU workspace; no planner installations or persistent cache budget changes.",
                      "Best cut is a post-hoc measurement, not an implemented online selection policy.",
                      "The reference harness uses index_select for State distribution, not a complete production scheduler path.",
                  ])
    path = OUT / ("smoke.json" if args.smoke else "results.json")
    for layers in ([2] if args.smoke else [1, 8, 30]):
        pool, parent, source, old, library = fixture(True, torch.float32, layers=layers, heads=8)
        for page in parent.pages:
            slot = pool.gate_slot(page)
            pool.factor_g[slot].copy_(-torch.rand_like(pool.factor_g[slot]) * .03)
            pool.factor_beta[slot].copy_(torch.sigmoid(torch.randn_like(pool.factor_beta[slot])))
        views = {}
        for length in ([112] if args.smoke else [112, 240]):
            configurations = [(64, 1, "single"), (64, 8, "shared"),
                              (64, 8, "distinct"), (64, 8, "mixed")]
            if layers == 30:
                configurations += [(16, 8, "distinct"), (16, 8, "mixed")]
            for suffix, batch, sharing in configurations:
                base = MultilayerCase(pool, parent, source, old.conv_weights, old.conv_bias,
                                     length, suffix, batch, sharing)
                base_errors = base.verify(library, views)
                cuts = common_cuts(base.ends)
                variants = {cut: CommonPrefixVariant(base, cut) for cut in cuts}
                errors = {cut: variant.verify() for cut, variant in variants.items()}
                perturbation = variants[cuts[-1]].verify(perturb=True)
                timing = time_variants(base, variants, repeats=10 if args.smoke else args.repeats,
                                       rounds=3 if args.smoke else args.rounds)
                best = min(cuts, key=lambda cut: timing[f"common_{cut}"]["median_us"])
                row = dict(layers=layers, length=length, suffix=suffix, batch=batch, sharing=sharing,
                           endpoints=base.ends, shared_cuts=cuts, best_measured_cut=best,
                           errors=errors, base_errors=base_errors, perturbation=perturbation,
                           timing=timing, transient_common_bytes=source.numel() * source.element_size())
                report["cases"].append(row)
                path.write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps({k: row[k] for k in ("layers", "length", "suffix", "batch", "sharing", "best_measured_cut")}
                                 | {"us": {name: round(t["median_us"], 2) for name, t in timing.items()}}), flush=True)
                del variants, base
                gc.collect()
        del pool, parent, source, old, library, views
        gc.collect()
        torch.cuda.empty_cache()
    report["status"] = "completed"
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--rounds", type=int, default=5)
    main(parser.parse_args())
