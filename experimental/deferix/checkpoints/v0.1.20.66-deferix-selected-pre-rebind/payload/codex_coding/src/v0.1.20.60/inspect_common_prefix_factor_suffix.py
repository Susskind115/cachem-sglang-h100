"""Validate zero-length tails, or profile warmed common-prefix execution."""

import argparse
import json

import torch

from probe_common_prefix_factor_suffix import (
    MultilayerCase, CommonPrefixVariant, fixture, OUT,
)


def main(args):
    layers, length = (30, 240) if args.profile else (2, 71)
    pool, parent, source, old, library = fixture(True, torch.float32, layers=layers, heads=8)
    for page in parent.pages:
        slot = pool.gate_slot(page)
        pool.factor_g[slot].copy_(-torch.rand_like(pool.factor_g[slot]) * .03)
        pool.factor_beta[slot].copy_(torch.sigmoid(torch.randn_like(pool.factor_beta[slot])))
    base = MultilayerCase(pool, parent, source, old.conv_weights, old.conv_bias,
                         length, 64, 8, "distinct")
    cut = 192 if args.profile else 64
    common = CommonPrefixVariant(base, cut)
    before = common.verify()
    if not args.profile:
        # The first endpoint has no tail. Reversing the GPU descriptors moves
        # that consumer to the last batch row without recapturing either graph.
        assert base.ends == list(range(64, 72))
        base.to_unique.copy_(base.to_unique.flip(0))
        common.descriptors.copy_(common.descriptors.flip(1))
        switched = common.verify(perturb=True)
        report = dict(status="completed", endpoints=base.ends, cut=cut,
                      before=before, after_metadata_switch=switched,
                      limits="Synthetic two-layer validation of mixed zero/nonzero tails and fixed-graph descriptor changes.")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "boundary_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return
    for _ in range(3):
        common.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for name in ("reference", "fused", "common_192"):
        with torch.cuda.nvtx.range(f"distinct240/{name}"):
            if name == "common_192":
                common.replay()
            else:
                base.prefix_graph.replay()
                base.graphs[name].replay()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    main(parser.parse_args())
