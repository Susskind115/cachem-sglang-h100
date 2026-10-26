"""Profile warmed 30-layer graph replays, excluding capture and compilation."""

import gc

import torch

from probe_multilayer_factor_suffix import MultilayerCase, fixture


def main():
    pool, parent, source, old, library = fixture(True, torch.float32, layers=30, heads=8)
    cases = []
    for batch, sharing in ((1, "single"), (8, "distinct"), (8, "mixed")):
        case = MultilayerCase(pool, parent, source, old.conv_weights, old.conv_bias,
                             112, 64, batch, sharing)
        for mode in ("reference", "fused", "hybrid"):
            case.prefix_graph.replay()
            case.graphs[mode].replay()
        cases.append((sharing, case))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for sharing, case in cases:
        for mode in ("reference", "fused", "hybrid"):
            with torch.cuda.nvtx.range(f"{sharing}/{mode}"):
                case.prefix_graph.replay()
                case.graphs[mode].replay()
                torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    del cases, case, pool, parent, source, old, library
    gc.collect()


if __name__ == "__main__":
    main()
