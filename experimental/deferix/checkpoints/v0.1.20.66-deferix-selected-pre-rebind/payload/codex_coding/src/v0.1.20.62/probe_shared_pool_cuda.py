"""Single-GPU shared-storage and graph-address smoke, not a TTFT benchmark."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
    import torch
    from sglang.srt.mem_cache.replayssm_convreplay_shared_storage import (
        ConvReplaySharedStorage, SharedStorageConfig,
    )
    from sglang.srt.mem_cache.replayssm_convreplay_factor import (
        ReplaySSMConvReplayTensorSpec, ReplaySSMConvReplayFactorDescriptor,
    )
    from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Allocate exactly one visible GPU for this probe")
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2, conv_dim=64, heads_v=4, head_dim=32, conv_window=3,
        beta_dtype=torch.float32,
    )
    temporal = torch.full((2, 1, 4, 32, 32), 7.0, device="cuda")
    conv = [torch.full((2, 1, 64, 3), 2.0, dtype=spec.conv_dtype, device="cuda")]
    storage = ConvReplaySharedStorage(
        SharedStorageConfig(16, 2, 16), spec=spec,
        active_temporal=temporal, active_conv=conv,
    )
    states, factors = storage.states, storage.factors
    pointers = (storage.arena.backing.data_ptr(), states.temporal.data_ptr(),
                factors.conv_inputs.data_ptr(), factors.factor_g.data_ptr())
    snapshots = []

    def record(label):
        snapshots.append(dict(label=label, snapshot=storage.snapshot()))

    def factor(name, tokens):
        descriptor = ReplaySSMConvReplayFactorDescriptor(
            ReplaySSMLogicalNodeId(name, "zero", 0),
            ReplaySSMLogicalNodeId(name, name, tokens),
        )
        return factors.reserve_prefix(descriptor)

    record("empty")
    high = states.reserve()
    assert high is not None
    states.copy_into_reserved(high, temporal=temporal, conv=conv, source_slot=0)
    states.publish_reserved(high)
    torch.cuda.synchronize()
    first = factor("first", 128)
    assert storage.factor_available_pages() == 0
    assert storage.state_available_slots() == 0
    record("state_and_factor_full")
    raw_slots = torch.tensor([factors.page_slot(page) for page in first.pages], device="cuda")
    gate_slots = torch.tensor([factors.gate_slot(page) for page in first.pages], device="cuda")

    def write_factor():
        factors.conv_inputs.index_fill_(0, raw_slots, 3.0)
        factors.factor_g.index_fill_(0, gate_slots, 4.0)
        factors.factor_beta.index_fill_(0, gate_slots, 5.0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        write_factor()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write_factor()
    graph.replay()
    torch.cuda.synchronize()
    first = factors.mark_ready(first)
    factors.acquire(first)
    assert not factors.can_retire_shared(first)
    factors.release_reader(first)
    factors.retire_shared(first)

    low = states.reserve()
    assert low is not None and low.slot_id != high.slot_id
    temporal.fill_(11.0)
    states.copy_into_reserved(low, temporal=temporal, conv=conv, source_slot=0)
    states.publish_reserved(low)
    torch.cuda.synchronize()
    record("factor_to_state")
    states.release_cache(high)
    second = factor("second", 128)
    second_raw = [factors.page_slot(page) for page in second.pages]
    assert second_raw != raw_slots.cpu().tolist()
    raw_slots.copy_(torch.tensor(second_raw, device="cuda"))
    gate_slots.copy_(torch.tensor([factors.gate_slot(page) for page in second.pages], device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    second = factors.mark_ready(second)
    assert torch.all(factors.conv_inputs[raw_slots] == 3.0).item()
    assert torch.all(factors.factor_g[gate_slots] == 4.0).item()
    assert torch.all(factors.factor_beta[gate_slots] == 5.0).item()
    temporal.zero_()
    states.restore(low, active_slot=0)
    torch.cuda.synchronize()
    assert torch.all(temporal == 11.0).item(), "Graph replay overwrote resident State"
    assert pointers == (storage.arena.backing.data_ptr(), states.temporal.data_ptr(),
                        factors.conv_inputs.data_ptr(), factors.factor_g.data_ptr())
    record("state_to_factor_graph_replay")
    factors.retire_shared(second)
    states.release_cache(low)
    assert storage.arena.report().reserved_hot_frames == 0
    assert storage.factor_available_pages() == 16
    assert storage.state_available_slots() == 2
    record("released")
    files = [Path(__file__)] + [ROOT / "main_lib/sglang/python/sglang/srt/mem_cache" / name
        for name in ("replayssm_convreplay_shared_storage.py", "replayssm_convreplay_hot_arena.py",
                     "replayssm_convreplay_factor.py", "replayssm_prefix_replica.py")]
    result = dict(status="passed", scope="Storage/graph address correctness; no serving or performance claim",
                  visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  device=torch.cuda.get_device_name(), snapshots=snapshots,
                  command=[sys.executable, "-B", str(Path(__file__)), "--tag", args.tag],
                  source_hashes={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in files})
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="passed", output=str(output), stages=len(snapshots))))


if __name__ == "__main__":
    main()
