"""Isolate existing Factor capture indexing at the signed-int32 element boundary."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "codex_coding/results/v0.1.20.62/full_factor_capacity_index"
SOURCE = ROOT / "codex_coding/src/v0.1.20.61/full_factor_cache.py"


def worker(args):
    sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
    sys.path.insert(0, str(SOURCE.parent))
    import torch
    import triton
    from full_factor_cache import capture_raw

    channels, layers = 2048, 30
    raw = torch.ones((1, channels), device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([0], device="cuda", dtype=torch.int32)
    storage = torch.empty((layers, channels, args.capacity), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    receipt = dict(capacity=args.capacity, layer=args.layer, channels=channels, layers=layers,
        storage_bytes=storage.numel() * storage.element_size(),
        minimum_element_offset=args.layer * channels * args.capacity,
        maximum_element_offset=(args.layer * channels + channels - 1) * args.capacity,
        source=str(SOURCE), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    print(json.dumps(dict(stage="before_capture", **receipt)), flush=True)
    try:
        compiled = capture_raw[(triton.cdiv(channels, 256),)](
            raw, slots, storage, 1, channels, args.capacity, args.layer,
            raw.stride(0), raw.stride(1), 256)
        (args.output / f"cap{args.capacity}_layer{args.layer}.ptx").write_text(compiled.asm["ptx"])
        torch.cuda.synchronize()
        actual = storage[args.layer, :, 0].cpu()
        assert torch.equal(actual, torch.ones(channels, dtype=torch.bfloat16))
        receipt.update(status="passed", checked_values=channels)
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        print(json.dumps(receipt), flush=True)
        (args.output / f"cap{args.capacity}_layer{args.layer}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        raise
    (args.output / f"cap{args.capacity}_layer{args.layer}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


def main(args):
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for capacity, layer in ((32768, 29), (65536, 15), (65536, 16)):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
               "--capacity", str(capacity), "--layer", str(layer), "--output", str(args.output)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="4", PYTHONDONTWRITEBYTECODE="1")
        with (args.output / f"cap{capacity}_layer{layer}.log").open("x") as log:
            process = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=120, check=False)
        path = args.output / f"cap{capacity}_layer{layer}.json"
        result = json.loads(path.read_text()) if path.exists() else dict(status="worker_failed_before_receipt")
        rows.append(dict(capacity=capacity, layer=layer, exit_code=process.returncode, result=result))
        print(json.dumps(rows[-1]), flush=True)
    (args.output / "summary.json").write_text(json.dumps(dict(
        source_unmodified=True, gpu=4, isolated_process_per_case=True, cases=rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args())
