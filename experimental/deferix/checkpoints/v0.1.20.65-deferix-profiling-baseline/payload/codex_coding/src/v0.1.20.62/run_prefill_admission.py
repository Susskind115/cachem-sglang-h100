"""Fixed-memory full-Factor admission ablation with reproducible arrivals."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
PREVIOUS = ROOT / "codex_coding/src/v0.1.20.61"
sys.path.insert(0, str(PREVIOUS))
import run_online_lifecycle as runner


async def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    base.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), Path(__file__).with_name("launch_ingress_probe.py"),
                    PREVIOUS / "run_online_lifecycle.py", PREVIOUS / "full_factor_cache.py",
                    PREVIOUS / "token_restore_probe.py"]
    config = dict(model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7], requests=args.requests,
        rate=args.rate, caps=args.caps, rounds=args.rounds, mode=args.only,
        state_budget=16, factor_capacity=32768, batch_reuse=False, head_cache=False,
        async_ab=True, global_dp=True, graph_buckets=[16,32,64,128,256,512,1024,2048,4096],
        source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        seed_order=602564, seed_arrivals=61020,
        limits=["Admission cap changes; the graph bucket set and cache memory capacities stay fixed.",
                "Clock tracing records frontend/IPC/receiver boundaries; plain timing disables those hooks.",
                "Existing State-vs-Factor numerical differences remain deferred; output differences are reported."])
    receipt = base / "configuration.json"
    if receipt.exists():
        assert json.loads(receipt.read_text()) == config, "Existing experiment contract differs"
    else:
        receipt.write_text(json.dumps(config, indent=2) + "\n")
    os.environ["FACTOR_INGRESS_TRACE"] = str(int(args.only == "clock"))
    os.environ["FULL_FACTOR_CAPACITY"] = "32768"
    for repeat in range(1, args.rounds + 1):
        caps = args.caps if repeat % 2 else list(reversed(args.caps))
        for cap in caps:
            folder = base / f"cap{cap}_r{repeat}"
            runner.OUT = folder
            options = argparse.Namespace(
                requests=args.requests, rate=args.rate, lanes=["state"], only=args.only,
                output_tag=args.tag,
                ab_cost_path=str(ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"),
                async_planner=True, global_allocator="dp", full_factor=True,
                full_factor_restore="direct", skip_legacy_install=True, head_weight_cache=False,
                reuse_batch_restore=False, max_prefill_tokens=cap, full_factor_profile=True,
                cold_factor_trace=False, continuous_trace=True, port_base=30900,
                launch_entrypoint=Path(__file__).with_name("launch_ingress_probe.py"),
            )
            print("BEGIN", folder, flush=True)
            await runner.main(options)
            # The shared runner already records the exact launch and dirty engine source.
            print("DONE", folder, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--caps", nargs="+", type=int, choices=[1024, 1536, 2048, 4096], default=[4096, 2048])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--only", choices=["clock", "plain"], default="clock")
    parser.add_argument("--requests", type=int, default=256)
    parser.add_argument("--rate", type=float, default=32)
    parser.add_argument("--tag", default="prefill_admission_clock")
    asyncio.run(main(parser.parse_args()))
