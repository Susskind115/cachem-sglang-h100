"""Isolate extra batch-row warmup at identical token bucket coverage."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import run_execution_warmup as warm

ROOT = warm.ROOT
T_SHAPES = [(1, tokens) for tokens in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)]
RECIPES = {
    "legacy_b": [(1, 1024)] + [(b, 128) for b in range(1, 9)],
    "t_only": T_SHAPES,
    "t_sparse": T_SHAPES + [(4, 256), (8, 128)],
    "compact_b": [(1, 1024), (4, 256), (8, 128)],
}


async def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    base.mkdir(parents=True, exist_ok=True)
    contract = dict(recipes=RECIPES, methods=args.methods, rounds=args.rounds,
        requests=256, rate=32, seed_order=602564, seed_arrivals=61020,
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4,5,6,7], mode="plain",
        state_budget=16, factor_slots=32768, prefill_cap=4096,
        graph_buckets=[16,32,64,128,256,512,1024,2048,4096],
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (Path(__file__), Path(warm.__file__), Path(warm.runner.__file__))},
        limits=["t_sparse adds only two row-count cases to t_only, at T=1024 already in both recipes.",
                "legacy_b is the current deployed experimental recipe; its T coverage is smaller, so compare it as a recipe, not an isolated B ablation.",
                "All warmup inputs are synthetic; observer disabled; cache/observer flushed before timed arrivals."])
    path = base / "configuration.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(contract))
    else:
        path.write_text(json.dumps(contract, indent=2) + "\n")
    runner = warm.runner
    original_send = runner.h.runner.send
    os.environ["FACTOR_INGRESS_TRACE"] = "0"
    os.environ["FULL_FACTOR_CAPACITY"] = "32768"
    for repeat in range(1, args.rounds + 1):
        methods = args.methods if repeat % 2 else list(reversed(args.methods))
        for method in methods:
            folder = base / f"{method}_r{repeat}"
            runner.OUT = folder
            warm.SHAPES = RECIPES[method]

            async def send(session, job, rid, *positional, **kwargs):
                result = await original_send(session, job, rid, *positional, **kwargs)
                if rid == "warmup_lifecycle":
                    await warm.prime(session, folder / "execution_warmup.json")
                return result

            runner.h.runner.send = send
            options = argparse.Namespace(
                requests=256, rate=32, lanes=["state"], only="plain", output_tag=args.tag,
                ab_cost_path=str(ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"),
                async_planner=True, global_allocator="dp", full_factor=True,
                full_factor_restore="direct", skip_legacy_install=True, head_weight_cache=False,
                reuse_batch_restore=False, max_prefill_tokens=4096, full_factor_profile=True,
                cold_factor_trace=False, continuous_trace=True, port_base=30940,
                launch_entrypoint=Path(__file__).with_name("launch_ingress_probe.py"))
            print("BEGIN", method, repeat, flush=True)
            try:
                await runner.main(options)
            finally:
                runner.h.runner.send = original_send
            print("DONE", method, repeat, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(RECIPES), default=["legacy_b", "t_only", "t_sparse"])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tag", default="warmup_dimensions_plain")
    asyncio.run(main(parser.parse_args()))
