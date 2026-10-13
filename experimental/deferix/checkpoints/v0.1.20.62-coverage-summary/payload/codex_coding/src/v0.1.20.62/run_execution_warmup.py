"""Prime execution shapes before flushing caches, without future workload data."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
PREVIOUS = ROOT / "codex_coding/src/v0.1.20.61"
sys.path.insert(0, str(PREVIOUS))
import run_online_lifecycle as runner

SHAPES = [(1, 1024)] + [(batch, 128) for batch in range(1, 9)]


async def prime(session, destination):
    rows = []
    for index, (batch, length) in enumerate(SHAPES):
        ids = [[101 + index * 97 + row * 23 + token % 17 for token in range(length)] for row in range(batch)]
        rids = [f"warm_exec_{index}_{row}" for row in range(batch)]
        payload = dict(input_ids=ids[0] if batch == 1 else ids,
                       rid=rids[0] if batch == 1 else rids, stream=False,
                       sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True,
                           custom_params=dict(convreplay_disable_online_observation=True)))
        started = time.perf_counter()
        async with session.post(runner.h.runner.URL + "/generate", json=payload) as response:
            response.raise_for_status()
            result = await response.json()
        result_rows = result if isinstance(result, list) else [result]
        assert len(result_rows) == batch, (batch, result)
        assert all(r["meta_info"]["completion_tokens"] == 1 and r["meta_info"]["prompt_tokens"] == length for r in result_rows)
        rows.append(dict(batch=batch, tokens_per_request=length,
                         wall_ms=(time.perf_counter() - started) * 1000,
                         response_metadata=[r["meta_info"] for r in result_rows]))
    destination.write_text(json.dumps(dict(shapes=SHAPES, synthetic_input=True,
        observation_disabled=True, cache_flush_follows=True, rows=rows,
        total_ms=sum(r["wall_ms"] for r in rows)), indent=2) + "\n")


async def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    base.mkdir(parents=True, exist_ok=True)
    contract = dict(methods=args.methods, rounds=args.rounds, mode=args.only,
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4,5,6,7], rate=32, requests=256,
        state_budget=16, factor_slots=32768, max_prefill_tokens=4096,
        seed_order=602564, seed_arrivals=61020, shapes=SHAPES,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limits=["Execution priming is before the shared cache/observer flush and timed arrivals.",
                "Synthetic token IDs depend only on shape indices, not future request prefixes.",
                "This moves first-use execution initialization into startup; report its cost separately.",
                "Memory capacities, planner, graph buckets, precision and arrival process remain unchanged."])
    config_path = base / "configuration.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == json.loads(json.dumps(contract))
    else:
        config_path.write_text(json.dumps(contract, indent=2) + "\n")
    original_send = runner.h.runner.send
    os.environ["FACTOR_INGRESS_TRACE"] = str(int(args.only == "clock"))
    os.environ["FULL_FACTOR_CAPACITY"] = "32768"
    for repeat in range(1, args.rounds + 1):
        methods = args.methods if repeat % 2 else list(reversed(args.methods))
        for method in methods:
            folder = base / f"{method}_r{repeat}"
            runner.OUT = folder

            async def send(session, job, rid, *positional, **kwargs):
                result = await original_send(session, job, rid, *positional, **kwargs)
                if rid == "warmup_lifecycle" and method == "primed":
                    await prime(session, folder / "execution_warmup.json")
                return result

            runner.h.runner.send = send
            options = argparse.Namespace(
                requests=256, rate=32, lanes=["state"], only=args.only, output_tag=args.tag,
                ab_cost_path=str(ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"),
                async_planner=True, global_allocator="dp", full_factor=True,
                full_factor_restore="direct", skip_legacy_install=True, head_weight_cache=False,
                reuse_batch_restore=False, max_prefill_tokens=4096, full_factor_profile=True,
                cold_factor_trace=False, continuous_trace=True, port_base=30920,
                launch_entrypoint=Path(__file__).with_name("launch_ingress_probe.py"),
            )
            print("BEGIN", folder, flush=True)
            try:
                await runner.main(options)
            finally:
                runner.h.runner.send = original_send
            print("DONE", folder, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=["control", "primed"], default=["control", "primed"])
    parser.add_argument("--only", choices=["clock", "plain"], default="clock")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--tag", default="execution_warmup_clock")
    asyncio.run(main(parser.parse_args()))
