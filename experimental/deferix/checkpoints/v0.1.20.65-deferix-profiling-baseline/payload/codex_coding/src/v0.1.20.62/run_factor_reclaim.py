"""Matched-capacity LRU/cold-factor comparison with unchanged async A/B."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import run_execution_warmup as warm

ROOT = warm.ROOT
runner = warm.runner


async def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    base.mkdir(parents=True, exist_ok=True)
    variants = [(32768, "lru"), (args.capacity, "lru"), (args.capacity, "cold")]
    sources = [Path(__file__), ROOT / "codex_coding/src/v0.1.20.61/full_factor_cache.py",
               ROOT / "codex_coding/src/v0.1.20.61/factor_reclaim_policy.py",
               ROOT / "codex_coding/src/v0.1.20.61/launch_full_factor.py"]
    config = dict(variants=variants, rounds=args.rounds, requests=256, rate=32,
                  state_budget=16, policy_window=32, soft_grace_captures=8,
                  sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  scope="Whole-record pressure eviction only; no interval trimming or histogram integration.")
    (base / "configuration.json").write_text(json.dumps(config, indent=2)+"\n")
    original_send = runner.h.runner.send
    os.environ.update(FACTOR_MEMORY_METHOD="full_factor", FACTOR_INGRESS_TRACE="0", MEMORY_LOCAL_CAP="4")
    for repeat in range(1, args.rounds+1):
        for capacity, policy in variants if repeat % 2 else reversed(variants):
            os.environ.update(FULL_FACTOR_CAPACITY=str(capacity), FULL_FACTOR_EVICTION=policy)
            folder = base / f"{policy}{capacity}_r{repeat}"
            runner.OUT = folder

            async def send(session, job, rid, *pos, **kwargs):
                result = await original_send(session, job, rid, *pos, **kwargs)
                if rid == "warmup_lifecycle":
                    await warm.prime(session, folder / "execution_warmup.json")
                return result

            runner.h.runner.send = send
            options = argparse.Namespace(requests=256, rate=32, lanes=["state"], only="plain",
                output_tag=args.tag, ab_cost_path=str(ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"),
                async_planner=True, global_allocator="dp", state_budget=16, full_factor=True,
                full_factor_restore="direct", skip_legacy_install=True, head_weight_cache=False,
                reuse_batch_restore=False, ingress_overlap=False, max_prefill_tokens=4096,
                full_factor_profile=True, cold_factor_trace=False, continuous_trace=True, port_base=31040,
                launch_entrypoint=Path(__file__).with_name("launch_memory_comparison.py"))
            print("BEGIN", folder.name, flush=True)
            try:
                await runner.main(options)
            finally:
                runner.h.runner.send = original_send
            print("DONE", folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity", type=int, default=12288)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--tag", default="factor_reclaim_trial")
    asyncio.run(main(parser.parse_args()))
