"""Reversed fresh-process rate32 comparisons for same-batch recovery sharing."""

import argparse
import asyncio
from pathlib import Path
import subprocess
import sys

import run_online_lifecycle as runner


async def main(args):
    index = 0
    for repeat in range(1, args.rounds + 1):
        for mode in (("control", "reuse") if repeat % 2 else ("reuse", "control")):
            tag = f"factor_batch_reuse/{mode}_r{repeat}"
            options = argparse.Namespace(
                requests=256, rate=32, lanes=["state"], only="plain", output_tag=tag,
                ab_cost_path=str(runner.ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"),
                async_planner=True, full_factor=True, full_factor_restore="direct",
                skip_legacy_install=True, head_weight_cache=False, max_prefill_tokens=4096,
                reuse_batch_restore=mode == "reuse", port_base=30740 + index * 4,
            )
            index += 1
            runner.OUT = runner.ROOT / "codex_coding/results/v0.1.20.61" / tag
            print("BEGIN", tag, flush=True)
            await runner.main(options)
            subprocess.run([sys.executable, str(Path(__file__).with_name("analyze_online_lifecycle.py")),
                            "--output-tag", tag], check=True, stdout=subprocess.DEVNULL)
            print("DONE", tag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    asyncio.run(main(parser.parse_args()))
