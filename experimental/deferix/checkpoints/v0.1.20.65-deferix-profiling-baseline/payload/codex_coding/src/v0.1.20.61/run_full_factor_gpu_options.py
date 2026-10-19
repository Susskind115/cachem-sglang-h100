"""Independent capture/head-cache ablations with reversed deployment order."""

import argparse
import asyncio
from pathlib import Path
import subprocess
import sys

import run_online_lifecycle as runner


async def main(rounds):
    index = 0
    for repeat in range(1, rounds + 1):
        modes = (
            ("base", "head", "skip", "both")
            if repeat % 2
            else ("both", "skip", "head", "base")
        )
        for mode in modes:
            tag = f"full_factor_gpu_options/{mode}_r{repeat}"
            args = argparse.Namespace(
                requests=256,
                rate=8,
                lanes=["state"],
                only="plain",
                output_tag=tag,
                ab_cost_path=str(
                    runner.ROOT
                    / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"
                ),
                async_planner=True,
                full_factor=True,
                full_factor_restore="direct",
                head_weight_cache=mode in ("head", "both"),
                skip_legacy_install=mode in ("skip", "both"),
                port_base=30400 + 2 * index,
            )
            index += 1
            runner.OUT = runner.ROOT / "codex_coding/results/v0.1.20.61" / tag
            print("BEGIN", tag, flush=True)
            await runner.main(args)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("analyze_online_lifecycle.py")),
                    "--output-tag",
                    tag,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            print("DONE", tag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    asyncio.run(main(args.rounds))
