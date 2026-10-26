"""Cold online direct/legacy/State controls in reversed deployment order."""

import argparse
import asyncio
from pathlib import Path
import subprocess
import sys

import run_online_lifecycle as runner


async def main(rounds):
    index = 0
    for repeat in range(1, rounds + 1):
        order = (
            ("direct", "legacy", "state")
            if repeat % 2
            else ("state", "legacy", "direct")
        )
        for mode in order:
            tag = f"full_factor_direct_eval/{mode}_r{repeat}"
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
                full_factor=mode != "state",
                full_factor_restore="direct" if mode == "direct" else "legacy",
                port_base=30300 + 2 * index,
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
