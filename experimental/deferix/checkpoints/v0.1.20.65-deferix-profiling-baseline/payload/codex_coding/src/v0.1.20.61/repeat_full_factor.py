"""Reverse the first full-Factor/control deployment order once."""

import argparse
import asyncio
import subprocess
import sys

import run_online_lifecycle as runner


async def main():
    for full, tag, port in (
        (False, "full_factor_control_r2", 30246),
        (True, "full_factor_online_r2", 30248),
    ):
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
            full_factor=full,
            port_base=port,
        )
        runner.OUT = runner.ROOT / "codex_coding/results/v0.1.20.61" / tag
        await runner.main(args)
        subprocess.run(
            [
                sys.executable,
                str(runner.Path(__file__).with_name("analyze_online_lifecycle.py")),
                "--output-tag",
                tag,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    asyncio.run(main())
