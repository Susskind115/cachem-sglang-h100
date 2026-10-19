"""Rate32 cold checkpoint lifecycle and first-batch GPU attribution."""

import argparse
import asyncio
from pathlib import Path
import subprocess
import sys

import run_online_lifecycle as runner


async def main(args):
    for index, case in enumerate(args.cases):
        full = case != "state_profile"
        only = "clock" if case == "current_clock" else "profile"
        tag = f"cold_factor_diagnosis/{case}"
        options = argparse.Namespace(
            requests=256, rate=32, lanes=["state"], only=only, output_tag=tag,
            ab_cost_path=str(runner.ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"),
            async_planner=True, full_factor=full, full_factor_restore="direct",
            skip_legacy_install=True, head_weight_cache=False, max_prefill_tokens=4096,
            full_factor_profile=full, cold_factor_trace=full,
            continuous_trace=True, port_base=30700 + index * 4,
        )
        runner.OUT = runner.ROOT / "codex_coding/results/v0.1.20.61" / tag
        print("BEGIN", tag, flush=True)
        await runner.main(options)
        subprocess.run([sys.executable, str(Path(__file__).with_name("analyze_online_lifecycle.py")),
                        "--output-tag", tag], check=True, stdout=subprocess.DEVNULL)
        print("DONE", tag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["current_clock", "current_profile", "state_profile"],
                        choices=["current_clock", "current_profile", "state_profile"])
    asyncio.run(main(parser.parse_args()))
