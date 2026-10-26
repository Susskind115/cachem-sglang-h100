"""Maintained State-only controls on one execution/workload configuration.

naive_state_only keeps historical State DP + global greedy + synchronous
planning, but shares present execution graphs. It is not the original SPC
implementation or an unchanged historical engine binary.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_online_lifecycle as runner

BASE = runner.ROOT / "codex_coding/results/v0.1.20.61/state_method_breakdown"
METHODS = {
    "optimized_state_only": dict(full_factor=False, ab=True, asynchronous=True, allocator="dp"),
    "full_factor": dict(full_factor=True, ab=True, asynchronous=True, allocator="dp"),
    "naive_state_only": dict(full_factor=False, ab=False, asynchronous=False, allocator="greedy"),
}


async def main(args):
    BASE.mkdir(parents=True, exist_ok=True)
    config = dict(
        methods=METHODS, requests=256, rate=32, order_seed=602564, arrival_seed=61020,
        model="/home/wuhang/models/Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7],
        state_budget=16, max_running_requests=8, max_prefill_tokens=4096,
        common="Same GDN/MHA/State capture/transfer graphs, FP32 head without weight cache, skip unused legacy capture slots",
        prior_strength=4, refresh_interval=8, refresh_warmup_requests=8,
        full_factor_pool="Separate32768 token slots; comparisons are not total-byte matched",
        history_reference=str(runner.ROOT / "drafts/0925/datas/runs/rate8/state_only/server/launch.json"),
        limits=["Clock runs are instrumented and are not paper-ready uninstrumented throughput points.",
                "Naive keeps old planning semantics with current common execution optimizations, not old engine performance.",
                "Historical18-State budget and32768 prefill limit become16 and4096 for this matched comparison.",
                "Naive also uses the older valuation, not just a different global allocator.",
                "Existing async worker requires AB+global DP; greedy mode cannot enable this async implementation directly."],
    )
    config["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (BASE / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    for index, method in enumerate(args.methods):
        mode = METHODS[method]
        tag = f"state_method_breakdown/{method}"
        options = argparse.Namespace(
            requests=256, rate=32, lanes=["state"], only=args.only, output_tag=tag,
            ab_cost_path=str(runner.ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json") if mode["ab"] else None,
            async_planner=mode["asynchronous"], global_allocator=mode["allocator"],
            full_factor=mode["full_factor"], full_factor_restore="direct",
            skip_legacy_install=True, head_weight_cache=False, max_prefill_tokens=4096,
            full_factor_profile=mode["full_factor"], cold_factor_trace=False,
            reuse_batch_restore=False, continuous_trace=True, port_base=30800 + index * 4,
            launch_entrypoint=None if mode["full_factor"] else Path(__file__).with_name("launch_state_breakdown.py"),
        )
        runner.OUT = BASE / method
        print("BEGIN", method, args.only, flush=True)
        await runner.main(options)
        subprocess.run([sys.executable, str(Path(__file__).with_name("analyze_online_lifecycle.py")),
                        "--output-tag", tag], check=True, stdout=subprocess.DEVNULL)
        print("DONE", method, args.only, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--only", choices=["clock", "plain", "profile"], default="clock")
    asyncio.run(main(parser.parse_args()))
