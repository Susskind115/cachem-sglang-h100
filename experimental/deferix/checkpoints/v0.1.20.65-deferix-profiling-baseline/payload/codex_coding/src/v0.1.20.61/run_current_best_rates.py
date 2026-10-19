"""Freeze the current recommended variant and compare four offered loads."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_online_lifecycle as runner

ROOT = runner.ROOT
BASE = ROOT / "codex_coding/results/v0.1.20.61/current_best_rates"


async def main(args):
    BASE.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in (
        "launch_online_lifecycle.py",
        "launch_full_factor.py",
        "full_factor_cache.py",
        "token_restore_probe.py",
        "run_online_lifecycle.py",
    ):
        path = Path(__file__).with_name(name)
        raw = path.read_bytes()
        sources[str(path)] = dict(sha256=hashlib.sha256(raw).hexdigest())
    config = dict(
        model="Qwen3.5-35B-A3B",
        model_path="/home/wuhang/models/Qwen3.5-35B-A3B",
        tp=4,
        gpus=[4, 5, 6, 7],
        rates=args.rates,
        requests=256,
        repetitions=args.rounds,
        seed_order=602564,
        seed_arrivals=61020,
        workload="Eight-group dense-fork fixture, first 256 requests of the same shuffled 800-request trace used in .61",
        workload_source=str(runner.h.previous.FIXTURE),
        state_budget=16,
        factor_capacity_tokens=32768,
        recommended=dict(
            full_factor=True,
            restore="direct",
            async_state_planner=True,
            global_allocator="dp",
            ab_cost_path=str(
                ROOT
                / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"
            ),
            refresh_interval=8,
            refresh_warmup_requests=8,
            skip_legacy_factor_capture=True,
            fp32_head=True,
            fp32_head_weight_cache=False,
        ),
        control="Recent async State-only with the same State valuation, global DP and common graph options; not the older paper SPC-style greedy baseline",
        common=dict(
            prefill_max_requests=8,
            max_running_requests=8,
            max_prefill_tokens=4096,
            chunked_prefill=False,
            gdn_graph=True,
            mha_graph=True,
            state_capture_graph=True,
            transfer_graph=True,
            moe_padding_mask=True,
            skip_legacy_factor_capture=True,
            fp32_head_weight_cache=False,
        ),
        serving=dict(
            output_tokens=1,
            temperature=0,
            stream=True,
            ttft="client send to first output_ids SSE event",
            cold_cache_and_observer=True,
            model_and_graphs_ready=True,
            profiler=False,
        ),
        limits=[
            "Additional full-Factor memory is reported separately; this is not an equal-memory comparison.",
            "The 4096-token admission cap matches the fixed capture metadata and captured graph limit in both systems.",
            "Historical B=1 costs are used for planning; no future histogram is supplied.",
            "Prior whole-model Factor-vs-State numerical differences are not resolved by this performance sweep.",
        ],
        engine_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True
        ).strip(),
        sources=sources,
    )
    (BASE / "configuration.json").write_text(json.dumps(config, indent=2) + "\n")
    index = 0
    for repeat in range(1, args.rounds + 1):
        rates = args.rates if repeat % 2 else list(reversed(args.rates))
        for rate in rates:
            modes = (
                ("state_only", "current") if repeat % 2 else ("current", "state_only")
            )
            for mode in modes:
                tag = f"current_best_rates/rate{rate}/{mode}_r{repeat}"
                run_args = argparse.Namespace(
                    requests=256,
                    rate=rate,
                    lanes=["state"],
                    only="plain",
                    output_tag=tag,
                    ab_cost_path=config["recommended"]["ab_cost_path"],
                    async_planner=True,
                    full_factor=mode == "current",
                    full_factor_restore="direct",
                    skip_legacy_install=True,
                    head_weight_cache=False,
                    max_prefill_tokens=4096,
                    port_base=30500 + index * 2,
                )
                index += 1
                runner.OUT = ROOT / "codex_coding/results/v0.1.20.61" / tag
                print("BEGIN", tag, flush=True)
                await runner.main(run_args)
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
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("analyze_current_best_rates.py")),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rates", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--rounds", type=int, default=2)
    asyncio.run(main(parser.parse_args()))
