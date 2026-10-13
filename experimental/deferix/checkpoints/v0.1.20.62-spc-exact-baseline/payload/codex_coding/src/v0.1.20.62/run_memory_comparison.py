"""Current full Factor versus naive State-only with measured byte matching."""

import argparse
import asyncio
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

import run_execution_warmup as warm

ROOT = warm.ROOT
runner = warm.runner


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def smi():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True)
    return [dict(index=int(row[0]), uuid=row[1].strip(), used_mib=int(row[2]),
                 free_mib=int(row[3]), gpu_util=int(row[4])) for row in csv.reader(io.StringIO(text))]


def matching_budget(base):
    rows = []
    for rank in range(4):
        def load(method):
            return json.loads((base / f"{method}_r1/state_plain/memory_rank{rank}_start.json").read_text())
        full, naive = load("full_factor"), load("naive16")
        assert full["state_capacity"] == naive["state_capacity"] == 16
        assert full["components"]["attention_kv_bytes"] == naive["components"]["attention_kv_bytes"]
        assert full["components"]["native_mamba_bytes"] == naive["components"]["native_mamba_bytes"]
        assert full["state_bytes_per_slot"] == naive["state_bytes_per_slot"]
        delta = full["torch_allocated_bytes"] - naive["torch_allocated_bytes"]
        assert delta > 0
        extra = delta // naive["state_bytes_per_slot"]
        rows.append(dict(rank=rank, full_allocated=full["torch_allocated_bytes"], naive_allocated=naive["torch_allocated_bytes"],
                         delta_bytes=delta, state_bytes=naive["state_bytes_per_slot"], extra_slots=extra))
    budget = 16 + min(r["extra_slots"] for r in rows)
    save(base / "memory_match.json", dict(state_budget=budget, ranks=rows,
        criterion="Use extra useful State storage so live torch CUDA allocation does not exceed full Factor, rounded down to complete States. NVML/reserved/peak are cross-checked separately."))
    return budget


async def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    base.mkdir(parents=True, exist_ok=True)
    methods = ["full_factor", "naive16", "naive_matched"]
    config = dict(methods=methods, rounds=args.rounds, requests=args.requests, rate=args.rate,
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4,5,6,7], seed_order=602564, seed_arrivals=61020,
        full_factor_slots=32768, full_state_budget=16, prefill_cap=4096, warmup_shapes=warm.SHAPES,
        common="Original nine-shape execution warmup; all common graphs; no head cache, batch restore reuse or overlap.",
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (Path(__file__), Path(__file__).with_name("launch_memory_comparison.py"), Path(warm.__file__), Path(runner.__file__))},
        limits=["Live CUDA allocation is the matching criterion, not logical occupancy or nominal State-equivalent units.",
                "State-only retains its old unified State DP, global greedy and synchronous planning.",
                "Memory snapshots are outside measured arrivals; no nvidia-smi polling is performed inside timed requests.",
                "If local State cap is reached, an additional matched-memory local-cap16 variant is measured separately."])
    save(base / "configuration.json", config)
    match_path = base / "memory_match.json"
    budget = json.loads(match_path.read_text())["state_budget"] if match_path.exists() else None
    original_send = runner.h.runner.send
    os.environ["FULL_FACTOR_CAPACITY"] = "32768"
    os.environ["FACTOR_INGRESS_TRACE"] = "0"
    os.environ["OVERLAP_CAPTURE_STATES"] = "0"
    for repeat in range(1, args.rounds + 1):
        order = list(methods) if repeat % 2 else list(reversed(methods))
        index = 0
        while index < len(order):
            method = order[index]
            index += 1
            if method.startswith("naive_matched") and budget is None:
                budget = matching_budget(base)
                print("MATCHED_STATE_BUDGET", budget, flush=True)
            full = method == "full_factor"
            capacity = budget if method.startswith("naive_matched") else 16
            os.environ["FACTOR_MEMORY_METHOD"] = "full_factor" if full else method
            os.environ["MEMORY_LOCAL_CAP"] = "16" if method == "naive_matched_local16" else "4"
            folder = base / f"{method}_r{repeat}"
            runner.OUT = folder

            async def send(session, job, rid, *positional, **kwargs):
                result = await original_send(session, job, rid, *positional, **kwargs)
                if rid == "warmup_lifecycle":
                    await warm.prime(session, folder / "execution_warmup.json")
                elif rid in ("control_start", "control_stop"):
                    save(folder / f"nvidia_smi_{rid}.json", smi())
                return result

            runner.h.runner.send = send
            options = argparse.Namespace(
                requests=args.requests, rate=args.rate, lanes=["state"], only="plain", output_tag=args.tag,
                ab_cost_path=str(ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json") if full else None,
                async_planner=full, global_allocator="dp" if full else "greedy", state_budget=capacity,
                full_factor=full, full_factor_restore="direct", skip_legacy_install=True,
                head_weight_cache=False, reuse_batch_restore=False, ingress_overlap=False,
                max_prefill_tokens=4096, full_factor_profile=full, cold_factor_trace=False,
                continuous_trace=True, port_base=31040,
                launch_entrypoint=Path(__file__).with_name("launch_memory_comparison.py"))
            print("BEGIN", method, repeat, "state_budget", capacity, flush=True)
            try:
                await runner.main(options)
            finally:
                runner.h.runner.send = original_send
            print("DONE", method, repeat, flush=True)
            if method == "naive_matched" and repeat == 1:
                stop = json.loads((folder / "state_plain/memory_rank0_stop.json").read_text())
                at_cap = any(len(s) >= stop["local_state_cap"] for s in stop["planned_states_per_family"].values())
                config["local_cap_reached"] = at_cap
                if at_cap:
                    methods.append("naive_matched_local16")
                    order.append("naive_matched_local16")
                save(base / "configuration.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--requests", type=int, default=256)
    parser.add_argument("--rate", type=float, default=32)
    parser.add_argument("--tag", default="full_factor_naive_memory")
    asyncio.run(main(parser.parse_args()))
