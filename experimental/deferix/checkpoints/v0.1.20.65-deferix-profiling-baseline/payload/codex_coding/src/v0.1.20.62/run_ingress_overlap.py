"""Bounded-ingress overlap: producer/consumer parity before online timing."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import aiohttp
import torch

import run_execution_warmup as warm

ROOT = warm.ROOT
runner = warm.runner


def options(method, only):
    return argparse.Namespace(
        requests=256, rate=32, lanes=["state"], only=only, output_tag="ingress_overlap",
        ab_cost_path=str(ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"),
        async_planner=True, global_allocator="dp", full_factor=True, full_factor_restore="direct",
        skip_legacy_install=True, head_weight_cache=False, reuse_batch_restore=False,
        max_prefill_tokens=4096, full_factor_profile=True, cold_factor_trace=only == "clock",
        continuous_trace=True, port_base=31000,
        ingress_overlap=method == "ingress",
        launch_entrypoint=Path(__file__).with_name("launch_overlap_probe.py"))


async def smoke(base, method):
    folder = base / method / "state_clock"
    opts = options(method, "clock")
    opts.requests = 2
    runner.h.runner.PORT = 31000
    runner.h.runner.URL = "http://127.0.0.1:31000"
    process = runner.launch(folder / "server", "state", True, opts)
    tasks = []
    runner.h.runner.save(folder / "status.json", dict(status="starting"))
    try:
        await runner.h.runner.ready(process, folder / "server/server.log")
        raw = json.loads(runner.h.previous.FIXTURE.read_text())["jobs"]
        producer = next((i, r) for i, r in enumerate(raw) if r["family"] == 0 and r["endpoint"] == 996)
        consumer = next((i, r) for i, r in enumerate(raw) if r["family"] == 0 and r["endpoint"] == 931)
        jobs = [runner.h.previous.job(r["tokens"], r["family"], i, r["endpoint"], "probe") for i, r in (producer, consumer)]
        control = runner.h.previous.job([101] * 32, 0, -1, 0, "control")
        async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=600),
                                        connector=aiohttp.TCPConnector(limit=0, force_close=True)) as session:
            await runner.h.runner.send(session, control, "warmup_lifecycle", 0, time.perf_counter(), warmup=True)
            await warm.prime(session, base / method / "execution_warmup.json")
            async with session.get(runner.h.runner.URL + "/flush_cache") as response:
                response.raise_for_status()
                await response.read()
            await runner.h.runner.send(session, control, "control_start", 0, time.perf_counter(),
                                       warmup=True, custom_params=dict(lifecycle_control="start"))
            epoch = time.perf_counter()
            task = asyncio.create_task(runner.h.runner.send(session, jobs[0], "life_state_0", 0, epoch))
            tasks.append(task)
            deadline = epoch + 30
            while True:
                text = (folder / "server/server.log").read_text(errors="replace")
                if "OVERLAP_PROBE_FORWARD_STARTED rids=['life_state_0']" in text:
                    break
                if task.done():
                    await task
                if time.perf_counter() > deadline:
                    raise TimeoutError("Producer forward-start marker not observed")
                await asyncio.sleep(.002)
            next_task = asyncio.create_task(runner.h.runner.send(session, jobs[1], "life_state_1", time.perf_counter() - epoch, epoch))
            tasks.append(next_task)
            rows = await asyncio.gather(*tasks)
            await runner.h.runner.send(session, control, "control_stop", 0, time.perf_counter(),
                                       warmup=True, custom_params=dict(lifecycle_control="stop"))
        prefix = 0
        for a, b in zip(jobs[0]["tokens"], jobs[1]["tokens"]):
            if a != b:
                break
            prefix += 1
        assert rows[0]["cached_tokens"] == 0
        assert rows[1]["cached_tokens"] == prefix, (prefix, rows[1])
        runner.h.runner.save(folder / "requests.json", rows)
        runner.h.runner.save(folder / "status.json", dict(status="completed", requests=2, matched_prefix=prefix))
    except BaseException as exc:
        runner.h.runner.save(folder / "status.json", dict(status="failed", error=repr(exc)))
        raise
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await runner.h.runner.stop(process)


def compare_smoke(base):
    torch.set_num_threads(1)
    report = dict(ranks=[], output_equal=True, states_equal=True, conv_equal=True)
    rows = {method: json.loads((base / method / "state_clock/requests.json").read_text()) for method in ("control", "ingress")}
    report["output_equal"] = all(a["output_token_ids"] == b["output_token_ids"] for a, b in zip(rows["control"], rows["ingress"]))
    for rank in range(4):
        states = {method: torch.load(base / method / f"state_clock/probe_states_rank{rank}.pt", map_location="cpu", weights_only=True)
                  for method in ("control", "ingress")}
        assert states["control"].keys() == states["ingress"].keys() == {"life_state_0", "life_state_1"}
        for rid, left in states["control"].items():
            right = states["ingress"][rid]
            assert all(torch.isfinite(t).all() and torch.count_nonzero(t) > 0 for t in (*left, *right))
            item = dict(rank=rank, rid=rid, state_exact=torch.equal(left[0], right[0]),
                        conv_exact=torch.equal(left[1], right[1]),
                        state_abs_sum=float(left[0].abs().sum()), conv_abs_sum=float(left[1].float().abs().sum()),
                        state_max_abs=float((left[0].float() - right[0].float()).abs().max()),
                        conv_max_abs=float((left[1].float() - right[1].float()).abs().max()))
            report["ranks"].append(item)
            report["states_equal"] &= item["state_exact"]
            report["conv_equal"] &= item["conv_exact"]
    (base / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    assert report["output_equal"] and report["states_equal"] and report["conv_equal"], report


async def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    if args.phase == "verify":
        compare_smoke(base)
        return
    base.mkdir(parents=True, exist_ok=True)
    contract = dict(phase=args.phase, rounds=args.rounds, methods=args.methods,
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4,5,6,7], state_budget=16, factor_slots=32768,
        prefill_cap=4096, warmup_shapes=warm.SHAPES, rate=32, seed_order=602564, seed_arrivals=61020,
        overlap="ingestion only; drain before tree matching and planning; whole-forward WAR",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (base / "configuration.json").write_text(json.dumps(contract, indent=2) + "\n")
    os.environ["FULL_FACTOR_CAPACITY"] = "32768"
    os.environ["FACTOR_INGRESS_TRACE"] = str(int(args.phase in ("smoke", "clock")))
    os.environ["OVERLAP_CAPTURE_STATES"] = str(int(args.phase == "smoke"))
    if args.phase == "smoke":
        for method in args.methods:
            print("BEGIN smoke", method, flush=True)
            await smoke(base, method)
        if set(args.methods) == {"control", "ingress"}:
            compare_smoke(base)
        return
    original_send = runner.h.runner.send
    for repeat in range(1, args.rounds + 1):
        methods = args.methods if repeat % 2 else list(reversed(args.methods))
        for method in methods:
            folder = base / f"{method}_r{repeat}"
            runner.OUT = folder

            async def send(session, job, rid, *positional, **kwargs):
                row = await original_send(session, job, rid, *positional, **kwargs)
                if rid == "warmup_lifecycle":
                    await warm.prime(session, folder / "execution_warmup.json")
                return row

            runner.h.runner.send = send
            print("BEGIN online", method, repeat, flush=True)
            try:
                await runner.main(options(method, "clock" if args.phase == "clock" else "plain"))
            finally:
                runner.h.runner.send = original_send
            print("DONE online", method, repeat, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["smoke", "online", "clock", "verify"], default="smoke")
    parser.add_argument("--methods", nargs="+", choices=["control", "ingress"], default=["control", "ingress"])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tag", default="ingress_overlap_smoke")
    asyncio.run(main(parser.parse_args()))
