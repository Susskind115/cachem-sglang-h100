"""Frozen ToolMind132 cost-reclaim trial; candidate only unless arms are explicit."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import run_factor_reclaim_minimal as previous
from analyze_factor_cost_reclaim import (
    ARMS, BASE, HISTORICAL, REQUIRED_SOURCES, MUTABLE_SOURCES,
    check, contract, historical_contract, read, sha,
)

serving = previous.serving
ROOT, HERE = previous.ROOT, previous.HERE
PORTS = dict(zip(ARMS, (32740, 32750, 32760)))


def engine_guard(old):
    engine = ROOT / "main_lib/sglang"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip()
    digest = hashlib.sha256(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD"], cwd=engine)).hexdigest()
    check(head == old["engine_head"] and digest == old["engine_tracked_diff_sha256"],
          "Engine changed since the accepted paged/r2 baseline")
    return head, digest


def prepare(args):
    old, jobs, offsets = historical_contract(HISTORICAL)
    head, diff_hash = engine_guard(old)
    sources = {p: sha(Path(p)) for p in set(old["source_hashes"]) | set(REQUIRED_SOURCES)}
    changes = {p: dict(historical=h, current=sources[p])
               for p, h in old["source_hashes"].items() if sources[p] != h}
    check(set(changes) <= set(MUTABLE_SOURCES),
          "Frozen sources changed outside reclaim scope: " + str(sorted(set(changes) - set(MUTABLE_SOURCES))))
    templates, methods = {}, {}
    for arm in ARMS:
        origin = "spc_state_only" if arm == ARMS[0] else "full_factor_lru"
        mode = "cost" if arm == "full_factor_cost" else "whole"
        receipt = deepcopy(old["launch_templates"][origin])
        receipt["environment"]["FULL_FACTOR_RECLAIM_MODE"] = mode
        receipt["experiment_sources"] = sources
        templates[arm] = receipt
        methods[arm] = dict(old["methods"][origin], reclaim_strategy=mode)
    config = dict(old, name=args.tag, methods=methods, launch_templates=templates,
        source_hashes=sources, engine_head=head, engine_tracked_diff_sha256=diff_hash,
        selected_arms=args.arms, serial_order=args.arms,
        historical_reference=str(HISTORICAL),
        historical_contract_sha256=sha(HISTORICAL / "configuration.json"),
        historical_arrival_sha256=sha(HISTORICAL / "arrival_contract.json"),
        historical_sources_changed=changes,
        previous_deferix=dict(measurement="historical", arm="full_factor_prefix", path=str(HISTORICAL)),
        historical_controls={a: dict(measurement="historical", path=str(HISTORICAL / "rate8" / f"{a}_r1"))
                             for a in ("spc_state_only", "full_factor_lru", "full_factor_prefix")},
        candidate_contract=dict(mode="cost", demand="host-side observed demand and READY State inventory only",
            actions="maintained whole/prefix-tail candidates, validated against live generation and ownership",
            unknown_value="reported as unknown; never fabricated zero",
            engine="unchanged accepted paged engine tracked diff"),
        limits=["Candidate only by default; historical SPC272/wholeFull/prefixFull are not current measurements.",
                "Optional explicit arms run serially with fresh services; one run per selected arm.",
                "State temporal + Factor raw quotas matched; auxiliary memory and graphs reported separately.",
                "Host selection_ms includes maintenance; timers are not additive TTFT/GPU components.",
                "Precision deferred; raw output token mismatches reported separately."])
    output = BASE.parent / args.tag
    if output.exists():
        serving.baseline.verify_existing(output / "configuration.json", config)
        serving.baseline.verify_existing(output / "arrival_contract.json", read(HISTORICAL / "arrival_contract.json"))
    else:
        output.mkdir(parents=True, exist_ok=False)
        serving.baseline.save_new(output / "configuration.json", config)
        serving.baseline.save_new(output / "arrival_contract.json", read(HISTORICAL / "arrival_contract.json"))
    contract(output, old, jobs, offsets, verify_live=True)
    return output, config, jobs, offsets


async def main(args):
    output, config, jobs, offsets = prepare(args)
    if args.prepare_only:
        print(json.dumps(dict(status="prepared", output=str(output), arms=args.arms,
            historical_controls=config["historical_controls"], engine_guard="passed",
            source_arrival_capacity_contract="passed", gpu_launched=False)), flush=True)
        return
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST = Path(config["prefill_cost"])
    serving.RESTORE_COST = Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    for arm in ARMS[1:]:
        serving.TEMPLATES[arm] = serving.TEMPLATES["full_factor"]
    runner = serving.runner
    old_template = serving.template
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    serving.template = lambda arm: deepcopy(config["launch_templates"][arm])
    try:
        for arm in args.arms:
            folder = output / "rate8" / f"{arm}_r1"
            check(not folder.exists(), f"Existing raw run preserved; choose a new tag: {folder}")
            engine_guard(config)
            for p, digest in config["source_hashes"].items():
                check(sha(Path(p)) == digest, f"Source changed after preparation: {p}")
            before = await previous.idle()
            folder.mkdir(parents=True, exist_ok=False)
            serving.baseline.save_new(folder / "gpu_before.json", before)
            serving.ACTIVE_METHOD = arm

            async def send(session, job, rid, *pos, **kwargs):
                if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                    job = serving.baseline.control_job(jobs)
                result = await old_send(session, job, rid, *pos, **kwargs)
                if rid == "warmup_lifecycle":
                    await serving.warm.prime(session, folder / "execution_warmup.json")
                if rid.startswith("life_state_"):
                    result["source_original_index"] = job["source_original_index"]
                return result

            runner.launch, runner.h.runner.send, runner.OUT = serving.launch, send, folder
            print("BEGIN", arm, flush=True)
            try:
                await runner.run("state", False, argparse.Namespace(
                    requests=132, rate=8, only="plain", port_base=PORTS[arm]), jobs, offsets)
                previous.validate(folder, jobs, offsets, arm)
                print("DONE", arm, flush=True)
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                serving.baseline.save_new(folder / "gpu_after.json", serving.gpu_snapshot())
    finally:
        serving.template = old_template
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=BASE.name)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["full_factor_cost"])
    parser.add_argument("--prepare-only", action="store_true", help="CPU only: freeze and validate, no GPU query/service")
    args = parser.parse_args()
    if args.tag in (".", "..") or Path(args.tag).name != args.tag:
        parser.error("tag must be a single directory name")
    if len(set(args.arms)) != len(args.arms):
        parser.error("duplicate arms would overwrite raw evidence")
    asyncio.run(main(args))
