"""Run exactly one frozen ToolMind132 tree Factor lane; preparation is CPU-only."""

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import socket
import sys

sys.dont_write_bytecode = True
import analyze_tree_factor_serving as analysis

ROOT, HERE = analysis.ROOT, analysis.HERE
ARM, PORT = analysis.ARM, analysis.PORT


def prepare(args, write=True):
    output = analysis.BASE.parent / args.tag
    if args.run_prepared:
        old, jobs, offsets = analysis.baseline_contract()
        config = analysis.contract(output, old, jobs, offsets, verify_live=True)
        analysis.check(not (output / "rate8" / f"{ARM}_r1").exists(), "Raw run exists; choose a fresh tag")
        return output, config, jobs, offsets
    analysis.check(not output.exists(), f"Existing result directory preserved; use --run-prepared or a fresh tag: {output}")
    old, jobs, offsets = analysis.baseline_contract()
    sources, changes = analysis.source_manifest(old)
    engine = analysis.engine_record()
    analysis.check(engine["engine_head"] == old["engine_head"], "Engine HEAD differs from original r3")
    config = dict(old, **engine, name=args.tag, port=PORT,
        methods={ARM: dict(old["methods"]["full_factor_cost"], reclaim_strategy="tree_intervals")},
        launch_templates={ARM: analysis.expected_template(old, sources)},
        selected_arms=[ARM], serial_order=[ARM], source_hashes=sources,
        core_source_exceptions=list(analysis.CORE_EXCEPTIONS), historical_sources_changed=changes,
        existing_launcher_exception=analysis.LAUNCHER_EXCEPTION,
        optional_sources_missing=[p for p in analysis.OPTIONAL_SOURCES if p not in sources],
        historical_reference=str(analysis.HISTORICAL),
        historical_contract_sha256=analysis.sha(analysis.HISTORICAL / "configuration.json"),
        historical_arrival_sha256=analysis.sha(analysis.HISTORICAL / "arrival_contract.json"),
        previous_deferix=dict(measurement="historical", arm="full_factor_cost", path=str(analysis.HISTORICAL)),
        historical_controls={**old["historical_controls"], "full_factor_cost": dict(
            measurement="historical", path=str(analysis.HISTORICAL / "rate8/full_factor_cost_r1"))},
        candidate_contract=dict(mode="tree", reclaim_strategy="tree_intervals", lane="state_plain",
            change="tree-owned interval storage/reclamation only; planner and costs frozen",
            source_guard="baseline file hashes with two core exceptions plus existing paged launcher wiring; actual HEAD diff recorded"),
        limits=analysis.LIMITS)
    if write:
        output.mkdir(parents=True, exist_ok=False)
        save_new(output / "configuration.json", config)
        # Preserve original arrival bytes, including order and floating-point serialization.
        with (output / "arrival_contract.json").open("xb") as stream:
            stream.write((analysis.HISTORICAL / "arrival_contract.json").read_bytes())
        analysis.contract(output, old, jobs, offsets, verify_live=True)
    return output, config, jobs, offsets


def save_new(path, payload):
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


async def main(args):
    output, config, jobs, offsets = prepare(args, write=not args.check_contract)
    if args.prepare_only or args.check_contract:
        print(json.dumps(dict(status="checked" if args.check_contract else "prepared", output=str(output),
            arm=ARM, port=PORT, gpu_launched=False, requests=132,
            source_changes=config["historical_sources_changed"],
            optional_sources_missing=config["optional_sources_missing"])), flush=True)
        return
    analysis.check(not config["optional_sources_missing"],
                   "Tree launcher/cache were absent at preparation; create them and use a fresh tag")
    # Import the existing client driver only for an actual run, never during CPU preparation.
    import run_factor_reclaim_minimal as driver

    serving, runner = driver.serving, driver.serving.runner
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(config["prefill_cost"]), Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    serving.TEMPLATES[ARM] = HERE / "launch_tree_factor.py"
    old_template, old_active = serving.template, serving.ACTIVE_METHOD
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    folder = output / "rate8" / f"{ARM}_r1"
    analysis.check(not folder.exists(), f"Raw run exists; use a fresh tag: {folder}")
    analysis.contract(output, analysis.baseline_contract()[0], jobs, offsets, verify_live=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    before = await driver.idle()
    folder.mkdir(parents=True, exist_ok=False)
    save_new(folder / "gpu_before.json", before)
    serving.template = lambda arm: deepcopy(config["launch_templates"][arm])
    serving.ACTIVE_METHOD = ARM

    async def send(session, job, rid, *pos, **kwargs):
        if rid in ("warmup_lifecycle", "control_start", "control_stop"):
            job = serving.baseline.control_job(jobs)
        result = await old_send(session, job, rid, *pos, **kwargs)
        if rid == "warmup_lifecycle":
            await serving.warm.prime(session, folder / "execution_warmup.json")
        if rid.startswith("life_state_"):
            result["source_original_index"] = job["source_original_index"]
        return result

    def launch(*pos, **kwargs):
        analysis.contract(output, analysis.baseline_contract()[0], jobs, offsets, verify_live=True)
        return serving.launch(*pos, **kwargs)

    runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
    print("BEGIN", ARM, flush=True)
    try:
        await runner.run("state", False, argparse.Namespace(
            requests=132, rate=8, only="plain", port_base=PORT), jobs, offsets)
        for rank in range(4):
            for edge in ("start", "stop"):
                analysis.storage_audit(analysis.read(folder / f"state_plain/memory_rank{rank}_{edge}.json"))
        driver.validate(folder, jobs, offsets, ARM)
        run, rows = analysis.analyze_candidate(output, config, jobs, offsets)
        analysis.check(rows is not None, "Tree lane validation failed: " + str(run["issues"]))
        save_new(folder / "tree_validation.json", dict(status="passed", requests=132,
            reclaim_strategy="tree_intervals", budget_verified=True, zero_outstanding_readers=True,
            zero_capture_continuations=True, same_input_order=True, precision_certified=False))
        print("DONE", ARM, flush=True)
    finally:
        serving.template, serving.ACTIVE_METHOD = old_template, old_active
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
        save_new(folder / "gpu_after.json", serving.gpu_snapshot())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=analysis.BASE.name)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="CPU only; create a new frozen contract, no GPU query/service")
    mode.add_argument("--run-prepared", action="store_true", help="Run a prepared contract once without rewriting it")
    mode.add_argument("--check-contract", action="store_true", help="Read-only CPU source/contract check; no artifacts")
    args = parser.parse_args()
    if args.tag in (".", "..") or Path(args.tag).name != args.tag:
        parser.error("tag must be a single directory name")
    asyncio.run(main(args))
