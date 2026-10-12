"""Freeze once, then run exactly two fresh serial cold-tail off/on lanes."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket
import sys

sys.dont_write_bytecode = True
import analyze_cold_tail_serving as analysis


def fresh_run(base):
    analysis.check(not (base / "run_started.json").exists(), "Prepared pair already attempted; choose a fresh tag")
    for arm in analysis.ARMS:
        analysis.check(not (base / "rate8" / f"{arm}_r1").exists(), "Existing raw lane preserved: " + arm)


def build_config(output, old, jobs, offsets):
    sources, changes, proof = analysis.source_manifest(old)
    engine = analysis.tree.engine_record()
    changed_engine = analysis.engine_guard(old, engine)
    histories = analysis.analyze_history(old, jobs, offsets)
    for run, rows in histories:
        analysis.check(rows is not None, "Historical evidence guard blocker: " +
                       run["comparison_key"] + ": " + str(run["issues"]))
    return dict({k: deepcopy(old[k]) for k in analysis.tree.MATCHED_KEYS}, **engine,
        name=output.name, ports=analysis.PORTS, methods=analysis.methods(old),
        selected_arms=list(analysis.ARMS), serial_order=list(analysis.ARMS),
        launch_templates={a: analysis.expected_template(old, sources, a) for a in analysis.ARMS},
        source_hashes=sources, source_exceptions=list(analysis.EXCEPTIONS), required_sources=list(analysis.REQUIRED),
        historical_sources_changed=changes, engine_files_changed=changed_engine, default_switch_proof=proof,
        historical_reference=str(analysis.HISTORICAL),
        historical_contract_sha256=analysis.sha(analysis.HISTORICAL / "configuration.json"),
        historical_arrival_sha256=analysis.sha(analysis.HISTORICAL / "arrival_contract.json"),
        historical_evidence_sha256=analysis.historical_evidence(histories),
        previous_deferix=dict(measurement="historical_single_trial", arm=analysis.PREVIOUS_ARM,
                             path=str(analysis.HISTORICAL / "rate8/full_factor_frequency_r1")),
        historical_controls=dict(spc_state_only=dict(measurement="historical_single_trial", path=str(analysis.SPC)),
            full_factor_tree=dict(measurement="historical_single_trial", path=str(analysis.previous.HISTORICAL))),
        lane_timeout_seconds=analysis.LANE_TIMEOUT_SECONDS,
        candidate_contract=analysis.candidate_contract(), limits=analysis.LIMITS)


def prepare(args, write=True):
    output = analysis.BASE.parent / args.tag
    old, jobs, offsets = analysis.baseline_contract()
    if args.run_prepared:
        config = analysis.contract(output, old, jobs, offsets, live=True)
        histories = analysis.analyze_history(old, jobs, offsets)
        analysis.check(all(rows is not None for _, rows in histories), "Historical controls invalid before GPU execution")
        analysis.check(analysis.historical_evidence(histories) == config["historical_evidence_sha256"],
                       "Historical raw evidence changed after preparation")
        fresh_run(output)
        return output, config, jobs, offsets
    analysis.check(not output.exists(), f"Existing result directory preserved; use --run-prepared or a fresh tag: {output}")
    config = build_config(output, old, jobs, offsets)
    if write:
        # Reuse the previous pair's verified bytes for unchanged sources.
        inherited = analysis.snapshot_manifest(old["source_hashes"])
        payloads = {}
        for p, digest in config["source_hashes"].items():
            if old["source_hashes"].get(p) == digest:
                payload = (analysis.HISTORICAL / inherited[p]["snapshot"]).read_bytes()
            else:
                payload = Path(p).read_bytes()
            analysis.check(hashlib.sha256(payload).hexdigest() == digest and analysis.sha(Path(p)) == digest,
                           "Source changed while preparing: " + p)
            payloads[p] = payload
        arrival = (analysis.HISTORICAL / "arrival_contract.json").read_bytes()
        analysis.check(hashlib.sha256(arrival).hexdigest() == config["historical_arrival_sha256"], "Arrivals changed while preparing")
        analysis.check(analysis.tree.engine_record() == {k: config[k] for k in analysis.tree.engine_record_keys()},
                       "Engine changed while preparing")
        output.mkdir(parents=True, exist_ok=False)
        analysis.save_new(output / "configuration.json", config)
        with (output / "arrival_contract.json").open("xb") as stream:
            stream.write(arrival)
        (output / "source_snapshots").mkdir(exist_ok=False)
        for p, entry in analysis.snapshot_manifest(config["source_hashes"]).items():
            path = output / entry["snapshot"]
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(payloads[p])
        analysis.save_new(output / "source_manifest.json", analysis.snapshot_manifest(config["source_hashes"]))
        analysis.contract(output, old, jobs, offsets, live=True)
    return output, config, jobs, offsets


async def run_pair(output, config, jobs, offsets):
    # Only --run-prepared imports the service driver or queries GPU state.
    import run_factor_reclaim_minimal as driver

    serving, runner = driver.serving, driver.serving.runner
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST = Path(config["prefill_cost"])
    serving.RESTORE_COST = Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    for arm in analysis.ARMS:
        serving.TEMPLATES[arm] = analysis.LAUNCHER
    old_template, old_active = serving.template, serving.ACTIVE_METHOD
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    serving.template = lambda arm: deepcopy(config["launch_templates"][arm])
    fresh_run(output)
    analysis.save_new(output / "run_started.json", dict(serial_order=list(analysis.ARMS),
        one_attempt=True, lane_timeout_seconds=config["lane_timeout_seconds"],
        configuration_sha256=analysis.sha(output / "configuration.json")))
    try:
        for arm in analysis.ARMS:
            analysis.contract(output, analysis.baseline_contract()[0], jobs, offsets, live=True)
            folder = output / "rate8" / f"{arm}_r1"
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", analysis.PORTS[arm]))
            before = await driver.idle()
            folder.mkdir(parents=True, exist_ok=False)
            analysis.save_new(folder / "gpu_before.json", before)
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

            def launch(*pos, **kwargs):
                analysis.contract(output, analysis.baseline_contract()[0], jobs, offsets, live=True)
                return serving.launch(*pos, **kwargs)

            runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
            print("BEGIN", arm, "demand=frequency cold=" + analysis.MODES[arm], flush=True)
            try:
                await asyncio.wait_for(runner.run("state", False, argparse.Namespace(
                    requests=132, rate=8, only="plain", port_base=analysis.PORTS[arm]), jobs, offsets),
                    timeout=config["lane_timeout_seconds"])
                driver.validate(folder, jobs, offsets, arm)
                run, rows = analysis.analyze_current(output, config, arm, jobs, offsets)
                analysis.check(rows is not None, "Lane validation failed: " + str(run["issues"]))
                analysis.save_new(folder / "cold_tail_validation.json", dict(status="passed", requests=132,
                    arm=arm, demand_mode="frequency", cold_tail_mode=analysis.MODES[arm], cold_tail_strength=1,
                    worker_mode_verified=True, reclaim_strategy="tree_intervals", budget_verified=True,
                    same_input_order=True, zero_outstanding_readers=True, zero_capture_continuations=True,
                    precision_certified=False, evidence_sha256=run["evidence_sha256"]))
                print("DONE", arm, flush=True)
            except BaseException as error:
                analysis.save_new(folder / "cold_tail_validation_failure.json", dict(status="failed", error=repr(error), arm=arm))
                raise
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                analysis.save_new(folder / "gpu_after.json", serving.gpu_snapshot())
        summary = analysis.summarize(output, live=True)
        analysis.check(summary["status"] == "complete", "Paired validation failed: " + str(summary["issues"]))
        print("ANALYSIS", analysis.write_comparison(output, summary), flush=True)
    finally:
        serving.template, serving.ACTIVE_METHOD = old_template, old_active
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out


async def main(args):
    output, config, jobs, offsets = prepare(args, write=not args.check_contract)
    if args.prepare_only or args.check_contract:
        print(json.dumps(dict(status="checked" if args.check_contract else "prepared", output=str(output),
            serial_order=list(analysis.ARMS), ports=analysis.PORTS, requests=132, gpu_launched=False,
            historical_sources_changed=config["historical_sources_changed"],
            default_switch_proof=config["default_switch_proof"], engine_files_changed=config["engine_files_changed"])), flush=True)
        return
    await run_pair(output, config, jobs, offsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=analysis.BASE.name)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true", help="CPU-only new contract and immutable source snapshots")
    mode.add_argument("--run-prepared", action="store_true", help="One serial attempt of the already frozen pair")
    mode.add_argument("--check-contract", action="store_true", help="Read-only CPU preflight; no result writes")
    args = parser.parse_args()
    if args.tag in ("", ".", "..") or Path(args.tag).name != args.tag:
        parser.error("tag must be a single directory name")
    try:
        asyncio.run(main(args))
    except analysis.ERRORS as error:
        print(json.dumps(dict(status="blocked", error=f"{type(error).__name__}: {error}",
            gpu_launched=False if not args.run_prepared else None)), file=sys.stderr, flush=True)
        sys.exit(1)
