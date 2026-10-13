"""Check/prepare on CPU; --run-prepared is reserved for the main agent's serial GPU pair."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket
import sys

sys.dont_write_bytecode = True
import analyze_sequential_reclaim_serving as analysis


def fresh_run(base):
    analysis.check(not (base / "run_started.json").exists(), "Prepared pair already attempted; use a fresh tag")
    for arm in analysis.ARMS:
        analysis.check(not (base / "rate8" / f"{arm}_r1").exists(), "Existing raw lane preserved: " + arm)


def build_config(output, old, jobs, offsets):
    paths = set(old["source_hashes"]) | set(analysis.REQUIRED)
    analysis.check(all(Path(p).is_file() for p in paths), "Missing required sources: " +
                   str(sorted(p for p in paths if not Path(p).is_file())))
    sources = {p: analysis.sha(Path(p)) for p in sorted(paths)}
    changes = analysis.source_changes(old, sources)
    analysis.runtime_interface()
    engine = analysis.tree.engine_record()
    analysis.cold.engine_guard(old, engine)
    pairs = analysis.analyze_history(old, jobs, offsets)
    analysis.check(all(rows is not None for _, rows in pairs), "Historical evidence invalid: " +
                   str([r["issues"] for r, rows in pairs if rows is None]))
    return dict({k: deepcopy(old[k]) for k in analysis.tree.MATCHED_KEYS}, **engine,
        name=output.name, ports=analysis.PORTS, methods=analysis.methods(old),
        selected_arms=list(analysis.ARMS), serial_order=list(analysis.ARMS),
        launch_templates={a: analysis.expected_template(old, sources, a) for a in analysis.ARMS},
        source_hashes=sources, source_exceptions=list(analysis.EXCEPTIONS), required_sources=list(analysis.REQUIRED),
        historical_sources_changed=changes, historical_reference=str(analysis.HISTORICAL),
        historical_contract_sha256=analysis.sha(analysis.HISTORICAL / "configuration.json"),
        historical_evidence_sha256=analysis.historical_evidence(old, pairs),
        lane_timeout_seconds=analysis.cold.LANE_TIMEOUT_SECONDS, selection_report_field="reclaim_selection")


def prepare(args, write=True):
    analysis.check(args.tag not in ("", ".", "..") and Path(args.tag).name == args.tag, "Tag must be a single directory name")
    output = analysis.BASE.parent / args.tag
    old, jobs, offsets = analysis.baseline_contract()
    if args.run_prepared:
        config = analysis.contract(output, old, jobs, offsets, live=True)
        fresh_run(output)
        return output, config, jobs, offsets
    analysis.check(not output.exists(), "Existing result directory preserved: " + str(output))
    config = build_config(output, old, jobs, offsets)
    if write:
        payloads = {p: Path(p).read_bytes() for p in config["source_hashes"]}
        for p, payload in payloads.items():
            analysis.check(hashlib.sha256(payload).hexdigest() == config["source_hashes"][p], "Source changed while preparing: " + p)
        arrival = (analysis.HISTORICAL / "arrival_contract.json").read_bytes()
        analysis.check(analysis.tree.engine_record() == {k: config[k] for k in analysis.tree.engine_record_keys()},
                       "Engine changed while preparing")
        analysis.check(config["historical_evidence_sha256"] == analysis.historical_evidence(old, analysis.analyze_history(old, jobs, offsets)),
                       "History changed while preparing")
        output.mkdir(parents=True, exist_ok=False)
        analysis.save_new(output / "configuration.json", config)
        with (output / "arrival_contract.json").open("xb") as stream:
            stream.write(arrival)
        (output / "source_snapshots").mkdir(exist_ok=False)
        manifest = analysis.snapshot_manifest(config["source_hashes"])
        for p, entry in manifest.items():
            path = output / entry["snapshot"]
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(payloads[p])
        analysis.save_new(output / "source_manifest.json", manifest)
        analysis.contract(output, old, jobs, offsets, live=True)
    return output, config, jobs, offsets


async def run_pair(output, config, jobs, offsets):
    # This is the only path importing the serving driver or probing GPUs.
    import run_factor_reclaim_minimal as driver

    serving, runner = driver.serving, driver.serving.runner
    old_template, old_active = serving.template, serving.ACTIVE_METHOD
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(config["prefill_cost"]), Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    serving.template = lambda arm: deepcopy(config["launch_templates"][arm])
    for arm in analysis.ARMS:
        serving.TEMPLATES[arm] = analysis.LAUNCHER
    fresh_run(output)
    analysis.save_new(output / "run_started.json", dict(serial_order=list(analysis.ARMS), one_attempt=True,
        configuration_sha256=analysis.sha(output / "configuration.json")))
    try:
        for arm in analysis.ARMS:
            analysis.contract(output, analysis.baseline_contract()[0], jobs, offsets, live=True)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", analysis.PORTS[arm]))
            before = await driver.idle()
            folder = output / "rate8" / f"{arm}_r1"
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
            print("BEGIN", arm, "cold=on strength=1 demand=frequency selection=" + analysis.MODES[arm], flush=True)
            try:
                await asyncio.wait_for(runner.run("state", False, argparse.Namespace(requests=132, rate=8,
                    only="plain", port_base=analysis.PORTS[arm]), jobs, offsets), config["lane_timeout_seconds"])
                driver.validate(folder, jobs, offsets, arm)
                run, rows = analysis.analyze_current(output, config, arm, jobs, offsets)
                analysis.check(rows is not None, "Lane invalid: " + str(run["issues"]))
                analysis.save_new(folder / "sequential_reclaim_validation.json", dict(status="passed", requests=132,
                    reclaim_selection=analysis.MODES[arm], precision_certified=False, evidence_sha256=run["evidence_sha256"]))
                print("DONE", arm, flush=True)
            except BaseException as error:
                analysis.save_new(folder / "sequential_reclaim_validation_failure.json", dict(status="failed", error=repr(error)))
                raise
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                analysis.save_new(folder / "gpu_after.json", serving.gpu_snapshot())
        summary = analysis.summarize(output, live=True)
        analysis.check(summary["status"] == "complete", "Pair invalid: " + str(summary["issues"]))
        print("ANALYSIS", analysis.write_comparison(output, summary), flush=True)
    finally:
        serving.template, serving.ACTIVE_METHOD = old_template, old_active
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out


async def main(args):
    output, config, jobs, offsets = prepare(args, write=not args.check_contract)
    if not args.run_prepared:
        print(json.dumps(dict(status="checked" if args.check_contract else "prepared", output=str(output),
            serial_order=list(analysis.ARMS), ports=analysis.PORTS, gpu_launched=False,
            historical_sources_changed=config["historical_sources_changed"])), flush=True)
        return
    await run_pair(output, config, jobs, offsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=analysis.BASE.name)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-contract", action="store_true", help="Read-only CPU preflight")
    mode.add_argument("--prepare-only", action="store_true", help="CPU-only freeze; refuse overwrite")
    mode.add_argument("--run-prepared", action="store_true", help="Main agent only: one serial GPU pair")
    args = parser.parse_args()
    try:
        asyncio.run(main(args))
    except analysis.ERRORS as error:
        print(json.dumps(dict(status="blocked", error=str(error), gpu_launched=False if not args.run_prepared else None)), file=sys.stderr)
        sys.exit(1)
