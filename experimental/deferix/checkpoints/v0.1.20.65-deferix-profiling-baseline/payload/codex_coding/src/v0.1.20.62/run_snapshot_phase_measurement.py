"""One snapshot aggregate diagnostic; --prepare-only never queries GPUs.

Integrate the launcher and probe before preparing. Execution uses the unchanged
shared272 business contract and existing lifecycle start/stop controls.
"""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys

import run_shared_state_budget as shared

ROOT, HERE, BASE = shared.ROOT, shared.HERE, shared.BASE
driver, guard, require = shared.driver, shared.guard, shared.require
TAG = "snapshot_phase_measure_20261019"
REFERENCE = BASE / "deferix_timing_measure_20261019/configuration.json"
METHOD = "full_factor"
LAUNCHER = "launch_snapshot_phase_probe.py"
REQUIRED_SOURCES = ("run_snapshot_phase_measurement.py", LAUNCHER, "snapshot_phase_probe.py")
CONTROL_KEYS = ("launch_templates", "methods", "warmup_shapes", "input", "input_sha256",
                "workload_contract", "rate", "arrival_seed", "requests", "order")


def save_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def plain_config(config):
    value = deepcopy(config)
    value["experiment"] = "shared_state_budget"
    value["launch_templates"][METHOD]["argv"][1] = str(HERE / "launch_lazy_candidate_pressure.py")
    return value


def reference_controls(reference):
    value = plain_config(reference)
    value["launch_templates"][METHOD]["environment"].pop("DEFERIX_TIMING_NSYS", None)
    return value


def source_drift(config, reference):
    before, after = reference["source_hashes"], config["source_hashes"]
    return {path: dict(reference=before.get(path), current=after.get(path))
            for path in sorted(set(before) | set(after)) if before.get(path) != after.get(path)}


def configuration_drift(config, reference):
    keys = (*CONTROL_KEYS, "experiment", "profiling", "trace_prefix", "engine_head",
            "engine_tracked_diff_sha256")
    return {key: dict(reference=reference.get(key), current=config.get(key))
            for key in keys if reference.get(key) != config.get(key)}


def check_config(config, reference=None):
    require(config["experiment"] == "snapshot_phase" and config["snapshot_phase"] is True,
            "Not a snapshot phase diagnostic")
    require(config["runtime_sources"] == [str(HERE / name) for name in REQUIRED_SOURCES],
            "Runtime source allowlist changed")
    require(all(path in config["source_hashes"] for path in config["runtime_sources"]),
            "Missing frozen runtime source")
    require(config["reference_configuration"] == str(REFERENCE), "Wrong reference configuration")
    require(not any(key in config for key in ("profiling", "trace_prefix", "deferix_timing")),
            "Profile/timing mode retained")
    template = config["launch_templates"][METHOD]
    require(template["argv"][1] == str(HERE / LAUNCHER), "Wrong snapshot launcher")
    require("DEFERIX_TIMING_NSYS" not in template["environment"], "Timing profile marker retained")
    normalized = plain_config(config)
    shared.check_config(normalized)
    reference = driver.read(REFERENCE) if reference is None else reference
    controls = reference_controls(reference)
    shared.check_config(controls)
    for key in CONTROL_KEYS:
        require(normalized.get(key) == controls.get(key), f"Reference business controls changed: {key}")
    require(config["source_drift_vs_reference"] == source_drift(config, reference), "Source drift record changed")
    require(config["configuration_drift_vs_reference"] == configuration_drift(config, reference),
            "Configuration drift record changed")


def contract(output):
    return dict(configuration_sha256=guard.sha(output / "configuration.json"),
                shared_configuration_sha256=guard.sha(output / "shared_configuration.json"),
                online_contract_sha256=guard.sha(output / "online_contract.json"),
                reference_sha256=guard.sha(output / "reference_configuration.json"),
                arrival_sha256=guard.sha(output / "arrival_contract.json"),
                engine_patch_sha256=guard.sha(output / "engine.patch"),
                diagnostic=True, plain_baseline=False, requests=132, rounds=1)


def prepare(output):
    require(not output.exists(), f"Existing trial retained: {output}")
    paths = [HERE / name for name in REQUIRED_SOURCES]
    require(all(path.is_file() for path in paths), "Runtime sources incomplete; integrate launcher/probe before prepare")
    reference = driver.read(REFERENCE)
    shared.check_config(reference_controls(reference))
    config = shared.prepare_trial(output, "shared272")
    save_new(output / "shared_configuration.json", config)
    shared.freeze_file(output, REFERENCE, guard.sha(REFERENCE))
    (output / "reference_configuration.json").write_bytes(REFERENCE.read_bytes())
    for path in paths:
        digest = guard.sha(path)
        require(str(path) not in config["source_hashes"] or config["source_hashes"][str(path)] == digest,
                f"Runtime source changed during prepare: {path}")
        shared.freeze_file(output, path, digest)
        config["source_hashes"][str(path)] = digest
    config["launch_templates"][METHOD]["argv"][1] = str(HERE / LAUNCHER)
    config.update(experiment="snapshot_phase", snapshot_phase=True,
        runtime_sources=[str(path) for path in paths], reference_configuration=str(REFERENCE),
        source_basis="Current working tree snapshot aggregate diagnostic; not historical r1 binary reproduction")
    config["source_drift_vs_reference"] = source_drift(config, reference)
    config["configuration_drift_vs_reference"] = configuration_drift(config, reference)
    check_config(config, reference)
    driver.save(output / "configuration.json", config)
    save_new(output / "snapshot_contract.json", contract(output))
    verify(output)
    print(f"PREPARED {output}; all runtime sources frozen; no GPU queried", flush=True)
    return config


def verify(output, captured=False):
    config = driver.read(output / "configuration.json")
    reference = driver.read(output / "reference_configuration.json")
    check_config(config, reference)
    receipt = driver.read(output / "snapshot_contract.json")
    require(receipt == contract(output), "Snapshot contract changed")
    baseline = driver.read(output / "shared_configuration.json")
    online = driver.read(output / "online_contract.json")
    require(online["configuration_sha256"] == guard.sha(output / "shared_configuration.json") and
            online["sources"] == baseline["source_hashes"], "Shared prepare receipt changed")
    shared.check_config(baseline)
    normalized = plain_config(config)
    for key, value in baseline.items():
        if key not in ("source_hashes", "source_basis"):
            require(normalized.get(key) == value, f"Prepared business configuration changed: {key}")
    require(all(config["source_hashes"].get(path) == digest
                for path, digest in baseline["source_hashes"].items()), "Baseline sources replaced")
    require(set(config["source_hashes"]) - set(baseline["source_hashes"]) <= set(config["runtime_sources"]),
            "Unexpected runtime source additions")
    for filename, digest in config["source_hashes"].items():
        path = Path(filename)
        archived = output / "sources" / path.relative_to(ROOT)
        require(guard.sha(archived) == digest, f"Captured source changed: {archived}")
        if not captured:
            require(guard.sha(path) == digest and not archived.samefile(path), f"Live source changed: {path}")
    source = Path(config["input"])
    frozen_input = output / "sources" / source.relative_to(ROOT)
    require(guard.sha(frozen_input) == config["input_sha256"] and
            len(driver.read(frozen_input)["jobs"]) == 132, "Frozen input changed")
    if not captured:
        require(guard.sha(REFERENCE) == receipt["reference_sha256"], "Live reference changed")
        patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
        require(hashlib.sha256(patch).hexdigest() == receipt["engine_patch_sha256"], "Live engine patch changed")
    arrivals = driver.read(output / "arrival_contract.json")
    require(arrivals["input"] == config["input"] and arrivals["seed"] == 25402 and
            arrivals["rate"] == 8 and arrivals["offsets"] ==
            shared.lazy.pressure.serving.baseline.offsets_for(8, 132), "Arrival contract changed")
    return config


def require_prepared(output):
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]),
            "Existing attempt retained; choose another tag")
    for name in ("rate8", "command.json", "driver.log", "execution_claim.json", "child_claim.json",
                 "resources_before.json", "resources_after.json"):
        require(not (output / name).exists(), f"Existing execution artifact retained: {name}")


def check_execution_receipts(output, config):
    shared.verify_trial_outputs(output, config)
    reports = shared.verify_receipts(output, config)
    folder = output / "rate8/full_factor_r1"
    require(driver.read(folder / "state_plain/status.json") == dict(status="completed", requests=132),
            "Serving did not complete all 132 requests")
    validation = driver.read(folder / "validation.json")
    require(validation["status"] == "passed" and validation["requests"] == 132, "Trial validation failed")
    return reports, validation["metrics"]


async def child(output):
    config = verify(output)
    require(driver.read(output / "status.json")["status"] == "running" and
            driver.read(output / "execution_claim.json") == dict(diagnostic=True) and
            not (output / "rate8").exists(), "Child requires a fresh parent execution claim")
    save_new(output / "child_claim.json", dict(method=METHOD, repeat=1))
    await shared.lazy.child(output, METHOD, 1)
    check_execution_receipts(output, config)
    verify(output)


def build_command(output, config):
    return [sys.executable, "-B", str(HERE / REQUIRED_SOURCES[0]), "--tag", output.name, "--child"]


def execute(output):
    require_prepared(output)
    config = verify(output)
    guard.require_idle(guard.resource_snapshot())
    save_new(output / "execution_claim.json", dict(diagnostic=True))
    command = build_command(output, config)
    save_new(output / "command.json", dict(argv=command, cwd=str(ROOT)))
    save_new(output / "resources_before.json", guard.resource_snapshot())
    driver.save(output / "status.json", dict(status="running", diagnostic=True, plain_baseline=False))
    try:
        with (output / "driver.log").open("x") as stream:
            code = guard.run_owned_child(command, stream)
        require(code == 0, f"Snapshot child exited {code}; preserve driver.log")
        verify(output)
        reports, metrics = check_execution_receipts(output, config)
        driver.save(output / "status.json", dict(status="complete", diagnostic=True, plain_baseline=False,
            shared_state_budget_receipts_verified=True, measured_budget_receipts=reports,
            completed=[dict(repeat=1, metrics=metrics)]))
        print(f"COMPLETE snapshot diagnostic mean TTFT {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", diagnostic=True, error=repr(error)))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


def verify_captured(output):
    config = verify(output, captured=True)
    reports, metrics = check_execution_receipts(output, config)
    destination = output / "posthoc_execution_validation.json"
    save_new(destination, dict(status="passed", diagnostic=True, plain_baseline=False,
        original_driver_status=driver.read(output / "status.json"), execution=reports, metrics=metrics,
        captured_sources_checked=len(config["source_hashes"]), verifier_sha256=guard.sha(Path(__file__))))
    print(f"VERIFIED captured snapshot run: {destination}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag", default=TAG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--check-config", action="store_true")
    mode.add_argument("--child", action="store_true")
    mode.add_argument("--verify-captured", action="store_true")
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be one directory name")
    output = BASE / args.tag
    if args.verify_captured:
        verify_captured(output)
        return
    if args.check_config:
        verify(output)
        print(f"CHECKED {output}; no GPU queried", flush=True)
        return

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        asyncio.run(child(output))
        return
    if not output.exists():
        prepare(output)
    verify(output)
    require_prepared(output)
    if not args.prepare_only:
        execute(output)


if __name__ == "__main__":
    main()
