"""One shared272 Deferix diagnostic; prepare and captured verification are CPU-only.

Diagnostic modules may still be under construction at prepare time. Their final
hashes are bound immediately before execution, without refreshing baseline code.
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
TAG = "deferix_timing_measure_20261019"
REFERENCE = BASE / "shared_state_budget_20261017_shared272_r1/configuration.json"
METHOD = "full_factor"
LAUNCHER = "launch_deferix_timing_probe.py"
REQUIRED_SOURCES = ("run_deferix_timing_measurement.py",
                    "test_run_deferix_timing_measurement.py", LAUNCHER,
                    "test_deferix_timing_probe.py", "linear_worker_timing_probe.py",
                    "test_linear_worker_timing_probe.py")
DIAGNOSTIC_KEYS = ("deferix_timing", "profiling", "trace_prefix",
                   "reference_configuration", "source_drift_vs_reference",
                   "diagnostic_sources_frozen")


def plain_config(config):
    """Undo only the diagnostic wrapper before invoking the unchanged guard."""
    value = deepcopy(config)
    value["experiment"] = "shared_state_budget"
    template = value["launch_templates"][METHOD]
    template["argv"][1] = str(HERE / "launch_lazy_candidate_pressure.py")
    template["environment"].pop("DEFERIX_TIMING_NSYS", None)
    for key in DIAGNOSTIC_KEYS:
        value.pop(key, None)
    return value


def diagnostic_sources():
    return {HERE / name for name in REQUIRED_SOURCES}


def save_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def source_drift(config, reference):
    return {path: dict(reference=digest, current=config["source_hashes"].get(path))
            for path, digest in reference["source_hashes"].items()
            if config["source_hashes"].get(path) != digest}


def check_config(config):
    require(config["experiment"] == "deferix_timing" and config["deferix_timing"] is True,
            "Not a Deferix diagnostic configuration")
    require(type(config["profiling"]) is bool, "Invalid profile mode")
    require(config["experiment_arm"] == "shared272", "Only shared272 is supported")
    template = config["launch_templates"][METHOD]
    require(template["argv"][1] == str(HERE / LAUNCHER), "Wrong diagnostic launcher")
    require(template["environment"].get("DEFERIX_TIMING_NSYS") == str(int(config["profiling"])),
            "Diagnostic profile environment mismatch")
    trace = config["trace_prefix"]
    if config["profiling"]:
        require(isinstance(trace, str) and Path(trace).is_absolute() and Path(trace).name == "trace",
                "Invalid trace destination")
    else:
        require(trace is None, "Unprofiled run has a trace destination")
    normalized = plain_config(config)
    shared.check_config(normalized)
    reference = driver.read(Path(config["reference_configuration"]))
    for key in ("launch_templates", "methods", "warmup_shapes"):
        require(normalized[key] == reference[key], f"Historical controls changed: {key}")


def contract(output, config):
    return dict(configuration_sha256=guard.sha(output / "configuration.json"),
                arrival_sha256=guard.sha(output / "arrival_contract.json"),
                engine_patch_sha256=guard.sha(output / "engine.patch"),
                reference_sha256=guard.sha(Path(config["reference_configuration"])),
                diagnostic=True, plain_baseline=False, requests=132, rounds=1)


def prepare(output, profile=False, trace_output_root=None):
    require(not output.exists(), f"Existing trial retained: {output}")
    require(profile or trace_output_root is None, "Trace root requires --profile nsys")
    trace_root = Path(trace_output_root) if trace_output_root is not None else Path(
        f"/dev/shm/cachem_deferix_timing_{output.name}")
    require(trace_root.is_absolute(), "Trace root must be absolute")
    reference = driver.read(REFERENCE)
    shared.check_config(reference)
    config = shared.prepare_trial(output, "shared272")
    for key in ("launch_templates", "methods", "warmup_shapes"):
        require(config[key] == reference[key], f"Historical controls changed: {key}")
    # The inherited prepare scans every experiment module. Unbind only this new
    # allowlist so parallel construction cannot invalidate the dry run.
    for path in diagnostic_sources():
        config["source_hashes"].pop(str(path), None)
        archived = output / "sources" / path.relative_to(ROOT)
        if archived.exists():
            archived.unlink()
    config["launch_templates"][METHOD]["argv"][1] = str(HERE / LAUNCHER)
    config["launch_templates"][METHOD]["environment"]["DEFERIX_TIMING_NSYS"] = str(int(profile))
    config.update(experiment="deferix_timing", deferix_timing=True, profiling=profile,
                  trace_prefix=str(trace_root / "trace") if profile else None,
                  reference_configuration=str(REFERENCE), diagnostic_sources_frozen=False)
    config["source_drift_vs_reference"] = source_drift(config, reference)
    check_config(config)
    driver.save(output / "configuration.json", config)
    driver.save(output / "diagnostic_contract.json", contract(output, config))
    verify(output)
    print(f"PREPARED {output}; diagnostic sources bind at execution; no GPU queried", flush=True)
    return config


def verify(output, captured=False):
    config = driver.read(output / "configuration.json")
    check_config(config)
    frozen = config["diagnostic_sources_frozen"]
    receipt = driver.read(output / ("execution_contract.json" if frozen else "diagnostic_contract.json"))
    require(receipt == contract(output, config), "Diagnostic contract changed")
    if frozen:
        prepared = output / "prepared_configuration.json"
        initial = driver.read(output / "diagnostic_contract.json")
        require(initial["configuration_sha256"] == guard.sha(prepared), "Prepare snapshot changed")
        require(all(initial[key] == value for key, value in receipt.items()
                    if key != "configuration_sha256"), "Non-source contract changed during freeze")
        before = driver.read(prepared)
        expected = deepcopy(config)
        expected["source_hashes"] = before["source_hashes"]
        expected["source_drift_vs_reference"] = before["source_drift_vs_reference"]
        expected["diagnostic_sources_frozen"] = False
        require(expected == before, "Controls changed during diagnostic source freeze")
        require(all(config["source_hashes"].get(path) == digest
                    for path, digest in before["source_hashes"].items()), "Baseline sources replaced")
        require(all(str(HERE / name) in config["source_hashes"] for name in REQUIRED_SOURCES),
                "Diagnostic source missing from execution manifest")
        additions = set(config["source_hashes"]) - set(before["source_hashes"])
        require(additions <= {str(path) for path in diagnostic_sources()}, "Unexpected source additions")
    elif captured:
        raise ValueError("Diagnostic sources were never frozen for execution")
    require(config["input_sha256"] == guard.sha(Path(config["input"])), "Input changed")
    for filename, digest in config["source_hashes"].items():
        path = Path(filename)
        archived = output / "sources" / path.relative_to(ROOT)
        require(guard.sha(archived) == digest, f"Captured source changed: {archived}")
        if not captured:
            require(guard.sha(path) == digest and not archived.samefile(path), f"Live source changed: {path}")
    if not captured:
        patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
        require(hashlib.sha256(patch).hexdigest() == receipt["engine_patch_sha256"], "Live engine patch changed")
    arrivals = driver.read(output / "arrival_contract.json")
    require(arrivals["input"] == config["input"] and arrivals["seed"] == 25402 and
            arrivals["rate"] == 8 and arrivals["offsets"] ==
            shared.lazy.pressure.serving.baseline.offsets_for(8, 132), "Arrival contract changed")
    require(len(driver.read(Path(config["input"]))["jobs"]) == 132, "Request count changed")
    return config


def require_prepared(output):
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]),
            "Existing attempt retained; choose another tag")
    for name in ("rate8", "command.json", "driver.log", "execution_claim.json", "child_claim.json"):
        require(not (output / name).exists(), f"Existing execution artifact retained: {name}")


def freeze_sources(output):
    require_prepared(output)
    config = verify(output)
    if config["diagnostic_sources_frozen"]:
        return config
    paths = diagnostic_sources()
    require(all(path.is_file() for path in paths), "Diagnostic modules not complete; missing required source")
    require(not (output / "prepared_configuration.json").exists() and
            not (output / "execution_contract.json").exists(), "Partial freeze retained; choose another tag")
    save_new(output / "prepared_configuration.json", config)
    for path in sorted(paths):
        digest = guard.sha(path)
        shared.freeze_file(output, path, digest)
        config["source_hashes"][str(path)] = digest
    config["diagnostic_sources_frozen"] = True
    config["source_drift_vs_reference"] = source_drift(config, driver.read(REFERENCE))
    driver.save(output / "configuration.json", config)
    save_new(output / "execution_contract.json", contract(output, config))
    return verify(output)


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
    require(config["diagnostic_sources_frozen"], "Parent must freeze sources before child execution")
    require(driver.read(output / "status.json")["status"] == "running" and
            not (output / "rate8").exists(), "Existing child attempt retained")
    save_new(output / "child_claim.json", dict(method=METHOD, repeat=1))
    await shared.lazy.child(output, METHOD, 1)
    check_execution_receipts(output, config)
    verify(output)


def build_command(output, config):
    command = [sys.executable, "-B", str(HERE / REQUIRED_SOURCES[0]), "--tag", output.name, "--child"]
    if config["profiling"]:
        command = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                   "--cpuctxsw=none", "--cuda-graph-trace=node",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                   "--wait=all", "--kill=none", "-o", config["trace_prefix"], *command]
    return command


def execute(output):
    require_prepared(output)
    config = freeze_sources(output)
    guard.require_idle(guard.resource_snapshot())
    if config["profiling"]:
        # Reserve a new directory, including for external (/dev/shm) traces.
        Path(config["trace_prefix"]).parent.mkdir(parents=True, exist_ok=False)
    save_new(output / "execution_claim.json", dict(diagnostic=True))
    command = build_command(output, config)
    save_new(output / "command.json", dict(argv=command, cwd=str(ROOT)))
    save_new(output / "resources_before.json", guard.resource_snapshot())
    driver.save(output / "status.json", dict(status="running", diagnostic=True, plain_baseline=False))
    try:
        with (output / "driver.log").open("x") as stream:
            code = guard.run_owned_child(command, stream)
        require(code == 0, f"Deferix diagnostic child exited {code}; preserve driver.log")
        verify(output)
        reports, metrics = check_execution_receipts(output, config)
        driver.save(output / "status.json", dict(status="complete", diagnostic=True, plain_baseline=False,
            shared_state_budget_receipts_verified=True, measured_budget_receipts=reports,
            completed=[dict(repeat=1, metrics=metrics)]))
        print(f"COMPLETE Deferix diagnostic mean TTFT {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", diagnostic=True, error=repr(error)))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


def verify_captured(output):
    config = verify(output, captured=True)
    reports, metrics = check_execution_receipts(output, config)
    destination = output / "posthoc_execution_validation.json"
    require(not destination.exists(), "Existing posthoc receipt retained")
    save_new(destination, dict(status="passed", diagnostic=True, plain_baseline=False,
        original_driver_status=driver.read(output / "status.json"), execution=reports, metrics=metrics,
        captured_sources_checked=len(config["source_hashes"]), verifier_sha256=guard.sha(Path(__file__))))
    print(f"VERIFIED captured Deferix run: {destination}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag", default=TAG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--child", action="store_true")
    mode.add_argument("--verify-captured", action="store_true")
    parser.add_argument("--profile", choices=("nsys",))
    parser.add_argument("--trace-output-root", type=Path)
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be one directory name")
    if args.trace_output_root is not None and (args.profile != "nsys" or not args.trace_output_root.is_absolute()):
        parser.error("--trace-output-root requires --profile nsys and an absolute directory")
    if (args.child or args.verify_captured) and (args.profile or args.trace_output_root):
        parser.error("Child/captured modes use the frozen profile configuration")
    output = BASE / args.tag
    if args.verify_captured:
        verify_captured(output)
        return

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        asyncio.run(child(output))
        return
    if not output.exists():
        prepare(output, profile=args.profile == "nsys", trace_output_root=args.trace_output_root)
    config = verify(output)
    require_prepared(output)
    if args.profile:
        require(config["profiling"], "Profile mode differs from prepared configuration")
    if args.trace_output_root is not None:
        require(config["trace_prefix"] == str(args.trace_output_root / "trace"), "Prepared trace root differs")
    if not args.prepare_only:
        execute(output)


if __name__ == "__main__":
    main()
