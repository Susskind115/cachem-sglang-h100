"""Bounded reference/witness/events screen; CPU prepare/verify, explicit run only."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys

sys.dont_write_bytecode = True
import run_records_incremental_e2e as base
from launch_records_event_scope import MODE_ENV, MODES

HERE = Path(__file__).resolve().parent
ROOT, BASE, REFERENCE = base.ROOT, base.BASE, base.REFERENCE
shared, driver, guard, require = base.shared, base.driver, base.guard, base.require
save_new, port_idle = base.save_new, base.port_idle
TAG = "records_event_e2e_20261020"
GPUS = (0, 1, 2, 3)
ARMS = dict(reference="off", witness="witness", candidate="events")
NEW_SOURCES = ("run_records_event_e2e.py", "launch_records_event_scope.py",
               "test_records_event_bootstrap.py")
CONTRACT_FILES = dict(base.CONTRACT_FILES, records_configuration="records_configuration.json",
                      records_receipt="records_contract.json")


def source_paths():
    return base.source_paths() | {HERE / name for name in NEW_SOURCES}


def normalized(config):
    """Project only validated event controls to the original records checker."""
    value = deepcopy(config)
    for key in ("records_event_arm", "records_check_mode", "records_event_scope"):
        value.pop(key)
    template = value["launch_templates"]["full_factor"]
    template["argv"][1] = str(base.HERE / "launch_records_incremental.py")
    index = template["argv"].index("--records-check-mode")
    template["argv"][index:index + 2] = ["--records-incremental", value["records_incremental_mode"]]
    template["environment"].pop(MODE_ENV)
    return value


def check_config(config, parent, shared_parent):
    arm = config["records_event_arm"]
    require(arm in ARMS, "Unknown event arm")
    mode = ARMS[arm]
    incremental, events = MODES[mode]
    require(config["records_check_mode"] == mode and config["records_event_scope"] is events,
            "Records event controls changed")
    require(config["gpus"] == list(GPUS) and all(type(gpu) is int for gpu in config["gpus"]),
            "Event screen requires GPUs0-3")
    require(config["records_incremental_arm"] == ("candidate" if incremental else "reference") and
            config["records_incremental_mode"] == ("on" if incremental else "off"),
            "Inherited records route changed")
    template = config["launch_templates"]["full_factor"]
    require(template["argv"][1] == str(HERE / "launch_records_event_scope.py"), "Event launcher changed")
    controls = [arg.split("=", 1)[0] for arg in template["argv"]]
    require(controls.count("--records-check-mode") == 1 and "--records-incremental" not in controls,
            "Duplicate or conflicting records route")
    shared.flag(template["argv"], "--records-check-mode", mode)
    require(template["environment"].get(MODE_ENV) == mode, "Event environment changed")
    projected = normalized(config)
    base.check_config(parent, shared_parent)
    base.check_config(projected, shared_parent)
    require({k: v for k, v in projected.items() if k != "source_hashes"} ==
            {k: v for k, v in parent.items() if k != "source_hashes"}, "Inherited records configuration changed")
    inherited = parent["source_hashes"]
    require(all(projected["source_hashes"].get(k) == v for k, v in inherited.items()),
            "Inherited source hashes changed")
    require(set(projected["source_hashes"]) - set(inherited) ==
            {str(HERE / name) for name in NEW_SOURCES} - set(inherited), "Unexpected event source additions")


def prepare_trial(path, arm):
    require(arm in ARMS, "Unknown event arm")
    parent_arm = "reference" if arm == "reference" else "candidate"
    config = base.prepare_trial(path, parent_arm, GPUS)
    parent = deepcopy(config)
    save_new(path / "records_configuration.json", parent)
    for name in NEW_SOURCES:
        source = HERE / name
        digest = guard.sha(source)
        shared.freeze_file(path, source, digest)
        config["source_hashes"][str(source)] = digest
    mode = ARMS[arm]
    template = config["launch_templates"]["full_factor"]
    template["argv"][1] = str(HERE / "launch_records_event_scope.py")
    index = template["argv"].index("--records-incremental")
    template["argv"][index:index + 2] = ["--records-check-mode", mode]
    template["environment"][MODE_ENV] = mode
    config.update(records_event_arm=arm, records_check_mode=mode, records_event_scope=MODES[mode][1])
    check_config(config, parent, driver.read(path / "shared_configuration.json"))
    driver.save(path / "configuration.json", config)
    save_new(path / "records_event_contract.json", {key: guard.sha(path / name)
                                                   for key, name in CONTRACT_FILES.items()})
    verify_trial(path)
    return config


def verify_trial(path):
    config = driver.read(path / "configuration.json")
    parent = driver.read(path / "records_configuration.json")
    shared_parent = driver.read(path / "shared_configuration.json")
    check_config(config, parent, shared_parent)
    contract = driver.read(path / "records_event_contract.json")
    for key, name in CONTRACT_FILES.items():
        require(guard.sha(path / name) == contract[key], f"Event contract changed: {name}")
    records = driver.read(path / "records_contract.json")
    for key, name in base.CONTRACT_FILES.items():
        original = "records_configuration.json" if key == "configuration" else name
        require(guard.sha(path / original) == records[key], f"Inherited records receipt changed: {name}")
    inherited = driver.read(path / "online_contract.json")
    require(inherited["configuration_sha256"] == contract["parent_configuration"] and
            inherited["sources"] == shared_parent["source_hashes"] and
            inherited["experiment_arm"] == "shared272" and inherited["arrival_sha256"] == contract["arrivals"] and
            inherited["input_sha256"] == config["input_sha256"] and
            inherited["engine_patch_sha256"] == config["engine_tracked_diff_sha256"] == contract["engine_patch"],
            "Inherited online receipt mismatch")
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    require(hashlib.sha256(patch).hexdigest() == contract["engine_patch"], "Live engine patch changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip()
    require(head == config["engine_head"], "Live engine HEAD changed")
    require(source_paths() <= set(map(Path, config["source_hashes"])), "Missing event/runtime sources")
    # Legacy prepare discovers every .62 helper; detect additions after freezing too.
    helpers = {p for p in shared.HERE.glob("*.py")
               if not p.name.startswith(("test_", "analyze_", "summarize_")) and
               not p.name.endswith("_test.py") and p.name != "lazy_candidate_pressure_audit.py"}
    require(helpers <= set(map(Path, config["source_hashes"])), "Missing discovered .62 runtime helper")
    for name, digest in config["source_hashes"].items():
        source = Path(name)
        frozen = path / "sources" / source.relative_to(ROOT)
        require(guard.sha(source) == guard.sha(frozen) == digest and not source.samefile(frozen),
                f"Live/frozen source changed: {name}")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Input changed")
    arrivals = driver.read(path / "arrival_contract.json")
    require(arrivals["input"] == config["input"] and arrivals["seed"] == 25402 and arrivals["rate"] == 8 and
            arrivals["offsets"] == shared.lazy.pressure.serving.baseline.offsets_for(8, 132), "Arrivals changed")
    require(len(driver.read(Path(config["input"]))["jobs"]) == 132, "Request count changed")
    return config


def verify_outputs(path, config):
    # Actual launch receipts must retain the new launcher, mode and source hashes.
    reports, metrics = base.verify_outputs(path, config)
    lane = path / "rate8/full_factor_r1/state_plain"
    for rank in range(4):
        for edge in ("start", "stop"):
            snapshot = driver.read(lane / f"memory_rank{rank}_{edge}.json")
            require(snapshot.get("records_event_scope") is config["records_event_scope"],
                    "Runtime event flag mismatch")
            require(snapshot.get("records_check_mode") == config["records_check_mode"],
                    "Runtime records check mode mismatch")
            if config["records_event_arm"] == "witness":
                samples = snapshot["full_factor"]["reclaim_value"].get("records_witness_failures")
                fields = {"group", "failed", "valid", "frozen_present", "pending_missing_namespace"}
                require(type(samples) is list and len(samples) <= 16 and
                        all(type(row) is dict and set(row) == fields for row in samples),
                        "Missing/invalid bounded witness failure fields")
    return reports, metrics


def trials(output):
    return [dict(arm=arm, repeat=1, path=str(output / f"{arm}_r1"), method="full_factor") for arm in ARMS]


def control_contract(config):
    return base.control_contract(normalized(config))


def matrix_configuration(output):
    return dict(development="v0.1.20.65", trials=trials(output), rounds=1, profiling=False,
                gpus=list(GPUS), reference=str(REFERENCE), spc_this_run="missing",
                scope="Only records off/witness/events; shared272/local4, 8K/AR32, native uint32, boundary reuse on",
                stop="Three serial trials or first resource/contract/execution failure; no automatic repeats")


def prepare(output):
    require(not output.exists(), "Existing screen retained; choose a new tag")
    output.mkdir(parents=True)
    configs = []
    runs = trials(output)
    reference = driver.read(REFERENCE)
    for run in runs:
        path = Path(run["path"])
        config = prepare_trial(path, run["arm"])
        configs.append(config)
        shared.share_archived_sources(Path(runs[0]["path"]), path)
        for key in ("input_sha256", "workload_contract", "rate", "arrival_seed", "requests", "warmup_shapes"):
            require(config[key] == reference[key], f"Original workload changed: {key}")
    require(all(control_contract(c) == control_contract(configs[0]) for c in configs),
            "Three-arm business controls differ")
    save_new(output / "comparison_configuration.json", matrix_configuration(output))
    save_new(output / "matrix_contract.json", dict(
        configuration=guard.sha(output / "comparison_configuration.json"),
        trials={run["path"]: guard.sha(Path(run["path"]) / "records_event_contract.json") for run in runs}))
    save_new(output / "status.json", dict(status="prepared", completed=[]))
    verify_matrix(output)
    print(f"PREPARED {output}; exactly three serial trials on GPUs0-3", flush=True)


def verify_matrix(output):
    config = driver.read(output / "comparison_configuration.json")
    receipt = driver.read(output / "matrix_contract.json")
    require(guard.sha(output / "comparison_configuration.json") == receipt["configuration"], "Matrix changed")
    require(config == matrix_configuration(output), "Matrix controls/order/paths changed")
    require(set(receipt["trials"]) == {r["path"] for r in config["trials"]}, "Matrix trial receipts changed")
    configs = []
    for run in config["trials"]:
        path = Path(run["path"])
        require(guard.sha(path / "records_event_contract.json") == receipt["trials"][str(path)],
                "Trial receipt changed")
        current = verify_trial(path)
        require(current["records_event_arm"] == run["arm"], "Trial event arm mismatch")
        configs.append(current)
    require(all(control_contract(c) == control_contract(configs[0]) for c in configs),
            "Three-arm business controls differ")
    return config


async def child(path):
    config = verify_trial(path)
    require(driver.read(path / "status.json") == dict(status="prepared", completed=[]), "Trial already executed")
    require(not (path / "rate8").exists(), "Existing trial evidence retained")
    save_new(path / "execution_claim.json", dict(arm=config["records_event_arm"], pid=os.getpid()))
    try:
        with base.serving_gpu_scope(GPUS):
            await shared.lazy.child(path, "full_factor", 1)
        reports, metrics = verify_outputs(path, config)
        verify_trial(path)
        driver.save(path / "status.json", dict(status="complete", arm=config["records_event_arm"],
            receipts_verified=True, reports=reports, completed=[dict(repeat=1, metrics=metrics)]))
    except BaseException as error:
        driver.save(path / "status.json", dict(status="failed", error=repr(error)))
        raise


def execute(output):
    config = verify_matrix(output)
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]), "Screen already executed")
    save_new(output / "execution_claim.json", dict(pid=os.getpid()))
    completed = []
    try:
        for run in config["trials"]:
            path = Path(run["path"])
            verify_trial(path)
            resource = guard.resource_snapshot()
            driver.save(path / "resources_before.json", resource)
            base.require_selected_idle(resource, GPUS)
            port_idle()
            command = [sys.executable, "-B", str(HERE / NEW_SOURCES[0]),
                       "--tag", output.name, "--child", path.name]
            save_new(path / "command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {path.name}", flush=True)
            with (path / "driver.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            after = guard.resource_snapshot()
            driver.save(path / "resources_after.json", after)
            require(code == 0, f"{path.name} failed ({code}); raw evidence retained")
            base.require_selected_idle(after, GPUS)
            port_idle()
            status = driver.read(path / "status.json")
            require(status["status"] == "complete" and status["receipts_verified"], "Missing execution receipts")
            reports, metrics = verify_outputs(path, verify_trial(path))
            require(status["reports"] == reports and status["completed"] == [dict(repeat=1, metrics=metrics)],
                    "Execution summary differs from receipts")
            completed.append(dict(run, metrics=metrics))
            driver.save(output / "status.json", dict(status="running", completed=completed))
            print(f"DONE {path.name}: mean TTFT={metrics['ttft_ms']['mean']:.3f} ms", flush=True)
        verify_matrix(output)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", error=repr(error), completed=completed))
        raise


def verify(output):
    config = verify_matrix(output)
    status = driver.read(output / "status.json")
    require(status["status"] in ("prepared", "complete"), "Screen incomplete or failed; raw evidence retained")
    if status["status"] == "complete":
        completed = []
        for run in config["trials"]:
            path = Path(run["path"])
            reports, metrics = verify_outputs(path, verify_trial(path))
            trial = driver.read(path / "status.json")
            require(trial["status"] == "complete" and trial["receipts_verified"] and trial["reports"] == reports and
                    trial["completed"] == [dict(repeat=1, metrics=metrics)], "Incomplete trial receipts")
            completed.append(dict(run, metrics=metrics))
        require(status["completed"] == completed, "Screen completion summary changed")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag", default=TAG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    output = BASE / args.tag

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        require(args.child in {Path(r["path"]).name for r in trials(output)}, "Unknown child trial")
        asyncio.run(child(output / args.child))
    elif args.prepare:
        prepare(output)
    elif args.verify:
        verify(output)
        print(f"VERIFIED {output}", flush=True)
    else:
        execute(output)


if __name__ == "__main__":
    main()
