"""Fixed new-Deferix plain/diagnostic pair, without business optimization."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import signal
import subprocess
import sys

sys.dont_write_bytecode = True
import run_lightweight_split_publish_e2e as experiment
from run_source_mapped_management_e2e import model_receipt
from run_legacy_boundary_regression import clean_environment

ROOT, BASE, HERE = experiment.ROOT, experiment.BASE, experiment.HERE
driver, guard, require, baseline = experiment.driver, experiment.guard, experiment.require, experiment.baseline
GPUS = (4, 5, 6, 7)
ARMS = ("plain", "diagnostic")
PARENT = BASE / "lightweight_split_publish_e2e_20261023_r1/candidate"
LAUNCHER = HERE / "launch_split_publish_profile.py"


def verify(path):
    config = driver.read(path / "configuration.json")
    contract = driver.read(path / "profile_contract.json")
    for name, key in (("configuration.json", "configuration"), ("arrival_contract.json", "arrival"),
                      ("model_location_receipt.json", "model")):
        require(guard.sha(path / name) == contract[key], f"Changed {name}")
    require(guard.sha(PARENT / "configuration.json") == contract["parent"], "Changed parent")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Changed workload")
    require(model_receipt(config) == driver.read(path / "model_location_receipt.json"), "Changed model metadata")
    core = ROOT / "main_lib/sglang"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=core, text=True).strip()
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=core)
    require(head == config["engine_head"] and hashlib.sha256(patch).hexdigest() == config["engine_tracked_diff_sha256"], "Changed core")
    guard.replay.check_manifest(config["source_hashes"])
    for filename, digest in config["source_hashes"].items():
        require(guard.sha(path / "sources" / Path(filename).relative_to(ROOT)) == digest, "Changed frozen source")
    require(config["lightweight_split_publish"] and config["lightweight_withdraw_delta"], "Wrong candidate")
    require(config["gpus"] == list(GPUS) and config["rate"] == 8 and config["requests"] == 132, "Wrong resources/workload")
    return config


def prepare(path, arm):
    path.mkdir(parents=True, exist_ok=False)
    config = deepcopy(driver.read(PARENT / "configuration.json"))
    guard.replay.check_manifest(config["source_hashes"])
    config.update(name=arm, source_mapped_arm=arm, source_mapped_diagnostic=arm == "diagnostic")
    template = config["launch_templates"]["full_factor"]
    require(template["argv"][1] == str(HERE / "launch_lightweight_split_publish.py"), "Unexpected parent launcher")
    template["argv"][1] = str(LAUNCHER)
    template["argv"].extend(["--source-mapped-profile", "on" if arm == "diagnostic" else "off"])
    template["environment"]["DEFERIX_SOURCE_MAPPED_PROFILE"] = "on" if arm == "diagnostic" else "off"
    for source in (LAUNCHER, Path(__file__).resolve(), HERE / "source_mapped_management_probe.py"):
        config["source_hashes"][str(source)] = guard.sha(source)
    for filename in config["source_hashes"]:
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    shutil.copyfile(PARENT / "arrival_contract.json", path / "arrival_contract.json")
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    shutil.copyfile(PARENT / "engine.patch", path / "engine.patch")
    driver.save(path / "configuration.json", config)
    driver.save(path / "model_location_receipt.json", model_receipt(config))
    driver.save(path / "profile_contract.json", dict(
        configuration=guard.sha(path / "configuration.json"), arrival=guard.sha(path / "arrival_contract.json"),
        parent=guard.sha(PARENT / "configuration.json"), model=guard.sha(path / "model_location_receipt.json")))
    verify(path)
    return config


async def child(path):
    config = verify(path)
    with baseline.events.base.serving_gpu_scope(GPUS):
        await baseline.shared.lazy.child(path, "full_factor", 1)
    verify(path)
    lane = path / "rate8/full_factor_r1/state_plain"
    for rank in range(4):
        stop = driver.read(lane / f"memory_rank{rank}_stop.json")
        require(stop["lightweight_split_publish"]["enabled"] and stop["lightweight_withdraw_delta"]["enabled"], "Runtime mode mismatch")
        require(stop["native_information_reuse"]["enabled"], "Native information disabled")
        active = config["source_mapped_diagnostic"]
        require(("source_mapped_profile" in stop) == active, "Probe mismatch")
        require(not stop.get("topology_owner_profile", {}).get("enabled", False), "Wrong heavy probe")
        if active:
            require((lane / f"source_mapped_rank{rank}.jsonl").stat().st_size > 0, "Missing probe data")
            require((lane / f"source_mapped_sources_rank{rank}.json").is_file(), "Missing source manifest")
            require(stop["source_mapped_profile"]["report"]["errors"] == 0, "Probe errors")
    metrics = driver.read(lane.parent / "validation.json")["metrics"]
    driver.save(path / "status.json", dict(status="complete", receipts_verified=True, metrics=metrics))


def execute(output):
    require(not output.exists(), "Preserve existing experiment")
    output.mkdir(parents=True)
    removed = clean_environment()
    driver.save(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", gpus=list(GPUS), requests=132, rate=8, rounds=1,
        parent=str(PARENT), trials=list(ARMS), cleared_environment=removed,
        scope="Source-mapped speed profiling of latest split/publish ON; no optimization or precision investigation",
        deferred_output_findings=str(PARENT.parent / "analysis/deferred_output_findings.md"),
        stop="One plain/diagnostic pair, or first validation/resource/execution failure"))
    completed = []
    try:
        configs = [prepare(output / arm, arm) for arm in ARMS]
        require(configs[0]["source_hashes"] == configs[1]["source_hashes"], "Pair source mismatch")
        for arm in ARMS:
            path = output / arm
            before = guard.resource_snapshot()
            baseline.events.base.require_selected_idle(before, GPUS)
            baseline.events.port_idle()
            driver.save(path / "resources_before.json", before)
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--tag", output.name, "--child", arm]
            driver.save(path / "command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=arm, completed=completed))
            print(f"BEGIN {arm}", flush=True)
            with (path / "driver.log").open("x") as log:
                code = guard.run_owned_child(command, log)
            after = guard.resource_snapshot()
            driver.save(path / "resources_after.json", after)
            require(code == 0, f"{arm} failed: {code}; evidence retained")
            baseline.events.base.require_selected_idle(after, GPUS)
            baseline.events.port_idle()
            metrics = driver.read(path / "status.json")["metrics"]
            completed.append(dict(arm=arm, metrics=metrics))
            print(f"DONE {arm}: {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", error=repr(error), completed=completed))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", choices=ARMS)
    args = parser.parse_args()
    require(Path(args.tag).name == args.tag and args.tag not in (".", ".."), "Use a directory name")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        clean_environment()
        asyncio.run(child(BASE / args.tag / args.child))
    else:
        execute(BASE / args.tag)
