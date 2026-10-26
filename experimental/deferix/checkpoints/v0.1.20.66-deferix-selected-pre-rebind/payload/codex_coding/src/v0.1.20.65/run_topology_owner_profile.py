"""One serial plain/diagnostic pair on the frozen lightweight-withdraw baseline."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

sys.dont_write_bytecode = True
import run_lightweight_group_rows_e2e as baseline
from run_legacy_boundary_regression import clean_environment

ROOT, BASE = baseline.ROOT, baseline.BASE
HERE = Path(__file__).resolve().parent
PARENT = BASE / "lightweight_group_rows_e2e_20261021_r3/candidate_r1"
GPUS = (4, 5, 6, 7)
ARMS = ("plain", "diagnostic")
EXTRA = ("launch_topology_owner_profile.py", "topology_owner_probe.py", "run_topology_owner_profile.py")
PROFILE_PARENT = BASE / "source_mapped_management_e2e_20261021_r5/diagnostic"
REVIEWED_DETAIL_FILES = {str(HERE.parent / "v0.1.20.62" / name) for name in (
    "factor_reclaim_value.py", "reclaim_group_reuse.py", "reclaim_tree_facts.py", "tree_factor_cache.py")}
driver, guard, require = baseline.driver, baseline.guard, baseline.require


def verify(path):
    config = driver.read(path / "configuration.json")
    receipt = driver.read(path / "profile_contract.json")
    require(guard.sha(path / "configuration.json") == receipt["configuration_sha256"], "Configuration changed")
    require(guard.sha(path / "arrival_contract.json") == receipt["arrival_sha256"], "Arrivals changed")
    require(guard.sha(PARENT / "configuration.json") == receipt["parent_sha256"], "Parent receipt changed")
    require(guard.sha(path / "parent_configuration.json") == receipt["parent_sha256"], "Copied parent receipt changed")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Workload changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip()
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    require(head == config["engine_head"] and hashlib.sha256(patch).hexdigest() == config["engine_tracked_diff_sha256"],
            "Engine source changed")
    guard.replay.check_manifest(config["source_hashes"])
    for filename, digest in config["source_hashes"].items():
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(ROOT)
        if not frozen.exists():
            frozen = PARENT / "sources" / source.relative_to(ROOT)
        require(frozen.is_file() and guard.sha(frozen) == digest, f"Frozen source missing or changed: {frozen}")
    require(config["lightweight_withdraw_delta"] is True, "Lightweight baseline is required")
    require(config["gpus"] == list(GPUS) and config["rate"] == 8 and config["requests"] == 132,
            "Resource or workload mismatch")
    return config


def prepare(path, arm):
    path.mkdir(parents=True, exist_ok=False)
    config = deepcopy(driver.read(PARENT / "configuration.json"))
    require(config["lightweight_withdraw_delta"] is True, "Parent is not the candidate")
    config.update(gpus=list(GPUS), topology_owner_profile=(arm == "diagnostic"))
    latest = driver.read(PROFILE_PARENT / "configuration.json")["source_hashes"]
    drift = {}
    for filename, expected in list(config["source_hashes"].items()):
        source = Path(filename)
        actual = guard.sha(source)
        if actual == expected:
            continue
        require(filename in REVIEWED_DETAIL_FILES and latest.get(filename) == actual,
                f"Unreviewed source drift: {filename}")
        drift[filename] = dict(previous=expected, current=actual,
                               basis="Reviewed r5 diagnostic counters; business choices unchanged")
        config["source_hashes"][filename] = actual
        frozen = path / "sources" / source.relative_to(ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    config["reviewed_diagnostic_source_drift"] = drift
    guard.replay.check_manifest(config["source_hashes"])
    template = config["launch_templates"]["full_factor"]
    require(template["argv"][1] == str(HERE / "launch_lightweight_group_rows.py"), "Unexpected parent entry")
    template["argv"][1] = str(HERE / "launch_topology_owner_profile.py")
    template["argv"].extend(["--topology-owner-profile", "on" if arm == "diagnostic" else "off"])
    template["environment"].update(CUDA_VISIBLE_DEVICES="4,5,6,7", NO_PROXY="127.0.0.1,localhost,::1",
                                   no_proxy="127.0.0.1,localhost,::1")
    for name in EXTRA:
        source = HERE / name
        config["source_hashes"][str(source)] = guard.sha(source)
        frozen = path / "sources" / source.relative_to(ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    shutil.copyfile(PARENT / "arrival_contract.json", path / "arrival_contract.json")
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    (path / "engine.patch").write_bytes(subprocess.check_output(["git", "diff", "--binary", "HEAD"],
                                                               cwd=ROOT / "main_lib/sglang"))
    driver.save(path / "configuration.json", config)
    driver.save(path / "profile_contract.json", dict(
        parent=str(PARENT), parent_sha256=guard.sha(PARENT / "configuration.json"),
        parent_frozen_sources=str(PARENT / "sources"),
        configuration_sha256=guard.sha(path / "configuration.json"),
        arrival_sha256=guard.sha(path / "arrival_contract.json"),
        changes=["GPU0-3 to GPU4-7", "loopback proxy bypass", "optional diagnostic launcher"],
        profiling=arm == "diagnostic"))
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
        require(stop["lightweight_withdraw_delta"]["enabled"] is True, "Runtime lightweight flag differs")
        require(stop["native_information_reuse"]["enabled"] is True, "Native information disabled")
        present = stop.get("topology_owner_profile", {}).get("enabled", False)
        require(present == config["topology_owner_profile"], "Probe enablement differs")
        if present:
            require((lane / f"topology_owner_rank{rank}.jsonl").is_file(), "Missing diagnostic records")
    metrics = driver.read(path / "rate8/full_factor_r1/validation.json")["metrics"]
    driver.save(path / "status.json", dict(status="complete", metrics=metrics))


def execute(output):
    require(not output.exists(), "Preserve existing experiments")
    output.mkdir(parents=True)
    removed = clean_environment()
    driver.save(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", gpus=list(GPUS), requests=132, rate=8,
        parent=str(PARENT), lightweight_withdraw_delta=True,
        trials=list(ARMS), rounds=1, cleared_environment=removed,
        scope="Attribute record_set_changed; no business optimization or new production guards",
        stop="One plain then one diagnostic, or first verification/resource/execution failure"))
    shutil.copyfile(__file__, output / "runner_source.py")
    completed = []
    try:
        for arm in ARMS:
            prepare(output / arm, arm)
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
            with (path / "driver.log").open("x") as handle:
                code = guard.run_owned_child(command, handle)
            after = guard.resource_snapshot()
            driver.save(path / "resources_after.json", after)
            require(code == 0, f"{arm} failed ({code}); evidence retained")
            baseline.events.base.require_selected_idle(after, GPUS)
            baseline.events.port_idle()
            report = driver.read(path / "status.json")
            completed.append(dict(arm=arm, metrics=report["metrics"]))
            print(f"DONE {arm}: {report['metrics']['ttft_ms']['mean']:.3f} ms", flush=True)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", completed=completed, error=repr(error)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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
