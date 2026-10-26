"""One serial off/on comparison against the accepted split/publish candidate."""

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
import run_topology_owner_profile as profile
from run_legacy_boundary_regression import clean_environment

baseline = profile.baseline
ROOT, BASE, HERE = profile.ROOT, profile.BASE, Path(__file__).resolve().parent
driver, guard, require = profile.driver, profile.guard, profile.require
PARENT = BASE / "topology_owner_profile_20261022_r4/plain"
ACCEPTED = BASE / "lightweight_split_publish_20261022"
GPUS = (4, 5, 6, 7)
ARMS = ("baseline", "candidate")
LAUNCHER = HERE / "launch_lightweight_split_publish.py"
CHANGES = {
    **{ROOT / "codex_coding/src/v0.1.20.62" / name: name for name in (
        "reclaim_static_facts.py", "reclaim_tree_facts.py", "tree_factor_cache.py", "tree_factor_facts.py")},
    HERE / "native_information_tree.py": "native_information_tree.py",
}


def verify(path):
    config = driver.read(path / "configuration.json")
    receipt = driver.read(path / "experiment_contract.json")
    require(guard.sha(path / "configuration.json") == receipt["configuration_sha256"], "Configuration changed")
    require(guard.sha(path / "arrival_contract.json") == receipt["arrival_sha256"], "Arrivals changed")
    require(guard.sha(PARENT / "configuration.json") == receipt["parent_sha256"], "Parent changed")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Workload changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip()
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    require(head == config["engine_head"] and hashlib.sha256(patch).hexdigest() == config["engine_tracked_diff_sha256"],
            "Core source changed")
    guard.replay.check_manifest(config["source_hashes"])
    for filename, digest in config["source_hashes"].items():
        frozen = path / "sources" / Path(filename).relative_to(ROOT)
        require(frozen.is_file() and guard.sha(frozen) == digest, f"Frozen source changed: {frozen}")
    require(config["gpus"] == list(GPUS) and config["rate"] == 8 and config["requests"] == 132,
            "Resource or workload mismatch")
    require(config["lightweight_withdraw_delta"] is True and config["topology_owner_profile"] is False,
            "Baseline controls changed")
    template = config["launch_templates"]["full_factor"]
    require(template["argv"][1] == str(LAUNCHER), "Wrong launcher")
    require(template["argv"][-2:] == ["--lightweight-split-publish",
            "on" if config["lightweight_split_publish"] else "off"], "Wrong mode")
    require(template["environment"]["CUDA_VISIBLE_DEVICES"] == "4,5,6,7", "Wrong devices")
    return config


def prepare(path, arm):
    path.mkdir(parents=True, exist_ok=False)
    config = deepcopy(driver.read(PARENT / "configuration.json"))
    config.update(development="v0.1.20.65", name=arm,
                  lightweight_split_publish=(arm == "candidate"), topology_owner_profile=False)
    changes = {}
    for filename, digest in list(config["source_hashes"].items()):
        source = Path(filename)
        actual = guard.sha(source)
        if source in CHANGES:
            name = CHANGES[source]
            require(guard.sha(ACCEPTED / "pre_candidate" / name) == digest,
                    f"Pre-candidate does not match previous plain source: {source}")
            require(guard.sha(ACCEPTED / "candidate_sources" / name) == actual,
                    f"Unaccepted production edit: {source}")
            changes[filename] = dict(previous=digest, current=actual)
        else:
            require(actual == digest, f"Unreviewed source drift: {source}")
        config["source_hashes"][filename] = actual
    require(set(changes) == {str(p) for p in CHANGES}, "Missing production source in manifest")
    require(guard.sha(LAUNCHER) == guard.sha(ACCEPTED / "candidate_sources" / LAUNCHER.name),
            "Launcher differs from accepted source")
    for source in (LAUNCHER, Path(__file__).resolve()):
        config["source_hashes"][str(source)] = guard.sha(source)
    for filename, digest in config["source_hashes"].items():
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    template = config["launch_templates"]["full_factor"]
    require(template["argv"][1] == str(HERE / "launch_topology_owner_profile.py"), "Unexpected previous launcher")
    require(template["argv"][-2:] == ["--topology-owner-profile", "off"], "Previous probe not off")
    template["argv"][1] = str(LAUNCHER)
    template["argv"][-2:] = ["--lightweight-split-publish", "on" if arm == "candidate" else "off"]
    template["environment"].update(
        CUDA_VISIBLE_DEVICES="4,5,6,7", NO_PROXY="127.0.0.1,localhost,::1",
        no_proxy="127.0.0.1,localhost,::1", DEFERIX_TOPOLOGY_OWNER_PROFILE="off",
        DEFERIX_LIGHTWEIGHT_SPLIT_PUBLISH="on" if arm == "candidate" else "off")
    shutil.copyfile(PARENT / "arrival_contract.json", path / "arrival_contract.json")
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    (path / "engine.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang"))
    driver.save(path / "configuration.json", config)
    driver.save(path / "experiment_contract.json", dict(
        parent=str(PARENT), parent_sha256=guard.sha(PARENT / "configuration.json"),
        accepted_sources=str(ACCEPTED), production_changes=changes,
        configuration_sha256=guard.sha(path / "configuration.json"),
        arrival_sha256=guard.sha(path / "arrival_contract.json"),
        scope="Only split/publish mode differs between arms; no detailed probe or performance tuning"))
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
        require(stop["lightweight_split_publish"]["enabled"] == config["lightweight_split_publish"], "Runtime mode differs")
        require(stop["lightweight_withdraw_delta"]["enabled"] is True, "Withdraw disabled")
        require(stop["native_information_reuse"]["enabled"] is True, "Native information disabled")
        require(not stop.get("topology_owner_profile", {}).get("enabled", False), "Heavy probe enabled")
    metrics = driver.read(path / "rate8/full_factor_r1/validation.json")["metrics"]
    driver.save(path / "status.json", dict(status="complete", metrics=metrics))


def execute(output):
    require(not output.exists(), "Preserve earlier experiment evidence")
    output.mkdir(parents=True)
    removed = clean_environment()
    driver.save(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", gpus=list(GPUS), requests=132, rate=8, rounds=1,
        parent=str(PARENT), trials=list(ARMS), cleared_environment=removed,
        scope="One fixed-load split/publish off/on E2E pair; no optimization edits",
        stop="Complete pair or first verification/resource/execution failure"))
    completed = []
    try:
        configs = [prepare(output / arm, arm) for arm in ARMS]
        require(configs[0]["source_hashes"] == configs[1]["source_hashes"], "Arm source mismatch")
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
