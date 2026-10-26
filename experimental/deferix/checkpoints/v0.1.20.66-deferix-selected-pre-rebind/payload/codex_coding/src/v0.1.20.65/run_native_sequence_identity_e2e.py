"""Serial current baseline/candidate on the frozen original workload."""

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
import run_split_publish_profile as support

ROOT, BASE, HERE = support.ROOT, support.BASE, support.HERE
driver, guard, require, baseline = support.driver, support.guard, support.require, support.baseline
GPUS = (4, 5, 6, 7)
ARMS = ("baseline", "candidate")
PARENT = BASE / "lightweight_split_publish_e2e_20261023_r1/candidate"
CHECKPOINT = BASE / "native_sequence_identity_20261023/pre_candidate"
LAUNCHER = HERE / "launch_native_sequence_identity.py"
CHANGED = tuple(ROOT / p for p in (
    "codex_coding/src/v0.1.20.61/full_factor_cache.py",
    "codex_coding/src/v0.1.20.62/tree_factor_cache.py",
    "codex_coding/src/v0.1.20.62/factor_reclaim_value.py",
    "codex_coding/src/v0.1.20.65/native_information_identity.py",
    "codex_coding/src/v0.1.20.65/native_information_tree.py",
    "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_online_planner.py",
    "main_lib/sglang/python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"))


def verify(path):
    config = driver.read(path / "configuration.json")
    contract = driver.read(path / "experiment_contract.json")
    require(guard.sha(path / "configuration.json") == contract["configuration"], "Configuration changed")
    require(guard.sha(path / "arrival_contract.json") == contract["arrival"], "Arrival changed")
    require(guard.sha(PARENT / "configuration.json") == contract["parent"], "Parent changed")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Input changed")
    core = ROOT / "main_lib/sglang"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=core, text=True).strip()
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=core)
    require(head == config["engine_head"] and hashlib.sha256(patch).hexdigest() == config["engine_tracked_diff_sha256"], "Core source changed")
    guard.replay.check_manifest(config["source_hashes"])
    for filename, digest in config["source_hashes"].items():
        require(guard.sha(path / "sources" / Path(filename).relative_to(ROOT)) == digest, "Frozen source changed")
    template = config["launch_templates"]["full_factor"]
    require(template["argv"][1] == str(LAUNCHER) and template["argv"][-2:] == ["--native-sequence-identity", "on" if config["native_sequence_identity"] else "off"], "Wrong input mode")
    require(config["lightweight_split_publish"] and config["lightweight_withdraw_delta"], "Parent optimizations disabled")
    require(config["gpus"] == list(GPUS) and config["rate"] == 8 and config["requests"] == 132, "Wrong resources/workload")
    return config


def prepare(path, arm):
    path.mkdir(parents=True, exist_ok=False)
    config = deepcopy(driver.read(PARENT / "configuration.json"))
    changes = {}
    for filename, expected in list(config["source_hashes"].items()):
        source = Path(filename)
        actual = guard.sha(source)
        if source in CHANGED:
            require(guard.sha(CHECKPOINT / source.relative_to(ROOT)) == expected, f"Previous source mismatch: {source}")
            changes[filename] = dict(previous=expected, current=actual)
        else:
            require(actual == expected, f"Unreviewed source drift: {source}")
        config["source_hashes"][filename] = actual
    require(set(changes) == {str(p) for p in CHANGED}, "Missing accepted source")
    for source in (LAUNCHER, Path(__file__).resolve()):
        config["source_hashes"][str(source)] = guard.sha(source)
    for filename in config["source_hashes"]:
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    config.update(name=arm, development="v0.1.20.65", native_sequence_identity=arm == "candidate",
                  engine_tracked_diff_sha256=hashlib.sha256(patch).hexdigest())
    template = config["launch_templates"]["full_factor"]
    require(template["argv"][1] == str(HERE / "launch_lightweight_split_publish.py"), "Wrong inherited launcher")
    template["argv"][1] = str(LAUNCHER)
    template["argv"].extend(["--native-sequence-identity", "on" if arm == "candidate" else "off"])
    template["environment"].update(DEFERIX_NATIVE_SEQUENCE_IDENTITY="on" if arm == "candidate" else "off")
    shutil.copyfile(PARENT / "arrival_contract.json", path / "arrival_contract.json")
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    (path / "engine.patch").write_bytes(patch)
    driver.save(path / "configuration.json", config)
    driver.save(path / "experiment_contract.json", dict(configuration=guard.sha(path / "configuration.json"),
        arrival=guard.sha(path / "arrival_contract.json"), parent=guard.sha(PARENT / "configuration.json"),
        production_changes=changes, scope="Only native integer adaptation changes; caches/A-B comparison/retained buffers unchanged"))
    verify(path)
    return config


async def child(path):
    config = verify(path)
    with baseline.events.base.serving_gpu_scope(GPUS):
        await baseline.shared.lazy.child(path, "full_factor", 1)
    verify(path)
    for rank in range(4):
        stop = driver.read(path / f"rate8/full_factor_r1/state_plain/memory_rank{rank}_stop.json")
        require(stop["native_sequence_identity"]["enabled"] == config["native_sequence_identity"], "Runtime input mode differs")
        require(stop["native_sequence_identity"]["planner_integer_input"] == config["native_sequence_identity"], "Planner provenance mode differs")
        require(stop["lightweight_split_publish"]["enabled"] and stop["lightweight_withdraw_delta"]["enabled"], "Parent optimizations differ")
        require("source_mapped_profile" not in stop and "identity_cause_profile" not in stop, "Diagnostic probe enabled")
    metrics = driver.read(path / "rate8/full_factor_r1/validation.json")["metrics"]
    driver.save(path / "status.json", dict(status="complete", metrics=metrics))


def execute(output):
    require(not output.exists(), "Retain existing experiments")
    output.mkdir(parents=True)
    cleaned = support.clean_environment()
    driver.save(output / "comparison_configuration.json", dict(development="v0.1.20.65", gpus=list(GPUS),
        requests=132, rate=8, rounds=1, trials=list(ARMS), parent=str(PARENT), cleared_environment=cleaned,
        scope="One plain off/on native integer sequence pair; no cache policy changes",
        stop="One pair or first contract/resource/execution failure"))
    completed = []
    try:
        configs = [prepare(output / arm, arm) for arm in ARMS]
        require(configs[0]["source_hashes"] == configs[1]["source_hashes"], "Pair source mismatch")
        for arm in ARMS:
            path = output / arm
            resource = guard.resource_snapshot()
            driver.save(path / "resources_before.json", resource)
            baseline.events.base.require_selected_idle(resource, GPUS)
            baseline.events.port_idle()
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--tag", output.name, "--child", arm]
            driver.save(path / "command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=arm, completed=completed))
            print(f"BEGIN {arm}", flush=True)
            with (path / "driver.log").open("x") as log:
                code = guard.run_owned_child(command, log)
            resource = guard.resource_snapshot()
            driver.save(path / "resources_after.json", resource)
            require(code == 0, f"{arm} failed ({code}); evidence retained")
            baseline.events.base.require_selected_idle(resource, GPUS)
            baseline.events.port_idle()
            metrics = driver.read(path / "status.json")["metrics"]
            completed.append(dict(arm=arm, metrics=metrics))
            print(f"DONE {arm}: {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", completed=completed, error=repr(error)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", choices=ARMS)
    args = parser.parse_args()
    require(Path(args.tag).name == args.tag and args.tag not in (".", ".."), "Use directory name")
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        support.clean_environment()
        asyncio.run(child(BASE / args.tag / args.child))
    else:
        execute(BASE / args.tag)
