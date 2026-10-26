"""Serial current-Deferix baseline/candidate E2E for lightweight group-row reuse."""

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
import run_native_information_e2e as native
from run_legacy_boundary_regression import clean_environment

ROOT, BASE, HERE = native.ROOT, native.BASE, Path(__file__).resolve().parent
driver, guard, require, shared, events = native.driver, native.guard, native.require, native.shared, native.events
GPUS = (0, 1, 2, 3)
MODEL = Path("/data/shared/wuhang/models/Qwen3.5-35B-A3B")
ORIGINAL_MODEL = "/home/wuhang/models/Qwen3.5-35B-A3B"
FEATURES = sorted(("tokens", "buffer", "lease", "chain", "split", "publish", "facts", "cold"))
ARMS = ("baseline", "candidate")
ORDER = (("baseline", "candidate"), ("candidate", "baseline"),
         ("baseline", "candidate"))
LAUNCHER = HERE / "launch_lightweight_group_rows.py"
SOURCES = (
    "native_information_identity.py", "native_information_prepare.py",
    "native_information_tree.py", "native_information_full_factor.py",
    "launch_native_information_reuse.py", "launch_lightweight_group_rows.py",
    "run_lightweight_group_rows_e2e.py",
)


def trials(output):
    return [(arm, number, output / f"{arm}_r{number}")
            for number, order in enumerate(ORDER, 1) for arm in order]


def prepare_trial(path, arm):
    require(MODEL.is_dir(), "Relocated model missing")
    original = native.events.prepare_trial(path, "reference")
    events.save_new(path / "parent_configuration.json", original)
    config = deepcopy(original)
    config["gpus"] = list(GPUS)
    template = config["launch_templates"]["full_factor"]
    template["environment"]["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    template["argv"][1] = str(LAUNCHER)
    model_index = template["argv"].index("--model-path") + 1
    require(template["argv"][model_index] == ORIGINAL_MODEL,
            "Unexpected inherited model path")
    template["argv"][model_index] = str(MODEL)
    template["argv"].extend([
        "--native-information-reuse", "on",
        "--native-information-features", "all",
        "--lightweight-withdraw-delta", "on" if arm == "candidate" else "off",
    ])
    for name in SOURCES:
        source = HERE / name
        digest = guard.sha(source)
        shared.freeze_file(path, source, digest)
        config["source_hashes"][str(source)] = digest
    config.update(
        lightweight_group_rows_arm=arm,
        native_information_arm="current",
        native_information_features=FEATURES,
        native_information_diagnostic=False,
        lightweight_withdraw_delta=(arm == "candidate"),
        actual_model_path=str(MODEL),
    )
    driver.save(path / "configuration.json", config)
    events.save_new(path / "lightweight_group_rows_contract.json", dict(
        configuration=guard.sha(path / "configuration.json"),
        parent=guard.sha(path / "parent_configuration.json"),
        extra_sources={str(HERE / name): guard.sha(HERE / name) for name in SOURCES},
        arm=arm,
    ))
    verify(path)
    return config


def verify(path):
    config = driver.read(path / "configuration.json")
    contract = driver.read(path / "lightweight_group_rows_contract.json")
    parent = driver.read(path / "parent_configuration.json")
    require(guard.sha(path / "configuration.json") == contract["configuration"],
            "Configuration changed")
    require(guard.sha(path / "parent_configuration.json") == contract["parent"],
            "Parent configuration changed")
    arm = config["lightweight_group_rows_arm"]
    require(arm in ARMS and config["gpus"] == list(GPUS), "Invalid arm or GPU mapping")
    require(config["native_information_arm"] == "current"
            and config["native_information_features"] == FEATURES
            and config["native_information_diagnostic"] is False,
            "Native information controls changed")
    model_index = config["launch_templates"]["full_factor"]["argv"].index("--model-path") + 1
    require(config["launch_templates"]["full_factor"]["argv"][model_index] == str(MODEL)
            and config["actual_model_path"] == str(MODEL),
            "Relocated model path changed")
    require(config["lightweight_withdraw_delta"] == (arm == "candidate"),
            "Lightweight delta control changed")
    template = config["launch_templates"]["full_factor"]
    expected_tail = [
        "--native-information-reuse", "on",
        "--native-information-features", "all",
        "--lightweight-withdraw-delta", "on" if arm == "candidate" else "off",
    ]
    require(template["argv"][1] == str(LAUNCHER)
            and template["argv"][-len(expected_tail):] == expected_tail,
            "Candidate launcher changed")
    require(template["environment"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3",
            "Wrong GPU mapping")
    require(config["input_sha256"] == parent["input_sha256"]
            and config["workload_contract"] == parent["workload_contract"],
            "Workload changed")
    require(config["arrival_seed"] == 25402 and config["rate"] == 8
            and config["requests"] == 132, "Arrival contract changed")
    for name, digest in contract["extra_sources"].items():
        source = Path(name)
        require(guard.sha(source) == digest, f"Source changed: {source}")
        frozen = path / "sources" / source.relative_to(ROOT)
        require(guard.sha(frozen) == digest, f"Frozen source changed: {frozen}")
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"],
                                    cwd=ROOT / "main_lib/sglang")
    require(hashlib.sha256(patch).hexdigest() == config["engine_tracked_diff_sha256"],
            "Engine changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                   cwd=ROOT / "main_lib/sglang", text=True).strip()
    require(head == config["engine_head"], "Engine HEAD changed")
    return config


def verify_outputs(path, config):
    reports, metrics = native.events.verify_outputs(path, config)
    lane = path / "rate8" / "full_factor_r1" / "state_plain"
    for rank in range(4):
        for edge in ("start", "stop"):
            data = driver.read(lane / f"memory_rank{rank}_{edge}.json")
            info = data.get("native_information_reuse")
            require(info is not None and info["enabled"] is True
                    and info["native_state"] is False
                    and info["identity_mode"] == "sglang_uint32"
                    and info["features"] == FEATURES,
                    "Native information runtime mismatch")
            if edge == "stop":
                require(data["full_factor"]["restored_requests"] > 0,
                        "No Factor restoration")
            lightweight = data.get("lightweight_withdraw_delta")
            if lightweight is not None:
                require(lightweight["enabled"] == config["lightweight_withdraw_delta"],
                        "Lightweight runtime receipt mismatch")
    return reports, metrics


async def child(path):
    config = verify(path)
    require(driver.read(path / "status.json") == dict(status="prepared", completed=[])
            and not (path / "rate8").exists(), "Trial already executed")
    try:
        with events.base.serving_gpu_scope(GPUS):
            await shared.lazy.child(path, "full_factor", 1)
        reports, metrics = verify_outputs(path, config)
        verify(path)
        driver.save(path / "status.json", dict(status="complete",
            receipts_verified=True, reports=reports,
            completed=[dict(repeat=1, metrics=metrics)]))
    except BaseException as error:
        driver.save(path / "status.json", dict(status="failed", error=repr(error)))
        raise


def execute(output):
    require(not output.exists(), "Choose a fresh tag; preserve previous evidence")
    output.mkdir(parents=True)
    removed = clean_environment()
    runs = trials(output)
    events.save_new(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", gpus=list(GPUS), rounds=3, requests=132,
        rate=8, trials=[dict(arm=arm, repeat=number, path=str(path))
                        for arm, number, path in runs],
        profiling=False, features=FEATURES, lightweight_delta=True,
        cleared_inherited_environment=removed,
        scope="current native-information Deferix baseline vs lightweight group-row candidate",
        stop="Six serial trials or first resource/contract/execution failure"))
    shutil.copyfile(Path(__file__).resolve(), output / "runner_source.py")
    completed = []
    try:
        configs = []
        for arm, _, path in runs:
            config = prepare_trial(path, arm)
            configs.append(config)
            shared.share_archived_sources(runs[0][2], path)
            print(f"PREPARED {path.name}", flush=True)
        require(all(config["input_sha256"] == configs[0]["input_sha256"]
                    for config in configs), "Comparison workload differs")
        for arm, number, path in runs:
            config = verify(path)
            before = guard.resource_snapshot()
            driver.save(path / "resources_before.json", before)
            events.base.require_selected_idle(before, GPUS)
            events.port_idle()
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--tag", output.name, "--child", path.name]
            events.save_new(path / "command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running",
                current=path.name, completed=completed))
            print(f"BEGIN {path.name}", flush=True)
            with (path / "driver.log").open("x") as log:
                code = guard.run_owned_child(command, log)
            after = guard.resource_snapshot()
            driver.save(path / "resources_after.json", after)
            require(code == 0, f"{path.name} failed ({code}); keep evidence")
            events.base.require_selected_idle(after, GPUS)
            events.port_idle()
            reports, metrics = verify_outputs(path, verify(path))
            completed.append(dict(arm=arm, repeat=number,
                                  path=str(path), metrics=metrics))
            driver.save(output / "status.json", dict(status="running",
                completed=completed))
            print(f"DONE {path.name}: TTFT {metrics['ttft_ms']['mean']:.3f} ms",
                  flush=True)
        driver.save(output / "status.json", dict(status="complete",
            completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed",
            error=repr(error), completed=completed))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child")
    args = parser.parse_args()
    require(Path(args.tag).name == args.tag and args.tag not in (".", ".."),
            "Use a directory name")
    output = BASE / args.tag

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        require(args.child in {path.name for _, _, path in trials(output)},
                "Unknown child")
        clean_environment()
        asyncio.run(child(output / args.child))
    else:
        execute(output)


if __name__ == "__main__":
    main()
