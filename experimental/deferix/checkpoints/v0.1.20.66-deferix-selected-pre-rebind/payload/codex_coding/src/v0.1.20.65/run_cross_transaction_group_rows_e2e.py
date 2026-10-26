"""One serial baseline/candidate pair; only immutable cross-transaction rows differ.

--prepare-only freezes both arms and verifies contracts without GPU queries or serving.
"""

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
import run_split_publish_profile as base

PARENT = base.BASE / "group_rows_transition_profile_20261023_r1/plain"
LAUNCHER = base.HERE / "launch_cross_transaction_group_rows.py"
ARMS = ("baseline", "candidate")
FLAG = "--cross-transaction-group-rows"
ENV = "DEFERIX_CROSS_TRANSACTION_GROUP_ROWS"
PROFILE_FLAG = "--source-mapped-profile"
PROFILE_ENV = "DEFERIX_SOURCE_MAPPED_PROFILE"
CHANGED = frozenset(base.ROOT / "codex_coding/src/v0.1.20.62" / name for name in (
    "reclaim_group_reuse.py", "factor_reclaim_value.py"))
NEW_SOURCES = tuple(base.HERE / name for name in (
    "launch_cross_transaction_group_rows.py", "run_cross_transaction_group_rows_e2e.py",
    "test_cross_transaction_group_rows_bootstrap.py"))
ORIGINAL_VERIFY = base.verify
ORIGINAL_CHILD = base.child


def strip_control(argv, flag, expected):
    result = list(argv)
    positions = [i for i, arg in enumerate(result) if arg.split("=", 1)[0] == flag]
    base.require(len(positions) == 1, f"Expected exactly one {flag}")
    index = positions[0]
    if "=" in result[index]:
        base.require(result[index].split("=", 1)[1] == expected, f"Wrong {flag}")
        del result[index]
    else:
        base.require(result[index + 1:index + 2] == [expected], f"Wrong {flag}")
        del result[index:index + 2]
    return result


def parent_template(config):
    template = deepcopy(config["launch_templates"]["full_factor"])
    base.require(template["argv"][1] == str(base.HERE / "launch_group_rows_transition_profile.py"),
                 "Wrong current parent launcher")
    template["argv"] = strip_control(template["argv"], PROFILE_FLAG, "off")
    base.require(template["environment"].pop(PROFILE_ENV, None) == "off", "Parent probe must be off")
    template["argv"][1] = str(LAUNCHER)
    base.require(not any(arg.split("=", 1)[0] == FLAG for arg in template["argv"]), "Parent already has new control")
    base.require(ENV not in template["environment"], "Parent already has new environment")
    base.require(config["withdraw_fact_count_fix"] is True and config["source_mapped_diagnostic"] is False,
                 "Expected latest production parent without probe")
    base.require(template["environment"]["DEFERIX_WITHDRAW_FACT_COUNT_FIX"] == "on", "Parent withdraw environment changed")
    strip_control(template["argv"], "--withdraw-fact-count-fix", "on")
    return template


def validate_load(config):
    base.require(config["gpus"] == [4, 5, 6, 7] and config["rate"] == 8 and
                 config["requests"] == 132 and config["rounds"] == 1 and config["tp"] == 4,
                 "Changed resources or workload")
    base.require(config["workload_contract"]["name"] == "toolmind-branch" and
                 config["shared_pool_budget"] == 272, "Changed ToolMind/shared budget")
    template = config["launch_templates"]["full_factor"]
    base.require(template["environment"]["CUDA_VISIBLE_DEVICES"] == "4,5,6,7", "Changed device assignment")
    for flag, value in (("--max-running-requests", "8"), ("--convreplay-full-factor-shared-budget", "272")):
        strip_control(template["argv"], flag, value)


def audit_sources(config):
    """Authenticate the entire parent freeze before accepting two reviewed changes."""
    hashes, drift = {}, []
    base.require(CHANGED <= {Path(name) for name in config["source_hashes"]}, "Missing changed production modules")
    for filename, expected in config["source_hashes"].items():
        source = Path(filename)
        frozen = PARENT / "sources" / source.relative_to(base.ROOT)
        base.require(base.guard.sha(frozen) == expected, f"Wrong original parent frozen source: {source}")
        actual = base.guard.sha(source)
        if actual != expected:
            base.require(source in CHANGED, f"Unreviewed source drift: {source}")
            drift.append(dict(path=filename, parent_sha256=expected, current_sha256=actual,
                              parent_frozen_source=str(frozen), review="User-authorized cross-transaction GroupRows implementation"))
        hashes[filename] = actual
    for source in NEW_SOURCES:
        base.require(str(source) not in hashes, f"New harness unexpectedly in parent: {source}")
        hashes[str(source)] = base.guard.sha(source)
    return hashes, drift


def business_configuration(config):
    result = deepcopy(config)
    enabled = result.pop("cross_transaction_group_rows")
    base.require(result.pop("name") == ("candidate" if enabled else "baseline"), "Wrong arm name")
    template = result["launch_templates"]["full_factor"]
    mode = "on" if enabled else "off"
    template["argv"] = strip_control(template["argv"], FLAG, mode)
    base.require(template["environment"].pop(ENV) == mode, "New switch environment mismatch")
    return result


def verify(path):
    config = ORIGINAL_VERIFY(path)
    validate_load(config)
    parent = base.driver.read(PARENT / "configuration.json")
    template = deepcopy(config["launch_templates"]["full_factor"])
    mode = "on" if config["cross_transaction_group_rows"] else "off"
    template["argv"] = strip_control(template["argv"], FLAG, mode)
    base.require(template["environment"].pop(ENV) == mode, "Runtime switch environment mismatch")
    base.require(template == parent_template(parent), "Unexpected parent launch parameter drift")
    base.require(config["source_mapped_diagnostic"] is False, "Old diagnostic enabled")
    contract = base.driver.read(path / "profile_contract.json")
    base.require(base.guard.sha(path / "engine.patch") == config["engine_tracked_diff_sha256"], "Changed frozen engine.patch")
    base.require(base.guard.sha(path / "reviewed_source_drift.json") == contract["reviewed_drift"], "Changed reviewed drift receipt")
    base.require(base.guard.sha(path / "parent_configuration.json") == contract["parent"], "Changed frozen parent configuration")
    hashes, drift = audit_sources(parent)
    base.require(config["source_hashes"] == hashes and base.driver.read(path / "reviewed_source_drift.json") == drift,
                 "Reviewed current source manifest changed")
    expected = deepcopy(parent)
    expected.update(source_hashes=hashes, reviewed_cross_transaction_source_drift=drift)
    expected["launch_templates"]["full_factor"] = parent_template(parent)
    normalized = business_configuration(config)
    expected.pop("name")
    base.require(normalized == expected, "Configuration changed beyond reviewed sources and new switch")
    other = path.parent / ("candidate" if path.name == "baseline" else "baseline") / "configuration.json"
    if other.is_file():
        base.require(normalized == business_configuration(base.driver.read(other)), "Arms differ beyond new switch")
    return config


def prepare(path, arm):
    base.require(arm in ARMS, "Unknown arm")
    config = deepcopy(base.driver.read(PARENT / "configuration.json"))
    validate_load(config)
    hashes, drift = audit_sources(config)
    config.update(name=arm, cross_transaction_group_rows=arm == "candidate", source_hashes=hashes,
                  reviewed_cross_transaction_source_drift=drift)
    template = parent_template(config)
    mode = "on" if arm == "candidate" else "off"
    template["argv"].extend((FLAG, mode))
    template["environment"][ENV] = mode
    config["launch_templates"]["full_factor"] = template
    core = base.ROOT / "main_lib/sglang"
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=core)
    base.require(hashlib.sha256(patch).hexdigest() == config["engine_tracked_diff_sha256"], "Core changed from parent")
    path.mkdir(parents=True, exist_ok=False)
    for filename, digest in hashes.items():
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(base.ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
        base.require(base.guard.sha(frozen) == digest, f"Source changed while freezing: {source}")
    shutil.copyfile(PARENT / "arrival_contract.json", path / "arrival_contract.json")
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    (path / "engine.patch").write_bytes(patch)
    base.driver.save(path / "reviewed_source_drift.json", drift)
    base.driver.save(path / "configuration.json", config)
    base.driver.save(path / "model_location_receipt.json", base.model_receipt(config))
    base.driver.save(path / "profile_contract.json", dict(
        configuration=base.guard.sha(path / "configuration.json"), arrival=base.guard.sha(path / "arrival_contract.json"),
        parent=base.guard.sha(PARENT / "configuration.json"), model=base.guard.sha(path / "model_location_receipt.json"),
        reviewed_drift=base.guard.sha(path / "reviewed_source_drift.json"),
        allowed_production_changes=sorted(str(source) for source in CHANGED)))
    metadata_path = path.parent / "comparison_configuration.json"
    metadata = base.driver.read(metadata_path)
    metadata.update(scope="Only cross-transaction immutable GroupRows off/on; latest production controls preserved; no probe",
                    allowed_production_changes=sorted(str(source) for source in CHANGED),
                    reviewed_source_drift=drift, source_mapped_diagnostic=False,
                    stop="One serial baseline/candidate pair, or first contract/resource/execution failure")
    base.driver.save(metadata_path, metadata)
    verify(path)
    return config


def verify_no_profile(path, config):
    lane = path / "rate8/full_factor_r1/state_plain"
    for pattern in ("source_mapped*", "group_rows_transition_rank*", "assembly_rank*"):
        base.require(not list(lane.rglob(pattern)), f"Unexpected old diagnostic artifacts: {pattern}")
    for snapshot in lane.glob("memory_rank*_*.json"):
        data = base.driver.read(snapshot)
        base.require("source_mapped_profile" not in data, f"Unexpected old profile data: {snapshot}")
        base.require(not data.get("topology_owner_profile", {}).get("enabled", False), "Heavy probe enabled")
    for rank in range(4):
        for edge in ("start", "stop"):
            stop = base.driver.read(lane / f"memory_rank{rank}_{edge}.json")
            base.require(stop["cross_transaction_group_rows"]["enabled"] == config["cross_transaction_group_rows"], "Switch mismatch")
            for control in ("withdraw_fact_count_fix", "ready_prefix_inheritance", "native_sequence_identity",
                            "lightweight_split_publish", "lightweight_withdraw_delta", "native_information_reuse"):
                base.require(stop[control]["enabled"] is True, f"Parent control changed: {control}")


async def child(path):
    await ORIGINAL_CHILD(path)
    verify_no_profile(path, verify(path))


def configure():
    base.__file__ = __file__
    base.PARENT = PARENT
    base.LAUNCHER = LAUNCHER
    base.ARMS = ARMS
    base.prepare = prepare
    base.verify = verify


def prepare_only(output):
    base.require(not output.exists(), "Preserve existing experiment")
    output.mkdir(parents=True)
    base.driver.save(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", parent=str(PARENT), trials=list(ARMS), gpus=list(base.GPUS),
        requests=132, rate=8, rounds=1, preparation_only=True))
    configs = [prepare(output / arm, arm) for arm in ARMS]
    base.require(business_configuration(configs[0]) == business_configuration(configs[1]), "Pair mismatch")
    base.driver.save(output / "status.json", dict(status="prepared", serving_started=False, gpu_queries=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", choices=ARMS)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    base.require(Path(args.tag).name == args.tag and args.tag not in (".", ".."), "Use directory name")
    base.require(not (args.child and args.prepare_only), "Child and prepare-only are exclusive")
    configure()

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    output = base.BASE / args.tag
    if args.prepare_only:
        prepare_only(output)
    elif args.child:
        base.clean_environment()
        asyncio.run(child(output / args.child))
    else:
        base.execute(output)


if __name__ == "__main__":
    main()
