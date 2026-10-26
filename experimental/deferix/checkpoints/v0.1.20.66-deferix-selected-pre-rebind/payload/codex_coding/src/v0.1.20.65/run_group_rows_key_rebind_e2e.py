"""One reversed-order original-load pair: repaired code, then frozen parent code."""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import shutil
import signal

import run_split_publish_profile as base

PARENT = base.BASE / "cross_transaction_group_rows_e2e_20261023_r1/candidate"
CHANGED = base.ROOT / "codex_coding/src/v0.1.20.62/reclaim_group_reuse.py"
BEFORE = base.BASE / "group_carry_regression_profile_20261023_r1/baseline/sources" / CHANGED.relative_to(base.ROOT)
ORIGINAL_CHILD = base.child
ARMS = ("candidate", "baseline")


def business_configuration(config):
    result = deepcopy(config)
    enabled = result.pop("group_rows_key_rebind")
    base.require(result.pop("name") == ("candidate" if enabled else "baseline"), "Arm label mismatch")
    template = result["launch_templates"]["full_factor"]
    mode = "on" if enabled else "off"
    base.require(template["argv"][-2:] == ["--group-rows-key-rebind", mode], "Wrong experiment control")
    del template["argv"][-2:]
    base.require(template["environment"].pop("DEFERIX_GROUP_ROWS_KEY_REBIND") == mode, "Wrong mode environment")
    return result


def prepare(path, arm):
    from launch_group_rows_key_rebind_e2e import BASELINE_SOURCE, EXPECTED_BASELINE_SHA

    base.require(BASELINE_SOURCE == BEFORE, "Baseline source path mismatch")
    base.require(base.guard.sha(BEFORE) == EXPECTED_BASELINE_SHA, "Baseline source changed")
    parent = base.driver.read(PARENT / "configuration.json")
    config = deepcopy(parent)
    base.require(config["cross_transaction_group_rows"] is True and not config["source_mapped_diagnostic"],
                 "Wrong uninstrumented parent")
    drift = []
    for filename, expected in parent["source_hashes"].items():
        source = Path(filename)
        frozen = PARENT / "sources" / source.relative_to(base.ROOT)
        base.require(base.guard.sha(frozen) == expected, f"Parent archive changed: {filename}")
        actual = base.guard.sha(source)
        if source == CHANGED:
            base.require(expected == EXPECTED_BASELINE_SHA, "Wrong parent implementation")
            drift.append(dict(path=filename, before_sha256=expected, after_sha256=actual))
        else:
            base.require(actual == expected, f"Unreviewed source drift: {filename}")
        config["source_hashes"][filename] = actual
    base.require(len(drift) == 1, "Missing changed source")
    for source in (BEFORE, base.HERE / "launch_group_rows_key_rebind_e2e.py",
                   Path(__file__).resolve(), base.HERE / "test_group_rows_key_rebind_e2e.py"):
        config["source_hashes"][str(source)] = base.guard.sha(source)
    config.update(name=arm, group_rows_key_rebind=arm == "candidate", key_rebind_source_drift=drift)
    template = config["launch_templates"]["full_factor"]
    base.require(template["argv"][1] == str(base.HERE / "launch_cross_transaction_group_rows.py"), "Wrong parent launcher")
    template["argv"][1] = str(base.LAUNCHER)
    mode = "on" if arm == "candidate" else "off"
    template["argv"].extend(("--group-rows-key-rebind", mode))
    template["environment"]["DEFERIX_GROUP_ROWS_KEY_REBIND"] = mode
    path.mkdir(parents=True, exist_ok=False)
    for filename, digest in config["source_hashes"].items():
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(base.ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
        base.require(base.guard.sha(frozen) == digest, "Changed source while freezing")
    for name in ("arrival_contract.json", "engine.patch"):
        shutil.copyfile(PARENT / name, path / name)
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    base.driver.save(path / "configuration.json", config)
    base.driver.save(path / "model_location_receipt.json", base.model_receipt(config))
    base.driver.save(path / "profile_contract.json", dict(
        configuration=base.guard.sha(path / "configuration.json"), arrival=base.guard.sha(path / "arrival_contract.json"),
        parent=base.guard.sha(PARENT / "configuration.json"), model=base.guard.sha(path / "model_location_receipt.json"),
        baseline_source=str(BEFORE), baseline_sha256=EXPECTED_BASELINE_SHA,
        current_sha256=base.guard.sha(CHANGED)))
    meta_path = path.parent / "comparison_configuration.json"
    meta = base.driver.read(meta_path)
    meta.update(scope="Five-line equal-value weighted key rebind only; cross-scope carry ON in both arms; no probe",
                trials=list(ARMS), source_drift=drift,
                stop="One reversed-order candidate/baseline pair, or first contract/resource/execution failure")
    base.driver.save(meta_path, meta)
    base.verify(path)
    other = path.parent / ("candidate" if arm == "baseline" else "baseline") / "configuration.json"
    if other.is_file():
        base.require(business_configuration(config) == business_configuration(base.driver.read(other)), "Pair differs beyond code mode")
    return config


async def child(path):
    await ORIGINAL_CHILD(path)
    config = base.verify(path)
    for rank in range(4):
        lane = path / "rate8/full_factor_r1/state_plain"
        for edge in ("start", "stop"):
            data = base.driver.read(lane / f"memory_rank{rank}_{edge}.json")
            receipt = data["group_rows_key_rebind"]
            base.require(receipt["enabled"] is config["group_rows_key_rebind"], "Implementation mismatch")
            base.require(receipt["baseline_sha256"] == base.guard.sha(BEFORE), "Loaded parent differs")
            base.require(receipt["current_sha256"] == base.guard.sha(CHANGED), "Loaded current differs")
            selected = CHANGED if config["group_rows_key_rebind"] else BEFORE
            base.require(receipt["effective_source"] == str(selected), "Wrong effective source path")
            base.require(receipt["effective_source_sha256"] == base.guard.sha(selected), "Wrong effective source hash")
            base.require("source_mapped_profile" not in data, "Unexpected profiling")
            for name in ("cross_transaction_group_rows", "withdraw_fact_count_fix",
                         "ready_prefix_inheritance", "native_sequence_identity"):
                base.require(data[name]["enabled"] is True, f"Parent control changed: {name}")
        for pattern in ("source_mapped*", "assembly_rank*", "group_carry_regression_rank*"):
            base.require(not list(lane.glob(pattern)), "Unexpected diagnostic artifact")


def configure():
    base.__file__ = __file__
    base.PARENT, base.ARMS = PARENT, ARMS
    base.LAUNCHER = base.HERE / "launch_group_rows_key_rebind_e2e.py"
    base.prepare = prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", choices=ARMS)
    args = parser.parse_args()
    base.require(Path(args.tag).name == args.tag and args.tag not in (".", ".."), "Use directory name")
    configure()

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        base.clean_environment()
        asyncio.run(child(base.BASE / args.tag / args.child))
    else:
        base.execute(base.BASE / args.tag)
