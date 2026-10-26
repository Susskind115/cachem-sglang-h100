"""One serial original-load plain/diagnostic pair; no optimization changes."""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import shutil
import signal

import run_split_publish_profile as base

PARENT = base.BASE / "withdraw_fact_count_fix_e2e_20261023_r1/candidate"
ORIGINAL_CHILD = base.child


def business_configuration(config):
    result = deepcopy(config)
    for key in ("name", "source_mapped_arm", "source_mapped_diagnostic"):
        result.pop(key)
    template = result["launch_templates"]["full_factor"]
    base.require(template["argv"][-2] == "--source-mapped-profile", "Missing diagnostic control")
    del template["argv"][-2:]
    template["environment"].pop("DEFERIX_SOURCE_MAPPED_PROFILE")
    return result


def prepare(path, arm):
    meta_path = path.parent / "comparison_configuration.json"
    meta = base.driver.read(meta_path)
    meta.update(scope="Cross-transaction GroupRows and demand producer attribution; no business changes",
                deferred_output_findings=str(base.BASE / "lightweight_split_publish_e2e_20261023_r1/analysis/deferred_output_findings.md"))
    base.driver.save(meta_path, meta)
    path.mkdir(parents=True, exist_ok=False)
    config = deepcopy(base.driver.read(PARENT / "configuration.json"))
    base.guard.replay.check_manifest(config["source_hashes"])
    base.require(config["withdraw_fact_count_fix"], "Wrong parent candidate")
    config.update(name=arm, source_mapped_arm=arm, source_mapped_diagnostic=arm == "diagnostic")
    template = config["launch_templates"]["full_factor"]
    base.require(template["argv"][1] == str(base.HERE / "launch_withdraw_fact_count_fix.py"), "Wrong parent launcher")
    template["argv"][1] = str(base.LAUNCHER)
    template["argv"].extend(["--source-mapped-profile", "on" if arm == "diagnostic" else "off"])
    template["environment"]["DEFERIX_SOURCE_MAPPED_PROFILE"] = "on" if arm == "diagnostic" else "off"
    for name in ("run_group_rows_transition_profile.py", "launch_group_rows_transition_profile.py",
                 "group_rows_transition_probe.py", "snapshot_assembly_probe.py",
                 "run_split_publish_profile.py", "native_sequence_phase_probe.py",
                 "identity_residual_phase_probe.py", "source_mapped_management_probe.py"):
        source = base.HERE / name
        config["source_hashes"][str(source)] = base.guard.sha(source)
    for filename in config["source_hashes"]:
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(base.ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    for name in ("arrival_contract.json", "engine.patch"):
        shutil.copyfile(PARENT / name, path / name)
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    base.driver.save(path / "configuration.json", config)
    base.driver.save(path / "model_location_receipt.json", base.model_receipt(config))
    base.driver.save(path / "profile_contract.json", dict(configuration=base.guard.sha(path / "configuration.json"),
        arrival=base.guard.sha(path / "arrival_contract.json"), parent=base.guard.sha(PARENT / "configuration.json"),
        model=base.guard.sha(path / "model_location_receipt.json")))
    base.verify(path)
    if arm == "diagnostic":
        plain = base.driver.read(path.parent / "plain/configuration.json")
        base.require(business_configuration(plain) == business_configuration(config),
                     "Business controls differ between plain and diagnostic")
    return config


async def child(path):
    await ORIGINAL_CHILD(path)
    config = base.verify(path)
    for rank in range(4):
        lane = path / "rate8/full_factor_r1/state_plain"
        stop = base.driver.read(lane / f"memory_rank{rank}_stop.json")
        for flag in ("withdraw_fact_count_fix", "ready_prefix_inheritance", "native_sequence_identity"):
            base.require(stop[flag]["enabled"], f"Parent control changed: {flag}")
        if config["source_mapped_diagnostic"]:
            report = stop["source_mapped_profile"]["report"]
            base.require(report["assembly"].get("errors", 0) == 0, "Assembly metadata errors")
            base.require(report["group_rows_transition"].get("errors", 0) == 0, "Transition metadata errors")
            base.require(report["group_rows_transition"].get("timing_anomalies", 0) == 0, "Transition timing anomaly")
            base.require((lane / f"group_rows_transition_rank{rank}.jsonl").stat().st_size > 0, "Missing transition data")


def configure():
    base.__file__ = __file__
    base.PARENT = PARENT
    base.LAUNCHER = base.HERE / "launch_group_rows_transition_profile.py"
    base.prepare = prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", choices=base.ARMS)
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
