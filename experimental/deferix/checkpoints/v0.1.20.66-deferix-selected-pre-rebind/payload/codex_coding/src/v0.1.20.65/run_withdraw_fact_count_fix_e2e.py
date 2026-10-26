"""Single fixed-load off/on pair for the count-only whole-withdraw correction."""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import shutil
import signal

import run_split_publish_profile as base

PARENT = base.BASE / "ready_prefix_inheritance_e2e_20261023_r1/candidate"
CHANGED = base.ROOT / "codex_coding/src/v0.1.20.62/reclaim_tree_facts.py"
BEFORE = base.BASE / "withdraw_fact_count_fix_20261023/pre_candidate" / CHANGED.relative_to(base.ROOT)
ORIGINAL_CHILD = base.child


def prepare(path, arm):
    metadata = base.driver.read(path.parent / "comparison_configuration.json")
    metadata.update(scope="Cumulative withdraw count correction only; current other controls unchanged",
        deferred_output_findings=str(base.BASE / "lightweight_split_publish_e2e_20261023_r1/analysis/deferred_output_findings.md"))
    base.driver.save(path.parent / "comparison_configuration.json", metadata)
    path.mkdir(parents=True, exist_ok=False)
    config = deepcopy(base.driver.read(PARENT / "configuration.json"))
    for filename, expected in list(config["source_hashes"].items()):
        source = Path(filename)
        actual = base.guard.sha(source)
        if source == CHANGED:
            base.require(base.guard.sha(BEFORE) == expected, "Wrong pre-candidate source")
        else:
            base.require(actual == expected, f"Unreviewed source drift: {source}")
        config["source_hashes"][filename] = actual
    base.require(str(CHANGED) in config["source_hashes"], "Changed module missing")
    for name in ("run_withdraw_fact_count_fix_e2e.py", "launch_withdraw_fact_count_fix.py", "run_split_publish_profile.py"):
        source = base.HERE / name
        config["source_hashes"][str(source)] = base.guard.sha(source)
    for filename in config["source_hashes"]:
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(base.ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    config.update(name=arm, withdraw_fact_count_fix=arm == "candidate", source_mapped_diagnostic=False)
    template = config["launch_templates"]["full_factor"]
    base.require(template["argv"][1] == str(base.HERE / "launch_ready_prefix_inheritance.py"), "Wrong parent")
    template["argv"][1] = str(base.LAUNCHER)
    template["argv"].extend(["--withdraw-fact-count-fix", "on" if arm == "candidate" else "off"])
    template["environment"]["DEFERIX_WITHDRAW_FACT_COUNT_FIX"] = "on" if arm == "candidate" else "off"
    for name in ("arrival_contract.json", "engine.patch"):
        shutil.copyfile(PARENT / name, path / name)
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    base.driver.save(path / "configuration.json", config)
    base.driver.save(path / "model_location_receipt.json", base.model_receipt(config))
    base.driver.save(path / "profile_contract.json", dict(configuration=base.guard.sha(path / "configuration.json"),
        arrival=base.guard.sha(path / "arrival_contract.json"), parent=base.guard.sha(PARENT / "configuration.json"),
        model=base.guard.sha(path / "model_location_receipt.json"), changed_source=str(CHANGED), before_sha=base.guard.sha(BEFORE)))
    base.verify(path)
    return config


async def child(path):
    await ORIGINAL_CHILD(path)
    config = base.verify(path)
    for rank in range(4):
        stop = base.driver.read(path / f"rate8/full_factor_r1/state_plain/memory_rank{rank}_stop.json")
        base.require(stop["withdraw_fact_count_fix"]["enabled"] == config["withdraw_fact_count_fix"], "Switch mismatch")
        base.require(stop["ready_prefix_inheritance"]["enabled"] and stop["native_sequence_identity"]["enabled"], "Parent changed")


def configure():
    base.__file__ = __file__
    base.PARENT = PARENT
    base.LAUNCHER = base.HERE / "launch_withdraw_fact_count_fix.py"
    base.ARMS = ("baseline", "candidate")
    base.prepare = prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", choices=("baseline", "candidate"))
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
