"""One serial off/on pair for the small READY extension-inheritance candidate."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import signal
import subprocess

import run_split_publish_profile as base

PARENT = base.BASE / "native_sequence_identity_e2e_20261023_r1/candidate"
SAVED = base.BASE / "ready_prefix_inheritance_20261023/pre_candidate"
ORIGINAL_CHILD = base.child
CHANGES = {base.ROOT / path for path in (
    "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_online_planner.py",
    "codex_coding/src/v0.1.20.62/factor_reclaim_value.py")}


def prepare(path, arm):
    metadata = base.driver.read(path.parent / "comparison_configuration.json")
    metadata.update(scope="One READY identity inheritance off/on pair; native sequence stays ON; no other optimization",
        deferred_output_findings=str(base.BASE / "lightweight_split_publish_e2e_20261023_r1/analysis/deferred_output_findings.md"))
    base.driver.save(path.parent / "comparison_configuration.json", metadata)
    path.mkdir(parents=True, exist_ok=False)
    config = deepcopy(base.driver.read(PARENT / "configuration.json"))
    changes = {}
    for filename, digest in list(config["source_hashes"].items()):
        source = Path(filename)
        actual = base.guard.sha(source)
        if source in CHANGES:
            base.require(base.guard.sha(SAVED / source.relative_to(base.ROOT)) == digest, "Pre-candidate mismatch")
            changes[filename] = dict(previous=digest, current=actual)
        else:
            base.require(actual == digest, f"Unreviewed source drift: {filename}")
        config["source_hashes"][filename] = actual
    base.require(set(changes) == {str(p) for p in CHANGES}, "Missing changed source")
    for name in ("run_ready_prefix_inheritance_e2e.py", "launch_ready_prefix_inheritance.py", "run_split_publish_profile.py"):
        source = base.HERE / name
        config["source_hashes"][str(source)] = base.guard.sha(source)
    for filename in config["source_hashes"]:
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(base.ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=base.ROOT / "main_lib/sglang")
    config.update(name=arm, ready_prefix_inheritance=arm == "candidate", source_mapped_diagnostic=False,
                  engine_tracked_diff_sha256=hashlib.sha256(patch).hexdigest())
    template = config["launch_templates"]["full_factor"]
    base.require(template["argv"][1] == str(base.HERE / "launch_native_sequence_identity.py"), "Wrong parent")
    template["argv"][1] = str(base.LAUNCHER)
    template["argv"].extend(["--ready-prefix-inheritance", "on" if arm == "candidate" else "off"])
    template["environment"]["DEFERIX_READY_PREFIX_INHERITANCE"] = "on" if arm == "candidate" else "off"
    for name in ("arrival_contract.json", "configuration.json"):
        shutil.copyfile(PARENT / name, path / ("parent_configuration.json" if name == "configuration.json" else name))
    (path / "engine.patch").write_bytes(patch)
    base.driver.save(path / "configuration.json", config)
    base.driver.save(path / "model_location_receipt.json", base.model_receipt(config))
    base.driver.save(path / "profile_contract.json", dict(configuration=base.guard.sha(path / "configuration.json"),
        arrival=base.guard.sha(path / "arrival_contract.json"), parent=base.guard.sha(PARENT / "configuration.json"),
        model=base.guard.sha(path / "model_location_receipt.json"), changes=changes))
    base.verify(path)
    return config


async def child(path):
    await ORIGINAL_CHILD(path)
    config = base.verify(path)
    for rank in range(4):
        stop = base.driver.read(path / f"rate8/full_factor_r1/state_plain/memory_rank{rank}_stop.json")
        active = config["ready_prefix_inheritance"]
        base.require(stop["ready_prefix_inheritance"] == dict(enabled=active, planner_enabled=active), "Inheritance switch mismatch")
        base.require(stop["native_sequence_identity"]["enabled"], "Native input adaptation disabled")


def configure():
    base.__file__ = __file__
    base.PARENT = PARENT
    base.LAUNCHER = base.HERE / "launch_ready_prefix_inheritance.py"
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
