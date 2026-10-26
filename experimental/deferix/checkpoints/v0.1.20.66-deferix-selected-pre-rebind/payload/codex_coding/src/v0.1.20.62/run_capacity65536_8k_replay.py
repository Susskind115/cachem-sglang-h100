"""Interleaved current 8K/AR32 SPC528 exact and Full65536 leftsnap comparison."""

import argparse
from copy import deepcopy
from pathlib import Path
import signal

import run_capacity65536_replay as driver

ROOT, HERE, BASE = driver.ROOT, driver.HERE, driver.BASE
REFERENCE = BASE / "v0_1_20_62_full_factor_leftsnap_8k_r1e/configuration.json"
BUCKETS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192]


def templates():
    history = driver.read(driver.HISTORY / "configuration.json")
    current = driver.read(REFERENCE)
    spc = deepcopy(history["launch_templates"]["spc_state_only"])
    full = {key: deepcopy(current["template"][key]) for key in ("argv", "environment")}
    for flag, value in (("--convreplay-full-factor-token-capacity", "65536"),
                        ("--convreplay-factor-pool-pages", "4096")):
        full["argv"][full["argv"].index(flag) + 1] = value
    full["environment"]["FULL_FACTOR_CAPACITY"] = "65536"
    spc["argv"].extend(["--convreplay-state-capture", "exact"])
    first = spc["argv"].index("--cuda-graph-bs-prefill") + 1
    last = first
    while last < len(spc["argv"]) and not spc["argv"][last].startswith("--"):
        last += 1
    spc["argv"][first:last] = list(map(str, BUCKETS))
    for template in (spc, full):
        template["argv"][1] = str(HERE / "launch_capacity65536_8k_replay.py")
        template["environment"]["LIFECYCLE_REQUESTS"] = "132"
    assert driver.guard.value(spc["argv"], "--convreplay-online-cache-budget") == "528"
    assert driver.guard.value(full["argv"], "--convreplay-online-cache-budget") == "16"
    assert driver.guard.value(full["argv"], "--convreplay-state-capture") == "leftsnap"
    assert full["environment"]["FULL_FACTOR_RECLAIM_MODE"] == "tree"
    return {"spc_state_only": spc, "full_factor": full}


def prepare(output):
    driver.templates = templates
    config = driver.prepare(output)
    config.update(source_basis="Current working tree: 8K/AR32; SPC528 exact vs Full16+65536 leftsnap",
        state_capture={"spc_state_only": "exact", "full_factor": "leftsnap"},
        custom_ar_pull_mib=32, prefill_graph_max_tokens=8192,
        previous_full_capacity32768=str(REFERENCE.parent),
        historical_config_reference=str(driver.HISTORY),
        historical_base=str(BASE / "capacity65536_4k_replay_20261014"))
    config["methods"]["full_factor"]["factor_eviction"] = "node_cost_tail8"
    config["methods"]["full_factor"]["state_capture"] = "leftsnap"
    config["methods"]["spc_state_only"]["state_capture"] = "exact"
    driver.save(output / "configuration.json", config)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="capacity65536_8k_leftsnap_20261014")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    output = BASE / args.tag
    if output.exists():
        assert driver.read(output / "status.json")["status"] == "prepared"
        config = driver.read(output / "configuration.json")
    else:
        config = prepare(output)
    if not args.prepare_only:
        driver.execute(output, config)
