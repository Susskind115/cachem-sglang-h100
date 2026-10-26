"""Nine serial plain SPC/previous/current trials on the fixed ToolMind132 workload."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v0.1.20.62"))
import run_shared_state_budget as shared

ROOT = shared.ROOT
BASE = ROOT / "codex_coding/results/v0.1.20.65"
TAG = "boundary_identity_e2e_20261020"
REFERENCE = BASE / "management_detail_e2e_20261020_r2/configuration.json"
ORDER = (("spc", "previous", "current"), ("current", "spc", "previous"),
         ("previous", "current", "spc"))
NEW_SOURCES = ("run_boundary_identity_e2e.py", "launch_boundary_identity_reuse.py",
               "launch_management_detail.py")
ENV = dict(SGLANG_CONVREPLAY_IDENTITY_MODE="sglang_uint32", MAX_JOBS="1")
FEATURES = dict(identity_mode="sglang_uint32", use_radix_fact_view=False,
                use_fact_event_ledger=False, use_topology_delta=False, use_record_input_proof=False)
driver, guard, require = shared.driver, shared.guard, shared.require


def save_new(path, value):
    import json

    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def normalized(config):
    value = deepcopy(config)
    method = shared.method_for(value["experiment_arm"])
    template = value["launch_templates"][method]
    if value["experiment_arm"] != "spc":
        template["argv"][1] = str(shared.HERE / "launch_lazy_candidate_pressure.py")
        argv = template["argv"]
        index = argv.index("--boundary-identity-reuse")
        del argv[index:index + 2]
    for key in ENV:
        template["environment"].pop(key, None)
    return value


def source_paths():
    return {HERE / name for name in NEW_SOURCES} | {
        ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/cpp_utils/hash_binding.cpp"}


def check_config(config, parent):
    arm = config["boundary_identity_arm"]
    require(arm in ("spc", "previous", "current"), "Unknown comparison arm")
    require(config["boundary_identity_mode"] == ("on" if arm == "current" else "off"), "Reuse mode changed")
    require(config["experiment_arm"] == ("spc" if arm == "spc" else "shared272"), "Capacity arm changed")
    require(config["boundary_feature_contract"] == FEATURES, "Feature contract changed")
    require(config.get("boundary_diagnostic") is False, "Plain comparison cannot enable diagnostics")
    method = shared.method_for(config["experiment_arm"])
    template = config["launch_templates"][method]
    for key, expected in ENV.items():
        require(template["environment"].get(key) == expected, f"Identity/toolchain changed: {key}")
    expected_launcher = shared.HERE / "launch_lazy_candidate_pressure.py" if arm == "spc" else HERE / "launch_boundary_identity_reuse.py"
    require(template["argv"][1] == str(expected_launcher), "Launcher changed")
    if arm == "spc":
        require("--boundary-identity-reuse" not in template["argv"], "SPC candidate switch present")
    else:
        shared.flag(template["argv"], "--boundary-identity-reuse", config["boundary_identity_mode"])
    business = normalized(config)
    shared.check_config(business)
    shared.check_config(parent)
    for key, expected in parent.items():
        if key != "source_hashes":
            require(business.get(key) == expected, f"Prepared business control changed: {key}")
    require(all(config["source_hashes"].get(key) == value for key, value in parent["source_hashes"].items()),
            "Inherited source hashes changed")


def prepare_trial(path, arm):
    config = shared.prepare_trial(path, "spc" if arm == "spc" else "shared272")
    save_new(path / "shared_configuration.json", config)
    parent = deepcopy(config)
    for source in sorted(source_paths()):
        digest = guard.sha(source)
        shared.freeze_file(path, source, digest)
        config["source_hashes"][str(source)] = digest
    method = shared.method_for(config["experiment_arm"])
    template = config["launch_templates"][method]
    mode = "on" if arm == "current" else "off"
    if arm != "spc":
        template["argv"][1] = str(HERE / "launch_boundary_identity_reuse.py")
        template["argv"].extend(["--boundary-identity-reuse", mode])
    template["environment"].update(ENV)
    config.update(boundary_identity_arm=arm, boundary_identity_mode=mode,
                  boundary_feature_contract=FEATURES, boundary_diagnostic=False)
    check_config(config, parent)
    driver.save(path / "configuration.json", config)
    save_new(path / "boundary_contract.json", dict(
        configuration=guard.sha(path / "configuration.json"),
        parent_configuration=guard.sha(path / "shared_configuration.json"),
        inherited_receipt=guard.sha(path / "online_contract.json"),
        arrivals=guard.sha(path / "arrival_contract.json"),
        engine_patch=guard.sha(path / "engine.patch")))
    verify_trial(path)
    return config


def verify_trial(path):
    config = driver.read(path / "configuration.json")
    parent = driver.read(path / "shared_configuration.json")
    check_config(config, parent)
    contract = driver.read(path / "boundary_contract.json")
    for key, name in dict(configuration="configuration.json", parent_configuration="shared_configuration.json",
                          inherited_receipt="online_contract.json", arrivals="arrival_contract.json",
                          engine_patch="engine.patch").items():
        require(guard.sha(path / name) == contract[key], f"Contract changed: {name}")
    inherited = driver.read(path / "online_contract.json")
    require(inherited["configuration_sha256"] == contract["parent_configuration"] and
            inherited["sources"] == parent["source_hashes"], "Inherited receipt mismatch")
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    require(hashlib.sha256(patch).hexdigest() == contract["engine_patch"], "Live engine patch changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip()
    require(head == config["engine_head"], "Live engine HEAD changed")
    require(source_paths() <= {Path(name) for name in config["source_hashes"]}, "Missing new runtime sources")
    for name, digest in config["source_hashes"].items():
        source = Path(name)
        frozen = path / "sources" / source.relative_to(ROOT)
        require(guard.sha(source) == guard.sha(frozen) == digest and not source.samefile(frozen),
                f"Live/frozen source changed: {name}")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Input changed")
    arrivals = driver.read(path / "arrival_contract.json")
    require(arrivals["seed"] == 25402 and arrivals["rate"] == 8 and
            arrivals["offsets"] == shared.lazy.pressure.serving.baseline.offsets_for(8, 132), "Arrivals changed")
    return config


def verify_outputs(path, config):
    shared.verify_trial_outputs(path, config)
    reports = shared.verify_receipts(path, config)
    method = shared.method_for(config["experiment_arm"])
    folder = path / "rate8" / f"{method}_r1"
    validation = driver.read(folder / "validation.json")
    require(validation["status"] == "passed" and validation["requests"] == 132, "Workload validation failed")
    lane = folder / "state_plain"
    require(driver.read(lane / "status.json") == dict(status="completed", requests=132), "Incomplete serving replay")
    require(not list(lane.glob("management_detail*.jsonl")) and not list(lane.glob("identity_detail*.jsonl")),
            "Detail profiling probe present in plain lane")
    if config["boundary_identity_arm"] != "spc":
        expected = dict.fromkeys(("plan", "restore", "tree"), config["boundary_identity_mode"] == "on")
        for rank in range(4):
            for edge in ("start", "stop"):
                snapshot = driver.read(lane / f"memory_rank{rank}_{edge}.json")
                require(snapshot["boundary_identity_reuse"] == expected, "Runtime reuse flags mismatch")
                require(snapshot["boundary_identity_contract"] == FEATURES, "Runtime feature contract mismatch")
                occupancy = snapshot.get("boundary_identity_cache")
                fields = ("plan_groups", "plan_endpoints", "restore_prefixes", "restore_endpoints")
                require(isinstance(occupancy, dict) and all(
                    type(occupancy.get(key)) is int and occupancy[key] >= 0 for key in fields),
                    "Missing/invalid identity cache occupancy")
                if not expected["plan"]:
                    require(all(occupancy[key] == 0 for key in fields), "Disabled candidate retained identity cache")
    return reports, validation["metrics"]


async def child(path):
    config = verify_trial(path)
    require(driver.read(path / "status.json") == dict(status="prepared", completed=[]), "Trial already executed")
    require(not (path / "rate8").exists(), "Existing trial evidence retained")
    save_new(path / "execution_claim.json", dict(arm=config["boundary_identity_arm"], pid=os.getpid()))
    try:
        method = shared.method_for(config["experiment_arm"])
        await shared.lazy.child(path, method, 1)
        reports, metrics = verify_outputs(path, config)
        verify_trial(path)
        driver.save(path / "status.json", dict(status="complete", arm=config["boundary_identity_arm"],
            receipts_verified=True, reports=reports, completed=[dict(repeat=1, metrics=metrics)]))
    except BaseException as error:
        driver.save(path / "status.json", dict(status="failed", error=repr(error)))
        raise


def trials(output):
    return [dict(arm=arm, repeat=number, path=str(output / f"{arm}_r{number}"),
                 method="spc_state_only" if arm == "spc" else "full_factor")
            for number, order in enumerate(ORDER, 1) for arm in order]


def prepare(output):
    require(not output.exists(), "Existing matrix retained; choose a new tag")
    output.mkdir(parents=True)
    runs = trials(output)
    configs = []
    for run in runs:
        path = Path(run["path"])
        configs.append(prepare_trial(path, run["arm"]))
        shared.share_archived_sources(Path(runs[0]["path"]), path)
    common = [(c["source_hashes"], c["input_sha256"], c["warmup_shapes"]) for c in configs]
    require(all(row == common[0] for row in common), "Sources/input/warmup differ across arms")
    reference = driver.read(REFERENCE)
    for config in configs:
        for key in ("input_sha256", "workload_contract", "rate", "arrival_seed", "requests", "warmup_shapes"):
            require(config[key] == reference[key], f"Original workload changed: {key}")
    save_new(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", trials=runs, rounds=3, requests=132, rate=8,
        model="Qwen3.5-35B-A3B", gpus=[4, 5, 6, 7], tp=4, arrival_seed=25402, server_seed=42,
        state_equivalents=272, factor_handle_tokens=34816, state_planner_budget=272, local4=True,
        graph_max_tokens=8192, ar_mib=32, profiling=False, reference=str(REFERENCE),
        scope="Only boundary identity reuse; no planner, scoring, lifecycle or hash algorithm change",
        stop="Nine serial trials, or first execution/resource/contract failure; no automatic tuning"))
    save_new(output / "matrix_contract.json", dict(
        configuration=guard.sha(output / "comparison_configuration.json"),
        trials={run["path"]: guard.sha(Path(run["path"]) / "boundary_contract.json") for run in runs}))
    save_new(output / "status.json", dict(status="prepared", completed=[]))
    verify_matrix(output)
    print(f"PREPARED {output}; nine plain serial trials", flush=True)


def verify_matrix(output):
    config = driver.read(output / "comparison_configuration.json")
    receipt = driver.read(output / "matrix_contract.json")
    require(guard.sha(output / "comparison_configuration.json") == receipt["configuration"], "Matrix changed")
    require(config["trials"] == trials(output), "Matrix order/paths changed")
    for run in config["trials"]:
        path = Path(run["path"])
        require(guard.sha(path / "boundary_contract.json") == receipt["trials"][str(path)], "Trial receipt changed")
        current = verify_trial(path)
        require(current["boundary_identity_arm"] == run["arm"], "Trial arm mismatch")
    return config


def port_idle(port=32540):
    with socket.socket() as sock:
        # Match the server's reuse policy: closed connections may remain in
        # TIME_WAIT even after all owned listeners and workers have exited.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def execute(output):
    config = verify_matrix(output)
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]), "Matrix already executed")
    save_new(output / "execution_claim.json", dict(pid=os.getpid()))
    completed = []
    try:
        for run in config["trials"]:
            path = Path(run["path"])
            verify_trial(path)
            resource = guard.resource_snapshot()
            driver.save(path / "resources_before.json", resource)
            guard.require_idle(resource)
            port_idle()
            command = [sys.executable, "-B", str(HERE / NEW_SOURCES[0]),
                       "--tag", output.name, "--child", path.name]
            save_new(path / "command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {path.name}", flush=True)
            with (path / "driver.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            after = guard.resource_snapshot()
            driver.save(path / "resources_after.json", after)
            require(code == 0, f"{path.name} failed ({code}); raw evidence retained")
            guard.require_idle(after)
            port_idle()
            status = driver.read(path / "status.json")
            require(status["status"] == "complete" and status["receipts_verified"], "Missing execution receipts")
            metrics = status["completed"][0]["metrics"]
            completed.append(dict(run, metrics=metrics))
            driver.save(output / "status.json", dict(status="running", completed=completed))
            print(f"DONE {path.name}: mean TTFT={metrics['ttft_ms']['mean']:.3f} ms", flush=True)
        verify_matrix(output)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", error=repr(error), completed=completed))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag", default=TAG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--check-config", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    output = BASE / args.tag
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        require(Path(args.child).name == args.child and args.child in {Path(r["path"]).name for r in trials(output)},
                "Unknown child trial")
        asyncio.run(child(output / args.child))
    elif args.prepare_only:
        prepare(output)
    elif args.check_config:
        verify_matrix(output)
        print(f"CHECKED {output}", flush=True)
    else:
        execute(output)


if __name__ == "__main__":
    main()
