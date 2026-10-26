"""One serial reference/candidate stage2 A/B; prepare, run, or verify a fixed tag."""

import argparse
import asyncio
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys

sys.dont_write_bytecode = True
import run_boundary_identity_e2e as boundary
from launch_records_incremental import MODE_ENV

HERE = Path(__file__).resolve().parent
shared = boundary.shared
driver, guard, require = boundary.driver, boundary.guard, boundary.require
ROOT, BASE, REFERENCE = boundary.ROOT, boundary.BASE, boundary.REFERENCE
TAG = "records_incremental_e2e_20261020"
ARMS = dict(reference="off", candidate="on")
HISTORICAL_GPUS = (4, 5, 6, 7)
GPU_SETS = (HISTORICAL_GPUS, (0, 1, 2, 3))
NEW_SOURCES = ("run_records_incremental_e2e.py", "launch_records_incremental.py",
               "test_records_incremental_bootstrap.py", "test_records_incremental_gpu_selection.py")
ENV = dict(boundary.ENV, PYTHONDONTWRITEBYTECODE="1")
save_new, port_idle = boundary.save_new, boundary.port_idle
CONTRACT_FILES = dict(configuration="configuration.json", parent_configuration="shared_configuration.json",
                      inherited_receipt="online_contract.json", arrivals="arrival_contract.json",
                      engine_patch="engine.patch")


def source_paths():
    return boundary.source_paths() | {HERE / name for name in NEW_SOURCES}


def normalized(config):
    """Project only this wrapper's controls to the unchanged boundary checker."""
    value = deepcopy(config)
    value.pop("records_incremental_arm")
    value.pop("records_incremental_mode")
    template = value["launch_templates"]["full_factor"]
    template["argv"][1] = str(boundary.HERE / "launch_boundary_identity_reuse.py")
    index = template["argv"].index("--records-incremental")
    del template["argv"][index:index + 2]
    template["environment"].pop(MODE_ENV)
    # The inherited checker fixes historical hardware. Validate actual devices
    # separately before projecting only these two fields for business checks.
    value["gpus"] = list(HISTORICAL_GPUS)
    template["environment"]["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, HISTORICAL_GPUS))
    return value


def check_config(config, parent):
    require(type(config["gpus"]) is list and all(type(gpu) is int for gpu in config["gpus"])
            and tuple(config["gpus"]) in GPU_SETS, "Unsupported GPU selection")
    arm = config["records_incremental_arm"]
    require(arm in ARMS, "Unknown records arm")
    mode = ARMS[arm]
    require(config["records_incremental_mode"] == mode, "Records mode changed")
    require(config["boundary_identity_arm"] == "current" and config["boundary_identity_mode"] == "on",
            "Both records arms require boundary identity reuse on")
    template = config["launch_templates"]["full_factor"]
    require(template["environment"]["CUDA_VISIBLE_DEVICES"] == ",".join(map(str, config["gpus"])),
            "Actual GPU mapping differs from selected devices")
    require(template["argv"][1] == str(HERE / "launch_records_incremental.py"), "Records launcher changed")
    shared.flag(template["argv"], "--records-incremental", mode)
    for key, expected in dict(ENV, **{MODE_ENV: mode}).items():
        require(template["environment"].get(key) == expected, f"Records environment changed: {key}")
    boundary.check_config(normalized(config), parent)


def prepare_trial(path, arm, gpus=HISTORICAL_GPUS):
    require(arm in ARMS, "Unknown records arm")
    require(tuple(gpus) in GPU_SETS, "Unsupported GPU selection")
    config = shared.prepare_trial(path, "shared272")
    parent = deepcopy(config)
    save_new(path / "shared_configuration.json", parent)
    for source in sorted(source_paths()):
        digest = guard.sha(source)
        shared.freeze_file(path, source, digest)
        config["source_hashes"][str(source)] = digest
    template = config["launch_templates"]["full_factor"]
    template["argv"][1] = str(HERE / "launch_records_incremental.py")
    template["argv"].extend(["--boundary-identity-reuse", "on", "--records-incremental", ARMS[arm]])
    template["environment"].update(ENV, **{MODE_ENV: ARMS[arm]})
    config["gpus"] = list(gpus)
    template["environment"]["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    config.update(records_incremental_arm=arm, records_incremental_mode=ARMS[arm],
                  boundary_identity_arm="current", boundary_identity_mode="on",
                  boundary_feature_contract=deepcopy(boundary.FEATURES), boundary_diagnostic=False)
    check_config(config, parent)
    driver.save(path / "configuration.json", config)
    save_new(path / "records_contract.json", {key: guard.sha(path / name)
                                              for key, name in CONTRACT_FILES.items()})
    verify_trial(path)
    return config


def verify_trial(path):
    config = driver.read(path / "configuration.json")
    parent = driver.read(path / "shared_configuration.json")
    check_config(config, parent)
    contract = driver.read(path / "records_contract.json")
    for key, name in CONTRACT_FILES.items():
        require(guard.sha(path / name) == contract[key], f"Contract changed: {name}")
    inherited = driver.read(path / "online_contract.json")
    require(inherited["configuration_sha256"] == contract["parent_configuration"] and
            inherited["sources"] == parent["source_hashes"] and
            inherited["experiment_arm"] == "shared272" and
            inherited["arrival_sha256"] == contract["arrivals"] and
            inherited["input_sha256"] == config["input_sha256"] and
            inherited["engine_patch_sha256"] == config["engine_tracked_diff_sha256"] == contract["engine_patch"],
            "Inherited receipt mismatch")
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    require(hashlib.sha256(patch).hexdigest() == contract["engine_patch"], "Live engine patch changed")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip()
    require(head == config["engine_head"], "Live engine HEAD changed")
    require(source_paths() <= {Path(name) for name in config["source_hashes"]}, "Missing stage2 sources")
    for name, digest in config["source_hashes"].items():
        source = Path(name)
        frozen = path / "sources" / source.relative_to(ROOT)
        require(guard.sha(source) == guard.sha(frozen) == digest and not source.samefile(frozen),
                f"Live/frozen source changed: {name}")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Input changed")
    arrivals = driver.read(path / "arrival_contract.json")
    require(arrivals["input"] == config["input"] and arrivals["seed"] == 25402 and arrivals["rate"] == 8 and
            arrivals["offsets"] == shared.lazy.pressure.serving.baseline.offsets_for(8, 132), "Arrivals changed")
    require(len(driver.read(Path(config["input"]))["jobs"]) == 132, "Request count changed")
    return config


def verify_outputs(path, config):
    reports, metrics = boundary.verify_outputs(path, config)
    lane = path / "rate8/full_factor_r1/state_plain"
    expected = config["records_incremental_mode"] == "on"
    for rank in range(4):
        for edge in ("start", "stop"):
            snapshot = driver.read(lane / f"memory_rank{rank}_{edge}.json")
            require(snapshot.get("records_incremental") is expected, "Runtime records flag mismatch")
    return reports, metrics


async def child(path):
    config = verify_trial(path)
    require(driver.read(path / "status.json") == dict(status="prepared", completed=[]), "Trial already executed")
    require(not (path / "rate8").exists(), "Existing trial evidence retained")
    save_new(path / "execution_claim.json", dict(arm=config["records_incremental_arm"], pid=os.getpid()))
    try:
        with serving_gpu_scope(config["gpus"]):
            await shared.lazy.child(path, "full_factor", 1)
        reports, metrics = verify_outputs(path, config)
        verify_trial(path)
        driver.save(path / "status.json", dict(status="complete", arm=config["records_incremental_arm"],
            receipts_verified=True, reports=reports, completed=[dict(repeat=1, metrics=metrics)]))
    except BaseException as error:
        driver.save(path / "status.json", dict(status="failed", error=repr(error)))
        raise


def trials(output):
    return [dict(arm=arm, repeat=1, path=str(output / f"{arm}_r1"), method="full_factor") for arm in ARMS]


def control_contract(config):
    value = normalized(config)
    value["gpus"] = config["gpus"]
    value.pop("name")
    return value


def prepare(output, gpus=HISTORICAL_GPUS):
    require(tuple(gpus) in GPU_SETS, "Unsupported GPU selection")
    require(not output.exists(), "Existing A/B retained; choose a new tag")
    output.mkdir(parents=True)
    runs = trials(output)
    configs = []
    for run in runs:
        path = Path(run["path"])
        configs.append(prepare_trial(path, run["arm"], gpus))
        shared.share_archived_sources(Path(runs[0]["path"]), path)
    require(control_contract(configs[0]) == control_contract(configs[1]), "A/B business controls differ")
    reference = driver.read(REFERENCE)
    for config in configs:
        for key in ("input_sha256", "workload_contract", "rate", "arrival_seed", "requests", "warmup_shapes"):
            require(config[key] == reference[key], f"Original workload changed: {key}")
    save_new(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", trials=runs, rounds=1, profiling=False, gpus=list(gpus),
        reference=str(REFERENCE), spc_this_run="missing",
        scope="Only records incremental off/on; native uint32 and boundary identity reuse on in both arms",
        stop="Two serial trials or first execution/resource/contract failure; no automatic tuning"))
    save_new(output / "matrix_contract.json", dict(
        configuration=guard.sha(output / "comparison_configuration.json"),
        trials={run["path"]: guard.sha(Path(run["path"]) / "records_contract.json") for run in runs}))
    save_new(output / "status.json", dict(status="prepared", completed=[]))
    verify_matrix(output)
    print(f"PREPARED {output}; two plain serial trials", flush=True)


def verify_matrix(output):
    config = driver.read(output / "comparison_configuration.json")
    receipt = driver.read(output / "matrix_contract.json")
    require(guard.sha(output / "comparison_configuration.json") == receipt["configuration"], "Matrix changed")
    require(config["trials"] == trials(output), "Matrix order/paths changed")
    configs = []
    for run in config["trials"]:
        path = Path(run["path"])
        require(guard.sha(path / "records_contract.json") == receipt["trials"][str(path)], "Trial receipt changed")
        current = verify_trial(path)
        require(current["records_incremental_arm"] == run["arm"], "Trial arm mismatch")
        require(current["gpus"] == config["gpus"], "Trial GPU selection differs from matrix")
        configs.append(current)
    require(control_contract(configs[0]) == control_contract(configs[1]), "A/B business controls differ")
    return config


def require_selected_idle(snapshot, gpus):
    require(tuple(gpus) in GPU_SETS, "Unsupported GPU selection")
    if tuple(gpus) == HISTORICAL_GPUS:
        return guard.require_idle(snapshot)
    rows = [list(map(int, line.split(","))) for line in snapshot["gpu"].splitlines()]
    selected = [row for row in rows if row[0] in gpus]
    if (len(selected) != len(gpus) or {row[0] for row in selected} != set(gpus)
            or any(memory > 512 or utilization for _, memory, utilization in selected)):
        raise RuntimeError(f"Selected GPUs {gpus} not idle: {selected}")


@contextmanager
def serving_gpu_scope(gpus):
    require(tuple(gpus) in GPU_SETS, "Unsupported GPU selection")
    if tuple(gpus) == HISTORICAL_GPUS:
        yield
        return
    serving = driver.trial.serving
    old_snapshot, old_check = serving.gpu_snapshot, serving.check_free

    def snapshot():
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True)
        rows = [dict(zip(("index", "memory_used_mib", "memory_total_mib", "utilization_pct"),
                         map(int, line.split(",")))) for line in raw.splitlines()]
        return [row for row in rows if row["index"] in gpus]

    def check_free():
        rows = snapshot()
        if (len(rows) != len(gpus) or {r["index"] for r in rows} != set(gpus)
                or any(r["memory_used_mib"] > 512 or r["utilization_pct"] > 0 for r in rows)):
            raise RuntimeError(f"Selected GPUs {gpus} not idle: {rows}")
        return rows

    serving.gpu_snapshot, serving.check_free = snapshot, check_free
    try:
        yield
    finally:
        serving.gpu_snapshot, serving.check_free = old_snapshot, old_check


def execute(output):
    config = verify_matrix(output)
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]), "A/B already executed")
    save_new(output / "execution_claim.json", dict(pid=os.getpid()))
    completed = []
    try:
        for run in config["trials"]:
            path = Path(run["path"])
            verify_trial(path)
            resource = guard.resource_snapshot()
            driver.save(path / "resources_before.json", resource)
            require_selected_idle(resource, config["gpus"])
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
            require_selected_idle(after, config["gpus"])
            port_idle()
            status = driver.read(path / "status.json")
            require(status["status"] == "complete" and status["receipts_verified"], "Missing execution receipts")
            reports, metrics = verify_outputs(path, verify_trial(path))
            require(status["reports"] == reports and status["completed"][0]["metrics"] == metrics,
                    "Execution summary differs from receipts")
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


def verify(output):
    config = verify_matrix(output)
    status = driver.read(output / "status.json")
    require(status["status"] in ("prepared", "complete"), "A/B incomplete or failed; raw evidence retained")
    if status["status"] == "complete":
        completed = []
        for run in config["trials"]:
            path = Path(run["path"])
            reports, metrics = verify_outputs(path, verify_trial(path))
            trial = driver.read(path / "status.json")
            require(trial["status"] == "complete" and trial["receipts_verified"] and trial["reports"] == reports and
                    trial["completed"] == [dict(repeat=1, metrics=metrics)], "Incomplete trial receipts")
            completed.append(dict(run, metrics=metrics))
        require(status["completed"] == completed, "A/B completion summary changed")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--gpus", choices=("0,1,2,3", "4,5,6,7"),
                        help="Devices for prepare; execution uses its frozen selection")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", "--prepare-only", dest="prepare", action="store_true")
    mode.add_argument("--run", "--execute", dest="run", action="store_true")
    mode.add_argument("--verify", "--check-config", dest="verify", action="store_true")
    mode.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    output = BASE / args.tag
    gpus = tuple(map(int, args.gpus.split(","))) if args.gpus else HISTORICAL_GPUS
    if not args.prepare and args.gpus:
        require(driver.read(output / "comparison_configuration.json")["gpus"] == list(gpus),
                "GPU override differs from frozen matrix")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        require(args.child in {Path(run["path"]).name for run in trials(output)}, "Unknown child trial")
        asyncio.run(child(output / args.child))
    elif args.prepare:
        prepare(output, gpus)
    elif args.verify:
        verify(output)
        print(f"VERIFIED {output}", flush=True)
    else:
        execute(output)


if __name__ == "__main__":
    main()
