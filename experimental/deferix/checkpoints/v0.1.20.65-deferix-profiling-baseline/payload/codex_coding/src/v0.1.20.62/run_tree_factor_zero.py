"""One diagnostic replay of the frozen tree r2 lane, not a performance trial."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import socket
import sys

sys.dont_write_bytecode = True
import analyze_tree_factor_serving as reference
from run_tree_factor_serving import save_new

HERE, ARM = reference.HERE, reference.ARM
HISTORY = reference.BASE.with_name("tree_factor32768_r2")
PORT = 32970
LAUNCH = HERE / "launch_tree_factor_zero.py"
DIAGNOSTICS = tuple(HERE / name for name in (
    "factor_zero_capture.py", "tree_factor_zero_capture.py",
    "launch_tree_factor_zero.py", "run_tree_factor_zero.py"))


def guard(config):
    reference.check(reference.engine_record() == {
        key: config[key] for key in reference.engine_record_keys()}, "Engine changed")
    for path, digest in config["source_hashes"].items():
        reference.check(reference.sha(Path(path)) == digest, "Frozen source changed: " + path)
    reference.check(reference.sha(Path(config["input"])) == config["input_sha256"], "Input changed")


def prepare(args):
    old, jobs, offsets = reference.baseline_contract()
    prior = reference.contract(HISTORY, old, jobs, offsets, verify_live=True, analysis_only=True)
    output = HISTORY.parent / args.tag
    sources = {path: reference.sha(Path(path)) for path in prior["source_hashes"]}
    sources.update({str(path): reference.sha(path) for path in DIAGNOSTICS})
    receipt = deepcopy(prior["launch_templates"][ARM])
    receipt["argv"][1] = str(LAUNCH)
    receipt["argv"][receipt["argv"].index("--port") + 1] = str(PORT)
    receipt["environment"]["FACTOR_ZERO_DIAGNOSTIC"] = "1"
    receipt["experiment_sources"] = sources
    config = dict(prior, name=args.tag, port=PORT, source_hashes=sources,
        launch_templates={ARM: receipt}, diagnostic_only=True, performance_comparable=False,
        reference_tree_run=str(HISTORY),
        reference_tree_configuration_sha256=reference.sha(HISTORY / "configuration.json"),
        original_tree_source_hashes=prior["source_hashes"],
        diagnostic_sources=[str(path) for path in DIAGNOSTICS],
        diagnostic_capture=f"rate8/{ARM}_r1/state_plain/factor_zero_rank0.json",
        limits=["Diagnostic instrumentation changes host timing and asynchronous scheduling.",
                "No TTFT improvement claims; compare anomaly classes, not old/new action IDs.",
                "Tree ownership, candidate order, cost calibration and request stream remain unchanged."])
    if args.run_prepared:
        reference.check(reference.read(output / "configuration.json") == config, "Prepared contract changed")
        reference.check((output / "arrival_contract.json").read_bytes() ==
                        (HISTORY / "arrival_contract.json").read_bytes(), "Arrivals changed")
    else:
        reference.check(not output.exists(), "Existing results preserved: " + str(output))
        output.mkdir(parents=True, exist_ok=False)
        save_new(output / "configuration.json", config)
        with (output / "arrival_contract.json").open("xb") as stream:
            stream.write((HISTORY / "arrival_contract.json").read_bytes())
    reference.check(not (output / "rate8" / f"{ARM}_r1").exists(), "Raw lane already exists")
    guard(config)
    return output, config, jobs, offsets


async def execute(output, config, jobs, offsets):
    import run_factor_reclaim_minimal as driver

    serving, runner = driver.serving, driver.serving.runner
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(config["prefill_cost"]), Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    old_template, old_active = serving.template, serving.ACTIVE_METHOD
    old_arm = serving.TEMPLATES.get(ARM)
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    folder = output / "rate8" / f"{ARM}_r1"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    before = await driver.idle()
    folder.mkdir(parents=True, exist_ok=False)
    save_new(folder / "gpu_before.json", before)
    serving.TEMPLATES[ARM] = LAUNCH
    serving.template = lambda arm: deepcopy(config["launch_templates"][arm])
    serving.ACTIVE_METHOD = ARM

    async def send(session, job, rid, *pos, **kwargs):
        if rid in ("warmup_lifecycle", "control_start", "control_stop"):
            job = serving.baseline.control_job(jobs)
        result = await old_send(session, job, rid, *pos, **kwargs)
        if rid == "warmup_lifecycle":
            await serving.warm.prime(session, folder / "execution_warmup.json")
        if rid.startswith("life_state_"):
            result["source_original_index"] = job["source_original_index"]
        return result

    def launch(*pos, **kwargs):
        guard(config)
        return serving.launch(*pos, **kwargs)

    runner.launch, runner.h.runner.send, runner.OUT = launch, send, folder
    print("BEGIN", ARM, "diagnostic_only", flush=True)
    try:
        await runner.run("state", False, argparse.Namespace(
            requests=132, rate=8, only="plain", port_base=PORT), jobs, offsets)
        lane = folder / "state_plain"
        actual = reference.read(lane / "server/launch.json")
        reference.check(reference.normalized(actual) == reference.normalized(config["launch_templates"][ARM]),
                        "Actual launch differs")
        for rank in range(4):
            for edge in ("start", "stop"):
                reference.storage_audit(reference.read(lane / f"memory_rank{rank}_{edge}.json"))
        driver.validate(folder, jobs, offsets, ARM)
        stop = reference.read(lane / "memory_rank0_stop.json")["full_factor"]
        capture = reference.read(Path(stop["zero_diagnostic"]["path"]))
        reference.check(capture["policy_unchanged"] and capture["no_extra_tree_matches"], "Policy probe mutated routing")
        reference.check(capture["dropped_actions"] == capture["dropped_scores"] == 0, "Diagnostic evidence dropped")
        guard(config)
        save_new(folder / "diagnostic_validation.json", dict(status="passed", completed=132,
            diagnostic_only=True, performance_comparable=False, capture=stop["zero_diagnostic"]["path"],
            actions=len(capture["actions"]), policy_hashes_unchanged=True, zero_pool_readers=True))
        print("DONE", ARM, "diagnostic_only", flush=True)
    finally:
        serving.template, serving.ACTIVE_METHOD = old_template, old_active
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
        if old_arm is None:
            serving.TEMPLATES.pop(ARM, None)
        else:
            serving.TEMPLATES[ARM] = old_arm
        save_new(folder / "gpu_after.json", serving.gpu_snapshot())


async def main(args):
    with (HISTORY.parent / ".tree_factor_zero.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output, config, jobs, offsets = prepare(args)
        if args.prepare_only:
            print(json.dumps(dict(status="prepared", output=str(output), gpu_launched=False,
                                  diagnostic_only=True, performance_comparable=False)))
        else:
            await execute(output, config, jobs, offsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="tree_factor_zero_r1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run-prepared", action="store_true")
    args = parser.parse_args()
    if args.tag in (".", "..") or Path(args.tag).name != args.tag:
        parser.error("tag must be a single directory name")
    asyncio.run(main(args))
