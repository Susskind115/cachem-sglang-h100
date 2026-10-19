"""Freeze then run serial whole-leaf public-path ablations on the fixed contract."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
HISTORY = RESULTS / "reclaim_strategy_confirmation_r1"
CHECKPOINT = RESULTS / "whole_tail_base_checkpoint"
ENGINE = ROOT / "main_lib/sglang"
MODES = ("baseline", "diagnostics_off", "common_off")
LAUNCHER = HERE / "launch_whole_common_path.py"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ENGINE).decode()


def lanes(phase):
    sequence = MODES if phase == "profile" else MODES + MODES[::-1]
    return [dict(arm=f"full_factor_common_{i}_{mode}", mode=mode,
                 round=1 if i < 3 else 2, port=31300 + i * 10)
            for i, mode in enumerate(sequence)]


def template(old, sources, lane, phase):
    receipt = deepcopy(old["launch_templates"]["full_factor_whole_round1"])
    argv = receipt["argv"]
    argv[1] = str(LAUNCHER)
    argv[argv.index("--port") + 1] = str(lane["port"])
    index = argv.index("--reclaim-policy")
    argv[index:index + 2] = ["--whole-common-mode", lane["mode"]]
    if phase == "profile":
        argv.append("--whole-common-profile")
    receipt["experiment_sources"] = sources
    return receipt


def verify_engine():
    checkpoint, committed = read(CHECKPOINT / "checkpoint.json"), read(CHECKPOINT / "commit.json")
    assert git("rev-parse", "HEAD").strip() == committed["head"]
    assert not git("status", "--porcelain"), "Engine working tree is not clean"
    for name, entry in checkpoint["engine_files"].items():
        assert sha(ENGINE / name) == entry["sha256"], name
    return committed["head"]


def verify(base, live=True):
    config = read(base / "configuration.json")
    old = read(HISTORY / "configuration.json")
    assert sha(HISTORY / "configuration.json") == config["history_configuration_sha256"]
    assert config["lanes"] == lanes(config["phase"])
    for name in ("model", "tp", "gpus", "requests", "rate", "arrival_seed", "input", "input_sha256",
                 "prefill_cost", "restore_cost", "methods"):
        if name != "methods":
            assert config[name] == old[name], name
    assert sha(Path(config["input"])) == config["input_sha256"]
    assert (base / "arrival_contract.json").read_bytes() == (HISTORY / "arrival_contract.json").read_bytes()
    for path, entry in read(base / "source_manifest.json").items():
        assert sha(base / entry["snapshot"]) == config["source_hashes"][path] == entry["sha256"]
        if live:
            assert sha(Path(path)) == entry["sha256"], path
    for lane in config["lanes"]:
        assert config["launch_templates"][lane["arm"]] == template(old, config["source_hashes"], lane, config["phase"])
        assert config["methods"][lane["arm"]] == old["methods"]["full_factor_whole_round1"]
    if live:
        assert verify_engine() == config["engine_head"]
    jobs = read(Path(config["input"]))["jobs"]
    offsets = read(base / "arrival_contract.json")["offsets"]
    assert len(jobs) == len(offsets) == 132
    return config, jobs, offsets


def prepare(base, phase):
    if base.exists():
        raise FileExistsError(base)
    old = read(HISTORY / "configuration.json")
    paths = set(old["source_hashes"])
    paths.update(str(p) for p in HERE.glob("*whole_common*.py"))
    paths.add(str(HERE / "save_reclaim_checkpoint.py"))
    payloads = {p: Path(p).read_bytes() for p in sorted(paths)}
    hashes = {p: hashlib.sha256(data).hexdigest() for p, data in payloads.items()}
    assert all(hashes[p] == digest for p, digest in old["source_hashes"].items()), "Historical runtime changed"
    config = deepcopy(old)
    order = lanes(phase)
    config.update(name=base.name, phase=phase, lanes=order, engine_head=verify_engine(),
        engine_tracked_diff="", engine_tracked_diff_sha256=hashlib.sha256(b"").hexdigest(),
        engine_checkpoint=str(CHECKPOINT), history_configuration_sha256=sha(HISTORY / "configuration.json"),
        source_hashes=hashes, rounds=1 if phase == "profile" else 2,
        methods={l["arm"]: deepcopy(old["methods"]["full_factor_whole_round1"]) for l in order},
        launch_templates={l["arm"]: template(old, hashes, l, phase) for l in order},
        serial_order=[l["arm"] for l in order], ports={l["arm"]: l["port"] for l in order},
        selected_arms=[l["arm"] for l in order],
        experiment_contract=dict(primary="mean true SSE TTFT on unprofiled reversed-order repetitions",
            ablations=dict(baseline="current whole with tail trace",
                diagnostics_off="remove tail-launcher trace only; keep cold/posterior trace and report schema",
                common_off="diagnostics_off plus omit ownership increment and ordinary split discard"),
            unchanged="workload, arrivals, model, budgets, warmup, planner, valuation, kernels",
            precision_certified=False))
    base.mkdir(parents=True)
    (base / "source_snapshots").mkdir()
    manifest = {}
    for p, data in payloads.items():
        relative = "source_snapshots/" + hashes[p]
        target = base / relative
        if not target.exists():
            target.write_bytes(data)
        manifest[p] = dict(snapshot=relative, sha256=hashes[p])
    save(base / "configuration.json", config)
    save(base / "source_manifest.json", manifest)
    (base / "arrival_contract.json").write_bytes((HISTORY / "arrival_contract.json").read_bytes())
    verify(base)
    print("PREPARED", base, flush=True)


async def run(base):
    import run_factor_reclaim_minimal as driver
    import analyze_whole_common_serving as analysis
    config, jobs, offsets = verify(base)
    serving, runner = driver.serving, driver.serving.runner
    save(base / "run_started.json", dict(serial_order=config["serial_order"],
        configuration_sha256=sha(base / "configuration.json")))
    old_template, old_active = serving.template, serving.ACTIVE_METHOD
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(config["prefill_cost"]), Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    serving.template = lambda arm: deepcopy(config["launch_templates"][arm])
    try:
        for lane in config["lanes"]:
            verify(base)
            arm = lane["arm"]
            serving.TEMPLATES[arm] = LAUNCHER
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", lane["port"]))
            idle = await driver.idle()
            folder = base / "rate8" / (arm + "_r1")
            folder.mkdir(parents=True, exist_ok=False)
            save(folder / "gpu_before.json", idle)
            serving.ACTIVE_METHOD = arm

            async def send(session, job, rid, *pos, **kwargs):
                if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                    job = serving.baseline.control_job(jobs)
                result = await old_send(session, job, rid, *pos, **kwargs)
                if rid == "warmup_lifecycle":
                    await serving.warm.prime(session, folder / "execution_warmup.json")
                if rid.startswith("life_state_"):
                    result["source_original_index"] = job["source_original_index"]
                return result

            runner.launch, runner.h.runner.send, runner.OUT = serving.launch, send, folder
            print("BEGIN", config["phase"], lane, flush=True)
            try:
                await asyncio.wait_for(runner.run("state", False, argparse.Namespace(
                    requests=132, rate=8, only="plain", port_base=lane["port"]), jobs, offsets),
                    config["lane_timeout_seconds"])
                driver.validate(folder, jobs, offsets, arm)
                result, _ = analysis.analyze_lane(base, config, lane, jobs, offsets)
                save(folder / "common_validation.json", result)
                print("DONE", arm, result["metrics"]["ttft_ms"], flush=True)
            except BaseException as error:
                save(folder / "common_failure.json", dict(error=repr(error)))
                raise
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                save(folder / "gpu_after.json", serving.gpu_snapshot())
        analysis.write_analysis(base)
    finally:
        serving.template, serving.ACTIVE_METHOD = old_template, old_active
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("profile", "plain"), required=True)
    parser.add_argument("--tag", required=True)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--prepare-only", action="store_true")
    operation.add_argument("--run-prepared", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        raise ValueError("Invalid tag")
    base = RESULTS / args.tag
    if args.prepare_only:
        prepare(base, args.phase)
    else:
        assert read(base / "configuration.json")["phase"] == args.phase
        asyncio.run(run(base))


if __name__ == "__main__":
    main()
