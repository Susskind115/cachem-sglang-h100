"""Freeze then run one serial SPC/shared272 Nsight diagnostic pair.

No policy changes. Historical plain measurements remain performance references.
"""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import run_shared_state_budget as common


ROOT, HERE, BASE = common.ROOT, common.HERE, common.BASE
driver, guard = common.driver, common.guard
ARMS = ("spc", "shared272")
TAG = "shared_diagnostic_20261018"
MODULES = ("run_shared_diagnostic.py", "launch_shared_diagnostic.py",
           "shared_diagnostic_observer.py", "shared_factor_diagnostic.py")
ENV_KEYS = ("DEFERIX_SHARED_DIAGNOSTIC_DIR", "DEFERIX_FOCUSED_TAIL_DIR",
            "DEFERIX_FOCUSED_TAIL_CUDA", "DEFERIX_TP_NSYS")
require = common.require


def normalized_config(config):
    value = deepcopy(config)
    value.pop("diagnostic", None)
    method = common.method_for(config["experiment_arm"])
    template = value["launch_templates"][method]
    require(template["argv"][1] == str(HERE / "launch_shared_diagnostic.py"), "Wrong diagnostic launcher")
    template["argv"][1] = str(HERE / "launch_lazy_candidate_pressure.py")
    for key in ENV_KEYS:
        template["environment"].pop(key, None)
    return value


def prepare_trial(path, arm):
    config = common.prepare_trial(path, arm)
    baseline = deepcopy(config)
    method = common.method_for(arm)
    lane = path / f"rate8/{method}_r1/state_plain"
    # The diagnostic launcher is part of the frozen runtime source set.
    # Register it before writing the diagnostic receipt and archive it below.
    for name in MODULES:
        source = HERE / name
        config["source_hashes"][str(source)] = guard.sha(source)
        archive = path / "sources" / source.relative_to(ROOT)
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, archive)
    template = config["launch_templates"][method]
    require(not any(key in template["environment"] for key in ENV_KEYS), "Unexpected inherited diagnostic")
    template["argv"][1] = str(HERE / "launch_shared_diagnostic.py")
    template["environment"].update(DEFERIX_SHARED_DIAGNOSTIC_DIR=str(lane),
        DEFERIX_FOCUSED_TAIL_DIR=str(lane), DEFERIX_FOCUSED_TAIL_CUDA="0", DEFERIX_TP_NSYS="1")
    config["diagnostic"] = dict(observer="shared_diagnostic_observer", factor_internal=arm != "spc",
        gpu_events=False, nsys=True, graph_trace="graph", performance_measurement=False)
    for name in MODULES:
        source = HERE / name
        require(str(source) in config["source_hashes"], f"Missing source: {name}")
    driver.save(path / "baseline_configuration.json", baseline)
    driver.save(path / "baseline_online_contract.json", driver.read(path / "online_contract.json"))
    driver.save(path / "configuration.json", config)
    contract = dict(
        baseline_sha256=guard.sha(path / "baseline_configuration.json"),
        configuration_sha256=guard.sha(path / "configuration.json"),
        arrival_sha256=guard.sha(path / "arrival_contract.json"),
        engine_patch_sha256=guard.sha(path / "engine.patch"),
        sources=config["source_hashes"],
        core_source_hashes=baseline["source_hashes"],
        baseline_source_hashes=baseline["source_hashes"],
        related_source_hashes={str(HERE / name): config["source_hashes"][str(HERE / name)]
                               for name in MODULES})
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    contract["sha256"] = hashlib.sha256(encoded).hexdigest()
    driver.save(path / "diagnostic_contract.json", contract)
    verify(path)
    return config


def verify(path):
    config = driver.read(path / "configuration.json")
    baseline = driver.read(path / "baseline_configuration.json")
    receipt = driver.read(path / "diagnostic_contract.json")
    require(config["experiment_arm"] in ARMS, "Unexpected arm")
    common.check_config(baseline)
    require(normalized_config(config) == baseline, "Non-observer launch change")
    for filename, key in (("configuration.json", "configuration_sha256"),
                          ("baseline_configuration.json", "baseline_sha256"),
                          ("arrival_contract.json", "arrival_sha256"),
                          ("engine.patch", "engine_patch_sha256")):
        require(guard.sha(path / filename) == receipt[key], f"Receipt mismatch: {filename}")
    require(receipt["sources"] == config["source_hashes"], "Source receipt mismatch")
    for name, digest in receipt["sources"].items():
        source = Path(name)
        archived = path / "sources" / source.relative_to(ROOT)
        require(guard.sha(source) == guard.sha(archived) == digest and not source.samefile(archived),
                f"Source changed: {name}")
    require(guard.sha(Path(config["input"])) == config["input_sha256"], "Input changed")
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    require(hashlib.sha256(patch).hexdigest() == receipt["engine_patch_sha256"], "Engine changed")
    return config


async def child(path):
    config = verify(path)
    require(driver.read(path / "status.json") == dict(status="prepared", completed=[])
            and not (path / "rate8").exists(), "Existing trial retained")
    arm = config["experiment_arm"]
    method = common.method_for(arm)
    try:
        await common.lazy.child(path, method, 1)
        common.verify_receipts(path, config)
        common.verify_trial_outputs(path, config)
        verify(path)
        validation = driver.read(path / f"rate8/{method}_r1/validation.json")
        driver.save(path / "status.json", dict(status="complete", arm=arm,
            diagnostic=True, metrics=validation["metrics"]))
    except BaseException as error:
        driver.save(path / "status.json", dict(status="failed", error=repr(error)))
        raise


def runs_for(output):
    return [dict(arm=arm, path=str(output.parent / f"{output.name}_{arm}")) for arm in ARMS]


def prepare(output):
    runs = runs_for(output)
    require(not output.exists() and not any(Path(r["path"]).exists() for r in runs), "Existing results retained")
    require(all((HERE / name).is_file() for name in MODULES), "Observer implementation incomplete")
    output.mkdir(parents=True)
    configs = []
    for run in runs:
        path = Path(run["path"])
        configs.append(prepare_trial(path, run["arm"]))
        common.share_archived_sources(Path(runs[0]["path"]), path)
    require(configs[0]["source_hashes"] == configs[1]["source_hashes"], "Sources differ")
    require(configs[0]["input_sha256"] == configs[1]["input_sha256"], "Inputs differ")
    require(guard.sha(Path(runs[0]["path"]) / "arrival_contract.json") ==
            guard.sha(Path(runs[1]["path"]) / "arrival_contract.json"), "Arrivals differ")
    matrix = dict(experiment="shared_diagnostic", runs=runs, diagnostic=True,
                  historical_plain=str(BASE / "shared_state_budget_20261017"),
                  stop="Two serial diagnostic trials or first failure; no policy tuning")
    driver.save(output / "matrix.json", matrix)
    driver.save(output / "status.json", dict(status="prepared", completed=[]))
    return matrix


def execute(output, matrix):
    require(matrix["runs"] == runs_for(output), "Matrix changed")
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]), "Already executed")
    completed = []
    try:
        for run in matrix["runs"]:
            path, arm = Path(run["path"]), run["arm"]
            verify(path)
            guard.require_idle(guard.resource_snapshot())
            require(shutil.disk_usage(output).free > 3 * 1024**3, "Less than3GiB disk space")
            trace = output / f"{arm}_trace"
            command = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
                "--cuda-graph-trace=graph", "--wait=all", "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop", "--kill=none", "--export=sqlite", "-o", str(trace),
                sys.executable, "-B", str(HERE / "run_shared_diagnostic.py"), "--tag", path.name, "--child"]
            driver.save(output / f"{arm}_command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN diagnostic {arm}", flush=True)
            with (output / f"{arm}.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            require(code == 0, f"Diagnostic {arm} failed: {code}")
            result = driver.read(path / "status.json")
            require(result["status"] == "complete", f"Trial failed: {arm}")
            require(trace.with_suffix(".nsys-rep").is_file() and trace.with_suffix(".sqlite").is_file(),
                    f"Missing Nsight artifacts: {arm}")
            verify(path)
            completed.append(dict(run, metrics=result["metrics"]))
            print(f"DONE diagnostic {arm}: {result['metrics']['ttft_ms']['mean']:.3f}ms", flush=True)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", completed=completed, error=repr(error)))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag", default=TAG)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--child", action="store_true")
    args = parser.parse_args()
    require(Path(args.tag).name == args.tag and args.tag not in ("", ".", ".."), "Invalid tag")
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal{signum}")
    signal.signal(signal.SIGTERM, interrupt)
    output = BASE / args.tag
    if args.child:
        asyncio.run(child(output))
        return
    matrix = driver.read(output / "matrix.json") if output.exists() else prepare(output)
    if args.prepare_only:
        for run in matrix["runs"]:
            verify(Path(run["path"]))
        print(f"Prepared {output}; no GPU work")
    else:
        execute(output, matrix)


if __name__ == "__main__":
    main()
