"""Six serial cold-cache trials of historical 4K/AR16/65536 settings on current code."""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import signal
import subprocess
import sys

import run_toolmind_four_family as trial
import run_stage1_fair_baseline as guard

ROOT, HERE, BASE = trial.ROOT, trial.HERE, trial.RESULT_ROOT
HISTORY = BASE / "toolmind_four_family_paged65536_r1"
ORDER = (("spc_state_only", 1), ("full_factor", 1), ("full_factor", 2),
         ("spc_state_only", 2), ("spc_state_only", 3), ("full_factor", 3))
read, save, sha = guard.read, guard.save, guard.sha


def templates():
    historical = read(HISTORY / "configuration.json")
    result = deepcopy(historical["launch_templates"])
    for method, template in result.items():
        argv, env = template["argv"], template["environment"]
        argv[1] = str(HERE / "launch_capacity65536_replay.py")
        argv.extend(["--convreplay-state-capture", "exact"])
        env.update(FULL_FACTOR_RECLAIM_MODE="whole", LIFECYCLE_REQUESTS="132")
        assert env["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"
        assert env["FULL_FACTOR_CAPACITY"] == "65536"
        assert env["FULL_FACTOR_EVICTION"] == "lru"
        for flag, value in (("--chunked-prefill-size", "8192"),
                            ("--max-prefill-tokens", "8192"), ("--random-seed", "42"),
                            ("--max-total-tokens", "524288"), ("--tp-size", "4"),
                            ("--convreplay-online-cache-budget", "16" if method == "full_factor" else "528")):
            assert guard.value(argv, flag) == value, (method, flag)
    return result


def prepare(output):
    history = read(HISTORY / "configuration.json")
    source = Path(history["input"])
    assert sha(source) == history["input_sha256"]
    arrivals = read(HISTORY / "arrival_contract.json")
    assert arrivals["offsets"] == trial.serving.baseline.offsets_for(8, 132)
    # Freeze all current experiment modules and tracked Python engine modules.
    paths = set()
    for directory in (HERE, HERE.parent / "v0.1.20.61", HERE.parent / "v0.1.20.60"):
        paths.update(directory.glob("*.py"))
    engine = ROOT / "main_lib/sglang"
    paths.update(engine / name for name in subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "python"],
        cwd=engine, text=True).splitlines()
        if name.endswith(".py"))
    for key in ("prefill_cost", "restore_cost"):
        paths.add(Path(history[key]))
    paths.add(ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json")
    paths.add(ROOT / "codex_coding/results/v0.1.20.62/factor_aware_planner/recovery_cost.json")
    sources = {str(path): sha(path) for path in sorted(paths)}
    historical_sources = history["source_hashes"]
    drift = {path: dict(historical=digest, current=sha(Path(path)))
             for path, digest in historical_sources.items()
             if Path(path).is_file() and sha(Path(path)) != digest}
    config = dict(history, name=output.name, rounds=3,
        source_basis="Historical workload/configuration replay on current working tree; not historical binary reproduction",
        historical=str(HISTORY), source_hashes=sources, source_drift=drift,
        engine_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip(),
        launch_templates=templates(), state_capture="exact", custom_ar_pull_mib=16,
        order=[dict(method=method, repeat=repeat) for method, repeat in ORDER],
        limits=["Current source differs from historical engine and external modules; drift is recorded.",
                "Three trials per method; fixed offered load is not a maximum throughput benchmark.",
                "Precision remains uncertified; output differences are reported without waiving them.",
                "Nominal528 State equivalents; gates/conv/graphs accounted separately."])
    output.mkdir(parents=True, exist_ok=False)
    save(output / "configuration.json", config)
    save(output / "arrival_contract.json", arrivals)
    (output / "engine.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD"], cwd=engine))
    snapshot = output / "sources"
    for path in paths:
        target = snapshot / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    save(output / "status.json", dict(status="prepared", completed=[]))
    return config


async def child(output, method, repeat):
    config = read(output / "configuration.json")
    guard.replay.check_manifest(config["source_hashes"])
    source = Path(config["input"])
    assert sha(source) == config["input_sha256"]
    jobs = read(source)["jobs"]
    arrivals = read(output / "arrival_contract.json")
    serving, runner = trial.serving, trial.serving.runner
    folder = output / "rate8" / f"{method}_r{repeat}"
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "gpu_before.json", serving.check_free())
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(config["prefill_cost"]), Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    serving.ACTIVE_METHOD = method
    serving.template = lambda key: deepcopy(config["launch_templates"][key])
    serving.TEMPLATES[method] = HERE / "launch_capacity65536_replay.py"
    old_send = runner.h.runner.send

    async def send(session, job, rid, *args, **kwargs):
        if rid in ("warmup_lifecycle", "control_start", "control_stop"):
            job = serving.baseline.control_job(jobs)
        result = await old_send(session, job, rid, *args, **kwargs)
        if rid == "warmup_lifecycle":
            await serving.warm.prime(session, folder / "execution_warmup.json")
        if rid.startswith("life_state_"):
            result["source_original_index"] = job["source_original_index"]
        return result

    runner.launch, runner.h.runner.send, runner.OUT = serving.launch, send, folder
    try:
        await asyncio.wait_for(runner.run("state", False, argparse.Namespace(
            requests=132, rate=8, only="plain", port_base=32540), jobs, arrivals["offsets"]), 900)
    finally:
        save(folder / "gpu_after.json", serving.gpu_snapshot())
    trial.validate(folder, jobs, arrivals["offsets"], method)
    guard.replay.check_manifest(config["source_hashes"])
    from analyze_toolmind_branch_serving import metrics
    result = read(folder / "validation.json")
    result["metrics"] = metrics(read(folder / "state_plain/requests.json"))
    save(folder / "validation.json", result)


def execute(output, config):
    completed = []
    guard.require_idle(guard.resource_snapshot())
    try:
        for item in config["order"]:
            guard.require_idle(guard.resource_snapshot())
            method, repeat = item["method"], item["repeat"]
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--tag", output.name, "--child", "--method", method, "--repeat", str(repeat)]
            save(output / "status.json", dict(status="running", current=item, completed=completed))
            save(output / f"{method}_r{repeat}_command.json", dict(argv=command))
            print(f"BEGIN {method} r{repeat}", flush=True)
            with (output / f"{method}_r{repeat}.log").open("x") as log:
                code = guard.run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed ({code}): {method} r{repeat}; preserve log")
            validation = read(output / "rate8" / f"{method}_r{repeat}" / "validation.json")
            completed.append(dict(item, metrics=validation["metrics"]))
            print(f"DONE {method} r{repeat}: {validation['metrics']['ttft_ms']['mean']:.3f} ms", flush=True)
        save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as exc:
        save(output / "status.json", dict(status="failed", error=repr(exc), completed=completed))
        raise
    finally:
        save(output / "resources_after.json", guard.resource_snapshot())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="capacity65536_4k_replay_20261014")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--method", choices=trial.METHODS)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = BASE / args.tag
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        if args.method is None or args.repeat is None:
            parser.error("Child requires method and repeat")
        asyncio.run(child(output, args.method, args.repeat))
    else:
        if output.exists():
            assert read(output / "status.json")["status"] == "prepared"
            config = read(output / "configuration.json")
        else:
            config = prepare(output)
        if not args.prepare_only:
            execute(output, config)
