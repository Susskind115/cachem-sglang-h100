"""Serial SPC4 / full backpointer / EMA cap matrix with frozen CPU preparation.

--prepare-only never queries GPUs or starts children. Online execution reuses the
original warmup, input validation, 900-second trial timeout and owned cleanup.
"""

import argparse
import asyncio
from dataclasses import asdict
import math
from pathlib import Path
import shutil
import signal
import sys

import run_spc_backpointer as previous
from spc_dynamic_cap import CapConfig

HERE, ROOT, BASE = previous.HERE, previous.ROOT, previous.BASE
driver, guard = previous.driver, previous.guard
ORDER = (("baseline", "backpointer", "dynamic"),
         ("dynamic", "baseline", "backpointer"),
         ("backpointer", "dynamic", "baseline"))
ARMS = dict(baseline=(4, "original", "reference", "off"),
            backpointer=(272, "linear", "backpointer", "off"),
            dynamic=(272, "linear", "backpointer", "ema"))
DEFAULT_CONFIG = dict(global_budget=272, min_cap=4, quantum=4, half_life_rounds=4,
                      headroom=4, near_fraction=.75, shrink_fraction=.25)
TAG = "spc_dynamic_cap_online_20261017"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_paths():
    # The old prepare copies *.py, but removes tests/analyzers from its manifest.
    # Explicitly bind every new dynamic-cap source, including this contract test.
    paths = set(HERE.glob("*dynamic_cap*.py"))
    paths.update(HERE / name for name in (
        "launch_spc_dynamic_cap.py", "spc_dynamic_cap.py", "spc_dynamic_cap_online.py",
        "run_spc_dynamic_cap.py", "test_spc_dynamic_cap_contract.py",
        "test_spc_dynamic_cap_online.py", "test_spc_solve_cap.py", "launch_spc_backpointer.py",
        "spc_linear_backpointer.py", "spc_linear_cost.py"))
    for path in paths:
        require(path.is_file(), f"Missing required experiment source: {path}")
    return paths


def freeze_file(output, path, digest):
    target = output / "sources" / path.relative_to(ROOT)
    require(guard.sha(path) == digest, f"Source changed during prepare: {path}")
    if target.exists():
        require(guard.sha(target) == digest, f"Archived source differs: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    require(guard.sha(target) == digest, f"Incomplete archive: {target}")


def check_config(config):
    arm = config["experiment_arm"]
    require(arm in ARMS, f"Unknown arm: {arm}")
    cap, cost, implementation, mode = ARMS[arm]
    require(config["experiment"] == "spc_dynamic_cap", "Wrong experiment")
    for key, expected in (("spc_local_state_cap", cap), ("spc_cost_mode", cost),
                          ("spc_linear_implementation", implementation),
                          ("spc_dynamic_cap", mode),
                          ("spc_dynamic_cap_config", DEFAULT_CONFIG)):
        require(config[key] == expected, f"Configuration mismatch: {key}")
    template = config["launch_templates"]["spc_state_only"]
    argv = template["argv"]
    require(argv[1] == str(HERE / "launch_spc_dynamic_cap.py"), "Wrong launch entrypoint")
    for flag, expected in (("--spc-local-state-cap", str(cap)),
                           ("--spc-cost-mode", cost),
                           ("--spc-linear-implementation", implementation),
                           ("--spc-dynamic-cap", mode), ("--tp-size", "4"),
                           ("--model-path", "/home/wuhang/models/Qwen3.5-35B-A3B"),
                           ("--random-seed", "42"), ("--max-total-tokens", "524288"),
                           ("--convreplay-materialized-state-capacity", "272"),
                           ("--convreplay-online-cache-budget", "272"),
                           ("--convreplay-online-global-allocator", "greedy"),
                           ("--convreplay-state-capture", "exact"),
                           ("--chunked-prefill-size", "8192"),
                           ("--max-prefill-tokens", "8192")):
        require(argv.count(flag) == 1 and guard.value(argv, flag) == expected,
                f"Launch flag mismatch: {flag}")
    first = argv.index("--cuda-graph-bs-prefill") + 1
    last = next((i for i in range(first, len(argv)) if argv[i].startswith("--")), len(argv))
    require(argv[first:last] == list(map(str, guard.BUCKETS)), "Graph buckets changed")
    require(template["environment"]["CUDA_VISIBLE_DEVICES"] == "4,5,6,7", "GPU mapping changed")
    require(template["environment"].get("MEMORY_LOCAL_CAP", "4") == "4", "Base cap changed")
    for flag in ("--convreplay-online-async-planner", "--convreplay-online-ab-cost-path",
                 "--convreplay-full-factor-shared-budget"):
        require(flag not in argv, f"Unexpected feature: {flag}")


def prepare_trial(output, arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    require(asdict(CapConfig()) == DEFAULT_CONFIG, "Dynamic cap defaults changed")
    additions = source_paths()
    config = previous.prepare_trial(output, "baseline" if arm == "baseline" else "backpointer")
    template = config["launch_templates"]["spc_state_only"]
    template["argv"][1] = str(HERE / "launch_spc_dynamic_cap.py")
    mode = ARMS[arm][3]
    template["argv"].extend(["--spc-dynamic-cap", mode])
    config.update(experiment="spc_dynamic_cap", experiment_arm=arm,
                  spc_dynamic_cap=mode, spc_dynamic_cap_config=dict(DEFAULT_CONFIG),
                  scope="Fixed SPC4, full linear backpointer272, round-causal EMA cap; no tuning")
    config["historical_engine_tracked_diff_sha256"] = config.get("engine_tracked_diff_sha256")
    config["engine_tracked_diff_sha256"] = guard.sha(output / "engine.patch")
    additions.add(Path(config["input"]))
    input_manifest = Path(config["input"]).with_name("manifest.json")
    if input_manifest.is_file():
        additions.add(input_manifest)
    hashes = config["source_hashes"]
    for path in sorted(additions):
        digest = guard.sha(path)
        require(str(path) not in hashes or hashes[str(path)] == digest,
                f"Source changed during prepare: {path}")
        hashes[str(path)] = digest
    for path, digest in hashes.items():
        freeze_file(output, Path(path), digest)
    config["dynamic_cap_source_hashes"] = {str(path): hashes[str(path)] for path in sorted(additions)}
    check_config(config)
    driver.save(output / "configuration.json", config)
    driver.save(output / "online_contract.json", dict(
        experiment_arm=arm, configuration_sha256=guard.sha(output / "configuration.json"),
        arrival_sha256=guard.sha(output / "arrival_contract.json"),
        engine_patch_sha256=config["engine_tracked_diff_sha256"],
        input_sha256=config["input_sha256"], sources=hashes))
    return config


def verify_prepared(output):
    config = driver.read(output / "configuration.json")
    receipt = driver.read(output / "online_contract.json")
    check_config(config)
    require(receipt["configuration_sha256"] == guard.sha(output / "configuration.json"),
            "Configuration receipt mismatch")
    require(receipt["arrival_sha256"] == guard.sha(output / "arrival_contract.json"),
            "Arrival receipt mismatch")
    require(receipt["experiment_arm"] == config["experiment_arm"] and
            receipt["sources"] == config["source_hashes"], "Source/arm receipt mismatch")
    require(receipt["input_sha256"] == config["input_sha256"] == guard.sha(Path(config["input"])),
            "Frozen input changed")
    require(receipt["engine_patch_sha256"] == config["engine_tracked_diff_sha256"] ==
            guard.sha(output / "engine.patch"), "Engine patch receipt mismatch")
    guard.replay.check_manifest(config["source_hashes"])
    for path, digest in config["source_hashes"].items():
        require(guard.sha(output / "sources" / Path(path).relative_to(ROOT)) == digest,
                f"Archive changed: {path}")
    return config


def verify_receipts(output, config):
    """Check every rank/boundary, and measured controller deltas (not warmup)."""
    lane = output / "rate8/spc_state_only_r1/state_plain"
    mode = config["spc_dynamic_cap"]
    reports, contracts, histories = [], [], []
    for rank in range(4):
        pair = {}
        for edge in ("start", "stop"):
            snap = driver.read(lane / f"memory_rank{rank}_{edge}.json")
            relax = snap["spc_relax"]
            dynamic = relax["dynamic_cap"]
            require(relax["linear_implementation"] == config["spc_linear_implementation"],
                    f"rank{rank}/{edge}: implementation mismatch")
            require(relax["cost_mode"] == config["spc_cost_mode"], f"rank{rank}/{edge}: cost mismatch")
            require(dynamic["mode"] == mode and dynamic["config"] == DEFAULT_CONFIG,
                    f"rank{rank}/{edge}: dynamic mode/config mismatch")
            contracts.append((relax["config"], relax["cost_mode"], relax["linear_cost_model"]))
            pair[edge] = dynamic
        reports.append(dict(rank=rank, **verify_dynamic_stats(pair["start"], pair["stop"])))
        if mode == "ema":
            histories.append(pair["stop"]["history"])
    require(all(item == contracts[0] for item in contracts), "Planner config changed across ranks/boundaries")
    for rank, history in enumerate(histories[1:], 1):
        require(history == histories[0], f"rank{rank}: dynamic history differs from rank0; raw receipts retained")
    return reports


def verify_dynamic_stats(start, stop):
    """Validate the producer's reset-at-start counters and complete round history."""
    count_keys = ("rounds", "builds", "cache_uses")
    time_keys = ("control_wall_ms", "control_cpu_ms")
    for edge, stats in (("start", start), ("stop", stop)):
        require(stats["mode"] in ("off", "ema") and stats["mode"] == start["mode"] and
                stats["config"] == DEFAULT_CONFIG, f"{edge}: dynamic mode/config mismatch")
        require(type(stats["violations"]) is int and stats["violations"] == 0,
                f"{edge}: dynamic violations")
        for key in count_keys:
            require(type(stats["counters"][key]) is int and stats["counters"][key] >= 0,
                    f"{edge}: invalid dynamic counter {key}")
        for key in time_keys:
            value = stats["counters"][key]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                    f"{edge}: invalid dynamic timing {key}")
        require(type(stats["groups"]) is dict and type(stats["history"]) is list,
                f"{edge}: invalid dynamic history/groups")
    require(not start["groups"] and not start["history"] and
            all(start["counters"][key] == 0 for key in (*count_keys, *time_keys)),
            "Dynamic start includes warmup state")
    deltas = {key: stop["counters"][key] - start["counters"][key]
              for key in (*count_keys, *time_keys)}
    if stop["mode"] == "off":
        require(not stop["groups"] and not stop["history"] and all(v == 0 for v in deltas.values()),
                "Disabled controller performed dynamic work")
        return dict(mode="off", counters=deltas)
    require(deltas["rounds"] > 0 and deltas["builds"] > 0, "No measured dynamic rounds/builds")
    require(deltas["control_wall_ms"] > 0 and deltas["control_cpu_ms"] > 0,
            "No measured dynamic control timing")
    history = stop["history"]
    require(len(history) == deltas["rounds"], "Round counter/history mismatch")
    builds = cache_uses = 0
    previous = {}
    for round_id, row in enumerate(history, 1):
        require(type(row["round_id"]) is int and row["round_id"] == round_id,
                "Duplicate, missing or unordered planning round")
        require(type(row["violations"]) is int and row["violations"] == 0,
                "Round contains dynamic violations")
        require(type(row["groups"]) is dict and bool(row["groups"]), "Missing dynamic round groups")
        for group, item in row["groups"].items():
            cap, legal, selected, owned = (item[key] for key in
                                           ("actual_cap", "legal_sources", "selected", "owned"))
            budget = stop["config"]["global_budget"]
            require(isinstance(group, str) and bool(group) and
                    all(type(v) is int for v in (cap, legal, selected, owned)) and
                    0 <= selected <= cap <= min(legal, budget) and 0 <= owned <= legal,
                    f"Invalid dynamic cap/selection bounds: {group}")
            require(type(item["built"]) is bool, f"Invalid built flag: {group}")
            require(type(item["heat"]) in (int, float) and math.isfinite(item["heat"]) and
                    item["heat"] >= 0, f"Invalid heat: {group}")
            if not item["built"]:
                require(group in previous and all(item[key] == previous[group][key]
                        for key in ("actual_cap", "legal_sources", "owned")),
                        f"Cached menu changed without a build: {group}")
            builds += int(item["built"])
            cache_uses += int(not item["built"])
            previous[group] = item
        require(sum(item["selected"] for item in row["groups"].values()) <= budget,
                "Global selection exceeds full budget")
    require(builds == deltas["builds"] and cache_uses == deltas["cache_uses"],
            "Build/cache counters disagree with one build per group/round history")
    require(stop["groups"] == history[-1]["groups"], "Final groups/history mismatch")
    return dict(mode="ema", counters=deltas, history_rounds=len(history),
                one_build_per_group_round_verified=True)


async def run_trial(output):
    config = verify_prepared(output)
    try:
        # The inherited checks use physical method spc_state_only, not arm aliases.
        await previous.previous.run_trial(output)
        reports = verify_receipts(output, config)
        verify_prepared(output)
        result = driver.read(output / "status.json")
        result.update(experiment_arm=config["experiment_arm"], dynamic_cap_receipts_verified=True,
                      dynamic_cap_measured=reports)
        driver.save(output / "status.json", result)
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", error=repr(error),
                    experiment_arm=config["experiment_arm"]))
        raise


def planned_runs(output):
    return [dict(arm=arm, repeat=repeat, path=str(output.parent / f"{output.name}_{arm}_r{repeat}"))
            for repeat, arms in enumerate(ORDER, 1) for arm in arms]


def verify_matrix_prepared(output, matrix):
    require(matrix["runs"] == planned_runs(output), "Matrix order/path changed")
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]),
            "Matrix is not pristine prepared state")
    require(not list(output.glob("*.log")) and not list(output.glob("*_command.json")),
            "Existing execution artifacts retained; choose another tag")
    contracts = []
    for run in matrix["runs"]:
        path = Path(run["path"])
        require(driver.read(path / "status.json") == dict(status="prepared", completed=[]) and
                not (path / "rate8").exists(), f"Existing trial/results retained: {path}")
        config = verify_prepared(path)
        require(config["experiment_arm"] == run["arm"], "Matrix arm differs from trial")
        contracts.append((config["source_hashes"], config["input_sha256"],
                          guard.sha(path / "arrival_contract.json"), config["warmup_shapes"]))
    require(all(item == contracts[0] for item in contracts), "Trial sources/input/arrivals/warmup differ")


def prepare_matrix(output):
    runs = planned_runs(output)
    require(not output.exists() and not any(Path(run["path"]).exists() for run in runs),
            "Existing matrix/trial retained; choose another tag")
    output.mkdir(parents=True, exist_ok=False)
    for run in runs:
        prepare_trial(Path(run["path"]), run["arm"])
        previous.previous.previous.previous.share_archived_sources(
            Path(runs[0]["path"]), Path(run["path"]))
    matrix = dict(experiment="SPC dynamic cap", development="v0.1.20.62", runs=runs,
                  model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7], requests=132, rate=8,
                  arrival_seed=25402, server_seed=42, state_capacity=272, global_budget=272,
                  kv_tokens=524288, state_capture="exact", allocator="greedy", asynchronous=False,
                  graph_max_tokens=8192, graph_buckets=guard.BUCKETS, ar_pull_mib=32, rounds=3,
                  local_caps={arm: spec[0] for arm, spec in ARMS.items()},
                  cost_modes={arm: spec[1] for arm, spec in ARMS.items()},
                  linear_implementations={arm: spec[2] for arm, spec in ARMS.items()},
                  dynamic_caps={arm: spec[3] for arm, spec in ARMS.items()},
                  dynamic_cap_config=dict(DEFAULT_CONFIG), formal_baseline_replaced=False,
                  stop="Nine serial trials or first execution/resource/receipt failure; no extra tuning")
    driver.save(output / "matrix.json", matrix)
    driver.save(output / "status.json", dict(status="prepared", completed=[]))
    return matrix


def execute(output, matrix):
    # Detect stale source/config/input receipts before launching the first child.
    verify_matrix_prepared(output, matrix)
    completed = []
    try:
        for run in matrix["runs"]:
            guard.require_idle(guard.resource_snapshot())
            name = f"{run['arm']}_r{run['repeat']}"
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--tag", Path(run["path"]).name, "--child"]
            driver.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {name}", flush=True)
            with (output / f"{name}.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            require(code == 0, f"{name} failed: {code}; raw evidence retained")
            result = driver.read(Path(run["path"]) / "status.json")
            require(result["status"] == "complete" and result["implementation_receipts_verified"] and
                    result["cost_mode_receipts_verified"] and result["dynamic_cap_receipts_verified"] and
                    result["experiment_arm"] == run["arm"], f"{name}: missing validation receipts")
            measured = result["completed"][0]["metrics"]
            completed.append(dict(run, metrics=measured))
            print(f"DONE {name}: mean TTFT {measured['ttft_ms']['mean']:.3f} ms", flush=True)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", error=repr(error), completed=completed))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=TAG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--child", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    output = BASE / args.tag

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        asyncio.run(run_trial(output))
        return
    if output.exists():
        require(driver.read(output / "status.json")["status"] == "prepared", "Matrix already executed")
        matrix = driver.read(output / "matrix.json")
        verify_matrix_prepared(output, matrix)
    else:
        matrix = prepare_matrix(output)
    if args.prepare_only:
        print(f"Prepared {output}; nine serial trials; no GPU queried or launched")
        return
    execute(output, matrix)


if __name__ == "__main__":
    main()
