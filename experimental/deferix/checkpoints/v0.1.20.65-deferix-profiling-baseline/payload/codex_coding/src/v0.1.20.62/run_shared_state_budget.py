"""Nine serial SPC/shared16/shared272 trials with a CPU-only prepare phase.

Prepare with --prepare-only, then run the same tag after source integration.
Any frozen-contract, execution, resource or receipt failure stops the matrix.
"""

import argparse
import asyncio
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import run_lazy_candidate_pressure as lazy
from run_linear_execution_online import share_archived_sources

driver, guard = lazy.driver, lazy.driver.guard
HERE, ROOT, BASE = lazy.HERE, lazy.ROOT, lazy.BASE
TAG = "shared_state_budget_20261017"
ARMS = dict(spc=272, shared16=16, shared272=272)
ORDER = (("spc", "shared16", "shared272"), ("shared272", "spc", "shared16"),
         ("shared16", "shared272", "spc"))
WARMUP = [[1, 1024], *[[batch, 128] for batch in range(1, 9)]]
SOURCES = ("run_shared_state_budget.py", "test_shared_state_budget_contract.py",
           "run_lazy_candidate_pressure.py", "launch_lazy_candidate_pressure.py",
           "run_linear_execution_online.py", "run_capacity65536_8k_replay.py",
           "run_capacity65536_replay.py", "run_execution_warmup.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def method_for(arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    return "spc_state_only" if arm == "spc" else "full_factor"


def flag(argv, key, expected):
    require(argv.count(key) == 1 and guard.value(argv, key) == str(expected),
            f"Launch flag mismatch: {key}")


def check_config(config):
    arm = config["experiment_arm"]
    method = method_for(arm)
    full = arm != "spc"
    budget = ARMS[arm]
    for key, expected in dict(experiment="shared_state_budget", model="Qwen3.5-35B-A3B",
            tp=4, gpus=[4, 5, 6, 7], requests=132, rate=8, arrival_seed=25402,
            state_planner_budget=budget, state_equivalent_budget=272, nominal_state_equivalents=272,
            shared_pool_budget=272 if full else 0, rounds=1, warmup_shapes=WARMUP,
            custom_ar_pull_mib=32, prefill_graph_max_tokens=8192, spc_observability=False,
            audit=False, candidate_maintenance="lazy" if full else "spc",
            state_planner="linear_hull" if full else "ab",
            planner_execution="async" if full else "sync",
            linear_state_prior=dict(mode="tail", strength=2.0) if full else None,
            factor_reclaim_context="reuse_candidates_eligible" if full else None).items():
        require(config[key] == expected, f"Configuration mismatch: {key}")
    require(config["order"] == [dict(method=method, repeat=1)], "Trial order changed")
    require(set(config["launch_templates"]) == set(config["methods"]) == {method}, "Inactive method retained")
    metadata = config["methods"][method]
    require(metadata["state_budget"] == budget and metadata["factor_capacity"] == (34816 if full else 0),
            "Stale method capacity")
    if full:
        require(metadata["state_handle_capacity"] == 272, "State handle capacity changed")
    template = config["launch_templates"][method]
    argv, env = template["argv"], template["environment"]
    require(argv[1] == str(HERE / "launch_lazy_candidate_pressure.py"), "Wrong launch entrypoint")
    for key, expected in {
            "--model-path": "/home/wuhang/models/Qwen3.5-35B-A3B", "--tp-size": 4,
            "--random-seed": 42, "--max-total-tokens": 524288,
            "--chunked-prefill-size": 8192, "--max-prefill-tokens": 8192,
            "--convreplay-materialized-state-capacity": 272,
            "--convreplay-online-cache-budget": budget,
            "--convreplay-online-global-allocator": "dp" if full else "greedy",
            "--convreplay-state-capture": "leftsnap" if full else "exact",
            "--convreplay-online-refresh-interval": 8,
            "--convreplay-online-refresh-warmup-requests": 8 if full else 1,
            "--candidate-maintenance": "lazy" if full else "spc"}.items():
        flag(argv, key, expected)
    first = argv.index("--cuda-graph-bs-prefill") + 1
    last = next((i for i in range(first, len(argv)) if argv[i].startswith("--")), len(argv))
    require(argv.count("--cuda-graph-bs-prefill") == 1 and
            argv[first:last] == list(map(str, guard.BUCKETS)), "Graph buckets changed")
    for key in ("--disable-overlap-schedule", "--skip-server-warmup", "--convreplay-online-state-only"):
        require(argv.count(key) == 1, f"Missing/duplicate control: {key}")
    for value in argv:
        require(not value.startswith(("--spc-", "--state-capture-probe", "--candidate-audit",
                                     "--enable-dp-attention", "--enable-convreplay-ingress-overlap")),
                f"Forbidden experiment hook: {value}")
    require(env["CUDA_VISIBLE_DEVICES"] == "4,5,6,7" and env["MEMORY_LOCAL_CAP"] == "4",
            "GPU mapping/local4 changed")
    for key in ("LIFECYCLE_INSTRUMENT", "LIFECYCLE_NSYS", "FULL_FACTOR_PROFILE",
                "FULL_FACTOR_COLD_TRACE", "FACTOR_INGRESS_TRACE", "OVERLAP_CAPTURE_STATES"):
        require(env.get(key, "0") == "0", f"Diagnostic hook enabled: {key}")
    if full:
        for key, expected in {"--convreplay-full-factor-shared-budget": 272,
                "--convreplay-full-factor-token-capacity": 34816, "--convreplay-factor-pool-pages": 2176,
                "--factor-reclaim-context": "reuse_candidates_eligible", "--linear-state-prior": "tail",
                "--linear-state-prior-strength": 2.0, "--planner-execution": "async",
                "--reclaim-policy": "tail8", "--prefill-graph-cap": 8192}.items():
            flag(argv, key, expected)
        require(argv.count("--convreplay-online-async-planner") == 1 and
                argv.count("--convreplay-online-ab-cost-path") == 1, "Missing async/cost contract")
        require(env["FULL_FACTOR_STATE_PLANNER"] == "linear_hull" and
                env["FULL_FACTOR_RECLAIM_MODE"] == "tree" and env["FULL_FACTOR_CAPACITY"] == "34816",
                "Full control environment changed")
    else:
        for key in ("--convreplay-online-async-planner", "--convreplay-online-ab-cost-path",
                    "--convreplay-full-factor-shared-budget", "--planner-execution"):
            require(key not in argv, f"SPC base path changed: {key}")


def freeze_file(output, path, digest):
    target = output / "sources" / path.relative_to(ROOT)
    require(guard.sha(path) == digest, f"Source changed during prepare: {path}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    require(guard.sha(target) == digest and not target.samefile(path), f"Archive differs/aliases live source: {path}")


def prepare_trial(output, arm):
    method = method_for(arm)
    full = arm != "spc"
    additions = {HERE / name for name in SOURCES}
    require(all(path.is_file() for path in additions), "Missing required experiment source")
    require(not output.exists(), f"Existing trial retained: {output}")
    args = argparse.Namespace(arm="lazy" if full else "spc", rounds=1, audit=False,
        spc_observability=False, shared_pool_budget=272 if full else 0,
        state_planner_budget=ARMS[arm] if full else 16,
        state_planner="linear_hull" if full else "ab", planner_execution="async",
        linear_state_prior="tail" if full else "none", linear_state_prior_strength=2.0,
        factor_reclaim_context="reuse_candidates_eligible" if full else "reference")
    # Both inherited prepare layers assign template functions on shared modules.
    old_current, old_driver = lazy.current.templates, driver.templates
    try:
        config = lazy.prepare(output, args)
    finally:
        lazy.current.templates, driver.templates = old_current, old_driver
    require(config["state_planner_budget"] == ARMS[arm], "Prepare interface returned wrong budget")
    template = config["launch_templates"][method]
    config["launch_templates"] = {method: {key: deepcopy(template[key]) for key in ("argv", "environment")}}
    config["methods"] = {method: config["methods"][method]}
    if full:
        config["launch_templates"][method]["environment"]["FULL_FACTOR_CAPACITY"] = "34816"
        argv = config["launch_templates"][method]["argv"]
        if "--cuda-graph-bs-prefill" not in argv:
            argv.extend(["--cuda-graph-bs-prefill", *map(str, guard.BUCKETS)])
    config.update(experiment="shared_state_budget", experiment_arm=arm,
        state_capture={method: "leftsnap" if full else "exact"},
        factor_token_capacity=34816 if full else 0,
        source_basis=f"Frozen shared physical272/local4; State planner{ARMS[arm]}; 8K/AR32",
        scope="Original SPC272 versus shared physical272 with global State planner16/272; no other tuning")
    config["historical_engine_tracked_diff_sha256"] = config.get("engine_tracked_diff_sha256")
    config["engine_tracked_diff_sha256"] = guard.sha(output / "engine.patch")
    source = Path(config["input"])
    additions.add(source)
    require(source.with_name("manifest.json").is_file(), "Missing input manifest")
    additions.add(source.with_name("manifest.json"))
    hashes = config["source_hashes"]
    for path in sorted(additions):
        digest = guard.sha(path)
        require(str(path) not in hashes or hashes[str(path)] == digest, f"Source changed during prepare: {path}")
        hashes[str(path)] = digest
    for path, digest in hashes.items():
        freeze_file(output, Path(path), digest)
    check_config(config)
    driver.save(output / "configuration.json", config)
    driver.save(output / "online_contract.json", dict(
        experiment_arm=arm, configuration_sha256=guard.sha(output / "configuration.json"),
        arrival_sha256=guard.sha(output / "arrival_contract.json"),
        engine_patch_sha256=config["engine_tracked_diff_sha256"],
        input_sha256=config["input_sha256"], sources=hashes))
    verify_prepared(output)
    return config


def verify_prepared(output):
    config = driver.read(output / "configuration.json")
    receipt = driver.read(output / "online_contract.json")
    check_config(config)
    require(receipt["configuration_sha256"] == guard.sha(output / "configuration.json"), "Configuration receipt mismatch")
    require(receipt["arrival_sha256"] == guard.sha(output / "arrival_contract.json"), "Arrival receipt mismatch")
    require(receipt["experiment_arm"] == config["experiment_arm"] and
            receipt["sources"] == config["source_hashes"], "Source/arm receipt mismatch")
    require(receipt["input_sha256"] == config["input_sha256"] == guard.sha(Path(config["input"])), "Input changed")
    require(receipt["engine_patch_sha256"] == config["engine_tracked_diff_sha256"] ==
            guard.sha(output / "engine.patch"), "Engine patch receipt mismatch")
    current_patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    require(hashlib.sha256(current_patch).hexdigest() == receipt["engine_patch_sha256"], "Live engine patch changed")
    for path, digest in config["source_hashes"].items():
        live = Path(path)
        archived = output / "sources" / live.relative_to(ROOT)
        require(guard.sha(live) == guard.sha(archived) == digest and not archived.samefile(live),
                f"Source/archive changed: {path}")
    require(all(str(HERE / name) in config["source_hashes"] for name in SOURCES), "Missing bound source")
    require(str(Path(config["input"]).with_name("manifest.json")) in config["source_hashes"], "Missing bound input manifest")
    arrivals = driver.read(output / "arrival_contract.json")
    require(arrivals["input"] == config["input"] and arrivals["seed"] == 25402 and arrivals["rate"] == 8 and
            arrivals["offsets"] == lazy.pressure.serving.baseline.offsets_for(8, 132), "Arrival contract changed")
    require(len(driver.read(Path(config["input"]))["jobs"]) == 132, "Frozen request count changed")
    return config


def control_contract(config):
    """Compare all shared-arm controls, allowing only budget and descriptions."""
    value = deepcopy(config)
    for key in ("name", "experiment_arm", "state_planner_budget", "source_basis", "limits", "migration_scope"):
        value.pop(key, None)
    value["methods"]["full_factor"]["state_budget"] = "budget"
    argv = value["launch_templates"]["full_factor"]["argv"]
    argv[argv.index("--convreplay-online-cache-budget") + 1] = "budget"
    return value


def check_layouts(layouts, budget):
    require(type(layouts) is dict and all(type(states) is list and len(states) <= 4 for states in layouts.values()),
            "Per-group State selection exceeds local4")
    require(sum(map(len, layouts.values())) <= budget, "Global State selection exceeds budget")


def verify_trial_outputs(output, config):
    method = method_for(config["experiment_arm"])
    folder = output / "rate8" / f"{method}_r1"
    warmup = driver.read(folder / "execution_warmup.json")
    require(warmup["shapes"] == WARMUP and len(warmup["rows"]) == len(WARMUP) and
            warmup["cache_flush_follows"] is True and warmup["observation_disabled"] is True,
            "Warmup/flush contract mismatch")
    launch = driver.read(folder / "state_plain/server/launch.json")
    require(launch["experiment_sources"] == config["source_hashes"], "Actual launch source mismatch")
    def normalized(template):
        value = {key: deepcopy(template[key]) for key in ("argv", "environment")}
        argv = value["argv"]
        if "--port" in argv:
            require(argv.count("--port") == 1, "Duplicate actual port")
            argv[argv.index("--port") + 1] = "port"
        value["environment"].pop("LIFECYCLE_OUTPUT", None)
        return value
    require(normalized(launch) == normalized(config["launch_templates"][method]),
            "Actual launch controls differ from frozen template")


def verify_receipts(output, config):
    arm, budget = config["experiment_arm"], config["state_planner_budget"]
    method = method_for(arm)
    full = arm != "spc"
    lane = output / "rate8" / f"{method}_r1/state_plain"
    reports = []
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = driver.read(lane / f"memory_rank{rank}_{edge}.json")
            require(snap["rank"] == rank and snap["method"] == method, "Rank/method receipt mismatch")
            require(snap["state_capacity"] == 272 and snap["kv_token_capacity"] == 524288 and
                    snap["local_state_cap"] == 4 and snap["allocator"] == ("dp" if full else "greedy") and
                    snap["asynchronous"] is full, "Budget/local4/execution mismatch")
            require(not any(key in snap for key in ("spc_relax", "state_capture_probe", "spc_dynamic_cap")),
                    "SPC experimental timer/probe installed")
            check_layouts(snap["planned_states_per_family"], budget)
            account, arena, execution = snap["budget_accounting"], snap["arena"], snap["replay_execution"]
            require(account["dominant_capacity_state_equivalents"] == 272 and
                    account["dominant_capacity_bytes"] == 272 * account["state_temporal_bytes_per_slot"],
                    "Physical State equivalent budget changed")
            require(arena["frame_capacity"] == 2176 and arena["state_frames"] == 8 and
                    0 <= arena["reserved_hot_frames"] <= 2176, "Physical frames changed")
            for key, expected in dict(state_capture="leftsnap" if full else "exact",
                    buckets=guard.BUCKETS, graph_max_tokens=8192, ar_disabled=False,
                    async_planner=full, ab_enabled=full, candidate_maintenance="lazy" if full else "spc",
                    state_planner="linear_hull" if full else "spc",
                    planner_execution="async" if full else "sync", audited=False).items():
                require(execution[key] == expected, f"Runtime execution mismatch: {key}")
            require(execution["ar"]["max_pull_size"] == 33554432, "AR32 changed")
            if full:
                shared, factor = snap["shared_storage"], snap["full_factor"]
                for key, expected in dict(same_raw_and_state_storage=True, protected_state_slots=0,
                        total_state_equivalents=272, state_handle_capacity=272,
                        state_planning_budget=budget, factor_page_capacity=2176).items():
                    require(shared[key] == expected, f"Shared storage mismatch: {key}")
                require(shared["capacity_snapshot"]["config"] == dict(frame_capacity=2176,
                        state_capacity=272, factor_page_capacity=2176, protected_state_slots=0),
                        "Shared capacity snapshot mismatch")
                require(shared["ownership"]["reader_refs"] == 0, "Live shared reader refs")
                for key, expected in dict(capacity_tokens=34816, chunk_continuations=0,
                        tail_reclaim_enabled=True, tail_reclaim_headroom_pages=8,
                        reclaim_selection="sequential", reclaim_context="reuse_candidates_eligible").items():
                    require(factor[key] == expected, f"Factor control mismatch: {key}")
                prior = execution["linear_state_prior"]
                require(prior["mode"] == "tail" and prior["strength"] == 2.0, "Tail prior changed")
        count = 0
        if full:
            rows = driver.read(lane / f"factor_aware_rank{rank}.json")["accepted"]
            require(any(row["accepted"] is True for row in rows), "No accepted worker result")
            for row in rows:
                require(type(row["budget"]) is int and row["budget"] == budget, "Worker accepted budget mismatch")
                check_layouts(row["states"], budget)
                allocations = row["allocation"]
                check_layouts({group: item["states"] for group, item in allocations.items()}, budget)
                resources = [item["resource_eighths"] for item in allocations.values()]
                require(all(type(n) is int and n >= 0 for n in resources) and sum(resources) <= budget * 8,
                        "Worker resource allocation exceeds budget")
                count += int(row["accepted"] is True)
        reports.append(dict(rank=rank, state_planner_budget=budget, accepted_results=count))
    return reports


async def run_trial(output, arm, budget):
    config = verify_prepared(output)
    require(config["experiment_arm"] == arm and config["state_planner_budget"] == budget,
            "Child arguments differ from frozen configuration")
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]) and
            not (output / "rate8").exists(), "Existing trial/results retained")
    try:
        method = method_for(arm)
        await lazy.child(output, method, 1)
        reports = verify_receipts(output, config)
        verify_trial_outputs(output, config)
        verify_prepared(output)
        folder = output / "rate8" / f"{method}_r1"
        validation = driver.read(folder / "validation.json")
        require(validation["status"] == "passed", "Input/arrival/warmup validation failed")
        driver.save(output / "status.json", dict(status="complete", experiment_arm=arm,
            shared_state_budget_receipts_verified=True, measured_budget_receipts=reports,
            completed=[dict(repeat=1, metrics=validation["metrics"])]))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", experiment_arm=arm, error=repr(error)))
        raise


def planned_runs(output):
    return [dict(arm=arm, repeat=repeat, path=str(output.parent / f"{output.name}_{arm}_r{repeat}"))
            for repeat, arms in enumerate(ORDER, 1) for arm in arms]


def matrix_spec(output):
    return dict(experiment="shared_state_budget", development="v0.1.20.62", runs=planned_runs(output),
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7], requests=132, rate=8,
        arrival_seed=25402, server_seed=42, kv_tokens=524288, state_equivalent_budget=272,
        state_handle_capacity=272, factor_capacity_tokens=34816, frame_capacity=2176,
        planner_budgets=dict(ARMS), local_state_cap=4, rounds=3, graph_buckets=guard.BUCKETS,
        graph_max_tokens=8192, ar_pull_mib=32, warmup_shapes=WARMUP, hooks=False,
        stop="Nine serial trials or first execution/resource/receipt failure; no extra tuning")


def verify_matrix_prepared(output, matrix):
    require(matrix == matrix_spec(output), "Matrix order/configuration changed")
    require(driver.read(output / "status.json") == dict(status="prepared", completed=[]), "Matrix already executed")
    require(not list(output.glob("*.log")) and not list(output.glob("*_command.json")), "Execution artifacts retained")
    receipt = driver.read(output / "matrix_contract.json")
    require(receipt["matrix_sha256"] == guard.sha(output / "matrix.json"), "Matrix receipt mismatch")
    common, shared = [], []
    for run in matrix["runs"]:
        path = Path(run["path"])
        require(driver.read(path / "status.json") == dict(status="prepared", completed=[]) and
                not (path / "rate8").exists(), f"Existing trial/results retained: {path}")
        require(receipt["trials"][str(path)] == guard.sha(path / "online_contract.json"), "Trial receipt changed")
        config = verify_prepared(path)
        require(config["experiment_arm"] == run["arm"], "Matrix arm mismatch")
        common.append((config["source_hashes"], config["input_sha256"], guard.sha(path / "arrival_contract.json"),
                       config["engine_tracked_diff_sha256"], config["warmup_shapes"]))
        if run["arm"] != "spc":
            shared.append(control_contract(config))
    require(all(item == common[0] for item in common), "Trial source/patch/input/arrival/warmup differ")
    require(all(item == shared[0] for item in shared), "Shared controls differ beyond State budget/descriptions")


def prepare_matrix(output):
    runs = planned_runs(output)
    require(not output.exists() and not any(Path(run["path"]).exists() for run in runs),
            "Existing matrix/trial retained; choose another tag")
    output.mkdir(parents=True, exist_ok=False)
    for run in runs:
        path = Path(run["path"])
        prepare_trial(path, run["arm"])
        share_archived_sources(Path(runs[0]["path"]), path)
    matrix = matrix_spec(output)
    driver.save(output / "matrix.json", matrix)
    driver.save(output / "matrix_contract.json", dict(matrix_sha256=guard.sha(output / "matrix.json"),
        trials={run["path"]: guard.sha(Path(run["path"]) / "online_contract.json") for run in runs}))
    driver.save(output / "status.json", dict(status="prepared", completed=[]))
    verify_matrix_prepared(output, matrix)
    return matrix


def execute(output, matrix):
    completed = []
    try:
        verify_matrix_prepared(output, matrix)
        for run in matrix["runs"]:
            path, arm = Path(run["path"]), run["arm"]
            verify_prepared(path)
            guard.require_idle(guard.resource_snapshot())
            name = f"{arm}_r{run['repeat']}"
            command = [sys.executable, "-B", str(HERE / "run_shared_state_budget.py"),
                "--tag", path.name, "--child", "--arm", arm, "--state-planner-budget", str(ARMS[arm])]
            driver.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", current=run, completed=completed))
            print(f"BEGIN {name}", flush=True)
            with (output / f"{name}.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            require(code == 0, f"{name} failed: {code}; raw evidence retained")
            result = driver.read(path / "status.json")
            require(result["status"] == "complete" and result["experiment_arm"] == arm and
                    result["shared_state_budget_receipts_verified"] is True, f"{name}: missing receipts")
            verify_prepared(path)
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
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag", default=TAG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--child", action="store_true")
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--state-planner-budget", type=int, choices=(16, 272))
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    if args.child:
        if args.arm is None or args.state_planner_budget != ARMS[args.arm]:
            parser.error("Child requires explicit matching arm and State planner budget")
    elif args.arm is not None or args.state_planner_budget is not None:
        parser.error("Arm/budget arguments are child-only; the matrix is fixed")
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    output = BASE / args.tag
    if args.child:
        asyncio.run(run_trial(output, args.arm, args.state_planner_budget))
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
