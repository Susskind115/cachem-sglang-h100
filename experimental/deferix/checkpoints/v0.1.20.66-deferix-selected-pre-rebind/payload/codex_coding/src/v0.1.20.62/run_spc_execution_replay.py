"""Compare legacy/current SPC execution settings on the same current sources."""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import signal
import shutil
import sys

import run_stage1_fair_baseline as stage

HERE, ROOT, BASE = stage.HERE, stage.ROOT, stage.BASE
read, save, sha = stage.read, stage.save, stage.sha
STATE_CAPTURES = ("exact", "leftsnap")
EXPERIMENTAL_CORE = tuple(
    str(ROOT / relative)
    for relative in (
        "main_lib/sglang/python/sglang/srt/server_args.py",
        "main_lib/sglang/python/sglang/srt/managers/schedule_batch.py",
        "main_lib/sglang/python/sglang/srt/model_executor/forward_batch_info.py",
        "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_plan_transition.py",
        "main_lib/sglang/python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py",
        "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_ab_planner.py",
    )
)
ORDER = (("legacy", 1), ("current", 1), ("current", 2),
         ("legacy", 2), ("legacy", 3), ("current", 3))
LEGACY = BASE / "toolmind_four_family_reclaim32768_r2/rate8/spc_state_only_r1"
REFERENCE = BASE / "stage1_fair_baseline_r2"


def template(mode, state_capture="exact"):
    if mode not in ("legacy", "current"):
        raise ValueError("Unknown SPC execution mode")
    if state_capture not in STATE_CAPTURES:
        raise ValueError("Unknown state capture policy")
    result = deepcopy(read(REFERENCE / "contract.json")["templates"]["spc"])
    argv = result["argv"]
    argv[1] = str(HERE / "launch_spc_execution_replay.py")
    for index, arg in reversed(list(enumerate(argv))):
        if arg == "--convreplay-state-capture":
            del argv[index:index + 2]
        elif arg.startswith("--convreplay-state-capture="):
            del argv[index]
    index = argv.index("--prefill-graph-cap")
    del argv[index:index + 2]
    argv.extend(["--convreplay-state-capture", state_capture,
                 "--spc-execution-mode", mode])
    return result


def prepare(tag, state_capture="exact", only_mode=None):
    if state_capture not in STATE_CAPTURES:
        raise ValueError("Unknown state capture policy")
    if only_mode is not None and only_mode not in ("legacy", "current"):
        raise ValueError("Unknown SPC execution mode")
    # Reuse the verified accepted-source backup contract from stage one.
    reference = read(REFERENCE / "contract.json")
    output = BASE / tag
    if output.exists():
        raise FileExistsError(output)
    contract = deepcopy(reference)
    contract.update(
        tag=tag,
        stage="spc_execution_replay",
        checkpoint_verification={
            "action": "working_tree_experiment",
            "checkpoint": str(stage.CHECKPOINT),
            "unverified_paths": sorted(EXPERIMENTAL_CORE),
            "note": "Only leftsnap experiment core files use current working-tree hashes.",
        },
    )
    experimental = set(EXPERIMENTAL_CORE)
    contract["replacements"] = [
        item for item in contract.get("replacements", [])
        if item["path"] not in experimental
        and item["path"] != str(HERE / "run_focused_tail.py")
    ]
    source_paths = set(EXPERIMENTAL_CORE) | {
        str(Path(__file__).resolve()),
        str(HERE / "run_stage1_fair_baseline.py"),
        str(HERE / "launch_stage1_spc.py"),
        str(HERE / "launch_spc_execution_replay.py"),
        str(HERE / "run_focused_tail.py"),
    }
    contract["new_sources"].update({path: sha(Path(path)) for path in source_paths})
    contract["checkpoint_verification"] = {
        "action": "working_tree_experiment",
        "checkpoint": str(stage.CHECKPOINT),
        "unverified_paths": sorted(experimental),
        "note": "Only leftsnap experiment core files use current working-tree hashes.",
    }
    templates = {mode: template(mode, state_capture) for mode in ("legacy", "current")}
    a, b = deepcopy(templates["legacy"]), deepcopy(templates["current"])
    a["argv"][-1] = b["argv"][-1] = "<mode>"
    assert a == b, "Only execution mode may differ"
    for path in (Path(__file__), HERE / "run_stage1_fair_baseline.py",
                 HERE / "launch_spc_execution_replay.py", HERE / "launch_stage1_spc.py",
                 REFERENCE / "contract.json"):
        contract["new_sources"][str(path)] = sha(path)
    contract.update(stage="spc_execution_replay", templates=templates,
        source_basis="Same accepted runtime sources in both arms; historical SPC sources not exactly recovered",
        historical_spc=str(LEGACY), stage1_reference=str(REFERENCE),
        old_communication_evidence=dict(
            log=str(LEGACY / "state_plain/server/server.log"),
            log_sha256=sha(LEGACY / "state_plain/server/server.log"),
            observation="24.01 MiB symmetric memory; TP4 layout and defaults support16 MiB pull",
            limitation="Historical direct threshold snapshot absent; both new arms verify actual runtime"),
        state_capture=state_capture, state_capture_choices=list(STATE_CAPTURES),
        modes={"legacy": dict(buckets=stage.BUCKETS[:-2], pull_mib=16,
                               state_capture=state_capture),
               "current": dict(buckets=stage.BUCKETS, pull_mib=32,
                                state_capture=state_capture)},
        order=[dict(arm=mode, round=i, state_capture=state_capture,
                    folder=str(BASE / f"{tag}_{mode}_r{i}"))
               for mode, i in ORDER if only_mode is None or mode == only_mode],
        scope="Six ordinary SPC trials; only graph/AR execution settings change, jointly; no historical-source claim",
        limits=["No separation of graph and communication contributions in this two-arm trial.",
                "Three serial trials per arm; no forced timing match to the historical single run.",
                "Work, capture readiness and outputs may change with execution/batching; report all changes.",
                "No Full Factor rerun; stage-one Full results are clearly labeled references."])
    for entry in contract["order"]:
        if Path(entry["folder"]).exists():
            raise FileExistsError(entry["folder"])
    output.mkdir(parents=True)
    current_sources = output / "current_sources"
    current_sources.mkdir()
    for item in contract["replacements"]:
        shutil.copyfile(item["path"], current_sources / Path(item["path"]).name)
    save(output / "contract.json", contract)
    save(output / "status.json", {"status": "prepared", "completed": []})
    return output, contract


def validate(output, mode, contract, jobs, offsets):
    import run_custom_ar32_serving_acceptance as acceptance
    from run_prefill8192_serving import batches

    lane = output / "state_plain"
    assert read(lane / "status.json") == dict(status="completed", requests=132)
    rows = read(lane / "requests.json")
    assert len(rows) == len(jobs) == len(offsets) == 132
    for row, job, offset in zip(rows, jobs, offsets):
        acceptance.validate_row(row, job, offset)
    expected = contract["modes"][mode]
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = read(lane / f"memory_rank{rank}_{edge}.json")
            assert snap["rank"] == rank and snap["method"] == "spc_state_only"
            assert snap["state_capacity"] == 272 and snap["kv_token_capacity"] == 524288
            assert snap["full_factor"] is None
            assert snap["spc_execution_mode"] == mode
            assert snap["spc_state_capture"] == contract["state_capture"]
            policy = snap["spc_policy"]
            assert policy["refresh_interval"] == 8 and policy["refresh_warmup_requests"] == 1
            assert policy["global_allocator"] == "greedy" and policy["asynchronous"] is False
            assert policy["enable_factors"] is False and policy["local_state_cap"] == 4
            assert policy["ab_planner_enabled"] is False and policy["async_worker_enabled"] is False
            if edge == "start":
                assert snap["occupied_state_slots"] == snap["runtime_families"] == 0
            account = snap["budget_accounting"]
            assert account["state_to_factor_tokens"] == 128
            assert account["dominant_capacity_bytes"] == 272 * account["state_temporal_bytes_per_slot"]
            graph, ar = snap["prefill_graph"], snap["custom_all_reduce_v2"]
            assert graph["buckets"] == expected["buckets"]
            assert sorted(s["size"] for s in graph["shapes"]) == expected["buckets"]
            assert ar["class"] == "CustomAllReduceV2" and not ar["disabled"]
            assert ar["max_pull_size"] == expected["pull_mib"] * 1024**2
            assert ar["max_push_size"] == 1024**2 and ar["graph_inputs_registered"] > 0
            assert all(ar["config"][key]["two_shot_pull_threshold"] == expected["pull_mib"] * 1024**2
                       for key in ("eager", "graph"))
    warm = read(output / "execution_warmup.json")
    assert len(warm["rows"]) == 9 and warm["observation_disabled"] and warm["cache_flush_follows"]
    observed = batches((lane / "server/server.log").read_text())
    large = [row for row in observed if row["tokens"] > 4096]
    assert large and all(row["graph"] == (mode == "current") for row in large)
    save(output / "validation.json", dict(status="passed", arm=mode,
        state_capture=contract["state_capture"], requests=132,
        frozen_inputs=True, frozen_arrivals=True, diagnostic=False,
        metrics=acceptance.metrics(rows), graph_batches=observed))


async def run_trial(tag, parent, mode, state_capture):
    import run_custom_ar32_serving_acceptance as acceptance
    import run_factor_reclaim_minimal as driver

    contract = read(BASE / parent / "contract.json")
    if contract["state_capture"] != state_capture:
        raise ValueError("Child state capture does not match the parent contract")
    sources = {**contract["historical_manifest"], **contract["new_sources"]}
    stage.replay.check_manifest(sources)
    arrivals = stage.check_arrivals(contract)
    jobs = read(Path(contract["input"]))["jobs"]
    assert sha(Path(contract["input"])) == contract["input_sha256"]
    output = BASE / tag
    output.mkdir(exist_ok=False)
    selected = contract["templates"][mode]
    if selected["argv"][selected["argv"].index("--convreplay-state-capture") + 1] != state_capture:
        raise ValueError("Contract template state capture mismatch")
    save(output / "configuration.json", dict(model=contract["model"], tp=4, gpus=contract["gpus"],
        input=contract["input"], input_sha256=contract["input_sha256"], requests=132, rate=8,
        stage=contract["stage"], arm=mode, state_capture=state_capture,
        template=selected, sources=sources,
        engine=acceptance.paired.engine(), diagnostic=False))
    save(output / "arrival_contract.json", arrivals)
    serving, runner = driver.serving, driver.serving.runner
    save(output / "gpu_before.json", await driver.idle())
    serving.CHUNK_SIZE = 8192
    serving.SOURCE_HASHES = sources
    serving.ACTIVE_METHOD = "spc_state_only"
    serving.TEMPLATES["spc_state_only"] = HERE / "launch_spc_execution_replay.py"
    serving.template = lambda key: deepcopy(selected)
    old_send = runner.h.runner.send

    async def send(session, job, rid, *pos, **kwargs):
        if rid in ("warmup_lifecycle", "control_start", "control_stop"):
            job = serving.baseline.control_job(jobs)
        result = await old_send(session, job, rid, *pos, **kwargs)
        if rid == "warmup_lifecycle":
            await serving.warm.prime(session, output / "execution_warmup.json")
        if rid.startswith("life_state_"):
            result["source_original_index"] = job["source_original_index"]
        return result

    runner.launch, runner.h.runner.send, runner.OUT = serving.launch, send, output
    try:
        await asyncio.wait_for(runner.run("state", False, argparse.Namespace(
            requests=132, rate=8, only="plain", port_base=31900), jobs, arrivals["offsets"]), 1800)
    finally:
        save(output / "gpu_after.json", serving.gpu_snapshot())
    validate(output, mode, contract, jobs, arrivals["offsets"])
    stage.replay.check_manifest(sources)


def execute(output, contract):
    completed, restore_allowed = [], True
    before = stage.resource_snapshot()
    stage.require_idle(before)
    save(output / "resources_before.json", before)
    try:
        stage.replay.check_manifest(contract["new_sources"])
        for item in contract["replacements"]:
            stage.replay.replace_verified(Path(item["path"]), item["current_sha256"],
                                          Path(item["historical_source"]).read_bytes())
        for trial in contract["order"]:
            sources = {**contract["historical_manifest"], **contract["new_sources"]}
            stage.replay.check_manifest(sources)
            arrivals = stage.check_arrivals(contract)
            folder = Path(trial["folder"])
            command = [sys.executable, "-B", str(Path(__file__)), "--child", "--tag", folder.name,
                       "--parent", output.name, "--mode", trial["arm"],
                       "--state-capture", trial["state_capture"]]
            save(output / "status.json", dict(status="running", current=trial, completed=completed))
            save(output / f"{trial['arm']}_r{trial['round']}_command.json", dict(argv=command))
            print(f"BEGIN {trial['arm']} round{trial['round']}", flush=True)
            with (output / f"{trial['arm']}_r{trial['round']}.log").open("x") as log:
                code = stage.run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed ({code}): {folder}")
            validation = read(folder / "validation.json")
            assert validation["status"] == "passed" and not validation["diagnostic"]
            assert read(folder / "arrival_contract.json") == arrivals
            stage.check_arrivals(contract)
            stage.replay.check_manifest(sources)
            completed.append({**trial, "metrics": validation["metrics"]})
            save(output / f"resources_after_{trial['arm']}_r{trial['round']}.json", stage.resource_snapshot())
            print(f"DONE {trial['arm']} round{trial['round']}: "
                  f"{validation['metrics']['ttft_ms']['mean']:.3f} ms", flush=True)
        save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as exc:
        restore_allowed = not isinstance(exc, stage.OwnedCleanupError)
        save(output / "status.json", dict(status="failed", error=repr(exc), completed=completed))
        raise
    finally:
        if restore_allowed:
            receipt = stage.replay.restore_workspace(output)
        else:
            receipt = dict(all_restored=False, reason="Owned service cleanup failed; restore after stopping it")
            save(output / "workspace_restoration.json", receipt)
        save(output / "resources_after.json", stage.resource_snapshot())
        print(f"Workspace restored: {receipt['all_restored']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="spc_execution_replay_r1")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--mode", choices=("legacy", "current"))
    parser.add_argument("--state-capture", choices=STATE_CAPTURES)
    parser.add_argument("--parent")
    parser.add_argument("--restore-only", action="store_true")
    args = parser.parse_args()
    for name in (args.tag, args.parent):
        if name is not None and (Path(name).name != name or name in (".", "..")):
            parser.error("Single directory names required")
    if args.restore_only:
        stage.replay.restore_workspace(BASE / args.tag)
    elif args.child:
        if not args.parent or not args.mode:
            parser.error("Child requires --parent and --mode")
        contract = read(BASE / args.parent / "contract.json")
        state_capture = args.state_capture or contract["state_capture"]
        if state_capture != contract["state_capture"]:
            parser.error("Child state capture differs from contract")
        asyncio.run(run_trial(args.tag, args.parent, args.mode, state_capture))
    elif args.prepare_only:
        prepare(args.tag, args.state_capture or "exact", args.mode)
    else:
        output = BASE / args.tag
        if output.exists():
            assert read(output / "status.json")["status"] == "prepared", "Use a fresh tag"
            contract = read(output / "contract.json")
            if args.state_capture is not None and args.state_capture != contract["state_capture"]:
                parser.error("Requested state capture differs from prepared contract")
            if contract.get("checkpoint_verification", {}).get("action") == "verify":
                stage.verify_checkpoint(stage.CHECKPOINT, ROOT)
            else:
                for path in EXPERIMENTAL_CORE:
                    expected = contract["new_sources"][path]
                    if sha(Path(path)) != expected:
                        raise RuntimeError(f"Experimental source changed: {path}")
        else:
            output, contract = prepare(args.tag, args.state_capture or "exact", args.mode)
        execute(output, contract)


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    main()
