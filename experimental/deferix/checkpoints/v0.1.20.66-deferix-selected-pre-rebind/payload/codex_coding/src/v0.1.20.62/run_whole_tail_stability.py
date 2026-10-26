"""Two counterbalanced whole/tail8 pairs on the frozen current serving base."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
from pathlib import Path
import socket
import sys

sys.dont_write_bytecode = True
import run_whole_common_serving as common
import analyze_factor_reclaim_minimal as raw
from analyze_tree_factor_serving import audit_server_log
from analyze_demand_posterior_serving import launch_identity
from analyze_tail_headroom_serving import headroom_audit

HERE, ROOT, RESULTS = common.HERE, common.ROOT, common.RESULTS
HISTORY = RESULTS / "whole_common_plain_r1"
LAUNCHER = HERE / "launch_reclaim_strategy_confirmation.py"
read, sha, save = common.read, common.sha, common.save
SEQUENCE = ("whole", "tail8", "tail8", "whole")
POLICIES = {"whole": (False, 0), "tail8": (True, 8)}


def lanes():
    return [dict(arm=f"full_factor_stability_{i}_{policy}", policy=policy,
                 round=i//2+1, port=31400+i*10) for i, policy in enumerate(SEQUENCE)]


def template(old, sources, lane):
    receipt = deepcopy(old["launch_templates"]["full_factor_common_0_baseline"])
    argv = receipt["argv"]
    argv[1] = str(LAUNCHER)
    argv[argv.index("--port")+1] = str(lane["port"])
    index = argv.index("--whole-common-mode")
    assert argv[index+1] == "baseline"
    argv[index:index+2] = ["--reclaim-policy", lane["policy"]]
    assert argv[argv.index("--random-seed")+1] == "42"
    receipt["experiment_sources"] = sources
    return receipt


def method(old, policy):
    enabled, headroom = POLICIES[policy]
    return dict(old["methods"]["full_factor_common_0_baseline"],
                tail_reclaim_enabled=enabled, tail_reclaim_headroom_pages=headroom)


def verify(base, live=True):
    config, old = read(base / "configuration.json"), read(HISTORY / "configuration.json")
    assert config["reference_sha256"] == sha(HISTORY / "configuration.json")
    assert config["lanes"] == lanes() and config["phase"] == "plain"
    assert config["serial_order"] == [l["arm"] for l in lanes()]
    for field in ("model", "tp", "gpus", "requests", "rate", "arrival_seed", "input",
                  "input_sha256", "prefill_cost", "restore_cost", "lane_timeout_seconds"):
        assert config[field] == old[field], field
    assert sha(Path(config["input"])) == config["input_sha256"]
    assert (base / "arrival_contract.json").read_bytes() == (HISTORY / "arrival_contract.json").read_bytes()
    manifest = read(base / "source_manifest.json")
    assert set(manifest) == set(config["source_hashes"])
    for path, entry in manifest.items():
        assert sha(base / entry["snapshot"]) == entry["sha256"] == config["source_hashes"][path]
        if live:
            assert sha(Path(path)) == entry["sha256"], path
    for lane in lanes():
        assert config["launch_templates"][lane["arm"]] == template(old, config["source_hashes"], lane)
        assert config["methods"][lane["arm"]] == method(old, lane["policy"])
    assert (config["requests"], config["rate"], config["arrival_seed"], config["gpus"]) == (132, 8, 25402, [4,5,6,7])
    if live:
        assert common.verify_engine() == config["engine_head"]
    jobs = read(Path(config["input"]))["jobs"]
    arrival = read(base / "arrival_contract.json")
    assert arrival["seed"] == 25402 and len(jobs) == len(arrival["offsets"]) == 132
    return config, jobs, arrival["offsets"]


def prepare(base):
    if base.exists():
        raise FileExistsError(base)
    old = read(HISTORY / "configuration.json")
    paths = set(old["source_hashes"]) | {str(Path(__file__).resolve()), str(HERE / "test_whole_tail_stability.py")}
    payloads = {p: Path(p).read_bytes() for p in sorted(paths)}
    hashes = {p: hashlib.sha256(data).hexdigest() for p, data in payloads.items()}
    assert all(hashes[p] == digest for p, digest in old["source_hashes"].items()), "Current serving sources changed"
    order = lanes()
    config = deepcopy(old)
    config.update(name=base.name, phase="plain", lanes=order, rounds=2,
        engine_head=common.verify_engine(), reference=str(HISTORY), reference_sha256=sha(HISTORY/"configuration.json"),
        source_hashes=hashes, methods={l["arm"]: method(old,l["policy"]) for l in order},
        launch_templates={l["arm"]: template(old,hashes,l) for l in order},
        serial_order=[l["arm"] for l in order], selected_arms=[l["arm"] for l in order],
        ports={l["arm"]:l["port"] for l in order},
        experiment_contract=dict(
            primary="paired mean TTFT differences in both rounds; report inconsistency without extending the matrix",
            secondary=["p50", "p99", "goodput", "output IDs", "prefill/replay tokens", "plan placements", "reclaim costs"],
            policy_scope="whole versus tail enabled with headroom8; sequential selection and diagnostics unchanged",
            order=list(SEQUENCE), seed_scope="same frozen workload and seed25402 arrivals; server seed42",
            unchanged="runtime source, model, GPUs, arrival schedule, budget, warmup, planner and cost calibration",
            precision_certified=False, runtime_optimization=False))
    base.mkdir(parents=True)
    (base / "source_snapshots").mkdir()
    manifest = {}
    for path, data in payloads.items():
        relative = "source_snapshots/" + hashes[path]
        target = base / relative
        if not target.exists():
            target.write_bytes(data)
        manifest[path] = dict(snapshot=relative, sha256=hashes[path])
    save(base / "configuration.json", config)
    save(base / "source_manifest.json", manifest)
    (base / "arrival_contract.json").write_bytes((HISTORY / "arrival_contract.json").read_bytes())
    verify(base)
    print("PREPARED", base, flush=True)


def validate_lane(base, config, lane, jobs, offsets):
    arm = lane["arm"]
    run, rows = raw.analyze(base, arm, config["methods"][arm], jobs, offsets)
    audit_server_log(run)
    assert rows is not None and not run["server_errors"], run["issues"] or run["server_errors"]
    assert launch_identity(run["launch"]) == launch_identity(config["launch_templates"][arm])
    path = Path(run["path"])
    assert run["launch"]["environment"]["LIFECYCLE_OUTPUT"] == str(path)
    warm = read(path.parent / "execution_warmup.json")
    assert warm["shapes"] == [[1,1024],*[ [b,128] for b in range(1,9)]]
    enabled, headroom = POLICIES[lane["policy"]]
    traces = []
    for edge, snapshots in run["memory"].items():
        assert len(snapshots) == 4
        for snapshot in snapshots:
            factor = snapshot["full_factor"]
            headroom_audit(factor, enabled, stopped=edge == "stop")
            assert factor["tail_reclaim_headroom_pages"] == headroom
            assert factor["tail_reclaim_stats"]["page_count_mismatches"] == 0
            assert factor["tail_reclaim_stats"]["execution_rejections"] == 0
            if edge == "stop":
                assert snapshot["shared_storage"]["ownership"]["reader_refs"] == 0
                assert factor["chunk_continuations"] == 0
                assert not factor["tail_reclaim_trace"]["dropped"], "Trace truncated; cannot certify all actions"
                if enabled:
                    assert factor["tail_reclaim_stats"]["trims"] > 0, "Tail mode was never exercised"
                else:
                    assert all(v == 0 for v in factor["tail_reclaim_stats"].values())
                traces.append(factor["tail_reclaim_trace"])
    assert len(traces) == 4 and all(t == traces[0] for t in traces), "TP actions differ"
    assert not list(path.glob("whole_common_profile_rank*.json"))
    return dict(status="passed", policy=lane["policy"], round=lane["round"], run=run)


async def run(base):
    import run_factor_reclaim_minimal as driver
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
            folder = base / "rate8" / (arm+"_r1")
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
            print("BEGIN", lane, flush=True)
            try:
                await asyncio.wait_for(runner.run("state", False, argparse.Namespace(
                    requests=132, rate=8, only="plain", port_base=lane["port"]), jobs, offsets),
                    config["lane_timeout_seconds"])
                driver.validate(folder, jobs, offsets, arm)
                result = validate_lane(base, config, lane, jobs, offsets)
                save(folder / "stability_validation.json", result)
                print("DONE", arm, result["run"]["metrics"], flush=True)
            except BaseException as error:
                save(folder / "stability_failure.json", dict(error=repr(error)))
                raise
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                save(folder / "gpu_after.json", serving.gpu_snapshot())
        save(base / "run_completed.json", dict(status="completed", lanes=4, requests=528))
        print("COMPLETE", base, flush=True)
    finally:
        serving.template, serving.ACTIVE_METHOD = old_template, old_active
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="whole_tail_stability_r1")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--prepare-only", action="store_true")
    operation.add_argument("--run-prepared", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        raise ValueError("Invalid tag")
    base = RESULTS / args.tag
    if args.prepare_only:
        prepare(base)
    else:
        asyncio.run(run(base))
