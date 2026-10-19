"""Stage one: three interleaved SPC/accepted-Factor trials with guarded replay."""

import argparse
import asyncio
from copy import deepcopy
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

import reproduce_accepted_coverage as replay
from restore_deferix_checkpoint import verify_checkpoint

HERE, ROOT, BASE = replay.HERE, replay.ROOT, replay.BASE
CHECKPOINT = ROOT / "main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-coverage-summary"
HISTORY = replay.HISTORY
SPC_TEMPLATE = BASE / "quality_spc_periodic_272/rate8/spc_state_only_r1/state_plain/server/launch.json"
ORDER = (("spc", 1), ("full", 1), ("full", 2), ("spc", 2), ("spc", 3), ("full", 3))
BUCKETS = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192]
read, save, sha = replay.read, replay.save, replay.sha


class OwnedCleanupError(RuntimeError):
    pass


def value(argv, flag):
    return argv[argv.index(flag) + 1]


def resource_snapshot():
    return dict(
        load_average=list(os.getloadavg()),
        gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True),
        processes=subprocess.check_output(["ps", "-eo", "pid,comm,pcpu,pmem", "--sort=-pcpu"],
                                          text=True).splitlines()[:25])


def require_idle(snapshot):
    rows = [list(map(int, line.split(","))) for line in snapshot["gpu"].splitlines()]
    selected = [row for row in rows if row[0] in (4, 5, 6, 7)]
    if len(selected) != 4 or any(memory > 512 or utilization for _, memory, utilization in selected):
        raise RuntimeError(f"GPUs4-7 not idle; no sources replaced: {selected}")


def run_owned_child(command, log):
    """Track owned descendants even when a child exits without its cleanup handler."""
    import psutil

    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    parent = psutil.Process(process.pid)
    owned = {parent.pid: parent}
    try:
        while True:
            for owner in list(owned.values()):
                try:
                    for child in owner.children(recursive=True):
                        owned[child.pid] = child
                except psutil.NoSuchProcess:
                    pass
            try:
                return process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
    finally:
        for owner in list(owned.values()):
            try:
                for child in owner.children(recursive=True):
                    owned[child.pid] = child
            except psutil.NoSuchProcess:
                pass
        for owner in owned.values():
            try:
                owner.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(list(owned.values()), timeout=10)
        for owner in alive:
            try:
                owner.kill()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(alive, timeout=10)
        process.wait()
        if any(owner.is_running() and owner.status() != psutil.STATUS_ZOMBIE for owner in alive):
            raise OwnedCleanupError("Owned serving descendants failed to stop; preserve active source files")


def check_arrivals(contract):
    for path, expected in contract["arrival_sources"].items():
        assert sha(Path(path)) == expected, f"Arrival source drift: {path}"
    frozen = read(Path(contract["arrivals"]))
    assert frozen == read(BASE / "batch_bucket_probe_r3/arrival_contract.json")
    return frozen


def spc_template():
    old = read(SPC_TEMPLATE)
    template = dict(argv=list(old["argv"]), environment=dict(old["environment"]))
    argv = template["argv"]
    assert value(argv, "--convreplay-online-refresh-warmup-requests") == "1"
    assert value(argv, "--convreplay-online-refresh-interval") == "8"
    assert value(argv, "--convreplay-online-global-allocator") == "greedy"
    assert value(argv, "--convreplay-materialized-state-capacity") == "272"
    assert value(argv, "--convreplay-online-cache-budget") == "272"
    assert "--convreplay-online-async-planner" not in argv
    assert "--convreplay-online-ab-cost-path" not in argv
    assert "--convreplay-full-factor-token-capacity" not in argv
    argv[1] = str(HERE / "launch_stage1_spc.py")
    for flag, setting in (("--port", "31900"), ("--chunked-prefill-size", "8192"),
                          ("--max-prefill-tokens", "8192")):
        argv[argv.index(flag) + 1] = setting
    start = argv.index("--cuda-graph-bs-prefill")
    end = start + 1
    while end < len(argv) and not argv[end].startswith("--"):
        end += 1
    del argv[start:end]
    argv.extend(["--prefill-graph-cap", "8192"])
    template["environment"].update(LIFECYCLE_REQUESTS="132", PYTHONDONTWRITEBYTECODE="1")
    return template


def verify_common_templates(full, spc):
    flags = ("--model-path", "--tp-size", "--max-running-requests", "--max-mamba-cache-size",
             "--max-total-tokens", "--chunked-prefill-size", "--mem-fraction-static",
             "--linear-attn-decode-backend", "--linear-attn-prefill-backend", "--random-seed",
             "--cuda-graph-backend-prefill", "--max-prefill-tokens", "--prefill-max-requests",
             "--convreplay-multi-state-capture-kmax", "--stream-interval")
    for flag in flags:
        assert value(full["argv"], flag) == value(spc["argv"], flag), flag
    toggles = ("--disable-overlap-schedule", "--disable-decode-cuda-graph", "--enable-fp32-lm-head",
               "--enable-prefill-moe-padding-mask", "--enable-prefill-gdn-graph",
               "--enable-prefill-state-capture-graph", "--enable-prefill-mha-graph",
               "--enable-convreplay-transfer-graph", "--skip-server-warmup")
    for flag in toggles:
        assert flag in full["argv"] and flag in spc["argv"], flag
    for key in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MEMORY_LOCAL_CAP", "TRITON_CACHE_DIR"):
        assert full["environment"][key] == spc["environment"][key], key


def prepare(tag):
    verified = verify_checkpoint(CHECKPOINT, ROOT)
    historical = read(HISTORY / "configuration.json")
    replacements = []
    for name, expected in historical["sources"].items():
        path = Path(name)
        actual = sha(path)
        if actual == expected:
            continue
        assert path.parent == HERE and path.name in replay.REPLACEABLE, f"Unexpected drift: {path}"
        frozen = CHECKPOINT / "payload" / path.relative_to(ROOT)
        assert sha(frozen) == expected
        replacements.append(dict(path=name, current_sha256=actual, historical_sha256=expected,
                                 historical_source=str(frozen)))
    full, spc = historical["template"], spc_template()
    verify_common_templates(full, spc)
    additions = [Path(__file__), HERE / "launch_stage1_spc.py", SPC_TEMPLATE,
                 HERE / "reproduce_accepted_coverage.py", HERE / "restore_deferix_checkpoint.py"]
    new_sources = {str(path): sha(path) for path in additions}
    arrivals = HISTORY / "arrival_contract.json"
    full_arrivals = BASE / "batch_bucket_probe_r3/arrival_contract.json"
    assert read(arrivals) == read(full_arrivals)
    contract = dict(stage=1, tag=tag, checkpoint=str(CHECKPOINT), checkpoint_verification=verified,
        historical_accepted=str(HISTORY), historical_exact_replay=str(BASE / "accepted_coverage_exact_replay_r1"),
        historical_manifest=historical["sources"], replacements=replacements, new_sources=new_sources,
        input=historical["input"], input_sha256=historical["input_sha256"],
        arrivals=str(arrivals), arrivals_sha256=sha(arrivals),
        arrival_sources={str(path): sha(path) for path in (arrivals, full_arrivals)},
        templates=dict(full=full, spc=spc), buckets=BUCKETS, rounds=3, requests=132, rate=8,
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7], server_seed=42, arrival_seed=25402,
        order=[dict(arm=arm, round=repeat, folder=str(BASE / f"{tag}_{arm}_r{repeat}"))
               for arm, repeat in ORDER],
        scope="Execution alignment only; accepted Full source and SPC policy unchanged; no optimization or profiling",
        limits=["Nominal272-State dominant budget, auxiliary memory not byte matched.",
                "Three serial runs per method, not whole-machine exclusivity or full numerical certification.",
                "Dynamic batching and async Full planner may change work; report outputs and work separately."])
    for key in os.environ:
        if key.startswith(("DEFERIX_", "SGLANG_", "GDN_PROBE_")):
            raise RuntimeError(f"Unexpected experiment environment: {key}")
    output = BASE / tag
    output.mkdir(exist_ok=False)
    (output / "current_sources").mkdir()
    for item in replacements:
        path = Path(item["path"])
        data = path.read_bytes()
        assert replay.sha_bytes(data) == item["current_sha256"]
        (output / "current_sources" / path.name).write_bytes(data)
    for item in contract["order"]:
        if Path(item["folder"]).exists():
            raise FileExistsError(item["folder"])
    save(output / "contract.json", contract)
    save(output / "status.json", dict(status="prepared", completed=[]))
    print(f"Prepared {output}; six serial trials; {len(replacements)} guarded source replacements", flush=True)
    return output, contract


def validate_spc(output, jobs, offsets):
    import run_custom_ar32_serving_acceptance as acceptance
    from run_prefill8192_serving import batches

    lane = output / "state_plain"
    assert read(lane / "status.json") == dict(status="completed", requests=132)
    rows = read(lane / "requests.json")
    assert len(rows) == len(jobs) == len(offsets) == 132
    for row, job, offset in zip(rows, jobs, offsets):
        acceptance.validate_row(row, job, offset)
    assert len(read(output / "execution_warmup.json")["rows"]) == 9
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = read(lane / f"memory_rank{rank}_{edge}.json")
            assert snap["rank"] == rank and snap["method"] == "spc_state_only"
            assert snap["state_capacity"] == 272 and snap["kv_token_capacity"] == 524288
            assert snap["local_state_cap"] == 4 and snap["full_factor"] is None
            assert snap["allocator"] == "greedy" and snap["asynchronous"] is False
            account = snap["budget_accounting"]
            assert account["state_to_factor_tokens"] == 128
            assert account["dominant_capacity_bytes"] == 272 * account["state_temporal_bytes_per_slot"]
            graph, ar = snap["prefill_graph"], snap["custom_all_reduce_v2"]
            assert graph["buckets"] == BUCKETS
            assert sorted(shape["size"] for shape in graph["shapes"]) == BUCKETS
            assert ar["class"] == "CustomAllReduceV2" and not ar["disabled"]
            assert ar["max_pull_size"] == 32 * 1024 * 1024 and ar["graph_inputs_registered"] > 0
            assert all(ar["config"][mode]["two_shot_pull_threshold"] == 32 * 1024 * 1024
                       for mode in ("eager", "graph"))
    observed = batches((lane / "server/server.log").read_text())
    assert observed and any(row["tokens"] > 4096 for row in observed)
    assert all(row["graph"] for row in observed if row["tokens"] > 4096)
    save(output / "validation.json", dict(status="passed", arm="spc", requests=132,
        frozen_inputs=True, frozen_arrivals=True, diagnostic=False,
        metrics=acceptance.metrics(rows), graph_batches=observed))


async def spc_child(tag, parent):
    import run_custom_ar32_serving_acceptance as acceptance
    import run_factor_reclaim_minimal as driver

    contract = read(BASE / parent / "contract.json")
    replay.check_manifest(contract["historical_manifest"])
    replay.check_manifest(contract["new_sources"])
    output = BASE / tag
    output.mkdir(exist_ok=False)
    source = Path(contract["input"])
    assert sha(source) == contract["input_sha256"]
    jobs = read(source)["jobs"]
    arrivals = check_arrivals(contract)
    offsets = arrivals["offsets"]
    sources = {**contract["historical_manifest"], **contract["new_sources"]}
    template = contract["templates"]["spc"]
    save(output / "configuration.json", dict(model=contract["model"], tp=4, gpus=contract["gpus"],
        input=str(source), input_sha256=sha(source), requests=132, rate=8, stage=1, arm="spc",
        template=template, sources=sources, engine=acceptance.paired.engine(), diagnostic=False))
    save(output / "arrival_contract.json", arrivals)
    serving, runner = driver.serving, driver.serving.runner
    save(output / "gpu_before.json", await driver.idle())
    serving.CHUNK_SIZE = 8192
    serving.SOURCE_HASHES = sources
    serving.ACTIVE_METHOD = "spc_state_only"
    serving.TEMPLATES["spc_state_only"] = HERE / "launch_stage1_spc.py"
    serving.template = lambda key: deepcopy(template)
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
            requests=132, rate=8, only="plain", port_base=31900), jobs, offsets), 1800)
    finally:
        save(output / "gpu_after.json", serving.gpu_snapshot())
    validate_spc(output, jobs, offsets)
    replay.check_manifest(sources)


def execute(output, contract):
    completed = []
    restore_allowed = True
    before = resource_snapshot()
    require_idle(before)
    save(output / "resources_before.json", before)
    try:
        replay.check_manifest(contract["new_sources"])
        for item in contract["replacements"]:
            replay.replace_verified(Path(item["path"]), item["current_sha256"],
                                    Path(item["historical_source"]).read_bytes())
        replay.check_manifest(contract["historical_manifest"])
        for trial in contract["order"]:
            replay.check_manifest(contract["historical_manifest"])
            replay.check_manifest(contract["new_sources"])
            arrivals = check_arrivals(contract)
            folder = Path(trial["folder"])
            if trial["arm"] == "full":
                command = [sys.executable, "-B", str(HERE / "run_focused_tail.py"), "--management",
                           "--no-observer", "--tree-facts", "on", "--coverage-summary", "on", "--tag", folder.name]
            else:
                command = [sys.executable, "-B", str(Path(__file__)), "--spc-child", "--tag", folder.name,
                           "--parent", output.name]
            save(output / "status.json", dict(status="running", current=trial, completed=completed))
            print(f"BEGIN {trial['arm']} round{trial['round']}: {shlex.join(command)}", flush=True)
            with (output / f"{trial['arm']}_r{trial['round']}.log").open("x") as log:
                code = run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed ({code}); evidence retained: {folder}")
            validation = read(folder / "validation.json")
            assert validation["status"] == "passed" and not validation["diagnostic"]
            assert read(folder / "arrival_contract.json") == arrivals
            check_arrivals(contract)
            if trial["arm"] == "full":
                current = read(folder / "configuration.json")
                historical = read(HISTORY / "configuration.json")
                assert current["template"] == historical["template"]
                assert current["sources"] == historical["sources"]
            save(output / f"resources_after_{trial['arm']}_r{trial['round']}.json", resource_snapshot())
            replay.check_manifest(contract["historical_manifest"])
            completed.append({**trial, "metrics": validation["metrics"]})
            print(f"DONE {trial['arm']} round{trial['round']}: mean TTFT "
                  f"{validation['metrics']['ttft_ms']['mean']:.3f} ms", flush=True)
        save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as exc:
        restore_allowed = not isinstance(exc, OwnedCleanupError)
        save(output / "status.json", dict(status="failed", error=repr(exc), completed=completed))
        raise
    finally:
        if restore_allowed:
            receipt = replay.restore_workspace(output)
        else:
            receipt = dict(all_restored=False, reason="Owned service cleanup failed; restore after stopping it")
            save(output / "workspace_restoration.json", receipt)
        save(output / "resources_after.json", resource_snapshot())
        print(f"Workspace restored: {receipt['all_restored']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="stage1_fair_baseline_r1")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--spc-child", action="store_true")
    parser.add_argument("--parent")
    parser.add_argument("--restore-only", action="store_true")
    args = parser.parse_args()
    for name in (args.tag, args.parent):
        if name is not None and (Path(name).name != name or name in (".", "..")):
            parser.error("Single directory names required")
    if args.restore_only:
        replay.restore_workspace(BASE / args.tag)
    elif args.spc_child:
        if not args.parent:
            parser.error("--spc-child requires --parent")
        asyncio.run(spc_child(args.tag, args.parent))
    elif args.prepare_only:
        prepare(args.tag)
    else:
        output = BASE / args.tag
        if output.exists():
            assert read(output / "status.json")["status"] == "prepared", "Use a fresh tag"
            contract = read(output / "contract.json")
            verify_checkpoint(CHECKPOINT, ROOT)
        else:
            output, contract = prepare(args.tag)
        execute(output, contract)


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    main()
