"""Fixed quality-comb matrix with periodic SPC planning and unchanged full Factor."""

import argparse
import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess

import run_quality_full_baseline as baseline


ROOT = baseline.ROOT
BASE = ROOT / "codex_coding/results/v0.1.20.62/quality_spc_periodic_272"
RATES = baseline.RATES
ROUNDS = baseline.ROUNDS
METHODS = baseline.METHODS
SEED = baseline.SEED
SHAPES = baseline.SHAPES
LAUNCH = baseline.LAUNCH
SOURCE = Path(__file__).resolve()
TEMPLATES = {
    method: baseline.BASE / f"rate32/{method}_r1/state_plain/server/launch.json"
    for method in METHODS
}
REFRESH = {
    "spc_state_only": dict(interval=8, warmup_requests=1,
                           group_refresh_requests="1,9,17,..."),
    "full_factor": dict(interval=8, warmup_requests=8,
                        group_refresh_requests="1..8,16,24,..."),
}
PORTS = {"spc_state_only": 31540, "full_factor": 31550}


def read_json(path):
    return baseline.read_json(path)


def template(method):
    payload = read_json(TEMPLATES[method])
    argv = payload["argv"]
    for flag, value in (("--convreplay-online-refresh-interval", "8"),
                        ("--convreplay-online-refresh-warmup-requests", "8")):
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != value:
            raise ValueError(f"Unexpected baseline launch template {flag}: {TEMPLATES[method]}")
    if argv[1] != str(LAUNCH):
        raise ValueError(f"Unexpected launch entrypoint: {TEMPLATES[method]}")
    return payload


def launch_argv(method, port):
    argv = list(template(method)["argv"])
    if argv.count("--port") != 1:
        raise ValueError("Expected one server port")
    argv[argv.index("--port") + 1] = str(port)
    argv[argv.index("--convreplay-online-refresh-warmup-requests") + 1] = str(
        REFRESH[method]["warmup_requests"])
    return argv


def actual_refresh(argv):
    result = {}
    for field, flag in (("interval", "--convreplay-online-refresh-interval"),
                        ("warmup_requests", "--convreplay-online-refresh-warmup-requests")):
        if argv.count(flag) != 1:
            raise ValueError(f"Expected exactly one {flag} in launch argv")
        result[field] = int(argv[argv.index(flag) + 1])
    return result


def method_options(method):
    return dict(baseline.method_options(method),
                refresh_interval=REFRESH[method]["interval"],
                refresh_warmup_requests=REFRESH[method]["warmup_requests"])


def schedule():
    return baseline.schedule()


def contract():
    result = baseline.contract()
    result.update(name="quality_spc_periodic_272", output=str(BASE),
                  methods={method: method_options(method) for method in METHODS},
                  planning_policy={
                      "spc_state_only": "Per-group snapshot refresh at 1,9,17,...; every request contributes to observations; pending and READY installs remain usable.",
                      "full_factor": "Original per-group 8-arrival warmup and interval-8 planning.",
                  })
    result["receipt"]["sources"][str(SOURCE.relative_to(ROOT))] = baseline.digest(SOURCE)
    result["receipt"]["launch_templates_sha256"] = {
        method: baseline.digest(TEMPLATES[method]) for method in METHODS
    }
    return result


def run_contract(point):
    method = point["method"]
    return dict(point=point, planning_policy=REFRESH[method], port=PORTS[method],
                expected_launch_refresh=actual_refresh(launch_argv(method, PORTS[method])),
                state_budget=method_options(method)["state_budget"],
                factor_capacity=method_options(method)["factor_capacity"],
                arrival_seed=SEED, warmup_shapes=[list(shape) for shape in SHAPES])


def check_completed(folder, jobs, offsets):
    baseline.check_completed(folder, jobs, offsets)
    name, round_number = folder.name.rsplit("_r", 1)
    method = name
    point = dict(rate=int(folder.parent.name.removeprefix("rate")),
                 round=int(round_number), method=method)
    baseline.verify_existing(folder / "run_contract.json", run_contract(point))
    receipt = read_json(folder / "state_plain/server/launch.json")
    argv = receipt["argv"]
    if argv != launch_argv(method, PORTS[method]):
        raise ValueError(f"Incorrect launch argv: {folder}")
    if receipt["actual_launch_refresh"] != actual_refresh(argv):
        raise ValueError(f"Incorrect launch refresh receipt: {folder}")
    environment = read_json(folder / "experiment_environment.json")["applied"]
    if any(receipt["environment"].get(key) != value for key, value in environment.items()):
        raise ValueError(f"Incorrect launch environment: {folder}")
    if receipt["environment"]["LIFECYCLE_OUTPUT"] != str(folder / "state_plain"):
        raise ValueError(f"Incorrect launch output: {folder}")
    expected = method_options(method)
    for rank in range(4):
        for edge in ("start", "stop"):
            snapshot = read_json(folder / f"state_plain/memory_rank{rank}_{edge}.json")
            if (snapshot["method"] != method
                    or snapshot["allocator"] != expected["global_allocator"]
                    or snapshot["asynchronous"] != expected["async_planner"]
                    or snapshot["budget_accounting"]["full_factor_raw_bytes"] !=
                    (32768 * snapshot["budget_accounting"]["factor_raw_bytes_per_token"]
                     if expected["full_factor"] else 0)):
                raise ValueError(f"Incorrect policy or Factor memory snapshot: {folder}")


def prepare(base=BASE):
    jobs = baseline.load_jobs()
    expected = contract()
    paths = {base / "configuration.json": expected}
    for rate in RATES:
        paths[base / f"rate{rate}/workload.json"] = dict(
            input=str(baseline.INPUT), input_sha256=expected["receipt"]["workload_sha256"],
            rate=rate, arrival_seed=SEED, jobs=jobs,
            offsets=baseline.offsets_for(rate, len(jobs)))
    if base.exists() and not (base / "configuration.json").is_file():
        unexpected = {entry.name for entry in base.iterdir()} - {"environment_before.json"}
        if unexpected:
            raise FileExistsError(f"Existing output without configuration: {base}: {sorted(unexpected)}")
    for path, value in paths.items():
        if path.exists():
            baseline.verify_existing(path, value)
    for point in schedule():
        folder = base / f"rate{point['rate']}" / f"{point['method']}_r{point['round']}"
        if folder.exists():
            try:
                check_completed(folder, jobs, baseline.offsets_for(point["rate"], len(jobs)))
            except (KeyError, IndexError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
                raise FileExistsError(f"Incomplete run, inspect without overwriting: {folder}") from exc
    for path, value in paths.items():
        if not path.exists():
            baseline.save_new(path, value)
    return jobs


@contextmanager
def patched_launch(runner):
    original = runner.launch
    runner.launch = launch
    try:
        yield
    finally:
        runner.launch = original


def launch(folder, lane, profile, args):
    """Build the real launch argv before spawning; the receipt records those exact args."""
    import run_execution_warmup as warm

    runner = warm.runner
    method = os.environ["FACTOR_MEMORY_METHOD"]
    if lane != "state" or profile or args.only != "plain" or args.full_factor != (method == "full_factor"):
        raise ValueError("Unexpected periodic-baseline lane")
    argv = launch_argv(method, runner.h.runner.PORT)
    folder.mkdir(parents=True, exist_ok=False)
    source = template(method)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CONVREPLAY_", "DEFERIX_", "SGLANG_", "GDN_PROBE_"))}
    # Only inherit the original launch's host settings, never its old output directory.
    env.update({key: source["environment"][key] for key in
                ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "PYTHONPATH", "TRITON_CACHE_DIR")})
    env.update(LIFECYCLE_OUTPUT=str(folder.parent), LIFECYCLE_INSTRUMENT="0",
               LIFECYCLE_REQUESTS=str(args.requests), LIFECYCLE_NSYS="0",
               PYTHONDONTWRITEBYTECODE="1", FULL_FACTOR_RESTORE="direct",
               FULL_FACTOR_SKIP_LEGACY_INSTALL="1",
               FULL_FACTOR_PROFILE=str(int(args.full_factor)),
               FULL_FACTOR_COLD_TRACE="0", FULL_FACTOR_BATCH_REUSE="0",
               LIFECYCLE_TRACE_CONTINUOUS="1")
    env["PATH"] = "/home/wuhang/miniconda3/envs/cachem/bin:" + env.get("PATH", "")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", runner.h.runner.PORT))
    with (folder / "server.log").open("x") as log:
        process = subprocess.Popen(argv, cwd=ROOT / "main_lib/sglang", env=env,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    previous = ROOT / "codex_coding/src/v0.1.20.61"
    runner.h.runner.save(folder / "launch.json", dict(
        argv=argv, actual_launch_refresh=actual_refresh(argv),
        pid=process.pid, head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip(),
        profile=False, diff=subprocess.check_output(
            ["git", "diff"], cwd=ROOT / "main_lib/sglang", text=True),
        ab_source=(ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_ab_planner.py").read_text()
        if args.ab_cost_path else None,
        async_source=(ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_async_planner.py").read_text()
        if args.async_planner else None,
        full_factor_source=(previous / "full_factor_cache.py").read_text() if args.full_factor else None,
        factor_reclaim_source=(previous / "factor_reclaim_policy.py").read_text() if args.full_factor else None,
        factor_reclaim_config={key: env.get(key) for key in ("FULL_FACTOR_CAPACITY", "FULL_FACTOR_EVICTION")},
        token_restore_source=(previous / "token_restore_probe.py").read_text() if args.full_factor else None,
        environment={key: env[key] for key in (
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "PYTHONPATH", "TRITON_CACHE_DIR",
            "LIFECYCLE_OUTPUT", "LIFECYCLE_INSTRUMENT", "LIFECYCLE_REQUESTS", "LIFECYCLE_NSYS",
            "FULL_FACTOR_RESTORE", "FULL_FACTOR_PROFILE", "FULL_FACTOR_COLD_TRACE",
            "FULL_FACTOR_BATCH_REUSE", "LIFECYCLE_TRACE_CONTINUOUS", "FULL_FACTOR_SKIP_LEGACY_INSTALL",
            *baseline.COMMON_ENV, "FACTOR_MEMORY_METHOD")},
    ))
    return process


async def execute(base, jobs, rates, rounds):
    import run_execution_warmup as warm
    import run_memory_comparison as memory

    runner = warm.runner
    original_send = runner.h.runner.send
    original_out = runner.OUT
    for point in schedule():
        rate, repeat, method = point["rate"], point["round"], point["method"]
        if rate not in rates or repeat not in rounds:
            continue
        folder = base / f"rate{rate}" / f"{method}_r{repeat}"
        if folder.exists():
            print("SKIP completed", folder, flush=True)
            continue
        offsets = read_json(base / f"rate{rate}/workload.json")["offsets"]
        options = method_options(method)
        full = options["full_factor"]
        args = argparse.Namespace(requests=len(jobs), rate=rate, only="plain",
                                  ab_cost_path=options["ab_cost_path"],
                                  async_planner=options["async_planner"],
                                  global_allocator=options["global_allocator"],
                                  state_budget=options["state_budget"], full_factor=full,
                                  full_factor_restore="direct", skip_legacy_install=True,
                                  head_weight_cache=False, reuse_batch_restore=False,
                                  ingress_overlap=False, max_prefill_tokens=4096,
                                  full_factor_profile=full, cold_factor_trace=False,
                                  continuous_trace=True, port_base=PORTS[method],
                                  launch_entrypoint=LAUNCH)

        async def send(session, job, rid, *positional, **kwargs):
            if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                job = baseline.control_job(jobs)
            result = await original_send(session, job, rid, *positional, **kwargs)
            if rid == "warmup_lifecycle":
                await warm.prime(session, folder / "execution_warmup.json")
            elif rid in ("control_start", "control_stop"):
                samples = [row for row in memory.smi() if row["index"] in (4, 5, 6, 7)]
                if sorted(row["index"] for row in samples) != [4, 5, 6, 7]:
                    raise ValueError("Expected exactly GPUs 4-7 in NVML snapshot")
                baseline.save_new(folder / f"nvidia_smi_{rid}.json", samples)
            return result

        folder.mkdir(parents=True, exist_ok=False)
        baseline.save_new(folder / "run_contract.json", run_contract(point))
        with baseline.clean_environment(method) as environment:
            baseline.save_new(folder / "experiment_environment.json", environment)
            runner.OUT = folder
            runner.h.runner.send = send
            print("BEGIN", folder, flush=True)
            try:
                with patched_launch(runner):
                    await runner.run("state", False, args, jobs, offsets)
            finally:
                runner.OUT = original_out
                runner.h.runner.send = original_send
        check_completed(folder, jobs, offsets)
        print("DONE", folder, flush=True)


def parse_args(argv=None):
    return baseline.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    jobs = prepare()
    print("CONTRACT", BASE, "runs", len(schedule()), "selected",
          sum(p["rate"] in args.rates and p["round"] in args.rounds for p in schedule()),
          flush=True)
    if not args.dry_run:
        asyncio.run(execute(BASE, jobs, args.rates, args.rounds))


if __name__ == "__main__":
    main()
