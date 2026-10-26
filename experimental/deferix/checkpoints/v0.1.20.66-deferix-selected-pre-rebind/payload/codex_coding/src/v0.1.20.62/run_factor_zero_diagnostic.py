"""Diagnostic-only replay of cost32768_r3; GPU execution belongs to the main agent."""

import argparse
import asyncio
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import run_factor_cost_reclaim as cost_runner
from analyze_toolmind_four_family import FIELDS, check, read, sha
from analyze_factor_reclaim_minimal import JOB_SHA256

previous = cost_runner.previous
serving = previous.serving
ROOT, HERE = previous.ROOT, previous.HERE
HISTORICAL = ROOT / "codex_coding/results/v0.1.20.62/cost32768_r3"
BASE = HISTORICAL.with_name("factor_zero_online_r1")
ARMS = ("full_factor_cost",)
PORTS = {ARMS[0]: 32860}
LAUNCH = HERE / "launch_factor_zero_diagnostic.py"
DIAGNOSTIC_NAMES = (
    "factor_zero_classifier.py", "factor_zero_route_audit.py",
    "factor_reclaim_zero_classifier.py", "factor_reclaim_route_audit.py",
    "factor_zero_capture.py", "launch_factor_zero_diagnostic.py",
    "run_factor_zero_diagnostic.py", "analyze_factor_zero_diagnostic.py",
)


def engine_guard(config):
    return cost_runner.engine_guard(config)


def sources_guard(sources):
    for path, digest in sources.items():
        check(sha(Path(path)) == digest,
              f"Frozen cost32768_r3/diagnostic source changed: {path}; no policy changes allowed")


def baseline_contract():
    old = read(HISTORICAL / "configuration.json")
    check(old["name"] == "cost32768_r3", "Wrong source run")
    check((old["model"], old["tp"], old["gpus"], old["requests"], old["rate"],
           old["rounds"], old["arrival_seed"], old["state_equivalent_budget"],
           old["factor_token_capacity"]) ==
          ("Qwen3.5-35B-A3B", 4, [4, 5, 6, 7], 132, 8, 1, 25402, 272, 32768),
          "Wrong fixed model/workload/capacity contract")
    spec = old["methods"][ARMS[0]]
    check((spec["state_budget"], spec["factor_capacity"], spec["reclaim_strategy"],
           spec["factor_memory_method"]) == (16, 32768, "cost", "full_factor"),
          "Wrong full-factor cost policy")
    engine_guard(old)
    sources_guard(old["source_hashes"])
    payload = read(Path(old["input"]))
    check(sha(Path(old["input"])) == old["input_sha256"], "Frozen input changed")
    check(payload["contract"] == old["workload_contract"], "Workload contract changed")
    jobs = payload["jobs"]
    digest = hashlib.sha256(json.dumps(jobs, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    check(digest == payload["contract"]["tokens_sha256"] == JOB_SHA256,
          "Original job/input token hash changed")
    originals = serving.load_jobs()
    check(len(jobs) == 132 and [j["original_index"] for j in jobs] == list(range(132)),
          "Wrong original workload order/count")
    for job in jobs:
        origin = originals[job["source_original_index"]]
        check(all(job[key] == origin[key] for key in ("tokens", *FIELDS[2:])),
              "Original input tokens/metadata changed")
    arrival = read(HISTORICAL / "arrival_contract.json")
    offsets = serving.baseline.offsets_for(8, 132)
    check(arrival == dict(input=old["input"], rate=8, seed=25402, offsets=offsets),
          "Original arrival contract changed")
    check(old["warmup_shapes"] == [list(s) for s in serving.warm.SHAPES],
          "Original execution warmup shapes changed")
    return old, payload, arrival


def diagnostic_sources():
    paths = {HERE / name for name in DIAGNOSTIC_NAMES}
    paths.update(HERE.glob("factor_zero*.py"))
    return {str(path): sha(path) for path in sorted(paths) if path.is_file()}


def prepare(args):
    old, payload, arrival = baseline_contract()
    diagnostic = diagnostic_sources()
    sources = dict(old["source_hashes"], **diagnostic)
    check(all(sources[p] == h for p, h in old["source_hashes"].items()),
          "Diagnostic sources cannot replace existing policy sources")
    receipt = deepcopy(old["launch_templates"][ARMS[0]])
    receipt["argv"][1] = str(LAUNCH)
    receipt["environment"]["FACTOR_ZERO_DIAGNOSTIC"] = "1"
    receipt["experiment_sources"] = sources
    config = deepcopy(old)
    # Retain the full cost algorithm and all calibrations; change only diagnostics.
    config.update(name=args.tag, diagnostic_only=True, performance_comparable=False,
        methods={ARMS[0]: deepcopy(old["methods"][ARMS[0]])},
        launch_templates={ARMS[0]: receipt}, source_hashes=sources,
        original_source_hashes=deepcopy(old["source_hashes"]),
        diagnostic_source_hashes=diagnostic,
        diagnostic_files_missing=[name for name in DIAGNOSTIC_NAMES if not (HERE / name).is_file()],
        selected_arms=list(ARMS), serial_order=list(ARMS), ports=PORTS,
        historical_reference=str(HISTORICAL),
        historical_contract_sha256=sha(HISTORICAL / "configuration.json"),
        historical_arrival_sha256=sha(HISTORICAL / "arrival_contract.json"),
        historical_sources_changed={}, historical_controls={},
        previous_deferix=dict(measurement="historical", arm=ARMS[0], path=str(HISTORICAL),
                             performance_comparable=False),
        diagnostic_capture="rate8/full_factor_cost_r1/state_plain/factor_zero_rank0.json",
        limits=["Diagnostic replay only; instrumentation makes performance incomparable.",
                "No baseline improvement or precision claims; original raw evidence is preserved.",
                "One arm, one fresh serial service; actual GPU execution is main-agent only."])
    output = BASE.parent / args.tag
    check(not (output / "rate8" / f"{ARMS[0]}_r1").exists(),
          f"Existing raw run preserved; choose a new tag: {output}")
    artifacts = {
        "configuration.json": config, "arrival_contract.json": arrival,
        "workload.json": payload,
        "control_input.json": serving.baseline.control_job(payload["jobs"]),
    }
    if output.exists():
        for name, data in artifacts.items():
            serving.baseline.verify_existing(output / name, data)
    else:
        output.mkdir(parents=True, exist_ok=False)
        for name, data in artifacts.items():
            serving.baseline.save_new(output / name, data)
    sources_guard(sources)
    check(not any(n == "torch" or n.startswith("sglang") for n in sys.modules),
          "Preparation must not import GPU/server modules")
    return output, config, payload["jobs"], arrival["offsets"]


def validate_launch(folder, config):
    actual = read(folder / "state_plain/server/launch.json")
    expected = deepcopy(config["launch_templates"][ARMS[0]])
    expected["argv"][expected["argv"].index("--port") + 1] = str(PORTS[ARMS[0]])
    expected["environment"].update(LIFECYCLE_OUTPUT=str(folder / "state_plain"),
                                    LIFECYCLE_REQUESTS="132")
    for key in ("argv", "environment", "experiment_sources"):
        check(actual[key] == expected[key], f"Actual diagnostic launch changed: {key}")


async def execute(output, config, jobs, offsets):
    check(str(LAUNCH) in config["diagnostic_source_hashes"],
          "New diagnostic launcher missing from frozen manifest; prepare a fresh tag after integration")
    check(str(HERE / "factor_zero_capture.py") in config["diagnostic_source_hashes"],
          "Diagnostic capture missing from frozen manifest; prepare a fresh tag after integration")
    serving.CHUNK_SIZE = config["chunked_prefill_size"]
    serving.PREFILL_COST = Path(config["prefill_cost"])
    serving.RESTORE_COST = Path(config["restore_cost"])
    serving.SOURCE_HASHES = config["source_hashes"]
    runner = serving.runner
    old_template = serving.template
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    old_active = serving.ACTIVE_METHOD
    old_arm_template = serving.TEMPLATES.get(ARMS[0])
    serving.TEMPLATES[ARMS[0]] = HISTORICAL / "rate8/full_factor_cost_r1/state_plain/server/launch.json"
    serving.template = lambda arm: deepcopy(config["launch_templates"][arm])
    folder = output / "rate8" / f"{ARMS[0]}_r1"
    try:
        check(not folder.exists(), f"Existing raw run preserved: {folder}")
        engine_guard(config)
        sources_guard(config["source_hashes"])
        before = await previous.idle()
        folder.mkdir(parents=True, exist_ok=False)
        serving.baseline.save_new(folder / "gpu_before.json", before)
        serving.ACTIVE_METHOD = ARMS[0]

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
        print("BEGIN", ARMS[0], "diagnostic_only", flush=True)
        try:
            await runner.run("state", False, argparse.Namespace(
                requests=132, rate=8, only="plain", port_base=PORTS[ARMS[0]]), jobs, offsets)
            validate_launch(folder, config)
            check((folder / "state_plain/factor_zero_rank0.json").is_file(),
                  "Missing diagnostic capture from launcher/report")
            previous.validate(folder, jobs, offsets, ARMS[0])
            engine_guard(config)
            sources_guard(config["source_hashes"])
            print("DONE", ARMS[0], "diagnostic_only", flush=True)
        finally:
            serving.baseline.save_new(folder / "gpu_after.json", serving.gpu_snapshot())
    finally:
        serving.template, serving.ACTIVE_METHOD = old_template, old_active
        runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
        if old_arm_template is None:
            serving.TEMPLATES.pop(ARMS[0], None)
        else:
            serving.TEMPLATES[ARMS[0]] = old_arm_template


async def main(args):
    if args.prepare_only:
        output, config, _, _ = prepare(args)
        print(json.dumps(dict(status="prepared", output=str(output), arms=list(ARMS),
            diagnostic_only=True, performance_comparable=False, gpu_launched=False,
            engine_guard="passed", source_arrival_capacity_contract="passed",
            diagnostic_source_hashes=config["diagnostic_source_hashes"],
            diagnostic_files_missing=config["diagnostic_files_missing"])), flush=True)
        return
    # The shared lock excludes overlapping diagnostic services across output tags.
    with (BASE.parent / ".factor_zero_diagnostic.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another factor-zero diagnostic is running; serial only") from error
        output, config, jobs, offsets = prepare(args)
        await execute(output, config, jobs, offsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=BASE.name)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--prepare-only", action="store_true",
                        help="CPU only: freeze and validate; no GPU query or service")
    args = parser.parse_args()
    if args.tag in (".", "..") or Path(args.tag).name != args.tag:
        parser.error("tag must be a single directory name")
    if args.arms != list(ARMS):
        parser.error("exactly one full_factor_cost arm is allowed")
    asyncio.run(main(args))
