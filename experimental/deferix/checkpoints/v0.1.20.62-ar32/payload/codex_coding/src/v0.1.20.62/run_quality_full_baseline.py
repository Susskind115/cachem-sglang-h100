"""Fixed quality-comb State-only versus full-Factor cold serving matrix."""

import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess


ROOT = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
BASE = ROOT / "codex_coding/results/v0.1.20.62/quality_full_baseline_272"
INPUT = ROOT / "codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json"
PLANNING = ROOT / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json"
LAUNCH = SRC / "launch_quality_full_baseline.py"
RATES = (8, 32)
ROUNDS = (1, 2, 3)
METHODS = ("spc_state_only", "full_factor")
SEED = 25402
SHAPES = [(1, 1024)] + [(batch, 128) for batch in range(1, 9)]
ENV_PREFIXES = ("CONVREPLAY_", "DEFERIX_", "SGLANG_", "GDN_PROBE_", "DENSE_",
                "LIFECYCLE_", "FULL_FACTOR_", "FACTOR_", "MEMORY_")
ENV_EXACT = ("OVERLAP_CAPTURE_STATES", "AB_PLANNING_FILE")
COMMON_ENV = dict(FULL_FACTOR_CAPACITY="32768", FULL_FACTOR_EVICTION="lru",
                  FACTOR_INGRESS_TRACE="0", OVERLAP_CAPTURE_STATES="0", MEMORY_LOCAL_CAP="4")
SOURCE_FILES = (
    "codex_coding/src/v0.1.20.62/run_quality_full_baseline.py",
    "codex_coding/src/v0.1.20.62/launch_quality_full_baseline.py",
    "codex_coding/src/v0.1.20.62/launch_memory_comparison.py",
    "codex_coding/src/v0.1.20.62/run_memory_comparison.py",
    "codex_coding/src/v0.1.20.62/run_execution_warmup.py",
    "codex_coding/src/v0.1.20.61/run_online_lifecycle.py",
    "codex_coding/src/v0.1.20.61/run_gdn_graph_serving.py",
    "codex_coding/src/v0.1.20.61/launch_online_lifecycle.py",
    "codex_coding/src/v0.1.20.61/launch_full_factor.py",
    "codex_coding/src/v0.1.20.61/launch_state_breakdown.py",
    "codex_coding/src/v0.1.20.61/full_factor_cache.py",
    "codex_coding/src/v0.1.20.61/factor_reclaim_policy.py",
    "codex_coding/src/v0.1.20.60/run_quality_comb_rates.py",
    "codex_coding/src/v0.1.20.60/measure_ab_budget_serving.py",
    "main_lib/sglang/python/sglang/srt/managers/scheduler.py",
    "main_lib/sglang/python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py",
    "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_online_planner.py",
    "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_unified_value.py",
    "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_ab_planner.py",
    "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_async_planner.py",
    "main_lib/sglang/python/sglang/srt/model_executor/gdn_prefill_graph.py",
    "main_lib/sglang/python/sglang/srt/model_executor/forward_batch_info.py",
    "main_lib/sglang/python/sglang/srt/server_args.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt():
    repo = ROOT / "main_lib/sglang"
    return dict(
        sources={name: digest(ROOT / name) for name in SOURCE_FILES},
        workload_sha256=digest(INPUT),
        ab_cost_sha256=digest(PLANNING),
        sglang_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        sglang_tracked_diff_sha256=hashlib.sha256(
            subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=repo)).hexdigest(),
    )


def load_jobs():
    payload = json.loads(INPUT.read_text())
    contract = payload["contract"]
    if (contract.get("name"), contract.get("variant"), contract.get("requests"),
            contract.get("requests_per_family"),
            contract.get("family_shape", {}).get("suffix_max_tokens")) != (
            "quality-comb", "sharegpt_suffix_max64", 1024, 128, 64):
        raise ValueError("Unexpected quality-comb suffix64 contract")
    jobs = payload["jobs"]
    if len(jobs) != 1024:
        raise ValueError("Expected exactly 1024 jobs")
    actual_hash = hashlib.sha256(json.dumps(jobs, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    if actual_hash != contract.get("tokens_sha256"):
        raise ValueError("Input jobs digest does not match contract.tokens_sha256")
    if Counter(row["family"] for row in jobs) != Counter({family: 128 for family in range(8)}):
        raise ValueError("Expected 128 requests per family")
    if any({row["family"] for row in jobs[start:start + 8]} != set(range(8))
           for start in range(0, 1024, 8)):
        raise ValueError("Expected exactly one request per family in each eight-job block")
    for index, row in enumerate(jobs):
        tokens = row["tokens"]
        suffix = row["suffix_tokens"]
        if (row["original_index"] != index or row["role"] != "consumer"
                or row["family_ordinal"] != index // 8
                or row["family"] not in range(8) or not isinstance(tokens, list)
                or not tokens or any(type(token) is not int or token < 0 for token in tokens)
                or type(suffix) is not int or not 1 <= suffix <= 64
                or suffix != min(row["original_suffix_tokens"], 64)
                or row["endpoint"] + suffix != len(tokens)):
            raise ValueError(f"Invalid input request at index {index}")
    return jobs


def offsets_for(rate, length=1024):
    rng = random.Random(SEED)
    offsets = []
    elapsed = 0.0
    for _ in range(length):
        elapsed += rng.expovariate(rate)
        offsets.append(elapsed)
    return offsets


def control_job(jobs):
    first_tokens = {row["tokens"][0] for row in jobs}
    first = next(token for token in range(100, 200) if token not in first_tokens)
    return dict(tokens=[first] + [101 + i % 17 for i in range(31)],
                family=0, family_ordinal=-1, original_index=-1,
                role="control", endpoint=0, suffix_tokens=32)


def schedule():
    return [dict(rate=rate, round=repeat, method=method)
            for rate in RATES for repeat in ROUNDS
            for method in (METHODS if repeat % 2 else METHODS[::-1])]


def method_options(method):
    full = method == "full_factor"
    if method not in METHODS:
        raise ValueError(method)
    return dict(state_budget=16 if full else 272, factor_capacity=32768 if full else 0,
                full_factor=full, ab_cost_path=str(PLANNING) if full else None,
                async_planner=full, global_allocator="dp" if full else "greedy",
                factor_memory_method=method, factor_eviction="lru" if full else None,
                full_factor_restore="direct" if full else None,
                skip_legacy_install=True, head_weight_cache=False,
                reuse_batch_restore=False, ingress_overlap=False,
                max_prefill_tokens=4096, max_running_requests=8)


def contract():
    return dict(name="quality_full_baseline_272", development="v0.1.20.62",
                input=str(INPUT), output=str(BASE), model="Qwen3.5-35B-A3B",
                tp=4, gpus=[4, 5, 6, 7], rates=list(RATES), rounds=list(ROUNDS),
                methods={method: method_options(method) for method in METHODS},
                schedule=schedule(), requests=1024, arrival="Poisson", arrival_seed=SEED,
                repeat_arrivals="same seed and request order in every rate/method/round",
                control_requests="Synthetic 32-token branch with first token absent from every business request; observation disabled. Control branch exists, business prefixes are cold.",
                budgets=dict(state_to_factor_tokens=128, spc_state_slots=272,
                             full_state_slots=16, full_factor_tokens=32768,
                             spc_dominant_factor_equivalents=272 * 128,
                             full_dominant_factor_equivalents=16 * 128 + 32768,
                             byte_matching="dominant State temporal + Factor raw only; no g/beta/window/graph matching"),
                execution=dict(kv_tokens=524288, native_mamba_slots=128,
                               max_running_requests=8, max_prefill_tokens=4096,
                               prefill_max_requests=8, warmup_shapes=[list(shape) for shape in SHAPES],
                               graphs="existing common GDN/MHA/State-capture/transfer prefill configuration",
                               cold_after_warmup=True, head_cache=False, batch_restore_reuse=False,
                               overlap=False, nsys=False),
                environment=dict(removed_prefixes=list(ENV_PREFIXES), removed_exact=list(ENV_EXACT),
                                 common=COMMON_ENV,
                                 per_method={method: {"FACTOR_MEMORY_METHOD": method} for method in METHODS}),
                receipt=receipt())


def read_json(path):
    return json.loads(path.read_text())


def save_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def verify_existing(path, expected):
    if read_json(path) != expected:
        raise ValueError(f"Existing contract differs: {path}")


def check_completed(folder, jobs, offsets):
    requests = len(jobs)
    state = folder / "state_plain"
    if read_json(state / "status.json") != dict(status="completed", requests=requests):
        raise ValueError(f"Invalid completed status: {state}")
    rows = read_json(state / "requests.json")
    if (len(rows) != requests or any(
            (row["original_index"], row["family"], row["endpoint"], row["suffix_tokens"],
             row["prompt_tokens"], row["arrival_offset_s"]) !=
            (job["original_index"], job["family"], job["endpoint"], job["suffix_tokens"],
             len(job["tokens"]), offsets[index]) for index, (row, job) in enumerate(zip(rows, jobs)))):
        raise ValueError(f"Invalid completed requests: {state}")
    if sum(1 for _ in (state / "requests.jsonl").open()) != requests:
        raise ValueError(f"Incomplete request journal: {state}")
    if len(read_json(folder / "execution_warmup.json")["rows"]) != 9:
        raise ValueError(f"Incomplete execution warmup: {folder}")
    for rank in range(4):
        for edge in ("start", "stop"):
            snapshot = read_json(state / f"memory_rank{rank}_{edge}.json")
            if (snapshot["method"] != folder.name.split("_r")[0]
                    or snapshot["state_capacity"] != method_options(snapshot["method"])["state_budget"]
                    or snapshot["budget_accounting"]["state_to_factor_tokens"] != 128
                    or snapshot["budget_accounting"]["dominant_capacity_bytes"] !=
                    272 * snapshot["budget_accounting"]["state_temporal_bytes_per_slot"]):
                raise ValueError(f"Incorrect memory snapshot: {state}")
    for edge in ("start", "stop"):
        if sorted(row["index"] for row in read_json(folder / f"nvidia_smi_control_{edge}.json")) != [4, 5, 6, 7]:
            raise ValueError(f"Incomplete NVML boundary: {folder}")
    if not (state / "server/launch.json").is_file():
        raise ValueError(f"Missing launch receipt: {state}")


def prepare(base=BASE):
    jobs = load_jobs()
    expected = contract()
    paths = {base / "configuration.json": expected}
    for rate in RATES:
        paths[base / f"rate{rate}/workload.json"] = dict(
            input=str(INPUT), input_sha256=expected["receipt"]["workload_sha256"],
            rate=rate, arrival_seed=SEED, jobs=jobs, offsets=offsets_for(rate, len(jobs)))
    if base.exists() and not (base / "configuration.json").is_file():
        unexpected = {entry.name for entry in base.iterdir()} - {"environment_before.json"}
        if unexpected:
            raise FileExistsError(f"Existing output without configuration: {base}: {sorted(unexpected)}")
    for path, value in paths.items():
        if path.exists():
            verify_existing(path, value)
    for point in schedule():
        folder = base / f"rate{point['rate']}" / f"{point['method']}_r{point['round']}"
        if folder.exists():
            try:
                check_completed(folder, jobs, offsets_for(point["rate"], len(jobs)))
            except (KeyError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
                raise FileExistsError(f"Incomplete run, inspect without overwriting: {folder}") from exc
    for path, value in paths.items():
        if not path.exists():
            save_new(path, value)
    return jobs


@contextmanager
def clean_environment(method):
    removed = {key: value for key, value in os.environ.items()
               if key.startswith(ENV_PREFIXES) or key in ENV_EXACT}
    for key in removed:
        del os.environ[key]
    applied = dict(COMMON_ENV, FACTOR_MEMORY_METHOD=method)
    os.environ.update(applied)
    try:
        yield dict(removed_names=sorted(removed), applied=applied)
    finally:
        for key in applied:
            os.environ.pop(key, None)
        os.environ.update(removed)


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
                                  continuous_trace=True, port_base=31040,
                                  launch_entrypoint=LAUNCH)

        async def send(session, job, rid, *positional, **kwargs):
            if rid in ("warmup_lifecycle", "control_start", "control_stop"):
                job = control_job(jobs)
            result = await original_send(session, job, rid, *positional, **kwargs)
            if rid == "warmup_lifecycle":
                await warm.prime(session, folder / "execution_warmup.json")
            elif rid in ("control_start", "control_stop"):
                samples = [row for row in memory.smi() if row["index"] in (4, 5, 6, 7)]
                if sorted(row["index"] for row in samples) != [4, 5, 6, 7]:
                    raise ValueError("Expected exactly GPUs 4-7 in NVML snapshot")
                save_new(folder / f"nvidia_smi_{rid}.json", samples)
            return result

        folder.mkdir(parents=True, exist_ok=False)
        with clean_environment(method) as environment:
            save_new(folder / "experiment_environment.json", environment)
            runner.OUT = folder
            runner.h.runner.send = send
            print("BEGIN", folder, flush=True)
            try:
                await runner.run("state", False, args, jobs, offsets)
            finally:
                runner.OUT = original_out
                runner.h.runner.send = original_send
        check_completed(folder, jobs, offsets)
        print("DONE", folder, flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate input and materialize the fixed contract only")
    parser.add_argument("--rates", nargs="+", type=int, choices=RATES, default=list(RATES))
    parser.add_argument("--rounds", nargs="+", type=int, choices=ROUNDS, default=list(ROUNDS))
    args = parser.parse_args(argv)
    if len(set(args.rates)) != len(args.rates) or len(set(args.rounds)) != len(args.rounds):
        parser.error("Duplicate rates or rounds are not allowed")
    return args


def main(argv=None):
    args = parse_args(argv)
    jobs = prepare()
    print("CONTRACT", BASE, "runs", len(schedule()), "selected",
          sum(p["rate"] in args.rates and p["round"] in args.rounds for p in schedule()), flush=True)
    if not args.dry_run:
        asyncio.run(execute(BASE, jobs, args.rates, args.rounds))


if __name__ == "__main__":
    main()
