"""Frozen three-arm pressure trial: SPC272, whole LRU, and prefix-retaining LRU."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

import run_toolmind_paged_full as previous
from analyze_toolmind_four_family import validate_row

serving = previous.serving
ROOT, HERE = previous.ROOT, previous.HERE
PRIOR = ROOT / "codex_coding/results/v0.1.20.62/toolmind_four_family_paged65536_r1"
ARMS = ("spc_state_only", "full_factor_lru", "full_factor_prefix")
PORTS = dict(zip(ARMS, (32640, 32650, 32660)))


def read(path):
    return json.loads(path.read_text())


async def idle():
    for attempt in range(16):
        rows = serving.gpu_snapshot()
        if len(rows) == 4 and all(r["memory_used_mib"] <= 512 and r["utilization_pct"] == 0 for r in rows):
            return rows
        if attempt == 15:
            raise RuntimeError(f"GPUs4-7 remain busy; no service started: {rows}")
        await asyncio.sleep(1)


def validate(folder, jobs, offsets, arm):
    lane = folder / "state_plain"
    full = arm != "spc_state_only"
    assert read(lane / "status.json") == dict(status="completed", requests=132)
    rows = read(lane / "requests.json")
    journal = [json.loads(line) for line in (lane / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == len(journal) == 132
    assert sorted(r["original_index"] for r in journal) == list(range(132))
    for i, row in enumerate(rows):
        validate_row(row, jobs[i], offsets[i])
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = read(lane / f"memory_rank{rank}_{edge}.json")
            assert snap["method"] == ("full_factor" if full else "spc_state_only")
            assert snap["state_capacity"] == (16 if full else 272)
            assert snap["kv_token_capacity"] == 524288
            account = snap["budget_accounting"]
            assert account["dominant_capacity_bytes"] == 272 * account["state_temporal_bytes_per_slot"]
            if full:
                assert snap["shared_storage"]["same_raw_and_state_storage"]
                assert snap["shared_storage"]["protected_state_slots"] == 16
                assert snap["full_factor"]["capacity_tokens"] == 32768
                assert snap["full_factor"]["chunk_continuations"] == 0
                assert snap["shared_storage"]["ownership"]["reader_refs"] == 0
    assert read(folder / "execution_warmup.json")["shapes"] == [list(s) for s in serving.warm.SHAPES]
    serving.baseline.save_new(folder / "validation.json", dict(
        status="passed", arm=arm, requests=132, exact_input_metadata=True,
        exact_arrival_offsets=True, four_rank_budget_checks=True, precision_certified=False))


async def main(args):
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    old = read(PRIOR / "configuration.json")
    source = Path(old["input"])
    assert serving.baseline.digest(source) == old["input_sha256"]
    jobs = read(source)["jobs"]
    arrival = read(PRIOR / "arrival_contract.json")
    offsets = arrival["offsets"]
    assert len(jobs) == len(offsets) == 132
    assert offsets == serving.baseline.offsets_for(8, 132)
    engine = ROOT / "main_lib/sglang"
    diff_hash = hashlib.sha256(subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=engine)).hexdigest()
    assert diff_hash == old["engine_tracked_diff_sha256"], "Engine changed since accepted paged baseline"
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(old["prefill_cost"]), Path(old["restore_cost"])
    for arm in ARMS[1:]:
        serving.TEMPLATES[arm] = serving.TEMPLATES["full_factor"]
    sources = dict(old["source_hashes"])
    for path in (Path(__file__), HERE / "full_factor_prefix_reclaim.py"):
        sources[str(path)] = ""
    sources = {p: serving.baseline.digest(Path(p)) for p in sources}
    serving.SOURCE_HASHES = sources

    def template(arm):
        full = arm != "spc_state_only"
        receipt = deepcopy(old["launch_templates"]["full_factor" if full else "spc_state_only"])
        argv, env = receipt["argv"], receipt["environment"]
        for flag in ("--convreplay-materialized-state-capacity", "--convreplay-online-cache-budget"):
            argv[argv.index(flag) + 1] = "16" if full else "272"
        if full:
            argv[argv.index("--convreplay-factor-pool-pages") + 1] = "2048"
            argv[argv.index("--convreplay-full-factor-token-capacity") + 1] = "32768"
        env["FULL_FACTOR_CAPACITY"] = "32768"
        env["FULL_FACTOR_RECLAIM_MODE"] = "prefix" if arm == "full_factor_prefix" else "whole"
        return receipt

    methods = {
        arm: dict(old["methods"]["spc_state_only" if arm == "spc_state_only" else "full_factor"],
                  state_budget=272 if arm == "spc_state_only" else 16,
                  factor_capacity=0 if arm == "spc_state_only" else 32768,
                  reclaim_strategy="prefix" if arm == "full_factor_prefix" else "whole")
        for arm in ARMS}
    config = dict(old, name=args.tag, methods=methods, rounds=1,
        state_equivalent_budget=272, factor_token_capacity=32768,
        launch_templates={arm: template(arm) for arm in ARMS}, source_hashes=sources,
        engine_tracked_diff_sha256=diff_hash,
        previous_deferix=dict(status="measured_in_this_trial", arm="full_factor_lru"),
        prior_capacity_reference=str(PRIOR),
        candidate_contract=dict(victim_order="same oldest eligible record as LRU",
            action="keep the longest nonempty page-aligned prefix that releases the needed unique suffix pages when possible",
            minimum_retained_tokens=16, fallback="whole record if no safe positive prefix reclaim",
            recency="truncation does not promote record to MRU", demand="no future requests or histogram scoring"),
        limits=["One run per arm, fixed order SPC then whole LRU then prefix LRU; not a stability claim.",
                "Shared dominant quotas matched; total auxiliary memory not byte matched.",
                "Only reclaim action differs between Full arms; planner/calibration remains frozen.",
                "Precision alignment deferred; report output mismatches separately."])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "configuration.json").exists():
        serving.baseline.verify_existing(output / "configuration.json", config)
    else:
        serving.baseline.save_new(output / "configuration.json", config)
        serving.baseline.save_new(output / "arrival_contract.json", arrival)
    if args.prepare_only:
        print(json.dumps(dict(status="prepared", output=str(output), arms=ARMS)), flush=True)
        return
    runner = serving.runner
    old_template = serving.template
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    serving.template = template
    try:
        for arm in args.arms:
            folder = output / "rate8" / f"{arm}_r1"
            if folder.exists():
                raise FileExistsError(f"Existing run preserved; choose a new tag: {folder}")
            before = await idle()
            folder.mkdir(parents=True)
            serving.baseline.save_new(folder / "gpu_before.json", before)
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
            print("BEGIN", arm, flush=True)
            try:
                await runner.run("state", False, argparse.Namespace(
                    requests=132, rate=8, only="plain", port_base=PORTS[arm]), jobs, offsets)
                validate(folder, jobs, offsets, arm)
                print("DONE", arm, flush=True)
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                serving.baseline.save_new(folder / "gpu_after.json", serving.gpu_snapshot())
    finally:
        serving.template = old_template


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="toolmind_four_family_reclaim32768_r1")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("tag must be a single directory name")
    asyncio.run(main(args))
