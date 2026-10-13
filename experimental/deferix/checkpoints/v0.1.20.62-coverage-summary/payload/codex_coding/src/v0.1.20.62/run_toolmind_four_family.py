"""Cold, serial SPC528 versus Full16+Factor65536 on a frozen 132-request subset."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess

import run_toolmind_branch_serving as serving

ROOT = serving.ROOT
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "codex_coding/results/v0.1.20.62/toolmind_four_family/workload.json"
PRIOR = ROOT / "codex_coding/results/v0.1.20.62/toolmind_branch_chunk8192_restore_once"
RESULT_ROOT = ROOT / "codex_coding/results/v0.1.20.62"
METHODS = ("spc_state_only", "full_factor")
PORTS = {"spc_state_only": 32440, "full_factor": 32450}


def read(path):
    return json.loads(path.read_text())


def validate(folder, jobs, offsets, method):
    lane = folder / "state_plain"
    assert read(lane / "status.json") == dict(status="completed", requests=132)
    rows = read(lane / "requests.json")
    journal = [json.loads(line) for line in (lane / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == len(journal) == len(jobs) == 132
    assert sorted(r["original_index"] for r in journal) == list(range(132))
    for i, (row, job) in enumerate(zip(rows, jobs)):
        for key in ("original_index", "family", "family_ordinal", "role", "endpoint", "suffix_tokens",
                    "source_original_index"):
            assert row[key] == job[key], (i, key)
        assert row["arrival_offset_s"] == offsets[i]
        assert row["prompt_tokens"] == len(job["tokens"])
        assert row["rid"] == f"life_state_{i}"
        assert row["stream"] and len(row["output_token_ids"]) == 1
    for edge in ("start", "stop"):
        for rank in range(4):
            snap = read(lane / f"memory_rank{rank}_{edge}.json")
            assert snap["method"] == method and snap["kv_token_capacity"] == 524288
            assert snap["state_capacity"] == (16 if method == "full_factor" else 528)
            account = snap["budget_accounting"]
            assert account["state_to_factor_tokens"] == 128
            assert account["dominant_capacity_bytes"] == 528 * account["state_temporal_bytes_per_slot"]
            if method == "full_factor":
                assert snap["full_factor"]["capacity_tokens"] == 65536
                assert snap["full_factor"]["chunk_continuations"] == 0
    warmup = read(folder / "execution_warmup.json")
    assert warmup["shapes"] == [list(s) for s in serving.warm.SHAPES]
    serving.baseline.save_new(folder / "validation.json", dict(
        status="passed", requests=132, exact_input_metadata=True,
        exact_arrival_offsets=True, four_rank_budget_checks=True,
        warmup_shapes_verified=True, precision_certified=False))


async def main(args):
    output = RESULT_ROOT / args.tag
    prior = read(PRIOR / "configuration.json")
    payload = read(SOURCE)
    jobs = payload["jobs"]
    assert len(jobs) == 132
    assert len({j["family"] for j in jobs}) == 4
    assert sum(j["role"] == "full_trunk" for j in jobs) == 4
    assert all(j["original_index"] == i for i, j in enumerate(jobs))
    assert [j["source_original_index"] for j in jobs] == sorted(j["source_original_index"] for j in jobs)
    original_jobs = serving.load_jobs()
    for job in jobs:
        original = original_jobs[job["source_original_index"]]
        assert all(job[key] == original[key] for key in
                   ("tokens", "family", "family_ordinal", "endpoint", "suffix_tokens", "role"))
    for path, digest in prior["sources"].items():
        assert serving.baseline.digest(Path(path)) == digest, f"Prior source changed: {path}"
    engine = ROOT / "main_lib/sglang"
    engine_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip()
    diff_hash = hashlib.sha256(subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=engine)).hexdigest()
    assert diff_hash == prior["engine_tracked_diff_sha256"] and engine_head == prior["engine_head"]
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST = Path(prior["prefill_cost"])
    serving.RESTORE_COST = Path(prior["restore_cost"])
    serving.SOURCE_HASHES = serving.sources()
    for path in (Path(__file__), HERE / "launch_toolmind_four_family.py", SOURCE,
                 SOURCE.with_name("manifest.json"), HERE / "build_toolmind_four_family.py"):
        serving.SOURCE_HASHES[str(path)] = serving.baseline.digest(path)
    offsets = serving.baseline.offsets_for(8, len(jobs))
    assert serving.baseline.SEED == 25402
    old_template = serving.template

    def template(method):
        receipt = old_template(method)
        argv = receipt["argv"]
        argv[1] = str(HERE / "launch_toolmind_four_family.py")
        capacity = 16 if method == "full_factor" else 528
        for flag in ("--convreplay-materialized-state-capacity", "--convreplay-online-cache-budget"):
            argv[argv.index(flag) + 1] = str(capacity)
        receipt["environment"]["FULL_FACTOR_CAPACITY"] = "65536"
        return receipt

    snapshots = {method: template(method) for method in METHODS}
    methods = {m: dict(prior["methods"][m],
                       state_budget=16 if m == "full_factor" else 528,
                       factor_capacity=65536 if m == "full_factor" else 0) for m in METHODS}
    config = dict(name=args.tag, development="v0.1.20.62", model=prior["model"],
        tp=4, gpus=[4, 5, 6, 7], rate=8, requests=132, rounds=1, methods=methods,
        input=str(SOURCE), input_sha256=serving.baseline.digest(SOURCE),
        workload_contract=payload["contract"], arrival_seed=25402,
        chunked_prefill_size=8192, prefill_graph_max_tokens=4096,
        warmup_shapes=[list(shape) for shape in serving.warm.SHAPES],
        state_to_factor_tokens=128, state_equivalent_budget=528,
        prefill_cost=str(serving.PREFILL_COST), restore_cost=str(serving.RESTORE_COST),
        source_hashes=serving.SOURCE_HASHES, engine_head=engine_head, engine_tracked_diff_sha256=diff_hash,
        launch_templates=snapshots, prior_execution=str(PRIOR),
        previous_deferix=dict(status="unavailable", reason="No prior run on this exact subset and budget."),
        limits=["Single cold run per method; 132 requests do not establish stable tails.",
                "State temporal+Factor raw capacity matched; auxiliary storage and graphs separate.",
                "Independent Factor allocation retained; no shared-pool migration or eviction-policy change.",
                "No diagnostic trace; existing aggregate hooks only.",
                "Precision alignment remains deferred; output-token equality is reported, not certified."])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "configuration.json").exists():
        serving.baseline.verify_existing(output / "configuration.json", config)
    else:
        serving.baseline.save_new(output / "configuration.json", config)
        serving.baseline.save_new(output / "arrival_contract.json", dict(
            input=str(SOURCE), rate=8, seed=25402, offsets=offsets))
    if args.prepare_only:
        print(json.dumps(dict(status="prepared", output=str(output), requests=132,
                              families=sorted({j["family"] for j in jobs}))), flush=True)
        return
    runner = serving.runner
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    serving.template = template
    try:
        for method in args.methods:
            folder = output / "rate8" / f"{method}_r1"
            if folder.exists():
                raise FileExistsError(f"Keep original run; use another tag for an authorized retry: {folder}")
            idle = serving.check_free()
            folder.mkdir(parents=True)
            serving.baseline.save_new(folder / "gpu_before.json", idle)
            serving.ACTIVE_METHOD = method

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
            print("BEGIN", method, flush=True)
            try:
                await runner.run("state", False, argparse.Namespace(
                    requests=132, rate=8, only="plain", port_base=PORTS[method]), jobs, offsets)
                validate(folder, jobs, offsets, method)
                print("DONE", method, flush=True)
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                serving.baseline.save_new(folder / "gpu_after.json", serving.gpu_snapshot())
    finally:
        serving.template = old_template


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="toolmind_four_family_factor65536_r1")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("tag must be one directory name")
    asyncio.run(main(args))
