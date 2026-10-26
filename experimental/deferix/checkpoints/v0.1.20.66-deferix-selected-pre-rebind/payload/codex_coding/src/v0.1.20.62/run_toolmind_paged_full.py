"""Validate shared paged Full coverage on the unchanged four-family contract."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

import run_toolmind_four_family as trial

serving = trial.serving
ROOT, HERE = trial.ROOT, trial.HERE
PREVIOUS = ROOT / "codex_coding/results/v0.1.20.62/toolmind_four_family_factor65536_r1"
PORTS = {"spc_state_only": 32540, "full_factor": 32550}


async def main(args):
    output = trial.RESULT_ROOT / args.tag
    old = trial.read(PREVIOUS / "configuration.json")
    source = Path(old["input"])
    assert serving.baseline.digest(source) == old["input_sha256"]
    payload = trial.read(source)
    jobs = payload["jobs"]
    arrival = trial.read(PREVIOUS / "arrival_contract.json")
    offsets = arrival["offsets"]
    assert len(jobs) == len(offsets) == 132
    assert offsets == serving.baseline.offsets_for(8, 132)
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST = Path(old["prefill_cost"])
    serving.RESTORE_COST = Path(old["restore_cost"])
    serving.SOURCE_HASHES = serving.sources()
    engine = ROOT / "main_lib/sglang"
    paths = [Path(__file__), HERE / "launch_toolmind_paged_full.py", HERE / "full_factor_paged_cache.py",
             source, source.with_name("manifest.json"), HERE / "run_toolmind_four_family.py"]
    paths += [engine / "python/sglang" / name for name in (
        "srt/mem_cache/replayssm_convreplay_factor.py",
        "srt/mem_cache/replayssm_convreplay_hot_arena.py",
        "srt/mem_cache/replayssm_convreplay_hot_state_store.py",
        "srt/model_executor/gdn_convreplay_paged_restore.py",
        "kernels/ops/mamba/convreplay_paged_restore.py",
        "kernels/ops/mamba/convreplay_paged_capture.py")]
    serving.SOURCE_HASHES.update({str(p): serving.baseline.digest(p) for p in paths})

    def template(method):
        receipt = deepcopy(old["launch_templates"][method])
        receipt["argv"][1] = str(HERE / "launch_toolmind_paged_full.py")
        if method == "full_factor":
            argv = receipt["argv"]
            argv[argv.index("--convreplay-factor-pool-pages") + 1] = "4096"
            argv.extend(["--convreplay-full-factor-token-capacity", "65536"])
        return receipt

    config = dict(old, name=args.tag, backend="engine_shared_paged",
        source_hashes=serving.SOURCE_HASHES,
        launch_templates={m: template(m) for m in trial.METHODS},
        engine_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip(),
        engine_tracked_diff_sha256=hashlib.sha256(subprocess.check_output(
            ["git", "diff", "--binary", "HEAD"], cwd=engine)).hexdigest(),
        previous_deferix=dict(status="failed", completed_requests=1, run=str(PREVIOUS),
            reason="Token-layout backend failed at capacity65536; no complete previous latency."),
        previous_spc=str(PREVIOUS / "rate8/spc_state_only_r1"),
        migration_scope="Reuse existing16-token page pool, HotArena and paged restore; fixed quotas and policies retained.",
        limits=old["limits"][:2] + [
            "Shared physical arena retains explicit State16 and Factor65536 quotas; no dynamic repartition policy.",
            "Long restore uses engine paged kernels; prior valuation curves retained without recalibration.",
            "No diagnostic scanning in measured serving. Precision alignment still deferred."])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "configuration.json").exists():
        serving.baseline.verify_existing(output / "configuration.json", config)
    else:
        serving.baseline.save_new(output / "configuration.json", config)
        serving.baseline.save_new(output / "arrival_contract.json", arrival)
    if args.prepare_only:
        print(json.dumps(dict(status="prepared", output=str(output), requests=132)), flush=True)
        return
    runner = serving.runner
    old_template = serving.template
    old_launch, old_send, old_out = runner.launch, runner.h.runner.send, runner.OUT
    serving.template = template
    try:
        for method in args.methods:
            folder = output / "rate8" / f"{method}_r1"
            if folder.exists():
                raise FileExistsError(f"Preserve existing run; use a new tag: {folder}")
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
                trial.validate(folder, jobs, offsets, method)
                if method == "full_factor":
                    for rank in range(4):
                        snap = trial.read(folder / f"state_plain/memory_rank{rank}_stop.json")
                        assert snap["shared_storage"]["same_raw_and_state_storage"]
                        assert snap["shared_storage"]["protected_state_slots"] == 16
                print("DONE", method, flush=True)
            finally:
                runner.launch, runner.h.runner.send, runner.OUT = old_launch, old_send, old_out
                serving.baseline.save_new(folder / "gpu_after.json", serving.gpu_snapshot())
    finally:
        serving.template = old_template


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="toolmind_four_family_paged65536_r1")
    parser.add_argument("--methods", nargs="+", choices=trial.METHODS, default=list(trial.METHODS))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("tag must be one directory name")
    asyncio.run(main(args))
