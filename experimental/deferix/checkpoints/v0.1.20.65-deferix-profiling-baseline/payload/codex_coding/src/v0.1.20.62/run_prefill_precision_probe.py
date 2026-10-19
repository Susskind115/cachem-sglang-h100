"""One untimed real-batch precision probe with frozen workload and capacity."""

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path

import run_batch_bucket_probe as paired

HERE, RESULTS = paired.HERE, paired.RESULTS

async def main(args):
    import run_factor_reclaim_minimal as driver
    base = RESULTS / args.tag
    base.mkdir(exist_ok=False)
    old = paired.read(RESULTS / "batch_bucket_probe_r3/configuration.json")
    template = deepcopy(old["launch_templates"][args.case])
    template["argv"][1] = str(HERE / "launch_prefill_precision_probe.py")
    template["argv"][template["argv"].index("--port") + 1] = "31700"
    if args.fp32_allreduce:
        template["argv"].append("--precision-fp32-allreduce")
    if args.fixed_allreduce:
        template["argv"].append("--precision-fixed-allreduce")
    paths = set(old["sources"]) | {str(HERE / name) for name in
        ("prefill_precision_probe.py", "launch_prefill_precision_probe.py", "run_prefill_precision_probe.py")}
    sources = {path: paired.sha(Path(path)) for path in paths}
    paired.save(base / "configuration.json", dict(reference=str(RESULTS / "batch_bucket_probe_r3"),
        case=args.case, template=template, engine=paired.engine(), sources=sources,
        performance_valid=False, unchanged_workload=True, fp32_allreduce=args.fp32_allreduce,
        fixed_allreduce=args.fixed_allreduce,
        budget="State16+Factor32768; KV524288"))
    snapshot = base / "sources"
    snapshot.mkdir()
    for path, digest in sources.items():
        target = snapshot / digest
        if not target.exists():
            target.write_bytes(Path(path).read_bytes())
    jobs = paired.read(Path(old["input"]))["jobs"]
    assert paired.sha(Path(old["input"])) == old["input_sha256"]
    offsets = paired.read(RESULTS / "batch_bucket_probe_r3/arrival_contract.json")["offsets"]
    serving, runner = driver.serving, driver.serving.runner
    await driver.idle()
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(old["prefill_cost"]), Path(old["restore_cost"])
    serving.SOURCE_HASHES = sources
    serving.template = lambda key: deepcopy(template)
    serving.ACTIVE_METHOD = "precision"
    serving.TEMPLATES["precision"] = HERE / "launch_prefill_precision_probe.py"
    old_send = runner.h.runner.send
    async def send(session, job, rid, *pos, **kwargs):
        if rid in ("warmup_lifecycle", "control_start", "control_stop"):
            job = serving.baseline.control_job(jobs)
        result = await old_send(session, job, rid, *pos, **kwargs)
        if rid == "warmup_lifecycle":
            await serving.warm.prime(session, base / "execution_warmup.json")
        return result
    runner.launch, runner.h.runner.send, runner.OUT = serving.launch, send, base
    await asyncio.wait_for(runner.run("state", False, argparse.Namespace(requests=132, rate=8,
        only="plain", port_base=31700), jobs, offsets), 1800)
    reports = [paired.read(base / "state_plain" / f"precision_rank{rank}.json") for rank in range(4)]
    assert all(report["final_cache_restore_equal"] for report in reports)
    print(json.dumps([dict(rank=r["rank"], first_different={mode: next(
        (name for name, value in stages.items() if not value["exact_equal"]), None)
        for mode, stages in r["modes"].items()}) for r in reports]), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--case", choices=tuple(paired.CASES), default="b1_5981")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fp32-allreduce", action="store_true")
    mode.add_argument("--fixed-allreduce", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        raise ValueError("Invalid tag")
    asyncio.run(main(args))
