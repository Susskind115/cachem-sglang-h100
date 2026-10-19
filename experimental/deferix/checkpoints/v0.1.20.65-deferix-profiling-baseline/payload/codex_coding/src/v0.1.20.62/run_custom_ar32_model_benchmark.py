"""Five fresh servers; native/fixed collectives paired within each real batch."""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path

import run_batch_bucket_probe as paired
from custom_ar32_config import configure_env

HERE, RESULTS = paired.HERE, paired.RESULTS
MODES = ("native_eager", "expanded_eager", "native_graph8", "expanded_graph8", "native_graph6_8", "expanded_graph6_8")

async def main(args):
    import run_factor_reclaim_minimal as driver
    base = RESULTS / args.tag
    base.mkdir(exist_ok=False)
    old = paired.read(RESULTS / "batch_bucket_probe_r3/configuration.json")
    paths = set(old["sources"]) | {str(HERE / name) for name in
        ("custom_ar32_model_benchmark.py", "launch_custom_ar32_model_benchmark.py", "run_custom_ar32_model_benchmark.py", "custom_ar32_config.py")}
    payload = {path:Path(path).read_bytes() for path in paths}
    sources = {path:paired.sha(Path(path)) for path in paths}
    templates = {}
    for i,case in enumerate(paired.CASES):
        template = deepcopy(old["launch_templates"][case])
        template["argv"][1] = str(HERE / "launch_custom_ar32_model_benchmark.py")
        template["argv"][template["argv"].index("--port")+1] = str(31800+i*10)
        template["environment"] = configure_env(template["environment"],True)
        templates[case] = template
    engine = paired.engine()
    paired.save(base / "configuration.json", dict(reference=str(RESULTS / "batch_bucket_probe_r3"),
        cases=list(paired.CASES), shapes=list(map(list,paired.SHAPES)), templates=templates,
        engine=engine, sources=sources, model=old["model"], tp=4, gpus=[4,5,6,7],
        input=old["input"], input_sha256=old["input_sha256"], arrival_seed=25402, server_seed=42,
        contract=dict(rounds=3,modes=list(MODES),warmups_per_mode=2,same_snapshot=True,online_ttft_valid=False),
        budget="State16+Factor32768; KV524288", stage_hooks=False, profiler=False))
    snapshot = base / "sources"
    snapshot.mkdir()
    for path,digest in sources.items():
        target = snapshot / digest
        if not target.exists():
            target.write_bytes(payload[path])
    jobs = paired.read(Path(old["input"]))["jobs"]
    assert paired.sha(Path(old["input"])) == old["input_sha256"]
    arrival_path = RESULTS / "batch_bucket_probe_r3/arrival_contract.json"
    (base / "arrival_contract.json").write_bytes(arrival_path.read_bytes())
    offsets = paired.read(arrival_path)["offsets"]
    serving,runner = driver.serving,driver.serving.runner
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST,serving.RESTORE_COST = Path(old["prefill_cost"]),Path(old["restore_cost"])
    serving.SOURCE_HASHES = sources
    serving.template = lambda key:deepcopy(templates[key])
    old_send = runner.h.runner.send
    for i,case in enumerate(paired.CASES):
        assert paired.engine() == engine
        assert all(paired.sha(Path(path)) == digest for path,digest in sources.items())
        await driver.idle()
        folder = base / case
        folder.mkdir()
        serving.ACTIVE_METHOD = case
        serving.TEMPLATES[case] = HERE / "launch_custom_ar32_model_benchmark.py"
        async def send(session,job,rid,*pos,**kwargs):
            if rid in ("warmup_lifecycle","control_start","control_stop"):
                job = serving.baseline.control_job(jobs)
            result = await old_send(session,job,rid,*pos,**kwargs)
            if rid == "warmup_lifecycle":
                await serving.warm.prime(session,folder / "execution_warmup.json")
            return result
        runner.launch,runner.h.runner.send,runner.OUT = serving.launch,send,folder
        print("BEGIN",case,flush=True)
        await asyncio.wait_for(runner.run("state",False,argparse.Namespace(requests=132,rate=8,
            only="plain",port_base=31800+i*10),jobs,offsets),1800)
        reports = [paired.read(folder / "state_plain" / f"collective_rank{rank}.json") for rank in range(4)]
        expected = {(mode,r) for mode in MODES for r in range(3)}
        for rank,report in enumerate(reports):
            assert report["rank"] == rank and report["case"] == case
            assert (report["batch"],report["tokens"]) == paired.SHAPES[i]
            assert report["final_cache_restore_equal"] and len(report["rows"]) == 18
            assert {(row["mode"],row["round"]) for row in report["rows"]} == expected
            assert all(report[key] == reports[0][key] for key in ("rids","lengths","prefixes","input_sha256"))
        paired.save(folder / "validation.json",dict(passed=True,rank_reports=4,samples_per_mode=3))
        print("DONE",case,flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="custom_ar32_model_r1")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".",".."):
        raise ValueError("Invalid tag")
    asyncio.run(main(args))
