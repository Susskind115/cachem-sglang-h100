"""One opt-in SPC timing capture using the frozen shared-budget controls."""

import argparse
import asyncio
from copy import deepcopy
import hashlib
from pathlib import Path
import signal
import subprocess
import sys

import run_shared_state_budget as shared

ROOT, HERE, BASE = shared.ROOT, shared.HERE, shared.BASE
driver, guard = shared.driver, shared.guard
TAG = "spc_state_timing_measure_20261019"
REFERENCE = BASE / "shared_state_budget_20261017_spc_r1/configuration.json"


def plain_config(config):
    result = deepcopy(config)
    result["experiment"] = "shared_state_budget"
    result["spc_observability"] = False
    result["launch_templates"]["spc_state_only"]["argv"][1] = str(HERE / "launch_lazy_candidate_pressure.py")
    return result


def verify(output):
    config = driver.read(output / "configuration.json")
    assert config["experiment"] == "spc_state_timing" and config["spc_observability"] is True
    assert config["launch_templates"]["spc_state_only"]["argv"][1] == str(HERE / "launch_spc_observability.py")
    shared.check_config(plain_config(config))
    receipt = driver.read(output / "diagnostic_contract.json")
    assert receipt["configuration_sha256"] == guard.sha(output / "configuration.json")
    assert receipt["arrival_sha256"] == guard.sha(output / "arrival_contract.json")
    assert config["input_sha256"] == guard.sha(Path(config["input"]))
    driver.guard.replay.check_manifest(config["source_hashes"])
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT / "main_lib/sglang")
    assert hashlib.sha256(patch).hexdigest() == receipt["engine_patch_sha256"]
    return config


def prepare(output):
    config = shared.prepare_trial(output, "spc")
    reference = driver.read(REFERENCE)
    template = config["launch_templates"]["spc_state_only"]
    assert template["argv"] == reference["launch_templates"]["spc_state_only"]["argv"]
    assert template["environment"] == reference["launch_templates"]["spc_state_only"]["environment"]
    template["argv"][1] = str(HERE / "launch_spc_observability.py")
    config.update(experiment="spc_state_timing", spc_observability=True,
                  reference_configuration=str(REFERENCE),
                  scope="One SPC diagnostic capture; original sync/greedy/local4/exact policy; not plain performance",
                  source_basis="Current source, controls matched to shared_state_budget SPC; observer only launch change")
    config["source_drift_vs_reference"] = {
        path: dict(reference=digest, current=config["source_hashes"].get(path))
        for path, digest in reference["source_hashes"].items()
        if config["source_hashes"].get(path) != digest
    }
    driver.save(output / "configuration.json", config)
    driver.save(output / "diagnostic_contract.json", dict(
        configuration_sha256=guard.sha(output / "configuration.json"),
        arrival_sha256=guard.sha(output / "arrival_contract.json"),
        engine_patch_sha256=guard.sha(output / "engine.patch"),
        template_delta="argv[1] only: launch_spc_observability.py; internally enables observer",
        requests=132, rounds=1, diagnostic=True, plain_baseline=False,
        reference_configuration=str(REFERENCE)))
    verify(output)
    print(f"PREPARED {output}", flush=True)


async def child(output):
    config = verify(output)
    await shared.lazy.child(output, "spc_state_only", 1)
    check_execution_receipts(output, config)
    verify(output)


def check_execution_receipts(output, config):
    shared.verify_trial_outputs(output, config)
    folder = output / "rate8/spc_state_only_r1"
    launch = driver.read(folder / "state_plain/server/launch.json")
    shared.flag(launch["argv"], "--convreplay-state-capture", "exact")
    reports = []
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = driver.read(folder / f"state_plain/memory_rank{rank}_{edge}.json")
            assert snap["state_capacity"] == 272 and snap["local_state_cap"] == 4
            assert snap["allocator"] == "greedy" and snap["asynchronous"] is False
            assert snap["kv_token_capacity"] == 524288 and snap["method"] == "spc_state_only"
            assert snap["prefill_graph"]["buckets"] == guard.BUCKETS
            ar = snap["custom_all_reduce_v2"]
            assert ar["class"] == "CustomAllReduceV2" and ar["disabled"] is False
            assert ar["max_pull_size"] == 33554432
            assert ar["config"]["graph"]["two_shot_pull_threshold"] == 33554432
            reports.append(dict(rank=rank, edge=edge, state_capacity=272, capture="exact",
                                allocator="greedy", asynchronous=False, graph_max=8192, ar_mib=32))
    return reports


def verify_captured(output):
    """Validate completed immutable receipts even after a verifier-only repair."""
    config = driver.read(output / "configuration.json")
    shared.check_config(plain_config(config))
    contract = driver.read(output / "diagnostic_contract.json")
    assert contract["configuration_sha256"] == guard.sha(output / "configuration.json")
    assert contract["arrival_sha256"] == guard.sha(output / "arrival_contract.json")
    assert contract["engine_patch_sha256"] == guard.sha(output / "engine.patch")
    assert config["input_sha256"] == guard.sha(Path(config["input"]))
    for filename, expected in config["source_hashes"].items():
        frozen = output / "sources" / Path(filename).relative_to(ROOT)
        assert guard.sha(frozen) == expected, f"Captured source changed: {frozen}"
    reports = check_execution_receipts(output, config)
    folder = output / "rate8/spc_state_only_r1"
    assert driver.read(folder / "state_plain/status.json") == dict(status="completed", requests=132)
    validation = driver.read(folder / "validation.json")
    assert validation["status"] == "passed" and validation["requests"] == 132
    destination = output / "posthoc_execution_validation.json"
    assert not destination.exists(), "Existing posthoc receipt retained"
    driver.save(destination, dict(status="passed", diagnostic=True, plain_baseline=False,
        original_driver_status=driver.read(output / "status.json"),
        correction="Use existing prefill_graph/custom_all_reduce_v2 receipts; no serving rerun",
        captured_sources_checked=len(config["source_hashes"]), execution=reports,
        verifier_sha256=guard.sha(Path(__file__)), metrics=validation["metrics"]))
    print(f"VERIFIED captured SPC run: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--verify-captured", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("tag must be one directory name")
    output = BASE / args.tag
    if args.verify_captured:
        verify_captured(output)
        return
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        asyncio.run(child(output))
        return
    if not output.exists():
        prepare(output)
    config = verify(output)
    assert driver.read(output / "status.json")["status"] == "prepared", "Existing attempt retained"
    if args.prepare_only:
        return
    guard.require_idle(guard.resource_snapshot())
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--tag", args.tag, "--child"]
    driver.save(output / "command.json", dict(argv=command, cwd=str(ROOT)))
    driver.save(output / "resources_before.json", guard.resource_snapshot())
    driver.save(output / "status.json", dict(status="running", diagnostic=True))
    try:
        with (output / "driver.log").open("x") as stream:
            code = guard.run_owned_child(command, stream)
        if code:
            raise RuntimeError(f"SPC diagnostic child exited {code}; preserve driver.log")
        verify(output)
        metrics = driver.read(output / "rate8/spc_state_only_r1/validation.json")["metrics"]
        driver.save(output / "status.json", dict(status="complete", diagnostic=True,
            plain_baseline=False, completed=[dict(repeat=1, metrics=metrics)]))
        print(f"COMPLETE SPC diagnostic mean TTFT {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
    except BaseException as error:
        driver.save(output / "status.json", dict(status="failed", diagnostic=True, error=repr(error)))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


if __name__ == "__main__":
    main()
