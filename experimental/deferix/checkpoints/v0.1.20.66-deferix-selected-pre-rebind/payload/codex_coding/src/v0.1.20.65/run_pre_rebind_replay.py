"""One original-load replay of the historical 100.404 ms pre-rebind arm."""

import argparse
import asyncio
from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil
import signal
import sys

sys.dont_write_bytecode = True
import run_group_rows_key_rebind_e2e as previous

base = previous.base
PARENT = base.BASE / "group_rows_key_rebind_e2e_20261023_r1/baseline"
ORIGINAL_VERIFY = base.verify


def expected_configuration():
    parent = base.driver.read(PARENT / "configuration.json")
    base.require(parent["group_rows_key_rebind"] is False and parent["cross_transaction_group_rows"] is True,
                 "Wrong pre-rebind parent")
    base.require(parent["withdraw_fact_count_fix"] is True and parent["source_mapped_diagnostic"] is False,
                 "Wrong parent features")
    for filename, digest in parent["source_hashes"].items():
        source = Path(filename)
        base.require(base.guard.sha(source) == digest, f"Current source differs from historical launch: {source}")
        base.require(base.guard.sha(PARENT / "sources" / source.relative_to(base.ROOT)) == digest,
                     f"Historical archive changed: {source}")
    result = deepcopy(parent)
    for source in (Path(__file__).absolute(), base.HERE / "analyze_frozen_best_replay.py"):
        result["source_hashes"][str(source)] = base.guard.sha(source)
    return result


def verify(path):
    config = ORIGINAL_VERIFY(path)
    base.require(config == expected_configuration(), "Unexpected configuration changes")
    for filename in ("arrival_contract.json", "engine.patch", "model_location_receipt.json"):
        base.require(base.guard.sha(path / filename) == base.guard.sha(PARENT / filename), f"Changed {filename}")
    base.require(base.guard.sha(path / "parent_configuration.json") == base.guard.sha(PARENT / "configuration.json"),
                 "Changed parent configuration")
    return config


def prepare(path):
    config = expected_configuration()
    path.mkdir(parents=True, exist_ok=False)
    for filename, digest in config["source_hashes"].items():
        source = Path(filename)
        frozen = path / "sources" / source.relative_to(base.ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, frozen)
        base.require(base.guard.sha(frozen) == digest, f"Source changed while freezing: {source}")
    for filename in ("arrival_contract.json", "engine.patch"):
        shutil.copyfile(PARENT / filename, path / filename)
    shutil.copyfile(PARENT / "configuration.json", path / "parent_configuration.json")
    base.driver.save(path / "configuration.json", config)
    base.driver.save(path / "model_location_receipt.json", base.model_receipt(config))
    base.driver.save(path / "profile_contract.json", dict(
        configuration=base.guard.sha(path / "configuration.json"), arrival=base.guard.sha(path / "arrival_contract.json"),
        parent=base.guard.sha(PARENT / "configuration.json"), model=base.guard.sha(path / "model_location_receipt.json")))
    return verify(path)


def configure():
    base.PARENT = PARENT
    base.verify = verify


def execute(output, prepare_only=False):
    base.require(not output.exists(), "Preserve existing runs; choose a new tag")
    output.mkdir(parents=True)
    cleared = base.clean_environment()
    base.driver.save(output / "comparison_configuration.json", dict(
        development="v0.1.20.65", parent=str(PARENT), gpus=list(base.GPUS), rate=8, requests=132,
        rounds=1, trials=["baseline"], cleared_environment=cleared,
        scope="One pre-rebind replay with the exact historical launch template; no new probe or optimization",
        stop="One complete valid measurement or first contract/resource/execution failure"))
    try:
        path = output / "baseline"
        prepare(path)
        if prepare_only:
            base.driver.save(output / "status.json", dict(status="prepared", serving_started=False))
            return
        before = base.guard.resource_snapshot()
        base.baseline.events.base.require_selected_idle(before, base.GPUS)
        base.baseline.events.port_idle()
        base.driver.save(path / "resources_before.json", before)
        command = [sys.executable, "-B", str(Path(__file__).absolute()), "--tag", output.name, "--child"]
        base.driver.save(path / "command.json", dict(argv=command, cwd=str(base.ROOT)))
        base.driver.save(output / "status.json", dict(status="running", current="baseline", completed=[]))
        print("BEGIN pre-rebind baseline", flush=True)
        try:
            with (path / "driver.log").open("x") as log:
                code = base.guard.run_owned_child(command, log)
        finally:
            after = base.guard.resource_snapshot()
            base.driver.save(path / "resources_after.json", after)
            base.baseline.events.base.require_selected_idle(after, base.GPUS)
            base.baseline.events.port_idle()
        base.require(code == 0, f"Replay failed: {code}; logs retained")
        verify(path)
        metrics = base.driver.read(path / "status.json")["metrics"]
        base.driver.save(output / "status.json", dict(status="complete", completed=[dict(arm="baseline", metrics=metrics)]))
        print(f"DONE pre-rebind baseline: {metrics['ttft_ms']['mean']:.3f} ms", flush=True)
    except BaseException as error:
        base.driver.save(output / "status.json", dict(status="failed", error=repr(error)))
        raise


def analyze(output):
    import analyze_frozen_best_replay as audit

    current = audit.load_arm(output, "baseline")
    status = base.driver.read(output / "status.json")
    base.require(len(status["completed"]) == 1, "Expected one measured arm")
    config = verify(output / "baseline")
    parent = base.driver.read(PARENT / "configuration.json")
    reduced = deepcopy(config)
    for source in (str(Path(__file__).absolute()), str(base.HERE / "analyze_frozen_best_replay.py")):
        del reduced["source_hashes"][source]
    base.require(reduced == parent, "Historical configuration differs")
    refs = {
        "historical_pre_rebind": audit.load_arm(PARENT.parent, "baseline"),
        "historical_post_rebind": audit.load_arm(PARENT.parent, "candidate"),
        "frozen_best_retest": audit.load_arm(base.BASE / "frozen_best_replay_e2e_20261023_r2", "plain"),
        "historical_frozen_best": audit.load_arm(base.BASE / "snapshot_assembly_profile_20261023_r1", "plain"),
    }
    joined = {name: audit.join_requests(current, ref, name) for name, ref in refs.items()}
    counters, receipts = {}, []
    for name, arm in {"current": current, **refs}.items():
        counters[name] = {}
        for rank in range(4):
            start, stop = [audit.read(arm["lane"] / f"memory_rank{rank}_{phase}.json") for phase in ("start", "stop")]
            counters[name][str(rank)] = {key: audit.get(stop["full_factor"], key) - audit.get(start["full_factor"], key)
                                         for key in audit.TIMERS}
            counters[name][str(rank)]["stop_counts"] = {key: audit.get(stop["full_factor"], key) for key in (
                "reclaim_value.snapshot_captures", "reclaim_value.reclaim_reuse_groups_rebuilt",
                "reclaim_value.reclaim_reuse_group_hits", "reclaim_value.lightweight_withdraw_group_rows_reuses")}
            if name == "current":
                for snapshot in (start, stop):
                    receipt = snapshot["group_rows_key_rebind"]
                    base.require(receipt == audit.read(refs["historical_pre_rebind"]["lane"] /
                                 f"memory_rank{rank}_stop.json")["group_rows_key_rebind"], "Effective method changed")
                    base.require(receipt["enabled"] is False, "Rebind unexpectedly enabled")
                    for flag in ("cross_transaction_group_rows", "withdraw_fact_count_fix", "native_sequence_identity",
                                 "ready_prefix_inheritance", "lightweight_split_publish", "lightweight_withdraw_delta"):
                        base.require(snapshot[flag]["enabled"] is True, f"Changed runtime feature {flag}")
                    receipts.append(dict(rank=rank, receipt=receipt))
    comparisons = {name: dict(metrics=ref["metrics"], numeric_improvement_percent=
        100 * (ref["metrics"]["ttft_ms"]["mean"] - current["metrics"]["ttft_ms"]["mean"]) /
        ref["metrics"]["ttft_ms"]["mean"], same_round_causal=False) for name, ref in refs.items()}
    summary = dict(metrics=current["metrics"], comparisons=comparisons, requests=joined, rank_counters=counters,
                   effective_receipts=receipts, source_and_template_match=True, spc_matching_baseline="missing")
    directory = output / "analysis"
    directory.mkdir(exist_ok=True)
    base.driver.save(directory / "summary.json", summary)
    rows = [row for comparison in joined.values() for row in comparison["requests"]]
    with (directory / "request_deltas.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Pre-rebind replay", "", "One plain E2E; same historical launch template and effective method.", "",
             "Qwen3.5-35B-A3B; ToolMind132; rate8; seed25402; TP4/GPU4-7; shared272; Factor34816; local4; max-running8.", "",
             "Matching contemporary SPC State-only: missing. Comparisons are numeric cross-run differences, not causal speedups.", "",
             "| Measurement | Mean TTFT ms | P50 ms | P99 ms | Numeric improvement % |", "|---|---:|---:|---:|---:|"]
    metric = current["metrics"]["ttft_ms"]
    lines.append(f"| Current pre-rebind replay | {metric['mean']:.3f} | {metric['p50']:.3f} | {metric['p99']:.3f} | - |")
    for name, value in comparisons.items():
        metric = value["metrics"]["ttft_ms"]
        lines.append(f"| {name} | {metric['mean']:.3f} | {metric['p50']:.3f} | {metric['p99']:.3f} | {value['numeric_improvement_percent']:.2f} |")
    lines += ["", "Rank0 cumulative stop-start timers; nested stages must not be added.", "",
              "| Stage | Historical pre-rebind ms | Current ms |", "|---|---:|---:|"]
    for name in audit.TIMERS:
        lines.append(f"| {name} | {counters['historical_pre_rebind']['0'][name]:.3f} | {counters['current']['0'][name]:.3f} |")
    lines += ["", "Counter values are stop endpoints, not assumed zero-based deltas.", ""]
    for name in ("historical_pre_rebind", "current"):
        values = [counters[name][str(rank)]["stop_counts"] for rank in range(4)]
        base.require(all(value == values[0] for value in values), "Four-rank counter disagreement")
        lines.append(f"- {name}: {json.dumps(values[0], sort_keys=True)}")
    for name, data in joined.items():
        lines += ["", f"{name}: {data['faster']} faster, {data['slower']} slower; "
                  f"cache differences {len(data['cache_differences'])}; output differences {len(data['output_differences'])}."]
    lines += ["", "All requests and output differences retained; no precision certification or new profiling.", ""]
    (directory / "report.md").write_text("\n".join(lines))
    print(json.dumps(dict(report=str(directory / "report.md"), mean=current["metrics"]["ttft_ms"]["mean"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--child", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    base.require(Path(args.tag).name == args.tag and args.tag not in (".", ".."), "Use directory name")
    configure()

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    output = base.BASE / args.tag
    if args.child:
        base.clean_environment()
        asyncio.run(previous.child(output / "baseline"))
    elif args.analyze_only:
        analyze(output)
    else:
        execute(output, args.prepare_only)


if __name__ == "__main__":
    main()
