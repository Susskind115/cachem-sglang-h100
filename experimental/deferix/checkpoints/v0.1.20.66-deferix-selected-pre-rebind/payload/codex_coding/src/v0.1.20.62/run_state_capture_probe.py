"""Two serial State-capture diagnostics with frozen sources and owned cleanup.

--prepare-only is CPU-only. Timing is diagnostic, not a benchmark.
"""

import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import signal
import subprocess
import sys

import run_spc_dynamic_cap as previous
from state_capture_probe import EXPECTED_RIDS, TARGETS

HERE, ROOT, BASE = previous.HERE, previous.ROOT, previous.BASE
driver, guard = previous.driver, previous.guard
ARMS = {arm: previous.ARMS[arm] for arm in ("baseline", "dynamic")}
TAG = "state_capture_probe_20261017"
EXPERIMENT = "state_capture_probe"
PROBE_SCHEMA = 1
require = previous.require


def source_paths():
    paths = previous.source_paths()
    paths.update(HERE.glob("*state_capture_probe*.py"))
    paths.update(HERE / name for name in (
        "launch_state_capture_probe.py", "state_capture_probe.py", "run_state_capture_probe.py",
        "test_state_capture_probe_contract.py"))
    for path in paths:
        require(path.is_file(), f"Missing required diagnostic source: {path}")
    return paths


def engine_identity():
    engine = ROOT / "main_lib/sglang"
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=engine)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip()
    return dict(head=head, patch_sha256=hashlib.sha256(patch).hexdigest())


def check_config(config):
    """Validate diagnostic identity before checking shared launch invariants.

    The legacy validator names its own entrypoint and experiment. A validated,
    in-memory projection changes only those identities and removes our one flag;
    the real configuration and archived argv always retain the diagnostic names.
    """
    arm = config["experiment_arm"]
    require(arm in ARMS, f"Unknown arm: {arm}")
    require(config["experiment"] == EXPERIMENT and config["diagnostic"] is True and
            config["performance_comparison"] is False, "Wrong diagnostic identity")
    require(config["state_capture_probe"] == "targeted", "Wrong probe mode")
    require(config["probe_stats_schema"] == PROBE_SCHEMA, "Probe stats schema changed")
    require(config["rounds"] == 1 and config["order"] == [dict(method="spc_state_only", repeat=1)],
            "Only one diagnostic trial per arm is allowed")
    template = config["launch_templates"]["spc_state_only"]
    argv = template["argv"]
    require(argv[1] == str(HERE / "launch_state_capture_probe.py"), "Wrong diagnostic launcher")
    require(argv.count("--state-capture-probe") == 1 and
            guard.value(argv, "--state-capture-probe") == "targeted", "Wrong probe launch flag")
    projected = deepcopy(config)
    projected["experiment"] = "spc_dynamic_cap"
    projected_argv = projected["launch_templates"]["spc_state_only"]["argv"]
    projected_argv[1] = str(previous.HERE / "launch_spc_dynamic_cap.py")
    index = projected_argv.index("--state-capture-probe")
    del projected_argv[index:index + 2]
    previous.check_config(projected)


def prepare_trial(output, arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    require(not output.exists(), f"Existing trial retained: {output}")
    additions = source_paths()
    identity = engine_identity()
    config = previous.prepare_trial(output, arm)
    argv = config["launch_templates"]["spc_state_only"]["argv"]
    argv[1] = str(HERE / "launch_state_capture_probe.py")
    argv.extend(["--state-capture-probe", "targeted"])
    config.update(experiment=EXPERIMENT, diagnostic=True, performance_comparison=False,
                  state_capture_probe="targeted", probe_stats_schema=PROBE_SCHEMA,
                  probe_engine_identity=identity, rounds=1,
                  order=[dict(method="spc_state_only", repeat=1)],
                  scope="Rank0 targeted State capture observer; identical source in both arms",
                  limits=["Diagnostic only; observer overhead is not a performance comparison.",
                          "One baseline and one dynamic trial; stop on first failure.",
                          "Require schema1 observer coverage and original four-rank lifecycle records.",
                          "No precision certification or change to State capture semantics."])
    require(config["engine_tracked_diff_sha256"] == identity["patch_sha256"],
            "Actual engine patch changed during prepare")
    for path in sorted(additions):
        digest = guard.sha(path)
        require(str(path) not in config["source_hashes"] or
                config["source_hashes"][str(path)] == digest, f"Source changed during prepare: {path}")
        config["source_hashes"][str(path)] = digest
        previous.freeze_file(output, path, digest)
    require(engine_identity() == identity, "Engine changed during prepare")
    check_config(config)
    driver.save(output / "configuration.json", config)
    driver.save(output / "online_contract.json", dict(
        experiment=EXPERIMENT, diagnostic=True, experiment_arm=arm,
        configuration_sha256=guard.sha(output / "configuration.json"),
        arrival_sha256=guard.sha(output / "arrival_contract.json"),
        engine_patch_sha256=config["engine_tracked_diff_sha256"], engine_identity=identity,
        input_sha256=config["input_sha256"], sources=config["source_hashes"]))
    driver.save(output / "status.json", prepared_status())
    return config


def verify_prepared(output):
    config = driver.read(output / "configuration.json")
    receipt = driver.read(output / "online_contract.json")
    check_config(config)
    require(receipt["experiment"] == EXPERIMENT and receipt["diagnostic"] is True and
            receipt["experiment_arm"] == config["experiment_arm"], "Diagnostic receipt mismatch")
    for filename, key in (("configuration.json", "configuration_sha256"),
                          ("arrival_contract.json", "arrival_sha256")):
        require(receipt[key] == guard.sha(output / filename), f"Receipt mismatch: {filename}")
    require(receipt["sources"] == config["source_hashes"], "Source receipt mismatch")
    require(receipt["input_sha256"] == config["input_sha256"] == guard.sha(Path(config["input"])),
            "Frozen input changed")
    require(receipt["engine_patch_sha256"] == config["engine_tracked_diff_sha256"] ==
            guard.sha(output / "engine.patch"), "Actual engine patch receipt mismatch")
    require(receipt["engine_identity"] == config["probe_engine_identity"] == engine_identity(),
            "Live engine changed after prepare")
    guard.replay.check_manifest(config["source_hashes"])
    require(source_paths() <= {Path(path) for path in config["source_hashes"]},
            "New diagnostic source is missing from the frozen manifest")
    for path, digest in config["source_hashes"].items():
        require(guard.sha(output / "sources" / Path(path).relative_to(ROOT)) == digest,
                f"Archived source changed: {path}")
    return config


def require_probe_schema():
    require(PROBE_SCHEMA == 1, "Unsupported observer stats schema")


def verify_probe_receipts(output, config):
    """Bind schema1 records to independent per-chunk admission coordinates."""
    lane = output / "rate8/spc_state_only_r1/state_plain"
    launch = driver.read(lane / "server/launch.json")
    require(launch["experiment_sources"] == config["source_hashes"], "Launch source contract changed")
    expected_argv = list(config["launch_templates"]["spc_state_only"]["argv"])
    expected_argv[expected_argv.index("--port") + 1] = "32540"
    require(launch["argv"] == expected_argv, "Actual diagnostic launch argv changed")
    require(launch["template"] == str(HERE / "launch_state_capture_probe.py"),
            "Actual launch receipt uses a legacy template identity")
    sources = [HERE / "state_capture_probe.py", HERE / "launch_state_capture_probe.py"]
    sources.extend(ROOT / "main_lib/sglang/python/sglang/srt/mem_cache" / name for name in (
        "replayssm_convreplay_runtime.py", "convreplay_plan_transition.py"))
    provenance = {str(path): config["source_hashes"][str(path)] for path in sources}
    pairs = []
    for rank in range(4):
        pairs.append({edge: driver.read(lane / f"memory_rank{rank}_{edge}.json")
                      ["spc_relax"]["state_capture_probe"] for edge in ("start", "stop")})
        if rank:
            for edge, snap in pairs[-1].items():
                require(snap == dict(schema_version=1, mode="disabled", requested_mode="targeted",
                    rank=rank, enabled=False, observation_rank=0, payload_included=False,
                    manifest={}, coverage={}, records=[], admissions_by_rid={}, completed_rids=[],
                    errors=[], dropped=0), f"rank{rank}/{edge}: observation must be disabled")
    return verify_probe_stats(pairs[0]["start"], pairs[0]["stop"],
                              argv=launch["argv"][2:], sources=provenance)


def nonnegative_integer(value, name):
    require(type(value) is int and value >= 0, f"Invalid observer counter/coordinate: {name}")
    return value


def verify_probe_stats(start, stop, *, argv, sources):
    targets = {rid: name for name, spec in TARGETS.items() for rid in spec["rids"]}
    require(len(targets) == 6 and len(EXPECTED_RIDS) == 132, "Target/workload contract changed")
    manifest_targets = {name: dict(route=list(spec["route"]), rids=list(spec["rids"]))
                        for name, spec in TARGETS.items()}
    counts = ("prepare_count", "admission_count", "completed_count", "unique_admitted_count",
              "unique_completed_count", "target_admissions", "record_count", "dropped", "error_count")
    for edge, snap in (("start", start), ("stop", stop)):
        require(type(snap["schema_version"]) is int and snap["schema_version"] == 1 and
                snap["mode"] == "targeted" and type(snap["rank"]) is int and snap["rank"] == 0 and
                snap["enabled"] is True and type(snap["observation_rank"]) is int and
                snap["observation_rank"] == 0 and snap["payload_included"] is (edge == "stop"),
                f"rank0/{edge}: observer identity/payload mismatch")
        require(nonnegative_integer(snap["dropped"], "dropped") == 0 and snap["errors"] == [],
                f"rank0/{edge}: dropped/error observer records")
        manifest = snap["manifest"]
        require(manifest["targets"] == manifest_targets and
                manifest["expected_rids"] == list(EXPECTED_RIDS) and
                manifest["null_means"] == "not_observed" and
                manifest["at_fields"] == ["prepare_sequence", "request_row"] and
                manifest["span_fields"] == ["prefix", "end", "input_length"],
                f"rank0/{edge}: observer target/record contract changed")
        require(manifest["sources"] == sources and manifest["argv"] == argv,
                f"rank0/{edge}: observer source/argv provenance mismatch")
        for key in counts:
            nonnegative_integer(snap["coverage"][key], key)
        require(snap["coverage"]["dropped"] == snap["coverage"]["error_count"] == 0,
                f"rank0/{edge}: dropped/error counters")
    require(all(start["coverage"][key] == 0 for key in counts) and
            not start["coverage"]["admission_rids"] and not start["coverage"]["completed_rids"] and
            not start["coverage"]["target_record_counts"] and not start["records"] and
            not start["admissions_by_rid"] and not start["completed_rids"] and
            not start["manifest"]["configuration_segments"], "Observer start includes warmup probes")
    require({k: v for k, v in start["manifest"].items() if k != "configuration_segments"} ==
            {k: v for k, v in stop["manifest"].items() if k != "configuration_segments"},
            "Observer manifest changed after start")
    coverage = stop["coverage"]
    require(coverage["workload_complete"] is True and coverage["target_coverage_complete"] is True,
            "Observer reports incomplete workload/target coverage")
    for key in ("missing_admitted_rids", "missing_completed_rids", "unexpected_admitted_rids",
                "unexpected_completed_rids", "duplicate_completed_rids", "admitted_without_completion",
                "completed_without_admission"):
        require(coverage[key] == [], f"Observer coverage failure: {key}")
    require(set(stop["admissions_by_rid"]) == set(EXPECTED_RIDS), "Admission RID inventory differs")
    inventory, seen_at = [], set()
    expected_target = set()
    for rid, coordinates in stop["admissions_by_rid"].items():
        require(type(coordinates) is list and bool(coordinates), f"No admissions: {rid}")
        normalized = []
        for at in coordinates:
            require(type(at) is list and len(at) == 2, f"Invalid admission coordinate: {rid}")
            sequence, row = (nonnegative_integer(value, rid) for value in at)
            require(1 <= sequence <= coverage["prepare_count"] and (sequence, row) not in seen_at,
                    f"Duplicate/out-of-range admission coordinate: {rid}")
            seen_at.add((sequence, row))
            normalized.append((sequence, row))
            inventory.append(((sequence, row), rid))
            if rid in targets:
                expected_target.add(((sequence, row), rid))
        require(normalized == sorted(normalized), f"Admission coordinates out of order: {rid}")
    admitted = [rid for _, rid in sorted(inventory)]
    require(coverage["admission_rids"] == admitted and coverage["admission_count"] == len(inventory) and
            coverage["unique_admitted_count"] == 132, "Admission inventory/counters disagree")
    require(coverage["completed_rids"] == stop["completed_rids"] and
            Counter(stop["completed_rids"]) == Counter(EXPECTED_RIDS) and
            coverage["completed_count"] == coverage["unique_completed_count"] == 132,
            "Measured workload completion coverage differs")
    records = stop["records"]
    actual = []
    allowed_codes = {"NO_TRANSITION", "OBS_DISABLED", "TARGET_ABSENT", "GROUP", "INTERVAL",
                     "ALIGN_REL", "ALIGN_64", "KMAX", "IDENTITY", "RESERVE_DESIRED",
                     "RESERVE_EXISTING", "RESERVE_CAPACITY", "RESERVED_NEW", "REUSED_RESERVED"}
    for record in records:
        rid, at = record["rid"], record["at"]
        require(rid in targets and record["target"] == targets[rid], "Record target/RID mismatch")
        require(type(at) is list and len(at) == 2 and all(type(v) is int for v in at),
                "Invalid record admission coordinate")
        require(record["decision"]["code"] in allowed_codes, "Observer ERROR/unknown terminal decision")
        actual.append((tuple(at), rid))
    require(len(actual) == len(set(actual)) and set(actual) == expected_target and
            actual == sorted(actual), "Missing, duplicate or replaced target chunk records")
    require(set(rid for _, rid in actual) == set(targets), "Not all six target RIDs have records")
    require(coverage["target_admissions"] == coverage["record_count"] == len(records) == len(expected_target)
            and coverage["target_record_counts"] == dict(Counter(r["rid"] for r in records)),
            "Target chunk counters disagree with independent admission inventory")
    segments = stop["manifest"]["configuration_segments"]
    require(type(segments) is list and bool(segments), "Missing measured runtime configuration")
    previous_at = 0
    for segment in segments:
        at, settings = segment["at"], segment["config"]
        require(type(at) is int and previous_at < at <= coverage["prepare_count"],
                "Invalid runtime configuration segment coordinate")
        require(type(settings["chunk"]) is int and settings["chunk"] > 0 and
                type(settings["kmax"]) is int and settings["kmax"] == 4 and
                settings["policy"] == "exact" and settings["budget"] == settings["capacity"] == 272,
                "Runtime capture configuration changed")
        previous_at = at
    return dict(schema_version=1, observation_rank=0, disabled_ranks=[1, 2, 3],
                requests=132, records=len(records), target_rids=sorted(targets),
                chunks_by_rid=dict(Counter(r["rid"] for r in records)),
                zero_start_verified=True, complete_chunk_coverage=True, dropped=0, errors=0)


def verify_lifecycle_receipts(output):
    """Keep the original all-rank lifecycle evidence independent of the probe."""
    lane = output / "rate8/spc_state_only_r1/state_plain"
    by_rank = [Counter() for _ in range(4)]
    stamp = re.compile(r"^\[[^\]]+ TP([0-3])\] ConvReplay State lifecycle (.*)$")
    for line in (lane / "server/server.log").read_text().split("\n"):
        match = stamp.match(line)
        if match:
            rank, body = match.groups()
            fields = dict(re.findall(r"(\w+)=(\S+)", body))
            if fields.get("owner") in EXPECTED_RIDS:
                by_rank[int(rank)][tuple(fields[key] for key in (
                    "action", "group", "endpoint", "owner", "slot", "generation"))] += 1
    require(all(counts for counts in by_rank) and all(counts == by_rank[0] for counts in by_rank),
            "Missing or inconsistent four-rank core State lifecycle records")
    for rank, counts in enumerate(by_rank):
        with (lane / f"events_rank{rank}.jsonl").open() as stream:
            journal = [json.loads(line) for line in stream if line.strip()]
        require(journal and journal[0]["kind"] == "start" and journal[-1]["kind"] == "stop" and
                sum(row["kind"] == "start" for row in journal) ==
                sum(row["kind"] == "stop" for row in journal) == 1,
                f"rank{rank}: missing/duplicate lifecycle boundaries")
        actions = Counter()
        for (action, *_), count in counts.items():
            actions[action] += count
        require(dict(actions) == {action: count for action, count in
                journal[-1]["snapshot"]["state_lifecycle"].items() if count},
                f"rank{rank}: lifecycle log/counter mismatch")
    return dict(ranks=4, lifecycle_events_per_rank=sum(by_rank[0].values()),
                source_contract="single launch experiment_sources shared by all TP workers")


def prepared_status():
    return dict(status="prepared", diagnostic=True, performance_comparison=False, completed=[])


def verify_trial_pristine(output):
    require(driver.read(output / "status.json") == prepared_status() and
            not (output / "rate8").exists(), f"Existing trial/results retained: {output}")
    require(not list(output.glob("*.log")) and not list(output.glob("*_command.json")),
            f"Existing execution artifacts retained: {output}")


async def run_trial(output):
    config = verify_prepared(output)
    verify_trial_pristine(output)
    require_probe_schema()
    try:
        # Linear-fast runs the existing physical SPC child and all core checks;
        # these checks read real arm fields without requiring a legacy identity.
        serving = driver.trial.serving
        original_launch = serving.launch
        original_template = serving.TEMPLATES["spc_state_only"]

        def launch(*args, **kwargs):
            # The inherited child assigns the legacy template label immediately
            # before launch. Correct that receipt at its original write point.
            serving.TEMPLATES["spc_state_only"] = HERE / "launch_state_capture_probe.py"
            return original_launch(*args, **kwargs)

        serving.launch = launch
        try:
            await previous.previous.previous.run_trial(output)
        finally:
            serving.launch = original_launch
            serving.TEMPLATES["spc_state_only"] = original_template
        receipts = verify_receipts(output, config)
        verify_prepared(output)
        result = driver.read(output / "status.json")
        require(result["status"] == "complete" and result["implementation_receipts_verified"] and
                result["cost_mode_receipts_verified"], "Missing inherited core receipts")
        result.update(status="diagnostic_complete", diagnostic=True, performance_comparison=False,
                      experiment=EXPERIMENT, experiment_arm=config["experiment_arm"],
                      dynamic_cap_receipts_verified=True, dynamic_cap_measured=receipts["dynamic"],
                      state_capture_probe_receipts_verified=True,
                      state_capture_probe_measured=receipts["probe"],
                      lifecycle_receipts_verified=True, lifecycle_measured=receipts["lifecycle"])
        driver.save(output / "status.json", result)
    except BaseException as error:
        driver.save(output / "status.json", dict(status="diagnostic_failed", diagnostic=True,
                    performance_comparison=False, experiment=EXPERIMENT,
                    experiment_arm=config["experiment_arm"], error=repr(error)))
        raise


def verify_receipts(output, config):
    return dict(dynamic=previous.verify_receipts(output, config),
                probe=verify_probe_receipts(output, config),
                lifecycle=verify_lifecycle_receipts(output))


def planned_runs(output):
    return [dict(arm=arm, repeat=1, path=str(output.parent / f"{output.name}_{arm}_r1"))
            for arm in ARMS]


def matrix_contract(output):
    return dict(experiment=EXPERIMENT, development="v0.1.20.62", diagnostic=True,
                performance_comparison=False, runs=planned_runs(output), rounds=1,
                model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7], requests=132, rate=8,
                arrival_seed=25402, server_seed=42, state_capacity=272, global_budget=272,
                kv_tokens=524288, state_capture="exact", allocator="greedy", asynchronous=False,
                graph_max_tokens=8192, graph_buckets=guard.BUCKETS, ar_pull_mib=32,
                local_caps={arm: spec[0] for arm, spec in ARMS.items()},
                cost_modes={arm: spec[1] for arm, spec in ARMS.items()},
                linear_implementations={arm: spec[2] for arm, spec in ARMS.items()},
                dynamic_caps={arm: spec[3] for arm, spec in ARMS.items()},
                dynamic_cap_config=dict(previous.DEFAULT_CONFIG), state_capture_probe="targeted",
                probe_stats_schema=PROBE_SCHEMA, formal_baseline_replaced=False,
                stop="Two serial diagnostic trials or first resource/execution/receipt failure; retain raw")


def verify_matrix_prepared(output, matrix):
    require(matrix == matrix_contract(output), "Diagnostic matrix contract changed")
    verify_trial_pristine(output)
    contracts = []
    for run in matrix["runs"]:
        path = Path(run["path"])
        verify_trial_pristine(path)
        config = verify_prepared(path)
        require(config["experiment_arm"] == run["arm"], "Matrix/trial arm mismatch")
        contracts.append((config["source_hashes"], config["input_sha256"],
                          guard.sha(path / "arrival_contract.json"), config["warmup_shapes"],
                          config["probe_engine_identity"]))
    require(all(item == contracts[0] for item in contracts),
            "Diagnostic arms differ in source/input/arrivals/warmup/engine patch")


def prepare_matrix(output):
    runs = planned_runs(output)
    require(not output.exists() and not any(Path(run["path"]).exists() for run in runs),
            "Existing matrix/trial retained; choose another tag")
    source_paths()
    output.mkdir(parents=True, exist_ok=False)
    for run in runs:
        prepare_trial(Path(run["path"]), run["arm"])
        previous.previous.previous.previous.previous.share_archived_sources(
            Path(runs[0]["path"]), Path(run["path"]))
    matrix = matrix_contract(output)
    driver.save(output / "matrix.json", matrix)
    driver.save(output / "status.json", prepared_status())
    verify_matrix_prepared(output, matrix)
    return matrix


def execute(output, matrix):
    verify_matrix_prepared(output, matrix)
    require_probe_schema()
    completed = []
    try:
        for run in matrix["runs"]:
            verify_prepared(Path(run["path"]))
            guard.require_idle(guard.resource_snapshot())
            name = f"{run['arm']}_r1"
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       "--tag", Path(run["path"]).name, "--child"]
            driver.save(output / f"{name}_command.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="diagnostic_running", diagnostic=True,
                        performance_comparison=False, current=run, completed=completed))
            print(f"BEGIN diagnostic {name}", flush=True)
            with (output / f"{name}.log").open("x") as stream:
                code = guard.run_owned_child(command, stream)
            require(code == 0, f"{name} failed: {code}; raw evidence retained")
            result = driver.read(Path(run["path"]) / "status.json")
            require(result["status"] == "diagnostic_complete" and result["diagnostic"] is True and
                    result["performance_comparison"] is False and
                    result["experiment_arm"] == run["arm"] and
                    all(result[key] is True for key in (
                        "implementation_receipts_verified", "cost_mode_receipts_verified",
                        "dynamic_cap_receipts_verified", "state_capture_probe_receipts_verified",
                        "lifecycle_receipts_verified")),
                    f"{name}: missing diagnostic/core receipts")
            completed.append(dict(run, status=result["status"],
                                  state_capture_probe_measured=result["state_capture_probe_measured"]))
            print(f"DONE diagnostic {name}; raw retained, no performance comparison", flush=True)
        driver.save(output / "status.json", dict(status="diagnostic_complete", diagnostic=True,
                    performance_comparison=False, completed=completed))
    except BaseException as error:
        driver.save(output / "status.json", dict(status="diagnostic_failed", diagnostic=True,
                    performance_comparison=False, error=repr(error), completed=completed))
        raise
    finally:
        driver.save(output / "resources_after.json", guard.resource_snapshot())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=TAG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--child", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    output = BASE / args.tag
    if args.child:
        asyncio.run(run_trial(output))
        return
    if output.exists():
        matrix = driver.read(output / "matrix.json")
        verify_matrix_prepared(output, matrix)
    else:
        matrix = prepare_matrix(output)
    if args.prepare_only:
        print(f"Prepared {output}; two diagnostic trials; no GPU queried or launched")
        return
    execute(output, matrix)


if __name__ == "__main__":
    main()
