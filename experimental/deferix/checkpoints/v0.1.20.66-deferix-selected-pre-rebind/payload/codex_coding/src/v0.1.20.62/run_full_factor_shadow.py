"""Serial frozen Full lazy pressure trials; shadow replay is not closed-loop evidence.

This runner launches GPU services only when explicitly executed, never on import.
The separately maintained launch_full_factor_shadow.py owns replay instrumentation.
"""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import signal
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "codex_coding/results/v0.1.20.62"
LAUNCHER = HERE / "launch_full_factor_shadow.py"


def shadow_template(template, mode, directory, solver="a_only"):
    result = deepcopy(template)
    argv = result["argv"]
    assert argv[argv.index("--candidate-maintenance") + 1] == "lazy"
    assert "--candidate-audit-dir" not in argv
    assert "--state-planner-shadow" not in argv
    argv[1] = str(LAUNCHER)
    argv.extend(["--state-planner-shadow", mode])
    argv.extend(["--state-planner-shadow-solver", solver])
    if mode == "compare":
        argv.extend(["--state-planner-shadow-dir", str(directory)])
    return result


def prepare(output, args, base):
    if not LAUNCHER.is_file():
        raise FileNotFoundError(f"Required launcher is not available: {LAUNCHER}")
    original = base.current.templates
    original_driver_templates = base.driver.templates
    try:
        config = base.prepare(output, argparse.Namespace(arm="lazy", audit=False, rounds=args.rounds))
    finally:
        base.current.templates = original
        base.driver.templates = original_driver_templates
    full = config["launch_templates"]["full_factor"]
    config["launch_templates"] = {"full_factor": shadow_template(full, args.mode, output / "shadow/r1", args.solver)}
    config["methods"] = {"full_factor": config["methods"]["full_factor"]}
    config["state_capture"] = {"full_factor": "leftsnap"}
    config["state_equivalent_budget"] = 272
    config["factor_token_capacity"] = 32768
    config["source_hashes"][str(Path(__file__).resolve())] = base.driver.sha(Path(__file__))
    config["source_hashes"][str(LAUNCHER)] = base.driver.sha(LAUNCHER)
    config.update(
        state_planner_shadow=args.mode,
        shadow_solver=args.solver,
        shadow_directories={str(r): str(output / f"shadow/r{r}") for r in range(1, args.rounds + 1)},
        source_basis="Unchanged frozen32768 lazy pressure; Full State16 leftsnap 8K/AR32",
        scope=f"Same-snapshot AB mirror versus {args.solver}; active remains AB; no closed-loop performance claim",
        frozen_contract=dict(requests=132, rate=8, arrival_seed=25402, server_seed=42,
                             state_capacity=16, factor_tokens=32768, factor_pages=2048,
                             capture="leftsnap", graph_max_tokens=8192, ar_pull_mib=32,
                             candidate_maintenance="lazy", active_planner="AB",
                             workload_and_arrivals="unchanged", serial_only=True),
        limits=["Shadow layouts never actuate; score differences do not imply TTFT benefit.",
                "Compare includes replay/queue/instrumentation overhead; off is an overhead control.",
                "SPC State-only and previous Deferix matching baselines are not run by this runner.",
                "Precision remains uncertified; frozen workload, warmup, resources and pressure checks retained."])
    argv = config["launch_templates"]["full_factor"]["argv"]
    for flag, value in (("--convreplay-online-cache-budget", "16"),
                        ("--convreplay-materialized-state-capacity", "16"),
                        ("--convreplay-full-factor-token-capacity", "32768"),
                        ("--convreplay-factor-pool-pages", "2048"),
                        ("--convreplay-state-capture", "leftsnap"),
                        ("--random-seed", "42")):
        assert base.driver.guard.value(argv, flag) == value, flag
    arrivals = base.driver.read(output / "arrival_contract.json")
    assert arrivals["seed"] == 25402 and arrivals["rate"] == 8 and len(arrivals["offsets"]) == 132
    base.driver.save(output / "configuration.json", config)
    return config


async def child(output, args, base):
    driver = base.driver
    config = driver.read(output / "configuration.json")
    assert config["state_planner_shadow"] == args.mode
    assert config.get("shadow_solver", "a_only") == args.solver
    assert 1 <= args.repeat <= config["rounds"]
    driver.guard.require_idle(driver.guard.resource_snapshot())
    serving = driver.trial.serving
    original_launch = serving.launch

    def launch(*pos, **kwargs):
        original_template = serving.template

        def template(method):
            receipt = original_template(method)
            assert method == "full_factor"
            if args.mode == "compare":
                argv = receipt["argv"]
                argv[argv.index("--state-planner-shadow-dir") + 1] = config["shadow_directories"][str(args.repeat)]
            return receipt

        serving.template = template
        try:
            return original_launch(*pos, **kwargs)
        finally:
            serving.template = original_template

    serving.launch = launch
    try:
        await base.child(output, "full_factor", args.repeat)
    finally:
        serving.launch = original_launch


def validate_shadow_result(output, solver, save):
    from analyze_full_factor_shadow import analyze, differences, jsonl

    report = analyze(output)
    save(output / "shadow_validation.json", report)
    grid_solver = solver in ("grid_replace", "bucket_fast", "linear_hull")
    allowed = ("passed", "partial_input_rejected") if grid_solver else ("passed",)
    if report["validation_status"] not in allowed:
        raise AssertionError("Shadow diagnostics failed; see shadow_validation.json")
    expected = {"a_only": "FullFactorStatePlanner", "state_dp": "FullFactorStateDPPlanner",
                "grid_replace": "FullFactorGridPlanner", "bucket_fast": "FullFactorBucketPlanner",
                "linear_hull": "FullFactorLinearHullPlanner"}[solver]
    paired = report["measured_counters"].get("measured_paired", 0)
    if paired < 1:
        raise AssertionError("No measured active/shadow pair was validated")
    for directory in report["settings_manifests"]:
        for row in jsonl(Path(directory).parent / "shadow_results.jsonl"):
            if row.get("candidate_class") != expected:
                raise AssertionError("Unexpected shadow solver implementation")
            if grid_solver and row.get("type") == "shadow_rejected":
                if row.get("input_unchanged") is not True or not row.get("rejection"):
                    raise AssertionError("Rejected snapshot lacks qualification evidence")
                continue
            if not grid_solver and differences(row["candidate"]["allocation"], row["ab_a"]):
                raise AssertionError(f"A-stage equivalence failed: {row['snapshot_id']}")
    if grid_solver:
        checks = [r for p in report["processes"] for r in p["inventory_checks"] if r.get("measured")]
        polled = sum("candidate_feasible" in row and not row["worker_only"]
                     for p in report["processes"] for row in p.get("measured", []))
        if polled < 1 or len(checks) != polled:
            raise AssertionError("Missing live inventory checks for returned grid proposals")
    return dict(status=report["validation_status"], measured_pairs=paired, solver=solver,
                input_rejected=report["measured_counters"].get("measured_input_rejected", 0))


def self_test():
    from types import SimpleNamespace
    from unittest.mock import patch

    full = dict(argv=["python", "old.py", "--candidate-maintenance", "lazy"], environment={})
    for flag, value in (("--convreplay-online-cache-budget", "16"),
                        ("--convreplay-materialized-state-capacity", "16"),
                        ("--convreplay-full-factor-token-capacity", "32768"),
                        ("--convreplay-factor-pool-pages", "2048"),
                        ("--convreplay-state-capture", "leftsnap"), ("--random-seed", "42")):
        full["argv"].extend([flag, value])
    original = deepcopy(full)
    for mode in ("off", "compare"):
        for solver in ("a_only", "state_dp", "grid_replace", "bucket_fast", "linear_hull"):
            receipt = shadow_template(full, mode, Path("shadow/r1"), solver)
            assert receipt["argv"][1] == str(LAUNCHER)
            assert ("--state-planner-shadow-dir" in receipt["argv"]) == (mode == "compare")
            assert receipt["argv"][receipt["argv"].index("--state-planner-shadow-solver") + 1] == solver
    assert full == original
    saved = {}
    fake_driver = SimpleNamespace(
        templates=object(), sha=lambda path: "fixture",
        read=lambda path: dict(seed=25402, rate=8, offsets=list(range(132))),
        save=lambda path, value: saved.update({str(path): deepcopy(value)}),
        guard=SimpleNamespace(value=lambda argv, flag: argv[argv.index(flag) + 1]))
    fake_base = SimpleNamespace(driver=fake_driver, current=SimpleNamespace(templates=object()),
        prepare=lambda output, args: dict(launch_templates={"full_factor": deepcopy(full)},
                                          methods={"full_factor": {}}, source_hashes={}))
    with patch.object(Path, "is_file", return_value=True):
        result = prepare(BASE / "fixture", SimpleNamespace(mode="compare", rounds=2, solver="state_dp"), fake_base)
    assert result["shadow_directories"]["2"].endswith("shadow/r2")
    assert result["state_equivalent_budget"] == 272
    assert result["frozen_contract"]["active_planner"] == "AB"
    assert result["shadow_solver"] == "state_dp"
    import analyze_full_factor_shadow as analyzer
    report = dict(validation_status="passed", measured_counters=dict(measured_paired=1),
                  settings_manifests={"/fixture/settings.json": {}})
    replay = dict(candidate_class="FullFactorStateDPPlanner", snapshot_id="fixture-1",
                  candidate=dict(allocation={"g": 1}), ab_a={"g": 1})
    with patch.object(analyzer, "analyze", return_value=report), \
            patch.object(analyzer, "jsonl", return_value=[replay]):
        assert validate_shadow_result(BASE / "fixture", "state_dp", fake_driver.save)["status"] == "passed"
        report.update(validation_status="partial_input_rejected",
                      processes=[dict(inventory_checks=[dict(measured=True)],
                                      measured=[dict(candidate_feasible=True, worker_only=False)])])
        report["measured_counters"].update(measured_shadow=1, measured_input_rejected=1)
        replay.update(candidate_class="FullFactorGridPlanner")
        replay["candidate"]["allocation"] = {"g": 75}
        assert validate_shadow_result(BASE / "fixture", "grid_replace", fake_driver.save)["status"] == "partial_input_rejected"
        report.update(validation_status="passed")
        replay.update(candidate_class="FullFactorStateDPPlanner")
        replay["candidate"]["allocation"] = {"g": 1}
        for change, restore in (
                (lambda: report.update(validation_status="failed"),
                 lambda: report.update(validation_status="passed")),
                (lambda: report["measured_counters"].update(measured_paired=0),
                 lambda: report["measured_counters"].update(measured_paired=1)),
                (lambda: replay.update(candidate_class="FullFactorStatePlanner"),
                 lambda: replay.update(candidate_class="FullFactorStateDPPlanner")),
                (lambda: replay["candidate"].update(allocation={"g": 2}),
                 lambda: replay["candidate"].update(allocation={"g": 1}))):
            change()
            try:
                validate_shadow_result(BASE / "fixture", "state_dp", fake_driver.save)
            except AssertionError:
                pass
            else:
                raise AssertionError("Invalid shadow evidence passed acceptance")
            finally:
                restore()
    print("CPU self-test passed: immutable templates, solver flags, frozen configuration, shadow acceptance")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tag")
    parser.add_argument("--mode", choices=("off", "compare"), default="off")
    parser.add_argument("--solver", choices=("a_only", "state_dp", "grid_replace", "bucket_fast", "linear_hull"), default="a_only")
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.tag is None:
        parser.error("--tag is required")
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    if args.child and (args.repeat is None or args.repeat < 1):
        parser.error("--child requires a positive --repeat")
    if not args.child and args.repeat is not None:
        parser.error("--repeat requires --child")
    import run_lazy_candidate_pressure as base

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    output = BASE / args.tag
    if args.child:
        asyncio.run(child(output, args, base))
        return
    if output.exists():
        raise FileExistsError(f"Existing evidence preserved; choose a new tag: {output}")
    driver = base.driver
    before = driver.guard.resource_snapshot()
    driver.guard.require_idle(before)
    config = prepare(output, args, base)
    driver.save(output / "resources_before.json", before)
    completed = []
    try:
        for repeat in range(1, args.rounds + 1):
            driver.guard.require_idle(driver.guard.resource_snapshot())
            driver.guard.replay.check_manifest(config["source_hashes"])
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--tag", args.tag,
                       "--mode", args.mode, "--solver", args.solver, "--child", "--repeat", str(repeat)]
            driver.save(output / f"command_r{repeat}.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", completed=completed))
            with (output / f"driver_r{repeat}.log").open("x") as log:
                code = driver.guard.run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed {code}; see driver_r{repeat}.log")
            validation = driver.read(output / f"rate8/full_factor_r{repeat}/validation.json")
            assert validation["status"] == "passed"
            driver.guard.replay.check_manifest(config["source_hashes"])
            completed.append(dict(repeat=repeat, metrics=validation["metrics"]))
            print(f"DONE shadow={args.mode} r{repeat}; active AB unchanged", flush=True)
        shadow_validation = (validate_shadow_result(output, args.solver, driver.save)
                             if args.mode == "compare" else None)
        final_status = ("complete_with_rejected_snapshots" if shadow_validation and
                        shadow_validation["status"] == "partial_input_rejected" else "complete")
        driver.save(output / "status.json", dict(status=final_status, completed=completed,
                                               shadow_validation=shadow_validation))
    except BaseException as exc:
        driver.save(output / "status.json", dict(status="failed", error=repr(exc), completed=completed))
        raise
    finally:
        driver.save(output / "resources_after.json", driver.guard.resource_snapshot())


if __name__ == "__main__":
    main()
