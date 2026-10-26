"""Frozen 32768 pressure trials, with CPU audit separated from plain timing."""

import argparse
import asyncio
from copy import deepcopy
from functools import partial
from pathlib import Path
import math
import signal
import sys

import run_capacity65536_8k_replay as current
import run_factor_reclaim_minimal as pressure

driver = current.driver
ROOT, HERE, BASE = current.ROOT, current.HERE, current.BASE


def state_budget_argument(args):
    """Validate the Full-only override, including legacy prepare callers."""
    budget = getattr(args, "state_planner_budget", 16)
    if budget not in (16, 272):
        raise ValueError("--state-planner-budget must be 16 or 272")
    if budget == 272 and (args.arm == "spc" or args.state_planner != "linear_hull"
                          or getattr(args, "shared_pool_budget", 0) != 272):
        raise ValueError("--state-planner-budget 272 requires Full Factor shared272 linear_hull")
    return budget


def prepare(output, args):
    full_budget = state_budget_argument(args)
    shared_budget = getattr(args, "shared_pool_budget", 0)
    original = current.templates
    def templates():
        result = deepcopy(original())
        for method, template in result.items():
            argv = template["argv"]
            argv[1] = str(HERE / "launch_lazy_candidate_pressure.py")
            full = method == "full_factor"
            if args.spc_observability and not full:
                argv[1] = str(HERE / "launch_spc_observability.py")
            for flag, value in (("--convreplay-online-cache-budget", full_budget if full else 272),
                                ("--convreplay-materialized-state-capacity", 16 if full else 272),
                                ("--convreplay-full-factor-token-capacity", 32768),
                                ("--convreplay-factor-pool-pages", 2048)):
                if flag in argv:
                    argv[argv.index(flag) + 1] = str(value)
            template["environment"]["FULL_FACTOR_CAPACITY"] = "32768"
            shared = getattr(args, "shared_pool_budget", 0) if full else 0
            if shared:
                argv.extend(["--convreplay-full-factor-shared-budget", str(shared)])
                for flag, value in (("--convreplay-full-factor-token-capacity", shared * 128),
                                    ("--convreplay-factor-pool-pages", shared * 8),
                                    ("--convreplay-materialized-state-capacity", shared)):
                    argv[argv.index(flag) + 1] = str(value)
            if full and args.state_planner != "ab":
                template["environment"]["FULL_FACTOR_STATE_PLANNER"] = args.state_planner
            argv.extend(["--candidate-maintenance", args.arm if full else "spc"])
            if full:
                argv.extend(["--factor-reclaim-context",
                             getattr(args, "factor_reclaim_context", "reference")])
                if args.state_planner == "linear_hull":
                    argv.extend(["--linear-state-prior", getattr(args, "linear_state_prior", "none"),
                                 "--linear-state-prior-strength",
                                 str(getattr(args, "linear_state_prior_strength", 2.0)),
                                 "--planner-execution", getattr(args, "planner_execution", "async")])
            if full and args.audit:
                argv.extend(["--candidate-audit-dir", str(output / "audit")])
        return result
    current.templates = templates
    try:
        config = current.prepare(output)
    finally:
        current.templates = original
    excluded = []
    for path in list(config["source_hashes"]):
        name = Path(path).name
        if name.startswith(("test_", "analyze_", "summarize_")) or name.endswith("_test.py") or (
                not args.audit and name == "lazy_candidate_pressure_audit.py"):
            excluded.append(path)
            config["source_hashes"].pop(path)
    method = "spc_state_only" if args.arm == "spc" else "full_factor"
    config.update(candidate_maintenance=args.arm, state_planner=args.state_planner,
        shared_pool_budget=shared_budget,
        state_planner_budget=272 if args.arm == "spc" else full_budget,
        planner_execution=getattr(args, "planner_execution", "async") if args.arm != "spc" else "sync",
        linear_state_prior=dict(mode=getattr(args, "linear_state_prior", "none"),
                                strength=getattr(args, "linear_state_prior_strength", 2.0))
            if args.state_planner == "linear_hull" and args.arm != "spc" else None,
        factor_reclaim_context=getattr(args, "factor_reclaim_context", "reference")
            if args.arm != "spc" else None,
        spc_observability=args.spc_observability,
        audit=args.audit,
        rounds=args.rounds, order=[dict(method=method, repeat=r) for r in range(1, args.rounds + 1)],
        source_basis=f"Current 8K/AR32; SPC272 exact or Full{full_budget}+32768 leftsnap",
        state_equivalent_budget=272, nominal_state_equivalents=272,
        excluded_nonruntime_sources=excluded,
        scope="Lazy candidate pressure verification; no scoring, granularity, or State planner changes")
    config["methods"]["spc_state_only"]["state_budget"] = 272
    config["methods"]["full_factor"]["state_budget"] = full_budget
    config["methods"]["full_factor"]["state_handle_capacity"] = shared_budget or 16
    config["methods"]["full_factor"]["factor_capacity"] = 32768
    if shared_budget:
        config["methods"]["full_factor"]["factor_capacity"] = shared_budget * 128
        config["source_basis"] = (
            f"Current 8K/AR32; SPC272 exact or Full State planner{full_budget} leftsnap; "
            "272 shared State handles, Factor34816/frames2176; total272, local4")
        config["scope"] = "Shared physical272/local4; explicit global State budget; existing scoring and reclaim"
    capacity_note = (f"Full shared272: State planner{full_budget}, 272 addressable State handles; "
                     "Factor34816/frames2176 are overlapping maxima, not added quotas."
                     if shared_budget else "Full fixed quotas: State16 plus Factor32768; total272.")
    config["limits"] = [
        f"{args.rounds} cold trial(s) for the selected arm; 132 requests do not establish stable tails.",
        "Nominal272 State equivalents; gates/conv/graphs accounted separately.",
        "SPC State planner272 with existing greedy allocator; Full uses allocate_options_exact; local4 retained.",
        capacity_note,
        "Precision remains uncertified; output differences are reported without waiving them.",
    ]
    config["migration_scope"] = capacity_note
    driver.save(output / "configuration.json", config)
    return config


def validate_shared(folder, jobs, offsets, arm, *, expected_state_budget=16):
    """Validate shared capacity directly, without fixed-quota assertions."""
    lane = folder / "state_plain"
    assert arm == "full_factor"
    assert expected_state_budget in (16, 272)
    assert driver.read(lane / "status.json") == dict(status="completed", requests=132)
    rows = driver.read(lane / "requests.json")
    import json
    journal = [json.loads(line) for line in (lane / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == len(journal) == 132
    assert sorted(row["original_index"] for row in journal) == list(range(132))
    for index, row in enumerate(rows):
        pressure.validate_row(row, jobs[index], offsets[index])
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = driver.read(lane / f"memory_rank{rank}_{edge}.json")
            shared = snap["shared_storage"]
            arena = snap["arena"]
            assert snap["method"] == "full_factor"
            assert snap["local_state_cap"] == 4 and snap["allocator"] == "dp"
            assert snap["state_capacity"] == 272 and snap["kv_token_capacity"] == 524288
            assert shared["same_raw_and_state_storage"] and shared["protected_state_slots"] == 0
            assert shared["total_state_equivalents"] == 272
            assert shared["state_planning_budget"] == expected_state_budget
            assert shared["state_handle_capacity"] == 272
            assert arena["reserved_hot_frames"] <= arena["frame_capacity"] == 2176
            assert snap["full_factor"]["capacity_tokens"] == 34816
            assert snap["full_factor"]["chunk_continuations"] == 0
            assert shared["ownership"]["reader_refs"] == 0
            account = snap["budget_accounting"]
            assert account["dominant_capacity_bytes"] == 272 * account["state_temporal_bytes_per_slot"]
        measured = driver.read(lane / f"factor_aware_rank{rank}.json")
        submitted = [row for row in measured["planner_events"] if row["kind"] == "submit"]
        if rank == 0:
            assert submitted, "No worker jobs recorded"
        assert all(row["budget"] == expected_state_budget for row in submitted), "Worker job budget mismatch"
        results = measured["accepted"]
        assert any(row["accepted"] for row in results), "No accepted planner results"
        assert all(row["budget"] == expected_state_budget for row in results), "Planner result budget mismatch"
    assert driver.read(folder / "execution_warmup.json")["shapes"] == [
        list(shape) for shape in pressure.serving.warm.SHAPES]
    driver.save(folder / "validation.json", dict(
        status="passed", arm=arm, requests=132, exact_input_metadata=True,
        exact_arrival_offsets=True, four_rank_budget_checks=True,
        state_planner_budget=expected_state_budget, worker_result_budget_checks=True,
        precision_certified=False))


async def child(output, method, repeat):
    configuration = driver.read(output / "configuration.json")
    driver.trial.validate = (partial(validate_shared, expected_state_budget=configuration.get(
        "state_planner_budget", 16)) if configuration.get("shared_pool_budget") else pressure.validate)
    await driver.child(output, method, repeat)
    lane = output / "rate8" / f"{method}_r{repeat}" / "state_plain"
    if method == "full_factor":
        config = driver.read(output / "configuration.json")
        for rank in range(4):
            stop = driver.read(lane / f"memory_rank{rank}_stop.json")
            assert stop["full_factor"]["reclaim_context"] == config.get(
                "factor_reclaim_context", "reference")
            if not config.get("shared_pool_budget"):
                assert stop["full_factor"]["reclaim_calls"] > 0, "Pressure case did not reclaim"
            assert stop["full_factor"]["tail_reclaim_stats"]["execution_rejections"] == 0
            assert stop["full_factor"]["tail_reclaim_stats"]["page_count_mismatches"] == 0
            prior = config.get("linear_state_prior")
            if prior is not None:
                receipt = stop["replay_execution"]["linear_state_prior"]
                assert all(receipt[key] == value for key, value in prior.items())
                measured = driver.read(lane / f"factor_aware_rank{rank}.json")
                assert measured["accepted"], "No measured planner results"
                assert all(row.get("linear_state_prior") == receipt for row in measured["accepted"])
                execution = config.get("planner_execution", "async")
                assert stop["replay_execution"]["planner_execution"] == execution
                reported = stop["planner_execution"]
                assert reported["mode"] == execution
                if execution == "sync":
                    assert not reported["background_worker"]
                    assert reported["counters"]["results"] > 0
                    assert reported["counters"]["errors"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--arm", choices=("eager", "lazy", "spc"), required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--state-planner", choices=("ab", "linear_hull"), default="ab")
    parser.add_argument("--state-planner-budget", type=int, choices=(16, 272), default=16,
                        help="Full global State budget; 272 requires shared272 linear_hull; SPC stays272")
    parser.add_argument("--linear-state-prior", choices=("none", "tail"), default="none")
    parser.add_argument("--linear-state-prior-strength", type=float, default=2.0)
    parser.add_argument("--planner-execution", choices=("async", "sync"), default="async")
    parser.add_argument("--shared-pool-budget", type=int, choices=(0, 272), default=0,
                        help="Share the matched physical272 budget; retain local4 and all272 State handles")
    parser.add_argument("--factor-reclaim-context", choices=("reference", "reuse", "reuse_facts", "reuse_cold", "reuse_validated", "reuse_local", "reuse_local_cold", "reuse_shared", "reuse_candidates", "reuse_candidates_short", "reuse_candidates_eligible"),
                        default="reference",
                        help="Choose transaction-local cost-row, facts, cold-input or validation reuse")
    parser.add_argument("--spc-observability", action="store_true",
                        help="Use the opt-in SPC request/State lifecycle observer")
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--repeat", type=int)
    args = parser.parse_args()
    try:
        state_budget_argument(args)
    except ValueError as error:
        parser.error(str(error))
    if args.shared_pool_budget and args.arm == "spc":
        parser.error("--shared-pool-budget requires Full Factor")
    if args.planner_execution == "sync" and (args.arm == "spc" or args.state_planner != "linear_hull"):
        parser.error("--planner-execution sync requires Full Factor linear_hull")
    if not math.isfinite(args.linear_state_prior_strength) or args.linear_state_prior_strength < 0:
        parser.error("--linear-state-prior-strength must be finite and nonnegative")
    if (args.arm == "spc" or args.state_planner != "linear_hull") and (
            args.linear_state_prior != "none" or args.linear_state_prior_strength != 2.0):
        parser.error("State prior options require a Full Factor linear_hull arm")
    if args.arm == "spc" and args.factor_reclaim_context != "reference":
        parser.error("--factor-reclaim-context reuse requires a Full Factor arm")
    if args.spc_observability and args.arm != "spc":
        parser.error("--spc-observability requires --arm spc")
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    if args.audit and (args.arm == "spc" or args.rounds != 1):
        parser.error("audit requires a single Full round")
    output = BASE / args.tag
    method = "spc_state_only" if args.arm == "spc" else "full_factor"
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        asyncio.run(child(output, method, args.repeat))
        return
    driver.guard.require_idle(driver.guard.resource_snapshot())
    config = prepare(output, args)
    completed = []
    try:
        for repeat in range(1, args.rounds + 1):
            driver.guard.require_idle(driver.guard.resource_snapshot())
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--tag", args.tag,
                       "--arm", args.arm, "--child", "--repeat", str(repeat),
                       "--factor-reclaim-context", args.factor_reclaim_context,
                       "--state-planner", args.state_planner,
                       "--state-planner-budget", str(args.state_planner_budget),
                       "--linear-state-prior", args.linear_state_prior,
                       "--linear-state-prior-strength", str(args.linear_state_prior_strength),
                       "--planner-execution", args.planner_execution,
                       "--shared-pool-budget", str(args.shared_pool_budget)]
            if args.spc_observability:
                command.append("--spc-observability")
            driver.save(output / f"command_r{repeat}.json", dict(argv=command, cwd=str(ROOT)))
            driver.save(output / "status.json", dict(status="running", completed=completed))
            with (output / f"driver_r{repeat}.log").open("x") as log:
                code = driver.guard.run_owned_child(command, log)
            if code:
                raise RuntimeError(f"Trial failed {code}; see driver_r{repeat}.log")
            validation = driver.read(output / "rate8" / f"{method}_r{repeat}" / "validation.json")
            completed.append(dict(repeat=repeat, metrics=validation["metrics"]))
            print(f"DONE {args.arm} r{repeat}: {validation['metrics']['ttft_ms']['mean']:.3f} ms", flush=True)
        driver.save(output / "status.json", dict(status="complete", completed=completed))
    except BaseException as exc:
        driver.save(output / "status.json", dict(status="failed", error=repr(exc), completed=completed))
        raise
    finally:
        driver.save(output / "resources_after.json", driver.guard.resource_snapshot())


if __name__ == "__main__":
    main()
