"""Frozen historical references and a single serial exact0/fixed8 serving pair."""

import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import FunctionType

sys.dont_write_bytecode = True
import analyze_tail_reclaim_serving as tail
import analyze_tail_reclaim_granularity as granularity
import analyze_tail_reclaim_overhead as overhead

cold, tree, previous = tail.cold, tail.tree, tail.previous
HERE, ROOT = tail.HERE, tail.ROOT
check, read, sha, numeric = tail.check, tail.read, tail.sha, tail.numeric
ERRORS, save_new, snapshot_manifest = tail.ERRORS, tail.save_new, tail.snapshot_manifest
HISTORICAL, BASE = tail.BASE, tail.BASE.with_name("tail_headroom_r2")
ARMS = ("full_factor_headroom0", "full_factor_headroom8")
HEADROOM = dict(zip(ARMS, (0, 8)))
ENABLED = dict.fromkeys(ARMS, True)
MODES = dict.fromkeys(ARMS, "sequential")
# Keep server ports outside the host's 32768-60999 ephemeral client range.
PORTS = dict(zip(ARMS, (31080, 31090)))
LAUNCHER = HERE / "launch_tail_headroom_serving.py"
ENGINE_FILES = ()
# Historical test bytes are evidence, not a requirement on today's test source.
HISTORICAL_TESTS = tuple(p for p in read(HISTORICAL / "configuration.json")["source_hashes"]
                         if Path(p).name.startswith("test_") and Path(p).suffix == ".py")
EXCEPTIONS = (str(HERE / "tree_factor_cache.py"),) + HISTORICAL_TESTS
REQUIRED = tuple(str(HERE / n) for n in (
    "launch_tail_headroom_serving.py", "run_tail_headroom_serving.py",
    "analyze_tail_headroom_serving.py", "test_tail_headroom_serving.py",
    "test_headroom_allocation_sequence.py", "analyze_tail_reclaim_granularity.py",
    "analyze_tail_reclaim_overhead.py"))
LIMITS = [
    "Historical SPC, previous tail, and extra adopted-default sequential reference are historical single trials; fresh exact0/fixed8 is one serial pair. No stability or precision certification; a candidate need not win to complete the experiment.",
    "Only constructor headroom 0/8 differs: tail=True, sequential, frequency, cold-on strength1. No new environment flag.",
    "Soft target=min(original_required_pages+headroom, selected whole_expected_pages); only the already selected object is considered. Illegal retained interval falls back to whole. Allocation stop condition is unchanged.",
    "Pressure episodes use ordered required-minus-freed inference, not allocation IDs. Broken/zero-yield/unresolved chains remain uncertain; dropped rows limit all trace counts.",
    "Retained-group chains follow producer receipts; no timestamps or global causal identity are inferred.",
    "Host maintenance timers overlap and are elapsed CPU-side time, not additive CPU utilization; solver CPU is separate. Forward duration includes host work and waits.",
    "More headroom can reduce trims while reclaiming more pages and increasing subsequent prefill. TTFT and <=500ms goodput use the same frozen client measurements.",
]

frozen_sources = tail.frozen_sources


def baseline_contract():
    prior, jobs, offsets = tail.baseline_contract()
    # Validate the complete old contract against its snapshots, never live tests.
    bindings = dict(tail.__dict__, source_integrity=lambda b, c, live=False: frozen_sources(b, c))
    validate = FunctionType(tail.contract.__code__, bindings, argdefs=tail.contract.__defaults__)
    old = validate(HISTORICAL, prior, jobs, offsets)
    check((old["model"], old["tp"], old["gpus"], old["requests"], old["rate"], old["arrival_seed"]) ==
          ("Qwen3.5-35B-A3B", 4, [4, 5, 6, 7], 132, 8, 25402), "Frozen serving budget differs")
    return old, jobs, offsets


def source_changes(old, sources):
    changes = {p: dict(historical=h, current=sources[p])
               for p, h in old["source_hashes"].items() if sources[p] != h}
    check(set(changes) <= set(EXCEPTIONS), "Sources changed outside approved scope: " +
          str(sorted(set(changes) - set(EXCEPTIONS))))
    return changes


def engine_guard(old, engine):
    check(engine["engine_head"] == old["engine_head"], "Engine HEAD differs")
    check(all(engine[k] == old[k] for k in tree.engine_record_keys()), "Engine must exactly match frozen tail engine")
    return []


def runtime_interface():
    tail.runtime_interface()
    module = ast.parse((HERE / "tree_factor_cache.py").read_text())
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "TreeFullFactorCache")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = dict(zip([a.arg for a in init.args.kwonlyargs], init.args.kw_defaults))
    for field, expected in (("tail_reclaim", False), ("tail_reclaim_headroom_pages", 0)):
        check(isinstance(defaults.get(field), ast.Constant) and
              type(defaults[field].value) is type(expected) and defaults[field].value == expected,
              "Waiting for default-off/default-zero constructor: " + field)
    fields = {n.value for n in ast.walk(module) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    fields |= {n.arg for n in ast.walk(module) if isinstance(n, ast.keyword)}
    check({"tail_reclaim_headroom_pages", "original_required_pages", "target_pages", "actual_pages",
           "requested_spare_pages", "actual_spare_pages"} <= fields, "Waiting for agreed headroom report/receipt fields")


def methods(old):
    return {a: dict(old["methods"][tail.ARMS[1]], tail_reclaim_headroom_pages=HEADROOM[a]) for a in ARMS}


def expected_template(old, sources, arm):
    receipt = deepcopy(old["launch_templates"][tail.ARMS[1]])
    argv = receipt["argv"]
    argv[1] = str(LAUNCHER)
    argv[argv.index("--port") + 1] = str(PORTS[arm])
    index = argv.index("--factor-tail-reclaim")
    check(argv[index + 1] == "on", "Expected historical tail-on launcher")
    argv[index:index + 2] = ["--factor-tail-headroom", str(HEADROOM[arm])]
    receipt["experiment_sources"] = sources
    return receipt


def analyze_history(old, jobs, offsets):
    references = tail.analyze_history(read(tail.HISTORICAL / "configuration.json"), jobs, offsets)
    spc, sequential_reference = references
    sequential_reference[0].update(measurement="historical_single_trial_extra_reference", comparison_key="historical/sequential_reference")
    prior_tail = tail.analyze_current(HISTORICAL, old, tail.ARMS[1], jobs, offsets)
    prior_tail[0].update(measurement="historical_previous_round", comparison_key="historical/previous_tail")
    pairs = [spc, prior_tail, sequential_reference]
    for (run, rows), expected in zip(pairs, (197.6068, 207.1101, 126.0608)):
        check(rows is not None, "Historical raw lane invalid: " + str(run["issues"]))
        check(abs(run["metrics"]["ttft_ms"]["mean"] - expected) < 0.00005, "Historical TTFT reference differs")
    return pairs


def historical_evidence(old, pairs):
    result = dict(old["historical_evidence_sha256"])
    for run, rows in pairs:
        check(rows is not None, "Historical raw lane invalid")
        for p, digest in run["evidence_sha256"].items():
            path = Path(p) if Path(p).is_absolute() else Path(run["path"]).parents[2] / p
            result[str(path)] = digest
    for name in ("configuration.json", "arrival_contract.json", "source_manifest.json"):
        result[str(HISTORICAL / name)] = sha(HISTORICAL / name)
    for p, digest in result.items():
        check(sha(Path(p)) == digest, "Historical evidence changed: " + p)
    return result


def source_integrity(base, config, live=False):
    manifest = frozen_sources(base, config)
    for p, entry in manifest.items():
        if live or p not in EXCEPTIONS:
            check(sha(Path(p)) == entry["sha256"], "Source changed after preparation: " + p)
    return dict(immutable_snapshots_checked=len(manifest), live_sources_checked=live)


def contract(base, old, jobs, offsets, live=False):
    bindings = dict(tail.__dict__, **{n: globals()[n] for n in (
        "ARMS", "PORTS", "EXCEPTIONS", "REQUIRED", "ENGINE_FILES", "HISTORICAL", "methods",
        "source_changes", "engine_guard", "expected_template", "historical_evidence", "analyze_history",
        "source_integrity", "runtime_interface")})
    validate = FunctionType(tail.contract.__code__, bindings, argdefs=tail.contract.__defaults__)
    return validate(base, old, jobs, offsets, live)


def headroom_audit(factor, enabled=True, stopped=False):
    tail.tail_audit(factor, enabled, stopped)
    headroom = factor["tail_reclaim_headroom_pages"]
    check(type(headroom) is int and headroom in (0, 8), "Actual headroom interface differs")
    receipts = [r["trim_receipt"] for r in factor["tail_reclaim_trace"]["rows"] if r["action"] == "trim"]
    last = factor["tail_reclaim_last_trim"]
    if last is not None and last not in receipts:
        receipts.append(last)
    for receipt in receipts:
        for field in ("original_required_pages", "target_pages", "actual_pages", "requested_spare_pages", "actual_spare_pages"):
            numeric(receipt[field], field, True)
        required, target = receipt["original_required_pages"], receipt["target_pages"]
        check(target == min(required + headroom, receipt["whole_expected_pages"]), "Soft selected-object target differs")
        check(receipt["requested_spare_pages"] == headroom, "Requested spare differs")
        check(receipt["actual_pages"] == receipt["freed_pages"] >= target and
              receipt["actual_spare_pages"] == receipt["actual_pages"] - required, "Actual spare/yield differs")
    for row in factor["tail_reclaim_trace"]["rows"]:
        if row["action"] == "trim":
            check(row["required_pages"] == row["trim_receipt"]["original_required_pages"], "Original shortage changed")
    return factor["tail_reclaim_trace"]


def reclaim_evidence(factor):
    result = tail.reclaim_evidence(factor)
    rows = factor["tail_reclaim_trace"]["rows"]
    episodes = granularity.infer_episodes(rows)
    complete = [e for e in episodes if e["status"] == "inferred_complete"]
    result.update(tail_reclaim_headroom_pages=factor["tail_reclaim_headroom_pages"],
        raw_trace_rows=deepcopy(rows), pressure_episodes_inferred=episodes,
        episode_summary=dict(inferred_complete=len(complete), uncertain=len(episodes)-len(complete),
            small_initial_gap_1_to_8=sum(0 < e["initial_required_pages"] <= 8 for e in complete)),
        required_pages=granularity.distribution([r["required_pages"] for r in rows]),
        trim_pages=granularity.distribution([r["freed_pages"] for r in rows if r["action"] == "trim"]),
        repeated_retained_group_chains=granularity.repeats(rows), limitation=LIMITS[3:6])
    return result


_fresh_bindings = dict(tail.__dict__, ENABLED=ENABLED, tail_audit=headroom_audit, reclaim_evidence=reclaim_evidence)
_fresh_analyze = FunctionType(tail.analyze_current.__code__, _fresh_bindings)


def analyze_current(base, config, arm, jobs, offsets):
    run, rows = _fresh_analyze(base, config, arm, jobs, offsets)
    run["comparison_key"] = "fresh/" + ("exact0" if HEADROOM[arm] == 0 else "newheadroom8")
    if rows is None:
        return run, rows
    try:
        for snapshots in run["memory"].values():
            for snap in snapshots:
                check(snap["full_factor"]["tail_reclaim_headroom_pages"] == HEADROOM[arm], "Wrong actual lane headroom")
        detail = overhead.measure(base, arm.removeprefix("full_factor_"))
        run["maintenance_detail"] = detail
        run["evidence_sha256"].update(detail["inputs"])
        run["input_tokens"] = dict(prompt_total=sum(r["prompt_tokens"] for r in rows),
                                   active_prefill_total=run["metrics"]["active_token_total"])
    except ERRORS as error:
        return previous.invalidate(run, error)
    return run, rows


def summarize(base, live=False):
    old, jobs, offsets = baseline_contract()
    config = contract(base, old, jobs, offsets, live)
    pairs = analyze_history(old, jobs, offsets) + [analyze_current(base, config, a, jobs, offsets) for a in ARMS]
    summary = dict(status="incomplete_measurement", configuration=config, runs=[], comparisons={},
                   output_token_mismatches={}, issues=[], limits=LIMITS)
    for run, _ in pairs:
        summary["runs"].append({k: run.get(k) for k in ("comparison_key", "arm", "measurement", "path", "status",
            "metrics", "issues", "timing", "cpu_management", "maintenance_detail", "input_tokens",
            "reclaim_evidence", "evidence_sha256")})
    if all(rows is not None for _, rows in pairs):
        try:
            left, right = [r["timing"] for r, _ in pairs[-2:]]
            check(left["last_finish_s"] < right["first_send_s"] and left["lifecycle_stop_ns"] < right["lifecycle_start_ns"],
                  "Fresh lanes overlap/wrong order")
            for i in (3, 4):
                for j in range(i):
                    change, mismatch = previous.paired_comparison(pairs[j][0], pairs[i][0], pairs[j][1], pairs[i][1])
                    key = pairs[i][0]["comparison_key"] + " vs " + pairs[j][0]["comparison_key"]
                    summary["comparisons"][key], summary["output_token_mismatches"][key] = change, mismatch
            summary["status"] = "complete"
        except ERRORS as error:
            summary.update(status="invalid_comparison", comparisons={}, output_token_mismatches={})
            summary["issues"].append(str(error))
    elif live and all(r["status"] == "missing" for r, _ in pairs[-2:]) and not (base / "run_started.json").exists():
        summary["status"] = "structure_passed_pair_unmeasured"
    return summary


def render(summary):
    text = tail.seq.render(summary).replace("# Sequential reclamation", "# Fixed8 tail headroom")
    text = text.replace("\n" + "\n".join(tail.seq.LIMITS), "\n" + "\n".join(LIMITS))
    for run in summary["runs"][-2:]:
        text += "\n" + run["comparison_key"] + " input/maintenance: " + json.dumps(
            dict(input_tokens=run["input_tokens"], maintenance_detail=run["maintenance_detail"])) + "\n"
    return text


_write_bindings = dict(tail.__dict__, render=render)
write_comparison = FunctionType(tail.write_comparison.__code__, _write_bindings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--check-structure", action="store_true")
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    try:
        summary = summarize(args.base.resolve(), live=args.check_structure)
        if args.stdout:
            print(json.dumps(summary, indent=2, allow_nan=False))
        elif args.check_structure:
            print(json.dumps(dict(status=summary["status"], issues=summary["issues"])))
        else:
            print(summary["status"], write_comparison(args.base.resolve(), summary))
        sys.exit(0 if summary["status"] in ("complete", "structure_passed_pair_unmeasured") else 1)
    except ERRORS as error:
        print(json.dumps(dict(status="blocked", error=str(error))), file=sys.stderr)
        sys.exit(1)
