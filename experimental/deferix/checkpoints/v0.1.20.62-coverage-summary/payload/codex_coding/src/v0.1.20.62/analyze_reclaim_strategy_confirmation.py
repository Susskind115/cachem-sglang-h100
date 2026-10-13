"""Same-source six-lane confirmation, including round-specific decisions."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
from types import FunctionType

sys.dont_write_bytecode = True
import analyze_tail_headroom_serving as h
from launch_reclaim_strategy_confirmation import POLICIES

HERE, ROOT, tree = h.HERE, h.ROOT, h.tree
cold, previous = h.cold, h.previous
check, read, sha = h.check, h.read, h.sha
ERRORS, save_new, snapshot_manifest = h.ERRORS, h.save_new, h.snapshot_manifest
HISTORICAL = h.BASE
BASE = HISTORICAL.with_name("reclaim_strategy_confirmation_r1")
LANES = ((1, "whole"), (1, "tail0"), (1, "tail8"),
         (2, "tail8"), (2, "tail0"), (2, "whole"))
ARMS = tuple(f"full_factor_{p}_round{r}" for r, p in LANES)
ROUND_POLICY = dict(zip(ARMS, LANES))
PORTS = dict(zip(ARMS, (31100, 31110, 31120, 31200, 31210, 31220)))
MODES = dict.fromkeys(ARMS, "sequential")
ENABLED = {a: POLICIES[p][0] for a, (_, p) in ROUND_POLICY.items()}
LAUNCHER = HERE / "launch_reclaim_strategy_confirmation.py"
REQUIRED = tuple(str(HERE / n) for n in (
    "launch_reclaim_strategy_confirmation.py", "run_reclaim_strategy_confirmation.py",
    "analyze_reclaim_strategy_confirmation.py", "test_reclaim_strategy_confirmation.py"))
EXCEPTIONS = ()
DECISION = dict(primary="mean_ttft_ms", rounds=2,
    order=[dict(round=r, policy=p) for r, p in LANES],
    support_whole="whole mean TTFT is lower than both alternatives in each round",
    secondary=["p50", "p99", "goodput"],
    aggregation="264 raw TTFT samples per policy; goodput=sum(SLO passes)/sum(measurement windows)",
    limitation="Two repetitions are not a significance or workload-generalization guarantee")
LIMITS = [
    "Same runtime source, two reversed-order rounds, fresh service and identical nine warmups then flush per lane.",
    "Historical SPC, previous headroom8 and historical sequential are references, not current-code controls.",
    "Report every round; pooled percentiles use raw 264 request samples, never averages of percentiles.",
    "Host timers overlap; server forward is not GPU-only time. Numerical precision remains uncertified.",
    "The predefined decision uses mean TTFT in both rounds. P99/goodput are reported without an invented composite score.",
]


def baseline_contract():
    prior, jobs, offsets = h.baseline_contract()
    return h.contract(HISTORICAL, prior, jobs, offsets, live=False), jobs, offsets


def analyze_history(old, jobs, offsets):
    prior, _, _ = h.baseline_contract()
    original = h.analyze_history(prior, jobs, offsets)
    spc, seq = original[0], original[2]
    prev = h.analyze_current(HISTORICAL, old, h.ARMS[1], jobs, offsets)
    prev[0].update(measurement="historical_previous_round", comparison_key="historical/previous_headroom8")
    seq[0].update(comparison_key="historical/sequential_reference")
    pairs = [spc, prev, seq]
    check(all(rows is not None for _, rows in pairs), "Historical evidence invalid")
    return pairs


def historical_evidence(old, pairs):
    result = dict(old["historical_evidence_sha256"])
    for run, _ in pairs:
        for p, digest in run["evidence_sha256"].items():
            path = Path(p) if Path(p).is_absolute() else Path(run["path"]).parents[2] / p
            result[str(path)] = digest
    for name in ("configuration.json", "arrival_contract.json", "source_manifest.json"):
        result[str(HISTORICAL / name)] = sha(HISTORICAL / name)
    check(all(sha(Path(p)) == v for p, v in result.items()), "Historical evidence changed")
    return result


def source_changes(old, sources):
    changed = [p for p, v in old["source_hashes"].items() if sources[p] != v]
    check(not changed, "Current runtime/helpers changed: " + str(changed))
    return {}


engine_guard = h.engine_guard
runtime_interface = h.runtime_interface


def methods(old):
    return {a: dict(old["methods"][h.ARMS[0]], tail_reclaim_enabled=POLICIES[p][0],
                    tail_reclaim_headroom_pages=POLICIES[p][1]) for a, (_, p) in ROUND_POLICY.items()}


def expected_template(old, sources, arm):
    receipt = deepcopy(old["launch_templates"][h.ARMS[0]])
    argv = receipt["argv"]
    argv[1] = str(LAUNCHER)
    argv[argv.index("--port") + 1] = str(PORTS[arm])
    i = argv.index("--factor-tail-headroom")
    argv[i:i+2] = ["--reclaim-policy", ROUND_POLICY[arm][1]]
    receipt["experiment_sources"] = sources
    return receipt


def contract(base, old, jobs, offsets, live=False):
    config = read(base / "configuration.json")
    check(all(config[k] == old[k] for k in tree.MATCHED_KEYS), "Measurement controls changed")
    check(config["name"] == base.name and config["ports"] == PORTS, "Tag/ports changed")
    check(config["decision_contract"] == DECISION, "Decision/order changed")
    check(config["selected_arms"] == config["serial_order"] == list(ARMS), "Six-lane order changed")
    check(config["methods"] == methods(old), "Policies changed")
    check(config["source_exceptions"] == [] and config["required_sources"] == list(REQUIRED)
          and config["engine_exceptions"] == [], "Source scope changed")
    sources = config["source_hashes"]
    check(set(sources) == set(old["source_hashes"]) | set(REQUIRED), "Source inventory changed")
    check(config["historical_sources_changed"] == source_changes(old, sources), "Runtime changed")
    engine_guard(old, config)
    check(config["launch_templates"] == {a: expected_template(old, sources, a) for a in ARMS}, "Launch changed")
    check(config["lane_timeout_seconds"] == cold.LANE_TIMEOUT_SECONDS, "Timeout changed")
    check(config["historical_reference"] == str(HISTORICAL) and
          config["historical_contract_sha256"] == sha(HISTORICAL / "configuration.json"), "History changed")
    check((base / "arrival_contract.json").read_bytes() == (HISTORICAL / "arrival_contract.json").read_bytes(), "Arrivals changed")
    check(config["historical_evidence_sha256"] == historical_evidence(old, analyze_history(old, jobs, offsets)), "Evidence changed")
    h.frozen_sources(base, config)
    if live:
        check(all(sha(Path(p)) == v for p, v in sources.items()), "Live sources changed after freeze")
        check(tree.engine_record() == {k: config[k] for k in tree.engine_record_keys()}, "Live engine changed")
        runtime_interface()
    check(len(jobs) == len(offsets) == 132, "Request count differs")
    return config


def audit(factor, enabled, stopped=False):
    h.headroom_audit(factor, enabled, stopped)
    return factor["tail_reclaim_trace"]


_bindings = dict(h.tail.__dict__, ENABLED=ENABLED, tail_audit=audit,
                 reclaim_evidence=h.reclaim_evidence)
_analyze = FunctionType(h.tail.analyze_current.__code__, _bindings)


def analyze_current(base, config, arm, jobs, offsets):
    run, rows = _analyze(base, config, arm, jobs, offsets)
    round_id, policy = ROUND_POLICY[arm]
    run.update(comparison_key=f"current/round{round_id}/{policy}", round=round_id, policy=policy)
    if rows is not None:
        try:
            for snaps in run["memory"].values():
                for snap in snaps:
                    f = snap["full_factor"]
                    check((f["tail_reclaim_enabled"], f["tail_reclaim_headroom_pages"]) == POLICIES[policy], "Actual policy differs")
            run["maintenance_detail"] = h.overhead.measure(base, arm.removeprefix("full_factor_"))
        except ERRORS as error:
            return previous.invalidate(run, error)
    return run, rows


def pooled(pairs):
    rows = [row for _, sample in pairs for row in sample]
    xs = sorted(r["ttft_ms"] for r in rows)
    window = sum(run["metrics"]["completion_window_s"] for run, _ in pairs)
    return dict(requests=len(xs), ttft_ms=dict(n=len(xs), mean=statistics.mean(xs),
        p50=statistics.median(xs), p99=xs[round(.99*(len(xs)-1))], max=max(xs)),
        slo_goodput_rps=sum(r["ttft_ms"] <= 500 for r in rows) / window,
        completion_window_s=window,
        active_token_total=sum(run["metrics"]["active_token_total"] for run, _ in pairs),
        round_means=[run["metrics"]["ttft_ms"]["mean"] for run, _ in pairs],
        definition=DECISION["aggregation"])


def summarize(base, live=False):
    old, jobs, offsets = baseline_contract()
    config = contract(base, old, jobs, offsets, live)
    history = analyze_history(old, jobs, offsets)
    current = [analyze_current(base, config, a, jobs, offsets) for a in ARMS]
    result = dict(status="incomplete_measurement", configuration=config, runs=[], aggregates={},
                  round_rankings={}, comparisons={}, output_token_mismatches={}, issues=[], limits=LIMITS,
                  decision=dict(whole_wins_both_rounds=None, primary="mean_ttft_ms"))
    for run, _ in history + current:
        result["runs"].append({k: run.get(k) for k in ("comparison_key", "measurement", "arm", "round", "policy", "path",
            "status", "metrics", "timing", "cpu_management", "maintenance_detail", "reclaim_evidence", "issues", "evidence_sha256")})
    if all(rows is not None for _, rows in current):
        for left, right in zip(current, current[1:]):
            a, b = left[0]["timing"], right[0]["timing"]
            check(a["last_finish_s"] < b["first_send_s"] and a["lifecycle_stop_ns"] < b["lifecycle_start_ns"], "Lanes overlap or out of order")
        for policy in POLICIES:
            samples = sorted([p for p in current if p[0]["policy"] == policy], key=lambda p: p[0]["round"])
            check([p[0]["round"] for p in samples] == [1, 2], "Policy repetitions differ")
            result["aggregates"][policy] = pooled(samples)
            for control, _ in history:
                a, b = control["metrics"], result["aggregates"][policy]
                result["comparisons"][policy + " vs " + control["comparison_key"]] = dict(
                    mean_ttft_reduction_pct=100*(1-b["ttft_ms"]["mean"]/a["ttft_ms"]["mean"]),
                    goodput_increase_pct=100*(b["slo_goodput_rps"]/a["slo_goodput_rps"]-1))
        wins = []
        for r in (1, 2):
            samples = {p[0]["policy"]: p for p in current if p[0]["round"] == r}
            rank = sorted(samples, key=lambda p: samples[p][0]["metrics"]["ttft_ms"]["mean"])
            result["round_rankings"][str(r)] = rank
            wins.append(all(samples["whole"][0]["metrics"]["ttft_ms"]["mean"] < samples[p][0]["metrics"]["ttft_ms"]["mean"]
                            for p in ("tail0", "tail8")))
            for policy in ("tail0", "tail8"):
                control, candidate = samples[policy], samples["whole"]
                key = f"round{r}/whole vs {policy}"
                change, mismatch = previous.paired_comparison(control[0], candidate[0], control[1], candidate[1])
                result["comparisons"][key], result["output_token_mismatches"][key] = change, mismatch
        result["decision"].update(whole_wins_both_rounds=all(wins), round_whole_wins=wins,
            action="retain_existing_whole_default" if all(wins) else "no_consistent_whole_win_keep_existing_default_pending_discussion",
            defaults=dict(reclaim_selection="sequential", tail_reclaim=False, tail_reclaim_headroom_pages=0),
            limitation=DECISION["limitation"])
        result["status"] = "complete"
    elif live and all(r["status"] == "missing" for r, _ in current) and not (base / "run_started.json").exists():
        result["status"] = "structure_passed_unmeasured"
    return result


def render(result):
    lines = ["# Same-Code Reclamation Confirmation", "", "Status: " + result["status"], "",
        "Qwen3.5-35B-A3B TP4 GPUs4567; ToolMind four families, 132 requests/replay, 8req/s, seed25402; State16+Factor32768; KV524288; chunk8192; nine warmups then flush.", "",
        "| Measurement | Mean TTFT ms | P50 ms | P99 ms | <=500ms goodput req/s |", "| --- | ---: | ---: | ---: | ---: |"]
    for run in result["runs"]:
        m = run["metrics"]
        values = (f"{m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p50']:.3f} | {m['ttft_ms']['p99']:.3f} | {m['slo_goodput_rps']:.6f}"
                  if m else "unavailable | unavailable | unavailable | unavailable")
        lines.append(f"| {run['comparison_key']} | {values} |")
    lines += ["", "| Policy | Round means ms | Pooled mean ms | Pooled P99 ms | Pooled goodput |",
              "| --- | --- | ---: | ---: | ---: |"]
    for policy, m in result["aggregates"].items():
        lines.append(f"| {policy} | {m['round_means']} | {m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p99']:.3f} | {m['slo_goodput_rps']:.6f} |")
    lines += ["", "Decision: " + json.dumps(result["decision"]), "", "Comparisons: " + json.dumps(result["comparisons"]),
              "", "Output differences (not precision certification): " + json.dumps(result["output_token_mismatches"]), "", *LIMITS]
    return "\n".join(lines) + "\n"


def write_comparison(base, result):
    folder = base / "analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    save_new(folder / "comparison.json", result)
    (folder / "comparison.md").write_text(render(result))
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--check-structure", action="store_true")
    args = p.parse_args()
    result = summarize(args.base, args.check_structure)
    print(json.dumps(dict(status=result["status"], decision=result["decision"])))
    if not args.check_structure:
        print(write_comparison(args.base, result))
    sys.exit(0 if result["status"] in ("complete", "structure_passed_unmeasured") else 1)
