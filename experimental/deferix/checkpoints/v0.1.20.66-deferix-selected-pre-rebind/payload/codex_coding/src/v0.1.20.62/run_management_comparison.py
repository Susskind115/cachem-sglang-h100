"""Three cold ordinary runs per arm, balanced serial order and frozen arrivals."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from analyze_custom_ar32_ttft import pooled, changes

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
ORDER = ("baseline", "candidate", "candidate", "baseline", "baseline", "candidate")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def main(tag, tree_facts=False, coverage_summary=False, record_facts_cache=False):
    base = RESULTS / tag
    base.mkdir(exist_ok=False)
    counts, runs = dict(baseline=0, candidate=0), []
    source_paths = [HERE/name for name in ("run_management_comparison.py", "run_focused_tail.py",
        "launch_factor_management.py", "factor_management_candidate.py", "factor_management_observer.py")]
    if tree_facts or coverage_summary or record_facts_cache:
        source_paths.extend(HERE/name for name in ("tree_factor_cache.py", "tree_factor_facts.py", "factor_reclaim_value.py"))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    save(base/"configuration.json", dict(order=ORDER, rounds_per_arm=3, sources=hashes,
        model="Qwen3.5-35B-A3B", tp=4, gpus=[4,5,6,7], rate=8, requests=132,
        state=16, factor_tokens=32768, kv_tokens=524288, arrival_seed=25402,
        tree_facts=tree_facts,
        coverage_summary=coverage_summary,
        record_facts_cache=record_facts_cache,
        contract="Frozen workload, arrivals, warmups and defaults; no detailed observer in either arm."))
    for arm in ORDER:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
        counts[arm] += 1
        name = f"{tag}_{arm}{counts[arm]}"
        command = [sys.executable, "-B", str(HERE/"run_focused_tail.py"), "--management",
                   "--no-observer", "--tag", name]
        if record_facts_cache:
            command.extend(["--tree-facts", "on", "--coverage-summary", "on",
                            "--record-facts-cache", "on" if arm == "candidate" else "off"])
        elif coverage_summary:
            command.extend(["--tree-facts", "on", "--coverage-summary",
                            "on" if arm == "candidate" else "off"])
        elif tree_facts:
            command.extend(["--tree-facts", "on" if arm == "candidate" else "off"])
        elif arm == "candidate":
            command.append("--candidate")
        print("BEGIN", name, flush=True)
        with (base/f"{arm}{counts[arm]}.log").open("x") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=1900)
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
        assert code == 0, f"{name} failed; inspect preserved log"
        result = read(RESULTS/name/"validation.json")
        assert result["status"] == "passed" and not result["diagnostic"]
        if record_facts_cache:
            assert result["record_facts_cache"] == ("on" if arm == "candidate" else "off")
            assert result["tree_facts"] == result["coverage_summary"] == "on" and not result["candidate"]
        if coverage_summary:
            assert result["coverage_summary"] == ("on" if arm == "candidate" else "off")
            assert result["tree_facts"] == "on" and not result["candidate"]
        if tree_facts:
            assert result["tree_facts"] == ("on" if arm == "candidate" else "off")
            assert not result["candidate"], "Hash candidate must stay off in both arms"
        assert not list((RESULTS/name/"state_plain").glob("focused_tail*.jsonl"))
        runs.append(dict(arm=arm, folder=name, command=command, metrics=result["metrics"]))
        print(json.dumps(dict(arm=arm, round=counts[arm], metrics=result["metrics"])), flush=True)
    aggregates = {arm: pooled([(run["metrics"], read(RESULTS/run["folder"]/"state_plain/requests.json"))
                              for run in runs if run["arm"]==arm]) for arm in counts}
    history = read(RESULTS/"custom_ar32_ttft_r1/analysis/summary.json")
    refs = {name:item["metrics"] for name,item in history["historical"].items()}
    refs["Previous AR32 historical3"] = history["current"]
    if tree_facts:
        refs["Previous hash candidate historical3"] = read(RESULTS/"management_hash_plain_r1/summary.json")["aggregates"]["candidate"]
    if coverage_summary:
        refs["Previous tree facts historical3"] = read(RESULTS/"tree_facts_plain_r1/summary.json")["aggregates"]["candidate"]
    if record_facts_cache:
        refs["Previous coverage summary historical3"] = read(RESULTS/"coverage_summary_plain_r1/summary.json")["aggregates"]["candidate"]
    baseline_label = ("Previous coverage summary remeasured3" if record_facts_cache else
                      "Previous tree facts remeasured3" if coverage_summary else "AR32 baseline remeasured3")
    refs[baseline_label] = aggregates["baseline"]
    differences = {name:changes(aggregates["candidate"], value) for name,value in refs.items()}
    outputs = {}
    for arm in counts:
        outputs[arm] = [[r["output_token_ids"] for r in read(RESULTS/run["folder"]/"state_plain/requests.json")]
                        for run in runs if run["arm"] == arm]
    mismatch = [sum(a != b for a,b in zip(outputs["baseline"][i],outputs["candidate"][i])) for i in range(3)]
    result = dict(status="completed", runs=runs, aggregates=aggregates, references=refs,
        descriptive_changes=differences, corresponding_round_token_mismatches=mismatch,
        limits="Three runs per arm on one fixed workload. Small sample, asynchronous planner timing can alter routes/batches. No universal speedup claim.")
    save(base/"summary.json", result)
    lines = ["# Management candidate ordinary serving", "", result["limits"], "",
        "35B TP4 GPUs4-7; frozen ToolMind4-family132,8req/s; State16+Factor32768,KV524288; nine warmups then cold flush. No detailed timing hooks.", "",
        "| System | Mean ms | P50 ms | P99 ms | Goodput | Round means ms |", "|---|---:|---:|---:|---:|---|"]
    for name, value in [*refs.items(), ("Candidate3", aggregates["candidate"])]:
        t = value["ttft_ms"]
        lines.append(f"| {name} | {t['mean']:.3f} | {t['p50']:.3f} | {t['p99']:.3f} | {value['slo_goodput_rps']:.3f} | {value.get('round_means', [])} |")
    lines += ["", "Descriptive changes (positive reductions/increases are favorable):", "", "```json", json.dumps(differences, indent=2), "```",
              "", f"Corresponding round output-token mismatches: {mismatch}"]
    (base/"summary.md").write_text("\n".join(lines)+"\n")
    print("COMPLETE", base, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="management_hash_plain_r1")
    parser.add_argument("--tree-facts", action="store_true")
    parser.add_argument("--coverage-summary", action="store_true")
    parser.add_argument("--record-facts-cache", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    if sum((args.tree_facts, args.coverage_summary, args.record_facts_cache)) > 1:
        parser.error("Select only one comparison")
    main(args.tag, args.tree_facts, args.coverage_summary, args.record_facts_cache)
