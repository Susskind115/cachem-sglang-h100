"""CPU-only report for the six SPC execution-configuration replay trials."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import analyze_stage1_fair_baseline as stage

BASE = stage.BASE
ANCHORS = {"online-2ad3d9cd8236edb9": 12928, "online-55824b625fff2e3d": 8192}
MEMORY_FIELDS = ("rank", "spc_execution_mode", "state_capacity", "occupied_state_slots",
                 "peak_state_slots", "kv_token_capacity", "budget_accounting", "spc_policy",
                 "prefill_graph", "custom_all_reduce_v2", *stage.MEMORY_KEYS)
LIMITS = [
    "Both arms use the same current runtime sources with legacy/current execution settings; "
    "this is not an exact historical-source reproduction.",
    "Graph buckets and AR pull capacity change jointly; their individual causal effects are not separated.",
    "Historical AR16 is inferred, without a direct historical threshold snapshot. New legacy/current "
    "runtime snapshots record actual AR settings; all four references are historical, with no new Full measurement.",
    "Input, arrival, source restoration and runtime audits belong to the runner/main-agent acceptance; "
    "this report consumes receipts and recomputes metrics. Actual sends can have jitter.",
    "Token differences are descriptive, not numerical accuracy certification. Three repeats are a small sample.",
]


def diagnostics(folder, rows, evidence, batches=None):
    path = Path(folder) / "state_plain/server/server.log"
    raw = path.read_bytes()
    evidence[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
    anchors = {str(endpoint): dict(group=group, endpoint=endpoint, first_ready=None, events=[])
               for group, endpoint in ANCHORS.items()}
    request_logs = {}
    for number, line in enumerate(raw.decode(errors="replace").splitlines(), 1):
        if " TP0] " not in line:
            continue
        if "ConvReplay State lifecycle " in line:
            fields = dict(re.findall(r"(\w+)=(\S+)", line))
            group, endpoint = fields.get("group"), fields.get("endpoint")
            if group in ANCHORS and endpoint == str(ANCHORS[group]):
                event = dict(line=number, raw=line, **fields)
                anchor = anchors[endpoint]
                anchor["events"].append(event)
                if fields.get("action") == "ready" and anchor["first_ready"] is None:
                    anchor["first_ready"] = event
        match = re.search(r"ReqTimeStats\(rid=life_state_(\d+),", line)
        if match:
            request_logs[int(match[1])] = dict(line=number, raw=line)
    selected = []
    for row in rows:
        index = row["original_index"]
        if index in (9, 17, 20, 42, 59, 85):
            target = 12928 if index in (9, 17, 42) else 8192
            selected.append(dict(request=index, rid=row["rid"], ttft_ms=row["ttft_ms"],
                prompt_tokens=row["prompt_tokens"], cached_tokens=row["cached_tokens"],
                active_tokens=row["prompt_tokens"] - row["cached_tokens"],
                output_token_ids=row["output_token_ids"], target_endpoint=target,
                cached_prefix_matches_target=row["cached_tokens"] == target,
                tp0_request_log=request_logs.get(index)))
    work = dict(active_token_total=sum(r["prompt_tokens"] - r["cached_tokens"] for r in rows),
        active_tokens_histogram=dict(sorted(Counter(r["prompt_tokens"] - r["cached_tokens"] for r in rows).items())))
    if batches is not None:
        work.update(batches=len(batches), graph_batches=sum(b["graph"] for b in batches),
            eager_batches=sum(not b["graph"] for b in batches),
            large_graph_batches=sum(b["tokens"] > 4096 and b["graph"] for b in batches),
            large_eager_batches=sum(b["tokens"] > 4096 and not b["graph"] for b in batches),
            prefill_token_total=sum(b["tokens"] for b in batches),
            batch_size_histogram=dict(sorted(Counter(b["batch"] for b in batches).items())),
            batch_tokens_histogram=dict(sorted(Counter(b["tokens"] for b in batches).items())))
        work["logged_tokens_match_active"] = work["prefill_token_total"] == work["active_token_total"]
    return dict(work=work, anchors=anchors, selected_requests=selected)


def analyze(base):
    base, evidence = Path(base).resolve(), {}
    read = lambda path: stage.read(path, evidence)
    contract = read(base / "contract.json")
    stage.check(contract["stage"] == "spc_execution_replay" and contract["rounds"] == 3,
                "Expected SPC execution replay with three rounds")
    receipts = dict(status=read(base / "status.json"), restoration=read(base / "workspace_restoration.json"))
    stage.check(receipts["status"]["status"] == "complete" and receipts["restoration"]["all_restored"],
                "Trials incomplete or workspace not restored")
    order = contract["order"]
    stage.check(len(order) == 6 and {(e["arm"], e["round"]) for e in order} ==
                {(arm, i) for arm in ("legacy", "current") for i in (1, 2, 3)}, "Incomplete/duplicate trials")
    runs, pairs = [], {}
    for entry in order:
        folder = Path(entry["folder"])
        stage.check(folder.is_absolute() and folder.resolve() == base.parent /
                    f"{base.name}_{entry['arm']}_r{entry['round']}", "Unexpected trial folder")
        validation = read(folder / "validation.json")
        stage.check(validation["status"] == "passed" and not validation["diagnostic"] and
                    validation["frozen_inputs"] and validation["frozen_arrivals"], "Invalid trial receipt")
        rows = read(folder / "state_plain/requests.json")
        measured = stage.measure(rows)
        stage.match_metrics(measured, validation["metrics"], str(folder))
        pairs[entry["arm"], entry["round"]] = (measured, rows)
        memory = {edge: [{key: snap[key] for key in MEMORY_FIELDS}
            for rank in range(4)
            for snap in [read(folder / f"state_plain/memory_rank{rank}_{edge}.json")]]
            for edge in ("start", "stop")}
        runs.append(dict(entry, metrics=measured, validation=validation, memory=memory,
            **diagnostics(folder, rows, evidence, validation["graph_batches"])))
    aggregates = {arm: stage.aggregate([pairs[arm, i] for i in (1, 2, 3)])
                  for arm in ("legacy", "current")}
    ref_path = Path(contract["stage1_reference"]) / "analysis/summary.json"
    reference = read(ref_path)
    historical_folder = Path(contract["historical_spc"])
    old_rows = read(historical_folder / "state_plain/requests.json")
    history = {"spc_original": dict(measurement="historical", rounds=1, source=str(historical_folder),
        metrics=stage.measure(old_rows), recomputed_from_raw=True,
        **diagnostics(historical_folder, old_rows, evidence))}
    for label, measured in (("spc_stage1", reference["aggregates"]["spc"]),
                            ("full_stage1", reference["aggregates"]["full"]),
                            ("full_previous", reference["historical"]["accepted"]["metrics"])):
        history[label] = dict(measurement="historical", rounds=3, source=str(ref_path),
                              metrics=measured, recomputed_from_raw=False)
    comparisons = {"current_vs_legacy": stage.changes(aggregates["current"], aggregates["legacy"])}
    comparisons.update({f"{arm}_vs_historical_{key}": stage.changes(measured, item["metrics"])
                        for arm, measured in aggregates.items() for key, item in history.items()})
    tokens = dict(within_arm={arm: [dict(first_round=a, second_round=b,
        **stage.token_diff(pairs[arm, a][1], pairs[arm, b][1])) for a, b in combinations((1, 2, 3), 2)]
        for arm in aggregates},
        across_arms=[dict(round=i, **stage.token_diff(pairs["legacy", i][1], pairs["current", i][1]))
                     for i in (1, 2, 3)],
        vs_historical_spc=[dict(arm=arm, round=i, **stage.token_diff(old_rows, pairs[arm, i][1]))
                           for arm in aggregates for i in (1, 2, 3)])
    return dict(status="analyzed", contract=contract, receipts=receipts, runs=runs, aggregates=aggregates,
        historical=history, comparisons=comparisons, output_tokens=tokens,
        per_round_comparisons=[dict(round=i, **stage.changes(pairs["current", i][0], pairs["legacy", i][0]))
                              for i in (1, 2, 3)], evidence_sha256=evidence, limitations=LIMITS,
        definitions=dict(performance="Client TTFT ms; P95/P99 sorted sample at round(q*(N-1)). "
            "Goodput uses TTFT <=500ms and the client completion window. Pooled goodput divides total "
            "passing requests by the sum of three windows, not the mean of round goodputs.",
            work="Active tokens = prompt minus cached; batch histograms include chunk forwards. Large means >4096 tokens.",
            anchors="All TP0 lifecycle events for each exact group/endpoint; first ready follows log order across all owners. "
            "Original reserved/captured/ready action names are retained. Missing ready remains null. "
            "Cached-prefix equality alone does not prove the specific State route.",
            memory="Per-rank start/stop occupancy, allocated/reserved/device bytes and runtime graph/AR/policy snapshots; "
            "State272, KV524288. Dominant capacity excludes graph/AR and other auxiliary allocations."))


def write_report(base, report):
    c = report["contract"]
    lines = ["# SPC execution replay", "",
        f"{c['model']}; TP{c['tp']}, GPUs {c['gpus']}; ToolMind four-family, "
        f"{c['requests']} requests/run at {c['rate']} req/s. State272, KV524288; "
        "historical Full: State16+Factor32768, same dominant capacity.",
        "Legacy: graphs through 4096, AR16 MiB. Current: graphs through 8192 including 6144, AR32 MiB.", "",
        "| Measurement | Mean ms | P95 ms | P99 ms | Goodput req/s |",
        "| --- | ---: | ---: | ---: | ---: |"]
    perf = [(f"Historical {k}", v["metrics"]) for k, v in report["historical"].items()]
    perf += [(f"{r['arm']} r{r['round']}", r["metrics"]) for r in report["runs"]]
    perf += [(f"{arm} pooled3", m) for arm, m in report["aggregates"].items()]
    for name, m in perf:
        lines.append(f"| {name} | " + " | ".join(stage.fmt(m["ttft_ms"][k]) for k in ("mean", "p95", "p99"))
                     + f" | {stage.fmt(m['slo_goodput_rps'])} |")
    lines += ["", report["definitions"]["performance"], "",
        "| Comparison | Mean reduction % | P95 reduction % | P99 reduction % | Goodput increase % |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for name, item in report["comparisons"].items():
        lines.append(f"| {name} | " + " | ".join(stage.fmt(item["ttft_reduction_pct"][k])
                     for k in ("mean", "p95", "p99")) + f" | {stage.fmt(item['goodput_increase_pct'])} |")
    lines += ["", "| Run | Active tokens | Batches | Large graph/eager | First ready @12928 | First ready @8192 |",
              "| --- | ---: | ---: | --- | --- | --- |"]
    for run in report["runs"]:
        w = run["work"]
        owners = [(run["anchors"][str(ep)]["first_ready"] or {}).get("owner", "not observed")
                  for ep in (12928, 8192)]
        lines.append(f"| {run['arm']} r{run['round']} | {w['active_token_total']} | {w['batches']} | "
                     f"{w['large_graph_batches']}/{w['large_eager_batches']} | {' | '.join(owners)} |")
    lines += ["", report["definitions"]["work"], report["definitions"]["anchors"], "",
              "Batch-size and prefill-token distributions:", ""]
    for run in report["runs"]:
        lines.append(f"- {run['arm']} r{run['round']}: batch sizes={json.dumps(run['work']['batch_size_histogram'])}; "
                     f"batch tokens={json.dumps(run['work']['batch_tokens_histogram'])}")
    lines += ["", "Output token differences (differing/compared requests):", ""]
    for arm, items in report["output_tokens"]["within_arm"].items():
        for item in items:
            lines.append(f"- {arm} r{item['first_round']}/r{item['second_round']}: "
                         f"{item['differing_requests']}/{item['compared_requests']}")
    for key in ("across_arms", "vs_historical_spc"):
        for item in report["output_tokens"][key]:
            lines.append(f"- {key} {item.get('arm', '')} r{item['round']}: "
                         f"{item['differing_requests']}/{item['compared_requests']}")
    lines += ["", "Four-rank memory, original TP0 anchor events with line numbers, selected request hits/outputs, "
              "per-request token differences and evidence hashes are in summary.json.",
              report["definitions"]["memory"], "", *[f"- {s}" for s in report["limitations"]], ""]
    output = Path(base) / "analysis"
    output.mkdir(exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tag", default="spc_execution_replay_r1")
    group.add_argument("--base", type=Path)
    args = parser.parse_args()
    stage.check(args.base is not None or (Path(args.tag).name == args.tag and args.tag not in (".", "..")),
                "Invalid tag")
    base = args.base or BASE / args.tag
    report = analyze(base)
    write_report(base, report)
    print(json.dumps(dict(status=report["status"], analysis=str(base / "analysis"),
                         aggregates=report["aggregates"]), indent=2))
    for run in report["runs"]:
        print(f"{run['arm']} r{run['round']}: {json.dumps(run['work'])}")


if __name__ == "__main__":
    main()
