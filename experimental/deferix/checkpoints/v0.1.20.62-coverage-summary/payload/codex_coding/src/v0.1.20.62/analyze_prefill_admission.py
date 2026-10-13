"""Ingress boundaries, scheduler overlap and matched admission comparisons."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "codex_coding/src/v0.1.20.61"))
import analyze_online_lifecycle as previous
sys.path.insert(0, str(ROOT / "codex_coding/src/v0.1.20.60"))
from analyze_ab_budget_breakdown import duration, intersection, merge


def distribution(values):
    values = sorted(values)
    return dict(n=len(values), mean=statistics.mean(values), p50=statistics.median(values),
                p99=values[round(.99 * (len(values) - 1))], max=max(values)) if values else {}


def measured_batches(log):
    batches, pending = [], []
    for line in log.splitlines():
        item = re.search(r"TP0\] ReqTimeStats\(rid=([^,]+),", line)
        if item:
            pending.append(item.group(1))
        item = re.search(r"TP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+).*cuda graph: (True|False)", line)
        if item:
            if any(r.startswith("life_") for r in pending):
                assert len(pending) == int(item.group(1)), pending
                batches.append(dict(rids=list(pending), requests=int(item.group(1)),
                                    tokens=int(item.group(2)), graph=item.group(3) == "True"))
            pending.clear()
    return dict(count=len(batches), requests=sum(b["requests"] for b in batches),
                graph_batches=sum(b["graph"] for b in batches),
                tokens=distribution([b["tokens"] for b in batches]),
                first_batches=batches[:8])


def ingress(folder, requests, events):
    facts = defaultdict(dict)
    for path in folder.glob("ingress_pid*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["rank"] not in (-1, 0):
                continue
            assert row["kind"] not in facts[row["rid"]], row
            facts[row["rid"]][row["kind"]] = row
    spans = [r for r in events if r["kind"] == "span"]
    stage_windows = {
        name: merge([(r["start_ns"], r["end_ns"]) for r in spans if r["name"] == name])
        for name in ("scheduler_run", "result_process", "scheduler_admit", "async_poll")
    }
    busy = merge([v for name, windows in stage_windows.items() if name != "async_poll" for v in windows])
    rows = []
    for request in requests:
        rid = request["rid"]
        f = facts[rid]
        required = ("frontend_entry", "send_prepare", "dispatch_begin", "dispatch_done", "scheduler_socket_read", "receiver_ready")
        assert all(k in f for k in required), (rid, list(f))
        handled = next(r for r in spans if r["name"] == "scheduler_receive" and rid in r["rids"])
        run = next(r for r in spans if r["name"] == "scheduler_run" and rid in r["rids"])
        points = [request["client_sent_monotonic_s"] * 1e9,
                  *[f[k]["time_ns"] for k in ("frontend_entry", "dispatch_begin", "scheduler_socket_read", "receiver_ready")],
                  handled["start_ns"], run["start_ns"], run["end_ns"], request["client_first_token_monotonic_s"] * 1e9]
        keys = ("client_to_frontend_ms", "frontend_prepare_ms", "dispatch_to_socket_read_ms",
                "receiver_broadcast_unwrap_ms", "receiver_to_handler_ms", "handler_to_run_ms",
                "run_ms", "after_run_ms")
        stages = {k: (b - a) / 1e6 for k, a, b in zip(keys, points, points[1:])}
        assert min(stages.values()) > -.001, (rid, stages)
        assert abs(sum(stages.values()) - request["ttft_ms"]) < .001
        wait = [(f["dispatch_begin"]["time_ns"], f["scheduler_socket_read"]["time_ns"])]
        overlap = {name + "_overlap_ms": duration(intersection(wait, windows)) for name, windows in stage_windows.items()}
        overlap["busy_union_ms"] = duration(intersection(wait, busy))
        rows.append(dict(rid=rid, index=int(rid.rsplit("_", 1)[1]), ttft_ms=request["ttft_ms"], stages=stages,
                         overlap=overlap, dispatch_call_ms=(f["dispatch_done"]["time_ns"] - f["dispatch_begin"]["time_ns"]) / 1e6,
                         receiver_call_start_ns=f["receiver_ready"]["receive_call_start_ns"]))
    return dict(stages={k: distribution([r["stages"][k] for r in rows]) for k in rows[0]["stages"]},
                overlap={k: distribution([r["overlap"][k] for r in rows]) for k in rows[0]["overlap"]},
                dispatch_call_ms=distribution([r["dispatch_call_ms"] for r in rows]), rows=rows)


def main(args):
    base = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    contract = json.loads((base / "configuration.json").read_text())
    output = dict(runs=[], comparisons=[], limits=[
        "Dispatch-to-read includes enqueue/transport and receiver polling delay; overlap shows scheduler occupancy, not a standalone queue implementation.",
        "Clock traces add host instrumentation; judge speed with the separate uninstrumented reversed-order runs.",
        "Async plan timing and batching may change; the paired requests/arrival seeds and memory capacities are held fixed."])
    bykey = {}
    pooled = defaultdict(list)
    for folder in sorted(base.glob("cap*_r*")):
        cap_text, repeat_text = folder.name.split("_r")
        cap, repeat = int(cap_text[3:]), int(repeat_text)
        lane = folder / ("state_clock" if contract["mode"] == "clock" else "state_plain")
        status = lane / "status.json"
        if not status.exists() or json.loads(status.read_text())["status"] != "completed":
            continue
        summary, requests, events = previous.analyze_host(lane)
        first = min(r["client_sent_monotonic_s"] for r in requests)
        last = max(r["client_first_token_monotonic_s"] for r in requests)
        launch = json.loads((lane / "server/launch.json").read_text())
        argv = launch["argv"]
        assert int(argv[argv.index("--max-prefill-tokens") + 1]) == cap
        assert "--disable-overlap-schedule" in argv
        full = summary["final_snapshot"]["full_factor"]
        assert full["capacity_tokens"] == 32768 and full["allocated_payload_bytes"] == 4089446400
        assert full["direct_graphs"] == 31 and not full["reuse_batch_restore"]
        actual_batches = measured_batches((lane / "server/server.log").read_text(errors="replace"))
        assert actual_batches["requests"] == len(requests)
        run = dict(cap=cap, repeat=repeat, ttft_ms=summary["ttft_ms"], active_tokens=summary["active_tokens"],
                   completion_rps=len(requests) / (last - first),
                   first32=distribution([r["ttft_ms"] for r in requests[:32]]),
                   last128=distribution([r["ttft_ms"] for r in requests[-128:]]),
                   request_path_ms=summary["request_path_ms"], batches=summary["batches"],
                   async_planner=summary.get("async"), full_factor=full,
                   actual_batches=actual_batches,
                   send_lag_ms=summary["send_lag_ms"])
        if contract["mode"] == "clock":
            run["ingress"] = ingress(lane, requests, events)
        bykey[cap, repeat] = requests
        pooled[cap].extend(requests)
        output["runs"].append(run)
        (folder / "analysis.json").write_text(json.dumps(run, indent=2) + "\n")
    for repeat in range(1, contract["rounds"] + 1):
        baseline = bykey.get((4096, repeat))
        if baseline is None:
            continue
        for cap in contract["caps"]:
            candidate = bykey.get((cap, repeat))
            if cap == 4096 or candidate is None:
                continue
            assert len(baseline) == len(candidate)
            assert all(a["original_index"] == b["original_index"] and a["arrival_offset_s"] == b["arrival_offset_s"]
                       for a, b in zip(baseline, candidate))
            output["comparisons"].append(dict(cap=cap, repeat=repeat,
                mean_saving_ms=statistics.mean(a["ttft_ms"] - b["ttft_ms"] for a, b in zip(baseline, candidate)),
                first_token_differences=sum(a["output_token_ids"] != b["output_token_ids"] for a, b in zip(baseline, candidate)),
                cached_length_differences=sum(a["cached_tokens"] != b["cached_tokens"] for a, b in zip(baseline, candidate))))
    output["pooled"] = {cap: distribution([r["ttft_ms"] for r in rows]) for cap, rows in pooled.items()}
    output["complete"] = len(output["runs"]) == len(contract["caps"]) * contract["rounds"]
    (base / "comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(dict(complete=output["complete"], pooled=output["pooled"], comparisons=output["comparisons"]), indent=2))
    for run in output["runs"]:
        if "ingress" in run:
            print(run["cap"], json.dumps(dict(stages={k: v["mean"] for k, v in run["ingress"]["stages"].items()},
                                             overlap={k: v["mean"] for k, v in run["ingress"]["overlap"].items()})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="prefill_admission_clock")
    main(parser.parse_args())
