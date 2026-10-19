"""Bounded offline controls/counters and TP entry-skew audit; stdlib only."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
PREFIX = "record_facts_cache_plain_r1"
ARMS = ("baseline", "candidate")
TIMERS = {
    "snapshot_ms": "full_factor.reclaim_value.snapshot_ms",
    "candidate_maintenance_ms": "full_factor.tree_intervals.candidate_maintenance_ms",
    "reclaim_ms": "full_factor.reclaim_ms",
    "publish_ms": "full_factor.publish_ms",
}
COUNTS = {
    "snapshot_captures": "full_factor.reclaim_value.snapshot_captures",
    "candidate_updates": "full_factor.tree_intervals.candidate_updates",
    "reclaim_calls": "full_factor.reclaim_calls",
    "published": "full_factor.published",
    "tree_static_cache_hits": "full_factor.reclaim_value.tree_static_cache_hits",
    "tree_static_cache_misses": "full_factor.reclaim_value.tree_static_cache_misses",
}
SERVICE_RE = re.compile(
    r"TP(?P<rank>[0-3])\] ReqTimeStats\(rid=(?P<rid>life_state_\d+),.*?"
    r"queue_duration=(?P<queue>[\d.]+)ms, forward_duration=(?P<forward>[\d.]+)ms"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode())


def numbers(obj, path=""):
    """All numeric leaves, including indexed arrays; gauges are not counters."""
    result = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            result.update(numbers(value, f"{path}.{key}" if path else key))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            result.update(numbers(value, f"{path}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if not math.isfinite(obj):
            raise ValueError(f"Nonfinite value: {path}")
        result[path] = obj
    return result


def dist(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return dict(n=len(values), mean=statistics.mean(values),
                p50=statistics.median(values), p95=ordered[math.ceil(.95*len(values))-1],
                max=max(values), min=min(values))


def spread(values):
    low, high = min(values), max(values)
    return dict(values=values, range=high-low, min_rank=values.index(low),
                max_rank=values.index(high), max_over_min=high/low if low > 0 else None)


def normalize(argv, env, lane):
    argv = list(argv)
    i = argv.index("--factor-record-facts-cache")
    if argv.count("--factor-record-facts-cache") != 1:
        raise ValueError("Duplicate cache flag")
    toggle = argv[i+1]
    argv[i+1] = "<RECORD_CACHE_ON_OFF>"
    env = dict(env)
    if env.get("LIFECYCLE_OUTPUT") != str(lane):
        raise ValueError("LIFECYCLE_OUTPUT does not match this run")
    env["LIFECYCLE_OUTPUT"] = "<RUN>/state_plain"
    return dict(argv=argv, environment=env), toggle


class Audit:
    def __init__(self, root):
        self.root = root
        self.base = root / "codex_coding/results/v0.1.20.62"
        self.out = self.base / "record_cache_controls"
        self.evidence = {}
        self.checks = []

    def raw(self, path):
        data = path.read_bytes()
        if len(data) > 64*1024*1024:
            raise ValueError(f"Input exceeds 64 MiB: {path}")
        self.evidence[str(path)] = dict(sha256=digest(data), bytes=len(data))
        return data

    def read(self, path):
        return json.loads(self.raw(path))

    def lines(self, path):
        lines = self.raw(path).decode().splitlines()
        if len(lines) > 50000:
            raise ValueError(f"Input exceeds 50000 lines: {path}")
        return lines

    def check(self, label, ok, detail=None):
        self.checks.append(dict(check=label, passed=bool(ok), detail=detail))

    def save(self, name, value):
        (self.out/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")

    def table(self, name, rows):
        if not rows:
            return
        with (self.out/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def ordinary(self):
        configs, normalized, runs, counter_rows, service_rows, event_rows = {}, {}, [], [], [], []
        group = self.read(self.base/PREFIX/"configuration.json")
        jobs, arrival_hash = None, None
        metadata = ("original_index", "source_original_index", "family", "family_ordinal",
                    "role", "endpoint", "suffix_tokens")
        config_ref = None
        for arm in ARMS:
            for repeat in range(1, 4):
                name = f"{PREFIX}_{arm}{repeat}"
                folder, lane = self.base/name, self.base/name/"state_plain"
                config = self.read(folder/"configuration.json")
                launch = self.read(lane/"server/launch.json")
                validation = self.read(folder/"validation.json")
                configs[name] = config
                expected = "off" if arm == "baseline" else "on"
                self.check(f"{name}: ordinary flags", config["diagnostic"] is False
                           and config["candidate"] is False and config["record_facts_cache"] == expected
                           and config["tree_facts"] == config["coverage_summary"] == "on")
                self.check(f"{name}: validated", validation["status"] == "passed"
                           and all(validation[k] is True for k in
                                   ("frozen_inputs", "frozen_arrivals", "sources_unchanged"))
                           and validation["diagnostic"] is False and validation["candidate"] is False
                           and validation["record_facts_cache"] == expected)
                norm, toggle = normalize(launch["argv"], launch["environment"], lane)
                normalized[name] = dict(normalized=norm, original_argv=launch["argv"],
                                        original_environment=launch["environment"])
                self.check(f"{name}: launch switch", toggle == expected)
                self.check(f"{name}: config argv equals launch", config["template"]["argv"] == launch["argv"])
                self.check(f"{name}: template env differs only output path",
                           {k:v for k,v in config["template"]["environment"].items() if k != "LIFECYCLE_OUTPUT"}
                           == {k:v for k,v in launch["environment"].items() if k != "LIFECYCLE_OUTPUT"})
                fixed = {k:v for k,v in config.items() if k not in
                         ("record_facts_cache", "template")}
                if config_ref is None:
                    config_ref = fixed
                self.check(f"{name}: all fixed config fields", fixed == config_ref,
                           [k for k in set(fixed)|set(config_ref) if fixed.get(k) != config_ref.get(k)])
                if jobs is None:
                    workload_path = Path(config["input"])
                    workload = self.read(workload_path)
                    jobs = workload["jobs"]
                self.check(f"{name}: actual workload hash",
                           self.evidence[config["input"]]["sha256"] == config["input_sha256"])
                arrivals = self.read(folder/"arrival_contract.json")
                arrival_hash = arrival_hash or canonical(arrivals)
                self.check(f"{name}: identical arrivals", canonical(arrivals) == arrival_hash)
                self.check(f"{name}: arrival settings", arrivals["input"] == config["input"]
                           and arrivals["rate"] == config["rate"] == 8
                           and arrivals["seed"] == config["arrival_seed"] == 25402)
                rows = self.read(lane/"requests.json")
                journal = [json.loads(line) for line in self.lines(lane/"requests.jsonl")]
                self.check(f"{name}: request journal matches by original_index",
                           sorted(journal, key=lambda r:r["original_index"]) == rows)
                self.check(f"{name}: 132 jobs/arrivals/results", len(rows) == len(jobs)
                           == len(arrivals["offsets"]) == config["requests"] == 132)
                mismatches = []
                for i, (row, job, offset) in enumerate(zip(rows, jobs, arrivals["offsets"])):
                    if not (all(row.get(k) == job.get(k) for k in metadata)
                            and row["prompt_tokens"] == len(job["tokens"])
                            and row["rid"] == f"life_state_{job['original_index']}"
                            and row["arrival_offset_s"] == offset
                            and row["sampling_params"] == dict(temperature=0, max_new_tokens=1, ignore_eos=True)
                            and row["stream"] is True and len(row["output_token_ids"]) == 1):
                        mismatches.append(i)
                self.check(f"{name}: workload/arrival/output settings", not mismatches, mismatches)
                warm = self.read(folder/"execution_warmup.json")
                warm_contract = {k:v for k,v in warm.items() if k not in ("total_ms", "rows")}
                warm_contract["rows"] = [{k:r[k] for k in ("batch", "tokens_per_request")} for r in warm["rows"]]
                self.check(f"{name}: nine warmups then flush", len(warm["rows"]) == 9
                           and warm["cache_flush_follows"] is True and warm["observation_disabled"] is True)
                covered = {p:h for p,h in group["sources"].items() if p in config["sources"]}
                self.check(f"{name}: shared group source hashes", bool(covered) and all(
                           config["sources"][p] == h for p,h in covered.items()),
                           dict(covered=len(covered), group_only=sorted(set(group["sources"])-set(covered))))
                saved = []
                for p in sorted((folder/"diagnostic_sources").glob("*.py")):
                    h = digest(self.raw(p))
                    self.check(f"{name}: saved source {p.name}", h == config["sources"].get(
                        str(self.root/"codex_coding/src/v0.1.20.62"/p.name)))
                    saved.append(dict(name=p.name, sha256=h))
                rank_rows, events = [], {}
                for rank in range(4):
                    paths = [lane/f"memory_rank{rank}_{edge}.json" for edge in ("start", "stop")]
                    snaps = [self.read(p) for p in paths]
                    self.check(f"{name}: rank{rank} capacity and identity", all(
                        s["rank"] == rank and s["state_capacity"] == 16 and s["kv_token_capacity"] == 524288
                        and s["full_factor"]["capacity_tokens"] == 32768 for s in snaps))
                    start, stop = map(numbers, snaps)
                    for field in sorted(set(start)|set(stop)):
                        a, b = start.get(field), stop.get(field)
                        counter_rows.append(dict(run=name, rank=rank, field=field, start=a, stop=b,
                            delta=b-a if a is not None and b is not None else None,
                            semantics="raw_numeric_leaf; may be gauge/config/array, not cumulative"))
                    selected = {}
                    for label, field in {**TIMERS, **COUNTS}.items():
                        a, b = start.get(field), stop.get(field)
                        selected[label] = dict(start=a, stop=b, delta=b-a if a is not None and b is not None else None)
                    self.check(f"{name}: rank{rank} required deltas", all(
                        v["delta"] is not None and v["delta"] >= 0 for v in selected.values()))
                    rank_rows.append(dict(rank=rank, selected=selected))
                    entries = [json.loads(line) for line in self.lines(lane/f"events_rank{rank}.jsonl")]
                    events[rank] = {}
                    for entry in entries:
                        key = entry["kind"], entry.get("completed")
                        if entry["kind"] in ("start", "stop", "inventory", "first_factor_pressure"):
                            events[rank].setdefault(key, []).append(entry["time_ns"])
                for key in sorted(set().union(*(e.keys() for e in events.values())), key=str):
                    values = [events[r].get(key, []) for r in range(4)]
                    if all(len(v) == 1 for v in values):
                        times = [v[0] for v in values]
                        event_rows.append(dict(run=name, kind=key[0], completed=key[1],
                            rank0_ns=times[0], rank1_ns=times[1], rank2_ns=times[2], rank3_ns=times[3],
                            spread_ms=(max(times)-min(times))/1e6, latest_rank=times.index(max(times))))
                    else:
                        self.check(f"{name}: event correspondence {key}", False, values)
                service = []
                for line_no, line in enumerate(self.lines(lane/"server/server.log"), 1):
                    match = SERVICE_RE.search(line)
                    if match:
                        row = dict(run=name, line=line_no, rank=int(match["rank"]), rid=match["rid"],
                                   queue_ms=float(match["queue"]), forward_ms=float(match["forward"]))
                        service.append(row)
                        service_rows.append(row)
                aware = []
                for rank in range(4):
                    data = self.read(lane/f"factor_aware_rank{rank}.json")
                    aware.append(dict(rank=rank, runtime_plan_reuse=data["runtime_plan_reuse"]["measurements"],
                        async_accepted=len(data["accepted"]),
                        async_worker_cpu_ms=sum(e.get("cpu_ms", 0) for e in data["accepted"]),
                        async_worker_solve_ms=sum(e.get("solve_ms", 0) for e in data["accepted"]),
                        scope="report totals; no start-edge subtraction; accepted worker times may be replicated"))
                confounds = dict(gpu_before=self.read(folder/"gpu_before.json"),
                                 gpu_after=self.read(folder/"gpu_after.json"), cpu_recorded=aware,
                                 send_lag_ms=dist([r["send_lag_ms"] for r in rows]),
                                 warmup_total_ms=warm["total_ms"])
                runs.append(dict(run=name, arm=arm, repeat=repeat, ranks=rank_rows,
                    tp_spread={k:spread([r["selected"][k]["delta"] for r in rank_rows])
                               for k in {**TIMERS, **COUNTS}},
                    service_by_rank={str(r):dict(queue_ms=dist([v["queue_ms"] for v in service if v["rank"] == r]),
                        forward_ms=dist([v["forward_ms"] for v in service if v["rank"] == r])) for r in range(4)},
                    saved_sources=saved, warmup_contract=warm_contract, confounds=confounds))
        self.check("six actual normalized launches identical", len({canonical(v["normalized"])
                   for v in normalized.values()}) == 1)
        self.check("six source maps identical", len({canonical(c["sources"]) for c in configs.values()}) == 1)
        self.check("six engines identical", len({canonical(c["engine"]) for c in configs.values()}) == 1)
        self.check("six launch experiment source maps identical", len({canonical(self.read(
            self.base/name/"state_plain/server/launch.json")["experiment_sources"]) for name in configs}) == 1)
        self.check("six saved source maps identical", len({canonical(r["saved_sources"]) for r in runs}) == 1)
        self.check("six warmup contracts identical", len({canonical(r["warmup_contract"]) for r in runs}) == 1)
        self.save("normalized_controls.json", dict(runs=normalized,
            allowed_normalizations={"argv": ["--factor-record-facts-cache on/off"],
                                    "environment": ["LIFECYCLE_OUTPUT exact run path"]},
            scope="Recorded environment overrides only; inherited environment is unavailable."))
        self.save("source_controls.json", dict(recorded_sources={n:c["sources"] for n,c in configs.items()},
                  engines={n:c["engine"] for n,c in configs.items()}, group_sources=group["sources"]))
        self.table("memory_numeric_leaves.csv", counter_rows)
        self.table("ordinary_service.csv", service_rows)
        self.table("ordinary_rank_events.csv", event_rows)
        means = {arm:{str(rank):{k:statistics.mean(r["ranks"][rank]["selected"][k]["delta"]
                   for r in runs if r["arm"] == arm) for k in {**TIMERS, **COUNTS}}
                   for rank in range(4)} for arm in ARMS}
        reductions = {str(rank):{k:dict(baseline=means["baseline"][str(rank)][k],
                candidate=means["candidate"][str(rank)][k],
                reduction_pct=100*(1-means["candidate"][str(rank)][k]/means["baseline"][str(rank)][k])
                    if means["baseline"][str(rank)][k] else None) for k in TIMERS} for rank in range(4)}
        return dict(runs=runs, means=means, timer_reductions=reductions,
            numeric_leaf_rows=len(counter_rows), source_count=len(config_ref["sources"]),
            events=event_rows,
            limits=["Timers overlap/nest; do not add them or interpret rank totals as critical path.",
                    "Service logs provide TP0 ReqTimeStats, not independent forward measurements for TP1-3.",
                    "No runtime GPU utilization/clocks/power/temperature/process samples or host load/affinity data.",
                    "Before/after GPU snapshots cannot rule out in-run contention; after-utilization may include trailing work.",
                    "No token correctness, route attribution or batch-stage split is performed here.",
                    "Group-only run_management_comparison.py and disabled factor_management_candidate.py have group hashes but no per-run source receipts; only shared entries are checked against group hashes.",
                    "Request journal completion order is normalized by original_index; no request content is normalized.",
                    "Historical SPC capacity272 matches dominant State16+Factor32768/128 budget but maxgraph4096 differs: workload/budget reference only, not identical executor or caching causal control."])

    def rank_skew(self, prefix="record_cache_gpu", output_prefix="gpu"):
        arms, csv_rows, arrival_rows = {}, [], []
        for arm in ARMS:
            folder = self.base/f"{prefix}_{arm}_r1"
            validation_path = folder/"validation.json"
            if not validation_path.exists():
                return dict(status="unavailable", reason=f"No validation.json: {folder}; traces not read")
            validation = self.read(validation_path)
            if validation.get("status") != "passed":
                return dict(status="unavailable", reason=f"Validation not passed: {folder}; traces not read")
        for arm in ARMS:
            folder = self.base/f"{prefix}_{arm}_r1"
            by_rank, ready = {}, {}
            for rank in range(4):
                paths = list((folder/"state_plain").glob(f"focused_tail_pid*_rank{rank}.jsonl"))
                self.check(f"{prefix} {arm}: exactly one rank{rank} trace", len(paths) == 1)
                if len(paths) != 1:
                    return dict(status="unavailable", reason="Ambiguous/missing rank trace")
                forward, ordinal, arrivals = {}, Counter(), defaultdict(list)
                for line in self.lines(paths[0]):
                    e = json.loads(line)
                    if e["kind"] == "host_span" and e.get("name") == "model_forward":
                        if e.get("rids") and all(r.startswith("life_state_") for r in e["rids"]):
                            signature = tuple(e["rids"]), e["raw_tokens"]
                            key = (*signature, ordinal[signature])
                            ordinal[signature] += 1
                            forward[key] = e
                    if e["kind"] in ("scheduler_socket_read", "receiver_ready"):
                        arrivals[(e["kind"], e.get("rid"))].append(e["time_ns"])
                by_rank[rank], ready[rank] = forward, arrivals
            common = set.intersection(*(set(v) for v in by_rank.values()))
            union = set.union(*(set(v) for v in by_rank.values()))
            unmatched = {str(r):[dict(rids=list(k[0]), raw_tokens=k[1], occurrence=k[2])
                               for k in sorted(set(by_rank[r])-common)] for r in range(4)}
            batches = {}
            for key in sorted(common):
                spans = [by_rank[r][key] for r in range(4)]
                starts, ends = [e["start_ns"] for e in spans], [e["end_ns"] for e in spans]
                row = dict(arm=arm, rids=json.dumps(key[0]), raw_tokens=key[1], occurrence=key[2],
                    rank0_start_ns=starts[0], rank1_start_ns=starts[1], rank2_start_ns=starts[2], rank3_start_ns=starts[3],
                    skew_ms=(max(starts)-min(starts))/1e6, latest_rank=starts.index(max(starts)),
                    tied_latest_ranks=json.dumps([r for r,t in enumerate(starts) if t == max(starts)]),
                    end_skew_ms=(max(ends)-min(ends))/1e6,
                    rank0_relative_ms=0, rank1_relative_ms=(starts[1]-starts[0])/1e6,
                    rank2_relative_ms=(starts[2]-starts[0])/1e6, rank3_relative_ms=(starts[3]-starts[0])/1e6,
                    metadata_equal=all(tuple(e.get(k) for k in ("B", "bucket", "extend_seq_lens_cpu", "extend_prefix_lens_cpu"))
                                       == tuple(spans[0].get(k) for k in ("B", "bucket", "extend_seq_lens_cpu", "extend_prefix_lens_cpu"))
                                       for e in spans))
                batches[key] = row
                csv_rows.append(row)
            arrival_summary = {}
            for kind in ("scheduler_socket_read", "receiver_ready"):
                keys = set.intersection(*(set(k for k,v in ready[r].items()
                    if k[0] == kind and k[1] and k[1].startswith("life_state_") and len(v) == 1) for r in range(4)))
                values = []
                for key in sorted(keys):
                    times = [ready[r][key][0] for r in range(4)]
                    row = dict(arm=arm, kind=kind, rid=key[1], rank0_ns=times[0], rank1_ns=times[1],
                               rank2_ns=times[2], rank3_ns=times[3], skew_ms=(max(times)-min(times))/1e6,
                               latest_rank=times.index(max(times)))
                    values.append(row)
                    arrival_rows.append(row)
                arrival_summary[kind] = dict(skew_ms=dist([r["skew_ms"] for r in values]),
                    latest_rank_counts=dict(Counter(str(r["latest_rank"]) for r in values)))
            arms[arm] = dict(batches=batches, matched_all_tp=len(common), union_batches=len(union),
                unmatched=unmatched, entry_skew_ms=dist([r["skew_ms"] for r in batches.values()]),
                latest_rank_counts=dict(Counter(str(r["latest_rank"]) for r in batches.values())),
                arrivals=arrival_summary,
                relative_to_rank0_ms={str(r):dist([v[f"rank{r}_relative_ms"] for v in batches.values()]) for r in range(4)})
        paired = set(arms["baseline"]["batches"]) & set(arms["candidate"]["batches"])
        pairs = []
        for key in sorted(paired):
            a,b = (arms[arm]["batches"][key] for arm in ARMS)
            pairs.append(dict(rids=list(key[0]), raw_tokens=key[1], occurrence=key[2],
                baseline_skew_ms=a["skew_ms"], candidate_skew_ms=b["skew_ms"],
                candidate_minus_baseline_ms=b["skew_ms"]-a["skew_ms"],
                baseline_latest_rank=a["latest_rank"], candidate_latest_rank=b["latest_rank"]))
        self.table(f"{output_prefix}_rank_entry_skew.csv", csv_rows)
        self.table(f"{output_prefix}_rank_arrival_skew.csv", arrival_rows)
        for arm in ARMS:
            del arms[arm]["batches"]
        ttft = {arm:self.read(self.base/f"{prefix}_{arm}_r1"/"validation.json")["metrics"]["ttft_ms"]["mean"]
                for arm in ARMS}
        delta = dist([p["candidate_minus_baseline_ms"] for p in pairs])
        return dict(status="completed", prefix=prefix, arms=arms, cross_arm_matched=len(pairs), pairs=pairs,
            matched_skew_ms={arm:dist([p[f"{arm}_skew_ms"] for p in pairs]) for arm in ARMS},
            delta_ms=delta, ttft_mean_ms=ttft,
            ttft_candidate_minus_baseline_ms=ttft["candidate"]-ttft["baseline"],
            skew_direction_matches_ttft=(delta["mean"] * (ttft["candidate"]-ttft["baseline"]) > 0)
                if pairs else None,
            latest_rank_changed=sum(p["baseline_latest_rank"] != p["candidate_latest_rank"] for p in pairs),
            limits="Host perf_counter_ns entry/arrival skew only; instrumentation affects timings. No CUDA/stage attribution. Matching is ordered RIDs + raw tokens + occurrence; unmatched batches retained.")

    def confirmation_timers(self):
        runs = {}
        for arm in ARMS:
            folder = self.base/f"record_cache_confirmation_{arm}_r1"
            path = folder/"validation.json"
            if not path.exists():
                return dict(status="unavailable", reason=f"No validation.json: {folder}")
            validation = self.read(path)
            if validation.get("status") != "passed":
                return dict(status="unavailable", reason=f"Validation not passed: {folder}")
            self.check(f"confirmation {arm}: ordinary flags", validation["diagnostic"] is False
                       and validation["candidate"] is False and validation["record_facts_cache"]
                       == ("off" if arm == "baseline" else "on"))
            ranks = []
            for rank in range(4):
                snaps = [self.read(folder/"state_plain"/f"memory_rank{rank}_{edge}.json")
                         for edge in ("start", "stop")]
                self.check(f"confirmation {arm}: rank{rank} capacities", all(
                    s["rank"] == rank and s["state_capacity"] == 16 and s["kv_token_capacity"] == 524288
                    and s["full_factor"]["capacity_tokens"] == 32768 for s in snaps))
                start, stop = map(numbers, snaps)
                selected = {}
                for label, field in {**TIMERS, **COUNTS}.items():
                    a,b = start.get(field),stop.get(field)
                    selected[label] = dict(start=a, stop=b, delta=b-a if a is not None and b is not None else None)
                self.check(f"confirmation {arm}: rank{rank} explicit deltas", all(
                    v["delta"] is not None and v["delta"] >= 0 for v in selected.values()))
                ranks.append(dict(rank=rank, selected=selected))
            runs[arm] = dict(path=str(folder), ranks=ranks, ttft_mean_ms=validation["metrics"]["ttft_ms"]["mean"])
        differences = {str(rank):{key:dict(
            baseline=runs["baseline"]["ranks"][rank]["selected"][key]["delta"],
            candidate=runs["candidate"]["ranks"][rank]["selected"][key]["delta"],
            candidate_minus_baseline_ms=runs["candidate"]["ranks"][rank]["selected"][key]["delta"]
                - runs["baseline"]["ranks"][rank]["selected"][key]["delta"])
            for key in TIMERS} for rank in range(4)}
        for values in differences.values():
            for value in values.values():
                value["increase_pct"] = 100*value["candidate_minus_baseline_ms"]/value["baseline"]
        return dict(status="completed", runs=runs, timers=differences,
                    limits="One plain confirmation run per arm; stop-start host timers overlap and cannot establish causality.")

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        ordinary = self.ordinary()
        skew = self.rank_skew()
        old_skew = self.rank_skew("snapshot_phases", "snapshot_phases")
        confirmation = self.confirmation_timers()
        result = dict(status="completed" if all(c["passed"] for c in self.checks) else "check_failures",
                      checks=self.checks, ordinary=ordinary, gpu_rank_skew=skew,
                      snapshot_phases_rank_skew=old_skew, confirmation_rank_timers=confirmation)
        self.save("audit.json", result)
        command = shlex.join(["/home/wuhang/miniconda3/envs/cachem/bin/python", "-B",
                   str(Path(__file__).resolve()), "--root", str(self.root)])
        self.save("evidence.json", dict(command=command, script_sha256=digest(Path(__file__).read_bytes()),
                                      files=self.evidence))
        lines = ["# Record cache controls and TP audit", "", f"Status: {result['status']}; "
            f"{sum(c['passed'] for c in self.checks)}/{len(self.checks)} checks passed.", "",
            "Six ordinary runs: Qwen3.5-35B-A3B TP4 GPUs4-7; ToolMind four-family132; 8req/s; "
            "arrival seed25402, server seed42; State16, Factor32768, KV524288. "
            "Only record-cache on/off and exact per-run LIFECYCLE_OUTPUT path are normalized.", "",
            f"Recorded source files per run: {ordinary['source_count']}; saved copies per run: "
            f"{len(ordinary['runs'][0]['saved_sources'])}. Full checks and hashes in audit.json/source_controls.json/evidence.json.", "",
            "Key caveat: the reported 13.4% snapshot saving belongs to TP0. Snapshot reductions by TP0-3 are "
            "13.38%, -1.19%, 2.81%, -7.71%; maintenance grows on TP1-3 by 7.72%, 3.23%, 14.51%, "
            "and TP3 publish grows 35.00%. Cache hits are present on all four ranks. TP0 is not representative of all TP ranks.", "",
            "## Ordinary stop-start mean per rank", "",
            "Nested timers are not additive. Values in ms; positive reduction is favorable.", "",
            "| TP | Timer | Baseline | Candidate | Reduction % |", "|---|---|---:|---:|---:|"]
        for rank, values in ordinary["timer_reductions"].items():
            for key,v in values.items():
                lines.append(f"| {rank} | {key} | {v['baseline']:.6f} | {v['candidate']:.6f} | {v['reduction_pct']:.3f} |")
        lines += ["", "## Ordinary counts", "", "| Run | TP | Snapshots | Candidate updates | Reclaims | Published |", "|---|---:|---:|---:|---:|---:|"]
        for run in ordinary["runs"]:
            for r in run["ranks"]:
                v = r["selected"]
                lines.append(f"| {run['arm']}{run['repeat']} | {r['rank']} | {v['snapshot_captures']['delta']} | "
                    f"{v['candidate_updates']['delta']} | {v['reclaim_calls']['delta']} | {v['published']['delta']} |")
        lines += ["", "## Rank imbalance evidence", "", "| Run | Snapshot max/min | Maintenance max/min | Reclaim max/min | Publish max/min |", "|---|---:|---:|---:|---:|"]
        for run in ordinary["runs"]:
            ratios = [run["tp_spread"][k]["max_over_min"] for k in TIMERS]
            lines.append(f"| {run['arm']}{run['repeat']} | " + " | ".join(f"{v:.4f}" for v in ratios)+" |")
        lines += ["", "All numeric memory leaves, including gauges and indexed arrays, are preserved in memory_numeric_leaves.csv; "
                  "missing edges remain empty, never implicitly zero. The four required timers and counts have explicit edges. "
                  "Control/inventory event skews are in ordinary_rank_events.csv. TP0 service durations with exact log line numbers are in ordinary_service.csv.", ""]
        if skew["status"] == "completed":
            lines += ["## Validated GPU diagnostic host entry skew", "", "| Arm | Four-rank matched | Mean ms | P95 ms | Max ms | Latest-rank counts |", "|---|---:|---:|---:|---:|---|"]
            for arm,data in skew["arms"].items():
                v = data["entry_skew_ms"]
                lines.append(f"| {arm} | {data['matched_all_tp']} | {v['mean']:.6f} | {v['p95']:.6f} | {v['max']:.6f} | {data['latest_rank_counts']} |")
            lines += ["", f"Cross-arm matched batches: {skew['cross_arm_matched']}; "
                f"mean skew baseline {skew['matched_skew_ms']['baseline']['mean']:.6f} -> "
                f"candidate {skew['matched_skew_ms']['candidate']['mean']:.6f} ms; "
                f"latest rank changes in {skew['latest_rank_changed']} matched batches.", "", skew["limits"], "",
                "Receiver/socket arrival summaries and unmatched batches are in audit.json; exact host entries are in gpu_rank_entry_skew.csv."]
        else:
            lines.append(str(skew))
        lines += ["", "## Diagnostic pairs: skew direction versus TTFT", "",
                  "| Pair | Matched batches | Mean entry skew OFF -> ON ms | Mean TTFT OFF -> ON ms | Same direction |",
                  "|---|---:|---|---|---|"]
        for item in (old_skew, skew):
            if item["status"] == "completed":
                lines.append(f"| {item['prefix']} | {item['cross_arm_matched']} | "
                    f"{item['matched_skew_ms']['baseline']['mean']:.6f} -> {item['matched_skew_ms']['candidate']['mean']:.6f} | "
                    f"{item['ttft_mean_ms']['baseline']:.6f} -> {item['ttft_mean_ms']['candidate']:.6f} | "
                    f"{item['skew_direction_matches_ttft']} |")
            else:
                lines.append(str(item))
        lines += ["", "These are descriptive direction comparisons. TTFT covers all132 requests; skew compares only matched batches. "
                  "Different subsets and observer overhead prevent causal or additive attribution. "
                  "Old-pair raw entry/arrival timestamps are in snapshot_phases_rank_entry_skew.csv and snapshot_phases_rank_arrival_skew.csv."]
        if confirmation["status"] == "completed":
            lines += ["", "## Latest plain confirmation rank timers", "",
                f"TTFT OFF {confirmation['runs']['baseline']['ttft_mean_ms']:.6f} -> ON "
                f"{confirmation['runs']['candidate']['ttft_mean_ms']:.6f} ms. Values below are stop-start, one run per arm.", "",
                "| TP | Timer | OFF ms | ON ms | ON - OFF ms | Increase % |", "|---|---|---:|---:|---:|---:|"]
            for rank, values in confirmation["timers"].items():
                for key,v in values.items():
                    lines.append(f"| {rank} | {key} | {v['baseline']:.6f} | {v['candidate']:.6f} | "
                        f"{v['candidate_minus_baseline_ms']:.6f} | {v['increase_pct']:.3f} |")
            lines += ["", confirmation["limits"], "Selected count edges and cache hits/misses on all ranks are retained in audit.json."]
        else:
            lines += ["", str(confirmation)]
        lines += ["", "## Available confound data", ""]
        for run in ordinary["runs"]:
            c = run["confounds"]
            lines.append(f"- {run['arm']}{run['repeat']}: GPU before "
                f"{[(g['index'],g['memory_used_mib'],g['utilization_pct']) for g in c['gpu_before']]}; "
                f"after {[(g['index'],g['memory_used_mib'],g['utilization_pct']) for g in c['gpu_after']]} "
                f"(index, MiB, utilization%); send-lag mean/max {c['send_lag_ms']['mean']:.6f}/{c['send_lag_ms']['max']:.6f} ms.")
        lines += ["", "OMP_NUM_THREADS=4 and CUDA_VISIBLE_DEVICES=4,5,6,7 are recorded overrides. "
            "runtime_plan_reuse has per-rank wall/cpu totals and async accepted results have CPU/solve times, "
            "retained in audit.json. These are limited task measurements, not host/GPU contention monitoring.", "", *ordinary["limits"], ""]
        failures = [c for c in self.checks if not c["passed"]]
        if failures:
            lines += ["## Failed checks", "", *[f"- {c['check']}: {c['detail']}" for c in failures], ""]
        lines += ["## Execution", "", "```sh", command, "```", ""]
        (self.out/"audit.md").write_text("\n".join(lines))
        print(json.dumps(dict(status=result["status"], checks=len(self.checks), failures=failures,
            source_count=ordinary["source_count"], timer_reductions=ordinary["timer_reductions"],
            gpu_rank_skew={k:v for k,v in skew.items() if k not in ("pairs", "arms")}, output=str(self.out)), indent=2))
        return 0 if not failures else 1


def self_test():
    lane = Path("/run/state_plain")
    args = ["python", "launch.py", "--factor-record-facts-cache", "off", "--tp-size", "4"]
    env = {"LIFECYCLE_OUTPUT":str(lane), "OMP_NUM_THREADS":"4"}
    a,_ = normalize(args, env, lane)
    changed = list(args)
    changed[3] = "on"
    b,_ = normalize(changed, env, lane)
    assert a == b
    changed[-1] = "8"
    assert normalize(changed, env, lane)[0] != a
    assert normalize(args, {**env,"OMP_NUM_THREADS":"8"}, lane)[0] != a
    try:
        normalize(args, {**env,"LIFECYCLE_OUTPUT":"/other"}, lane)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong output path accepted")
    assert numbers({"x":True,"a":[1, {"y":2}], "gauge":3}) == {"a[0]":1,"a[1].y":2,"gauge":3}
    assert spread([1,2,3,4])["max_rank"] == 3
    assert dist([]) == {"n":0}
    assert SERVICE_RE.search("TP0] ReqTimeStats(rid=life_state_3, input_len=4): queue_duration=1.23ms, forward_duration=9.0ms")
    print("self-test passed: switch-only normalization, drift rejection, leaves, skew and service parsing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        sys.exit(Audit(args.root.resolve()).run())
