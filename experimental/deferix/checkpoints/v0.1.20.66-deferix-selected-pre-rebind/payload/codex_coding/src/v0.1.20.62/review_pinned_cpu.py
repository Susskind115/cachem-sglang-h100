"""Audit only saved pinned OFF/ON data; write only the authorized review folder."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics


BASE = Path(__file__).resolve().parents[2] / "results/v0.1.20.62"
TAG = "pinned_external_frequency_r1"
PAIR = BASE / TAG
EVIDENCE = {}


def read(path):
    data = path.read_bytes()
    EVIDENCE[str(path)] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [row for key in sorted(a.keys() | b.keys())
                for row in differences(a.get(key), b.get(key), f"{path}/{key}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [row for i, (left, right) in enumerate(zip(a, b))
                for row in differences(left, right, f"{path}/{i}")]
    if a == b:
        return []
    return [dict(path=path, off=str(a)[:300], on=str(b)[:300])]


def changed(a, b, owner):
    return {tid: [a[tid], b[tid]] for tid in sorted(a.keys() & b.keys())
            if tid != owner and a[tid] != b[tid]}


def normalized(value, mode):
    if isinstance(value, dict):
        return {k: normalized(v, mode) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v, mode) for v in value]
    if isinstance(value, str):
        return value.replace(f"{TAG}_{mode}", "<arm>")
    return value


def raw_counters(row, cpu):
    counters = row["counters"][str(cpu)]
    return [counters.get(key, 0) for key in
            ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")]


def main():
    summary = read(PAIR / "analysis/summary.json")
    contract = read(PAIR / "contract.json")
    configs, launches, arms, reqs_by_arm = {}, {}, {}, {}
    for mode in ("off", "on"):
        folder = BASE / f"{TAG}_{mode}"
        config = read(folder / "configuration.json")
        configs[mode] = normalized(config, mode)
        launches[mode] = normalized(read(folder / "state_plain/server/launch.json"), mode)
        assert not config["diagnostic"] and not config["cpu_frequency"]
        assert not any(key in launches[mode]["environment"] for key in
                       ("DEFERIX_FOCUSED_TAIL_DIR", "DEFERIX_TP_HOST_PROBE",
                        "DEFERIX_TP_CPU_FREQUENCY", "DEFERIX_TP_NSYS"))
        reqs = read(folder / "state_plain/requests.json")
        reqs_by_arm[mode] = reqs
        begin = round(min(r["client_sent_monotonic_s"] for r in reqs) * 1e9)
        end = round(max(r["client_first_token_monotonic_s"] for r in reqs) * 1e9)
        valid = read(folder / "validation.json")
        assert len(reqs) == 132 and valid["status"] == "passed"
        mean = statistics.mean(r["ttft_ms"] for r in reqs)
        assert abs(mean - summary["runs"][mode]["metrics"]["ttft_ms"]["mean"]) < 1e-9
        snap_checks = {}
        for snapshot in sorted((folder / "diagnostic_sources").iterdir()):
            expected = config["sources"][str(Path(__file__).parent / snapshot.name)]
            snap_checks[snapshot.name] = hashlib.sha256(snapshot.read_bytes()).hexdigest() == expected
        assert all(snap_checks.values())
        ranks = {}
        for rank, cpu in enumerate(contract["cpus"]):
            start, stop = [read(folder / f"state_plain/placement_rank{rank}_{edge}.json")
                           for edge in ("start", "stop")]
            owner = str(start["native_tid"])
            a, b = start["all_thread_affinities_before"], start["all_thread_affinities"]
            c, d = stop["all_thread_affinities_before"], stop["all_thread_affinities"]
            assert start["pid"] == start["native_tid"] == stop["pid"] == stop["native_tid"]
            assert start["rank"] == stop["rank"] == rank
            assert start["effective_affinity"] == [cpu] and b[owner] == c[owner] == str(cpu)
            assert stop["effective_affinity"] == start["original_affinity"] == stop["original_affinity"]
            assert a[owner] == d[owner]
            assert start["perf_counter_ns"] < begin < end < stop["perf_counter_ns"]
            assert not start["handler_exception"] and not stop["handler_exception"]
            topo = start["topology"]
            assert len({r["numa_node"] for r in topo}) == len({r["socket"] for r in topo}) == 1
            assert len({(r["socket"], r["core"]) for r in topo}) == 4
            assert sum(len(r["thread_siblings"]) for r in topo) == len(
                {s for r in topo for s in r["thread_siblings"]})
            new = {tid: d[tid] for tid in d.keys() - b.keys()}
            assert sorted(map(int, new)) == stop["new_thread_ids"]
            assert sorted(map(int, b.keys() - d.keys())) == stop["exited_thread_ids"]
            mem_start, mem_stop = [read(folder / f"state_plain/memory_rank{rank}_{edge}.json")
                                   for edge in ("start", "stop")]
            counters = dict(
                snapshot_captures=mem_stop["full_factor"]["reclaim_value"]["snapshot_captures"]
                - mem_start["full_factor"]["reclaim_value"]["snapshot_captures"],
                restored_tokens=mem_stop["full_factor"]["replay_tokens"]
                - mem_start["full_factor"]["replay_tokens"])
            assert all(value == summary["runs"][mode]["counters"][str(rank)][key]
                       for key, value in counters.items())
            ranks[str(rank)] = dict(cpu=cpu, owner_tid=int(owner), owner_restored=True,
                inherited_mask=a[owner], existing_auxiliary_masks=dict(Counter(
                    mask for tid, mask in a.items() if tid != owner)),
                existing_changed_at_start=changed(a, b, owner),
                existing_changed_during_interval=changed(b, c, owner),
                auxiliary_changed_at_restore=changed(c, d, owner),
                new_threads_at_stop=new, exited_thread_ids=stop["exited_thread_ids"],
                pin_lead_ms=(begin-start["perf_counter_ns"])/1e6,
                restore_lag_ms=(stop["perf_counter_ns"]-end)/1e6, counters=counters)
        observer = PAIR / mode / "observer"
        meta = read(observer / "metadata.json")
        receipt = read(observer / "summary.json")
        assert meta["cpus"] == contract["cpus"] and meta["interval_s"] == 0.2
        assert receipt["reason"] == "stop_file" and receipt["observer_affinity"]["effective"] == [0]
        raw_path = observer / "raw.jsonl"
        EVIDENCE[str(raw_path)] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
        proc = [r for r in rows if r["type"] == "proc_stat"]
        intervals = [(p, q) for p, q in zip(proc, proc[1:])
                     if begin <= p["read_end_ns"] < q["read_end_ns"] <= end]
        assert intervals and all(begin <= p["read_start_ns"] for p, _ in intervals)
        frequencies = {}
        for cpu in contract["cpus"]:
            selected = [r for r in rows if r["type"] == "frequency" and r["cpu"] == cpu
                        and begin <= r["read_start_ns"] <= r["read_end_ns"] <= end]
            assert all(r["error"] is None and r["frequency_khz"] is not None for r in selected)
            ghz = statistics.median(r["frequency_khz"] / 1e6 for r in selected)
            expected = summary["online_frequency"][mode][str(cpu)]
            assert len(selected) == expected["samples"] and ghz == expected["frequency_ghz"]["median"]
            activity = {}
            for logical in meta["topology"][str(cpu)]["thread_siblings_list"]["value"]:
                totals, busy = [], []
                for p, q in intervals:
                    delta = [y-x for x, y in zip(raw_counters(p, logical), raw_counters(q, logical))]
                    assert all(v >= 0 for v in delta)
                    total = sum(delta)
                    totals.append(total)
                    busy.append(total-delta[3]-delta[4])
                value = dict(intervals=len(intervals), total_ticks=sum(totals), busy_ticks=sum(busy),
                             busy_fraction=sum(busy)/sum(totals))
                assert value == expected["activity"][str(logical)]
                activity[str(logical)] = dict(value, nonzero_intervals=sum(v > 0 for v in busy),
                    max_interval_busy_fraction=max(b/t for b, t in zip(busy, totals)))
            frequencies[str(cpu)] = dict(samples=len(selected), median_ghz=ghz, activity=activity,
                first_read_offset_ms=(selected[0]["read_start_ns"]-begin)/1e6,
                last_read_gap_ms=(end-selected[-1]["read_end_ns"])/1e6)
        arms[mode] = dict(mean_ttft_ms=mean, business_start_ns=begin, business_end_ns=end,
            business_duration_s=(end-begin)/1e9, ranks=ranks, frequency=frequencies,
            source_snapshot_checks=snap_checks, observer_clock=meta["clock"],
            proc_interval_coverage_s=(intervals[-1][1]["read_end_ns"]-intervals[0][0]["read_end_ns"])/1e9,
            foreground_probe_files=list(map(str, (folder / "state_plain").glob("focused_tail_pid*.jsonl"))))
    off, on = configs["off"], configs["on"]
    for entries, key in ((configs, "template"), (launches, None)):
        left = entries["off"][key]["argv"] if key else entries["off"]["argv"]
        right = entries["on"][key]["argv"] if key else entries["on"]["argv"]
        flag_index = left.index("--factor-record-facts-cache") + 1
        assert differences(left, right) == [dict(path=f"/{flag_index}", off="off", on="on")]
    arrivals_equal = (BASE / f"{TAG}_off/arrival_contract.json").read_bytes() == (
        BASE / f"{TAG}_on/arrival_contract.json").read_bytes()
    assert arrivals_equal and off["sources"] == on["sources"] and off["engine"] == on["engine"]
    source_receipts = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
                       for path, expected in contract["sources"].items()}
    fields = ("rid", "source_original_index", "arrival_offset_s", "prompt_tokens", "sampling_params")
    assert [{k: r[k] for k in fields} for r in reqs_by_arm["off"]] == [
        {k: r[k] for k in fields} for r in reqs_by_arm["on"]]
    assert [r["output_token_ids"] for r in reqs_by_arm["off"]] == [
        r["output_token_ids"] for r in reqs_by_arm["on"]]
    comparison = {}
    for rank in map(str, range(4)):
        a, b = arms["off"]["ranks"][rank], arms["on"]["ranks"][rank]
        comparison[rank] = dict(existing_auxiliary_mask_histograms_equal=
            a["existing_auxiliary_masks"] == b["existing_auxiliary_masks"],
            new_thread_mask_histograms_equal=Counter(a["new_threads_at_stop"].values()) ==
            Counter(b["new_threads_at_stop"].values()),
            work_delta={k: b["counters"][k]-a["counters"][k] for k in a["counters"]})
    result = dict(arms=arms, cross_arm= comparison, configuration_differences=differences(off, on),
        actual_launch_differences=differences(launches["off"], launches["on"]),
        source_manifest_entries=len(off["sources"]), source_manifests_equal=True,
        engine_head_and_diff_equal=True, contract_sources_still_match=source_receipts,
        input_sha_equal=off["input_sha256"] == on["input_sha256"], arrivals_equal=arrivals_equal,
        outputs_equal=True, ttft_change_pct=(arms["on"]["mean_ttft_ms"]/arms["off"]["mean_ttft_ms"]-1)*100,
        limits=["Boundary thread snapshots cannot identify thread purpose, CPU time, transient threads, or intermediate mask changes.",
                "A new rank-0 singleton-mask thread in each arm is consistent with inheritance, not proof of its creator or queue-feeder identity.",
                "Matched new-thread mask counts do not establish equal auxiliary execution demand.",
                "CPU-wide proc/stat includes other tasks; low sibling busy fractions do not imply exclusive core use.",
                "Frequency is an unweighted driver-reading distribution in the client send-to-last-first-token window.",
                "Fixed affinity does not control governor/frequency. Different work counters prevent causal cache-body or frequency attribution.",
                "One deployment pair, not a stable-frequency or reproducible-speedup claim."], evidence=EVIDENCE)
    output = PAIR / "review"
    output.mkdir(exist_ok=True)
    (output / "review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("arms", "evidence", "limits")}, indent=2))
    for mode, arm in arms.items():
        print(mode, "window_s", arm["business_duration_s"], "proc_coverage_s", arm["proc_interval_coverage_s"])
        for rank, row in arm["ranks"].items():
            print(mode, rank, json.dumps(row, sort_keys=True))
        for cpu, row in arm["frequency"].items():
            print(mode, cpu, json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
