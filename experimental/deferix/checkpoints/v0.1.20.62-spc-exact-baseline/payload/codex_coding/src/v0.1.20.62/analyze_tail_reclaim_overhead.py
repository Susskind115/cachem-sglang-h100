"""Read-only measurements and coarse timing attribution from the frozen pair.

Derived outputs are separate from raw lanes. Server forward duration includes
host work and waits; it is not GPU kernel time. Nested host timers are not summed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "codex_coding/results/v0.1.20.62/tail_reclaim_r1"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(base, arm):
    lane = base / "rate8" / f"full_factor_{arm}_r1/state_plain"
    paths = [lane / "requests.json", lane / "server/server.log"]
    requests = read(paths[0])
    times = {}
    for rid, queue, forward in re.findall(
        r"TP0\] ReqTimeStats\(rid=(life_[^,]+),.*?queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms",
        paths[1].read_text()):
        assert rid not in times, rid
        times[rid] = float(queue), float(forward)
    assert len(times) == len(requests) == 132
    rows = [dict(rid=r["rid"], ttft_ms=r["ttft_ms"], queue_ms=times[r["rid"]][0],
                 forward_ms=times[r["rid"]][1],
                 residual_ms=r["ttft_ms"] - sum(times[r["rid"]]),
                 active_tokens=r["prompt_tokens"] - r["cached_tokens"])
            for r in requests]
    ranks = {}
    fields = {
        "reclaim_ms": ("reclaim_ms",), "prepare_ms": ("prepare_ms",),
        "publish_ms": ("publish_ms",), "reclaim_calls": ("reclaim_calls",),
        "candidate_maintenance_ms": ("tree_intervals", "candidate_maintenance_ms"),
        "candidate_updates": ("tree_intervals", "candidate_updates"),
        "split_intervals": ("tree_intervals", "split_intervals"),
        "refresh_checks": ("reclaim_value", "refresh_checks"),
        "snapshot_captures": ("reclaim_value", "snapshot_captures"),
        "demand_captures": ("reclaim_value", "demand_captures"),
        "lcp_computations": ("reclaim_value", "lcp_computations"),
        "loss_calls": ("reclaim_value", "loss_calls"),
        "refresh_ms": ("reclaim_value", "refresh_ms"),
        "snapshot_ms": ("reclaim_value", "snapshot_ms"),
        "cold_prepare_ms": ("cold_tail_values", "stats", "prepare_ms"),
        "cold_loss_ms": ("cold_tail_values", "stats", "loss_ms"),
    }

    def get(value, keys, allow_missing=False):
        for index, key in enumerate(keys):
            # These producer Counter entries are absent before their first use.
            if allow_missing and index == len(keys) - 1 and key not in value:
                return 0
            value = value[key]
        return value

    for rank in range(4):
        pair = [lane / f"memory_rank{rank}_{edge}.json" for edge in ("start", "stop")]
        paths += pair
        before, after = [read(p)["full_factor"] for p in pair]
        sparse_counters = {"lcp_computations", "loss_calls", "cold_prepare_ms", "cold_loss_ms"}
        delta = {name: get(after, keys) - get(before, keys, name in sparse_counters)
                 for name, keys in fields.items()}
        assert all(v >= 0 for v in delta.values()), delta
        delta["refresh_minus_snapshot_ms"] = delta["refresh_ms"] - delta["snapshot_ms"]
        delta["mean_snapshot_ms"] = delta["snapshot_ms"] / delta["snapshot_captures"]
        delta["loss_calls_minus_candidate_updates"] = delta["loss_calls"] - delta["candidate_updates"]
        ranks[str(rank)] = delta
    return dict(mean_request={key: statistics.mean(r[key] for r in rows)
                              for key in ("ttft_ms", "queue_ms", "forward_ms", "residual_ms", "active_tokens")},
                per_rank_delta=ranks, requests=rows, inputs={str(p): sha(p) for p in paths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.base / "analysis/overhead_r1"
    if output.exists():
        raise FileExistsError(output)
    runs = {arm: measure(args.base, arm) for arm in ("whole", "tail")}
    delta = {key: runs["tail"]["mean_request"][key] - runs["whole"]["mean_request"][key]
             for key in runs["whole"]["mean_request"]}
    result = dict(runs=runs, mean_request_delta=delta,
                  limitations=["No per-cut, split-kernel or exclusive CPU profiling was collected.",
                               "Server forward is an end-to-end server stage, not GPU-only time.",
                               "Raw cumulative timers are differenced at lifecycle start/stop; nested timers must not be added.",
                               "This analyzes the frozen measured pair, not a new experiment or current-source performance."],
                  script_sha256=sha(Path(__file__)))
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    compact = dict(mean_request_delta=delta,
                   runs={arm: dict(mean_request=run["mean_request"], rank0=run["per_rank_delta"]["0"])
                         for arm, run in runs.items()}, output=str(output))
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
