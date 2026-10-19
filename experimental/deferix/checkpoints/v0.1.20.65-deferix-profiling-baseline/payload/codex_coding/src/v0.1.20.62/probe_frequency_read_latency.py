"""Contrast stale and refreshed sysfs frequency reads outside inference."""

import argparse
import json
import os
from pathlib import Path
import statistics
import time


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    original = os.sched_getaffinity(0)
    assert args.observer_cpu in original and args.observer_cpu != args.target_cpu
    os.sched_setaffinity(0, {args.observer_cpu})
    path = Path(f"/sys/devices/system/cpu/cpu{args.target_cpu}/cpufreq/scaling_cur_freq")
    rows = []
    try:
        for repeat in range(3):
            for label, delay in (("after_1.2s", 1.2), ("after_0.05s", 0.05), ("immediate", 0)):
                if delay:
                    time.sleep(delay)
                start, cpu = time.perf_counter_ns(), time.thread_time_ns()
                value = path.read_text().strip()
                end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
                rows.append(dict(repeat=repeat, kind=label, requested_gap_s=delay,
                                 read_start_ns=start, read_end_ns=end,
                                 wall_ms=(end-start)/1e6, thread_cpu_ms=(cpu_end-cpu)/1e6,
                                 scaling_cur_freq_khz=int(value)))
        result = dict(target_cpu=args.target_cpu, observer_cpu=args.observer_cpu, rows=rows,
            medians={label: {key: statistics.median(r[key] for r in rows if r["kind"] == label)
                            for key in ("wall_ms", "thread_cpu_ms")}
                     for label in ("after_1.2s", "after_0.05s", "immediate")},
            interpretation="Read latency contrast, not effective workload frequency or TTFT.",
            limits=["Kernel branch not traced; external frequency readers can refresh shared samples.",
                    "Controlled caller gaps do not guarantee no other activity on the target CPU.",
                    "No frequency/governor changes; all reads run outside inference."])
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    finally:
        os.sched_setaffinity(0, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-cpu", type=int, default=40)
    parser.add_argument("--observer-cpu", type=int, default=0)
    main(parser.parse_args())
