"""Bounded, single-process CPU observer; launch separately from the target.

Outputs metadata.json, buffered raw.jsonl, and summary.json. No threads, target
foreground reads, policy writes, MSR access, or perf counters are used.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import signal
import time


CPU_ROOT = Path("/sys/devices/system/cpu")
STAT_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq",
               "steal", "guest", "guest_nice")
MIN_INTERVAL = 0.05
MAX_DURATION = 3600.0
FLUSH_INTERVAL_NS = 1_000_000_000
FREQUENCY_NOTE = (
    "scaling_cur_freq is a driver-computed historical active frequency estimate "
    "in kHz, not sustained exact request frequency. Root-restricted MSR/perf "
    "counters are unavailable and are not used. Read windows are sequential, "
    "not simultaneous. This observer is not hardware independent or zero overhead."
)


def parse_cpu_list(text):
    cpus = set()
    for part in text.strip().split(","):
        bounds = part.split("-")
        if len(bounds) == 1:
            first = last = int(bounds[0])
        elif len(bounds) == 2:
            first, last = map(int, bounds)
        else:
            raise ValueError("invalid CPU list")
        if first < 0 or last < first:
            raise ValueError("invalid CPU range")
        cpus.update(range(first, last + 1))
    return sorted(cpus)


def parse_proc_stat(text):
    """Preserve raw jiffy counters; guest counters already occur in user/nice."""
    result = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or not parts[0].startswith("cpu"):
            continue
        label = parts[0][3:]
        if not label.isdigit():
            continue
        values = [int(value) for value in parts[1:]]
        if len(values) < 4 or any(value < 0 for value in values):
            raise ValueError(f"invalid counters for cpu{label}")
        cpu = int(label)
        if cpu in result:
            raise ValueError(f"duplicate cpu{label}")
        counters = dict(zip(STAT_FIELDS, values))
        if len(values) > len(STAT_FIELDS):
            counters["extra"] = values[len(STAT_FIELDS):]
        result[cpu] = counters
    if not result:
        raise ValueError("no per-CPU counters in /proc/stat")
    return result


def cpu_activity(current, previous):
    """Classify logical CPUs over the interval, never from cumulative totals."""
    activity = {}
    busy, idle, unknown = [], [], []
    for cpu, counters in current.items():
        before = previous.get(cpu) if previous is not None else None
        row = {"busy_ticks": None, "idle_ticks": None, "total_ticks": None,
               "busy_fraction": None, "error": None}
        if before is None:
            row["error"] = "no_previous_sample"
        elif any((field in counters) != (field in before)
                 for field in STAT_FIELDS[:8]):
            row["error"] = "counter_fields_changed"
        else:
            delta = {field: counters.get(field, 0) - before.get(field, 0)
                     for field in STAT_FIELDS[:8]}
            if any(value < 0 for value in delta.values()):
                row["error"] = "counter_regression"
            else:
                total = sum(delta.values())
                idle_ticks = delta["idle"] + delta["iowait"]
                busy_ticks = total - idle_ticks
                row.update(busy_ticks=busy_ticks, idle_ticks=idle_ticks,
                           total_ticks=total,
                           busy_fraction=busy_ticks / total if total else None)
                if total == 0:
                    row["error"] = "no_elapsed_ticks"
        if row["busy_fraction"] is None:
            unknown.append(cpu)
        elif row["busy_ticks"]:
            busy.append(cpu)
        else:
            idle.append(cpu)
        activity[cpu] = row
    return {"per_cpu": activity, "busy_logical_cpus": busy,
            "idle_logical_cpus": idle, "unclassified_logical_cpus": unknown}


def timed_read(path, clock=time.perf_counter_ns, parse=None):
    start = clock()
    raw, value, error = None, None, None
    try:
        raw = Path(path).read_text(encoding="ascii").strip()
        value = parse(raw) if parse is not None else raw
    except (OSError, UnicodeError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    end = clock()
    return {"path": str(path), "read_start_ns": start, "read_end_ns": end,
            "read_duration_ns": end - start, "raw": raw,
            "value": value, "error": error}


def positive_frequency(raw):
    value = int(raw)
    if value <= 0:
        raise ValueError("frequency must be positive kHz")
    return value


def next_deadline(scheduled_ns, now_ns, interval_ns):
    """Skip expired grid slots instead of performing catch-up reads."""
    candidate = scheduled_ns + interval_ns
    skipped = 0
    if candidate < now_ns:
        skipped = (now_ns - candidate) // interval_ns + 1
        candidate += skipped * interval_ns
    return candidate, skipped


class ObserverAffinity:
    """Only the calling observer's affinity may change."""

    def __init__(self, cpu):
        self.cpu = cpu
        self.original = None
        self.changed = False
        self.status = {"requested_cpu": cpu, "original": None, "effective": None,
                       "pinned": False, "error": None, "restore_error": None,
                       "restored": None}

    def __enter__(self):
        try:
            self.original = os.sched_getaffinity(0)
            self.status["original"] = sorted(self.original)
            self.status["effective"] = sorted(self.original)
            if self.cpu not in self.original:
                self.status["error"] = "observer_cpu_not_in_allowed_affinity"
                return self
            os.sched_setaffinity(0, {self.cpu})
            self.changed = True
            self.status["effective"] = sorted(os.sched_getaffinity(0))
            self.status["pinned"] = self.status["effective"] == [self.cpu]
        except (AttributeError, OSError) as exc:
            self.status["error"] = f"{type(exc).__name__}: {exc}"
        return self

    def __exit__(self, *exc):
        if self.changed:
            try:
                os.sched_setaffinity(0, self.original)
                self.status["restored"] = os.sched_getaffinity(0) == self.original
            except (AttributeError, OSError) as error:
                self.status["restored"] = False
                self.status["restore_error"] = f"{type(error).__name__}: {error}"


def snapshot(cpus, observer_cpu, sysfs_root, clock):
    topology = {}
    watched = set(cpus) | {observer_cpu}
    for cpu in sorted(watched):
        siblings = timed_read(sysfs_root / f"cpu{cpu}/topology/thread_siblings_list",
                              clock, parse_cpu_list)
        topology[cpu] = {"thread_siblings_list": siblings}
        watched.update(siblings["value"] or [])
    for cpu in sorted(watched):
        entry = topology.setdefault(cpu, {})
        base = sysfs_root / f"cpu{cpu}"
        for name in ("thread_siblings_list", "physical_package_id", "core_id"):
            if name not in entry:
                entry[name] = timed_read(base / "topology" / name, clock,
                                         parse_cpu_list if name.endswith("list") else int)
        entry["online"] = timed_read(base / "online", clock, int)
        entry["cpufreq"] = {
            name: timed_read(base / "cpufreq" / name, clock)
            for name in ("scaling_driver", "scaling_governor", "scaling_min_freq",
                         "scaling_max_freq", "cpuinfo_min_freq", "cpuinfo_max_freq",
                         "related_cpus", "affected_cpus")
        }
    return {"topology": topology, "proc_stat_cpus": "all visible logical CPUs",
            "selected_and_smt_cpus": sorted(watched),
            "intel_pstate": {name: timed_read(sysfs_root / "intel_pstate" / name, clock)
                             for name in ("status", "no_turbo")},
            "cpufreq_boost": timed_read(sysfs_root / "cpufreq/boost", clock)}


def write_json(path, value):
    with Path(path).open("x", encoding="ascii") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def validate_options(cpus, observer_cpu, interval, duration):
    if not cpus or any(cpu < 0 for cpu in cpus) or observer_cpu < 0:
        raise ValueError("CPU identifiers must be nonnegative; --cpus is required")
    if not math.isfinite(interval) or interval < MIN_INTERVAL:
        raise ValueError(f"interval must be finite and >= {MIN_INTERVAL} seconds")
    if not math.isfinite(duration) or not 0 < duration <= MAX_DURATION:
        raise ValueError("duration must be finite, positive, and <= 3600 seconds")


def run_observer(cpus, observer_cpu, interval, duration, output, stop_file=None,
                 ready_file=None, *, sysfs_root=CPU_ROOT,
                 proc_stat_path=Path("/proc/stat"), clock=time.perf_counter_ns,
                 sleep=time.sleep, stop_requested=lambda: False):
    """Run in a dedicated process. Injected sources/clocks permit synthetic tests.

    Duration limits new reads; a blocking kernel read cannot be preempted here
    and may finish after the deadline. Final flush/cleanup also occurs afterward.
    """
    validate_options(cpus, observer_cpu, interval, duration)
    cpus = sorted(set(cpus))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sysfs_root = Path(sysfs_root)
    stop_file = Path(stop_file) if stop_file is not None else None
    interval_ns = round(interval * 1_000_000_000)
    attempts, valid = Counter(), Counter()
    cycles = skipped = proc_attempts = proc_valid = 0
    start = deadline = None
    reason, run_error = "duration", None
    affinity = ObserverAffinity(observer_cpu)
    try:
        with affinity:
            metadata = snapshot(cpus, observer_cpu, sysfs_root, clock)
            start = clock()
            deadline = start + round(duration * 1_000_000_000)
            metadata.update(schema_version=1, pid=os.getpid(), cpus=cpus,
                            observer_affinity=dict(affinity.status),
                            interval_s=interval, duration_s=duration,
                            start_ns=start, deadline_ns=deadline,
                            clock="time.perf_counter_ns (monotonic)",
                            frequency_source="scaling_cur_freq", frequency_note=FREQUENCY_NOTE,
                            counter_units="/proc/stat USER_HZ ticks",
                            activity_definition="busy=first 8 counters minus idle+iowait; "
                            "guest/guest_nice are not added; busy means any busy ticks "
                            "over an interval, not simultaneous physical core activity",
                            buffer_bytes=65536, flush_interval_s=1.0,
                            cadence="expired deadlines skipped; no catch-up",
                            deadline_note="in-flight kernel reads and final cleanup may overrun",
                            stop_file=str(stop_file) if stop_file else None,
                            ready_file=str(ready_file) if ready_file else None)
            write_json(output / "metadata.json", metadata)
            with (output / "raw.jsonl").open("x", encoding="ascii", buffering=65536) as handle:
                if ready_file is not None:
                    write_json(ready_file, {"pid": os.getpid(), "ready_ns": clock(),
                                           "output": str(output.resolve())})
                scheduled, last_flush, previous = start, clock(), None

                def stopped():
                    if stop_requested():
                        return "signal"
                    if stop_file is not None and stop_file.exists():
                        return "stop_file"
                    if clock() >= deadline:
                        return "duration"
                    return None

                def record(row):
                    handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

                while True:
                    now = clock()
                    if now - last_flush >= FLUSH_INTERVAL_NS:
                        handle.flush()
                        last_flush = clock()
                    stop = stopped()
                    if stop:
                        reason = stop
                        break
                    now = clock()
                    if now >= deadline:
                        continue
                    if now < scheduled:
                        sleep(min((scheduled - now) / 1e9,
                                  (deadline - now) / 1e9, 0.2))
                        continue
                    for cpu in cpus:
                        if stopped():
                            break
                        row = timed_read(sysfs_root / f"cpu{cpu}/cpufreq/scaling_cur_freq",
                                         clock, positive_frequency)
                        row["frequency_khz"] = row.pop("value")
                        row.update(type="frequency", cpu=cpu, sample_index=cycles,
                                   scheduled_ns=scheduled)
                        attempts[cpu] += 1
                        valid[cpu] += row["frequency_khz"] is not None
                        record(row)
                    if not stopped():
                        row = timed_read(proc_stat_path, clock, parse_proc_stat)
                        counters = row.pop("value")
                        # Keep CPU counters, not the large irrelevant intr line.
                        row.pop("raw")
                        row.update(type="proc_stat", sample_index=cycles,
                                   scheduled_ns=scheduled, counters=counters,
                                   activity=cpu_activity(counters, previous)
                                   if counters is not None else None)
                        previous = counters
                        proc_attempts += 1
                        proc_valid += counters is not None
                        record(row)
                    cycles += 1
                    scheduled, missed = next_deadline(scheduled, clock(), interval_ns)
                    skipped += missed
    except BaseException as exc:
        reason = "error"
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        ended = clock()
        summary = {"schema_version": 1, "reason": reason, "error": run_error,
                   "start_ns": start, "end_ns": ended, "deadline_ns": deadline,
                   "elapsed_s": (ended - start) / 1e9 if start is not None else None,
                   "cycles": cycles, "skipped_cadence_slots": skipped,
                   "no_samples": not sum(attempts.values()),
                   "frequency": {cpu: {"attempts": attempts[cpu], "valid": valid[cpu],
                                       "no_samples": attempts[cpu] == 0,
                                       "valid_fraction": valid[cpu] / attempts[cpu]
                                       if attempts[cpu] else None} for cpu in cpus},
                   "proc_stat": {"attempts": proc_attempts, "valid": proc_valid,
                                 "no_samples": proc_attempts == 0,
                                 "valid_fraction": proc_valid / proc_attempts
                                 if proc_attempts else None},
                   "observer_affinity": affinity.status}
        write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--observer-cpu", type=int, required=True)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    try:
        validate_options(args.cpus, args.observer_cpu, args.interval, args.duration)
    except ValueError as exc:
        parser.error(str(exc))
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        summary = run_observer(**vars(args), stop_requested=lambda: stopped)
        print(json.dumps(summary, allow_nan=False))
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
