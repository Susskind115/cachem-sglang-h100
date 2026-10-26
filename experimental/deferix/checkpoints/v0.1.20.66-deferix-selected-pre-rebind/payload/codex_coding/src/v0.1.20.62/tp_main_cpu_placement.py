"""Opt-in, single-interval placement of the lifecycle-calling TP thread.

Install after existing lifecycle wrappers. No affinity calls happen during
installation or ordinary requests. Existing auxiliary threads are not written;
future threads may inherit their creator's affinity, including the pinned mask.
"""

import atexit
import functools
import json
import os
from pathlib import Path
import sys
import threading
import time


_SYS_CPU = Path("/sys/devices/system/cpu")


def _parse_cpu_list(text):
    values = set()
    for item in text.strip().split(","):
        bounds = item.split("-")
        if len(bounds) > 2:
            raise ValueError("Invalid CPU list")
        first, last = int(bounds[0]), int(bounds[-1])
        if first < 0 or last < first:
            raise ValueError("Invalid CPU range")
        values.update(range(first, last + 1))
    return values


def _compact(cpus):
    ranges = []
    for cpu in sorted(cpus):
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1][1] = cpu
        else:
            ranges.append([cpu, cpu])
    return ",".join(str(first) if first == last else f"{first}-{last}"
                    for first, last in ranges)


def _topology(cpus):
    rows = []
    for cpu in cpus:
        root = _SYS_CPU / f"cpu{cpu}"
        nodes = list(root.glob("node[0-9]*"))
        if len(nodes) != 1:
            raise ValueError(f"CPU {cpu}: expected one NUMA node, got {len(nodes)}")
        topology = root / "topology"
        row = dict(cpu=cpu, numa_node=int(nodes[0].name[4:]),
                   socket=int((topology / "physical_package_id").read_text()),
                   core=int((topology / "core_id").read_text()),
                   thread_siblings=sorted(_parse_cpu_list(
                       (topology / "thread_siblings_list").read_text())))
        if row["socket"] < 0 or row["core"] < 0 or cpu not in row["thread_siblings"]:
            raise ValueError(f"CPU {cpu}: incomplete physical-core topology")
        rows.append(row)
    if len({row["numa_node"] for row in rows}) != 1:
        raise ValueError("TP CPUs must share the same NUMA node")
    if len({row["socket"] for row in rows}) != 1:
        raise ValueError("TP CPUs must share the same socket")
    if len({(row["socket"], row["core"]) for row in rows}) != 4:
        raise ValueError("TP CPUs must occupy four distinct physical cores")
    siblings = set()
    for row in rows:
        if siblings.intersection(row["thread_siblings"]):
            raise ValueError("TP CPUs must have no SMT sibling overlap")
        siblings.update(row["thread_siblings"])
    return rows


def _thread_affinities(pid):
    """Read only; compact cpulists keep large thread-count receipts small."""
    rows = {}
    for task in sorted(Path(f"/proc/{pid}/task").iterdir(), key=lambda p: int(p.name)):
        try:
            rows[task.name] = _compact(os.sched_getaffinity(int(task.name)))
        except ProcessLookupError:
            # Threads may exit between task enumeration and the affinity read.
            continue
    return rows


class _Placement:
    def __init__(self, hooks, cpus, output_dir):
        self.hooks = hooks
        self.cpus = cpus
        self.output_dir = output_dir
        self.pid = None
        self.native_tid = None
        self.rank = None
        self.original_affinity = None
        self.topology = None
        self.start_threads = {}
        self.pinned = False
        self.started = False

    def _receipt(self, command, before, after, reason, handler_exception=None):
        reference = self.start_threads if command == "stop" else before
        row = dict(command=command, reason=reason, rank=self.rank, pid=self.pid,
                   native_tid=self.native_tid, selected_cpu=self.cpus[self.rank],
                   original_affinity=sorted(self.original_affinity),
                   effective_affinity=sorted(os.sched_getaffinity(self.native_tid)),
                   topology=self.topology, perf_counter_ns=time.perf_counter_ns(),
                   all_thread_affinities_before=before, all_thread_affinities=after,
                   affinity_encoding="Linux cpulist",
                   new_thread_ids=sorted(map(int, after.keys() - reference.keys())),
                   exited_thread_ids=sorted(map(int, reference.keys() - after.keys())),
                   handler_exception=(type(handler_exception).__name__
                                      if handler_exception is not None else None),
                   future_thread_inheritance="New threads may inherit creator affinity")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"placement_rank{self.rank}_{command}.json"
        path.write_text(json.dumps(row, separators=(",", ":")) + "\n")

    def start(self):
        if self.started:
            raise RuntimeError("TP main CPU placement: duplicate lifecycle start")
        rank = self.hooks.rank()
        if type(rank) is not int or not 0 <= rank < 4:
            raise ValueError(f"TP main CPU placement requires initialized rank 0..3, got {rank!r}")
        original = set(os.sched_getaffinity(0))
        cpu = self.cpus[rank]
        if cpu not in original:
            raise ValueError(f"TP rank {rank}: CPU {cpu} is outside inherited affinity")
        topology = _topology(self.cpus)
        self.pid, self.native_tid = os.getpid(), threading.get_native_id()
        self.rank, self.original_affinity, self.topology = rank, original, topology
        before = _thread_affinities(self.pid)
        os.sched_setaffinity(0, {cpu})
        self.pinned = True
        try:
            if set(os.sched_getaffinity(0)) != {cpu}:
                raise RuntimeError("TP main CPU placement: effective affinity differs from requested CPU")
            after = _thread_affinities(self.pid)
            self._receipt("start", before, after, "lifecycle_start")
            self.start_threads = after
            self.started = True
        except BaseException as exc:
            # Receipt/verification failure must not leave an unreported pin.
            try:
                os.sched_setaffinity(0, original)
                self.pinned = False
            except BaseException as restore_error:
                self._report_error(restore_error, exc)
            raise

    @staticmethod
    def _report_error(error, original_exception=None):
        message = f"TP main CPU placement cleanup failed: {type(error).__name__}: {error}"
        if original_exception is not None and hasattr(original_exception, "add_note"):
            original_exception.add_note(message)
        print(message, file=sys.stderr)

    def stop(self, reason="lifecycle_stop", handler_exception=None):
        if not self.pinned or os.getpid() != self.pid:
            return
        current = threading.get_native_id()
        if reason == "lifecycle_stop" and current != self.native_tid:
            raise RuntimeError("TP main CPU placement: stop must run on the start thread")
        # Cleanup at exit may run on a different thread: target only our owner.
        target = 0 if current == self.native_tid else self.native_tid
        observation_error = None
        try:
            before = _thread_affinities(self.pid)
        except Exception as exc:
            before, observation_error = {}, exc
        os.sched_setaffinity(target, self.original_affinity)
        self.pinned = False
        if set(os.sched_getaffinity(self.native_tid)) != self.original_affinity:
            self.pinned = True
            raise RuntimeError("TP main CPU placement: original affinity was not restored")
        after = _thread_affinities(self.pid)
        self._receipt("stop", before, after, reason, handler_exception)
        if observation_error is not None:
            raise observation_error

    def cleanup(self):
        try:
            self.stop(reason="atexit")
        except ProcessLookupError:
            self.pinned = False
        except Exception as exc:
            self._report_error(exc)


def install(hooks, cpus, output_dir):
    """Return the installed placement, or None for cpus=None (OFF).

    cpus is an ordered sequence of four CPU integers, indexed by TP rank.
    Validation requiring rank/affinity/topology is deferred until lifecycle start.
    One start/stop interval is allowed, protecting the two receipt files.
    """
    if cpus is None:
        return None
    cpus = tuple(cpus)
    if len(cpus) != 4 or any(type(cpu) is not int or cpu < 0 for cpu in cpus):
        raise ValueError("TP placement requires exactly four nonnegative CPU integers")
    if len(set(cpus)) != 4:
        raise ValueError("TP placement requires four distinct CPUs")
    output_dir = Path(output_dir)
    existing = hooks.Req.__dict__.get("_tp_main_cpu_placement")
    if existing is not None:
        if existing.cpus != cpus or existing.output_dir != output_dir:
            raise ValueError("Cannot change an installed TP main CPU placement")
        return existing
    placement = _Placement(hooks, cpus, output_dir)
    original = hooks.Req.init_next_round_input

    @functools.wraps(original)
    def prepare(req, *args, **kwargs):
        command = (getattr(req.sampling_params, "custom_params", None) or {}).get("lifecycle_control")
        if command == "stop":
            error = None
            try:
                return original(req, *args, **kwargs)
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    placement.stop(handler_exception=error)
                except BaseException as cleanup_error:
                    if error is None:
                        raise
                    placement._report_error(cleanup_error, error)
        result = original(req, *args, **kwargs)
        if command == "start":
            placement.start()
        return result

    hooks.Req.init_next_round_input = prepare
    hooks.Req._tp_main_cpu_placement = placement
    atexit.register(placement.cleanup)
    return placement
