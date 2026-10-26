"""CPU-only TP diagnostics, sampled explicitly at coarse phase boundaries.

Use sample() at roughly 500 boundaries per run, never in inner/kernel calls.
Counters are cumulative for the calling native thread; unavailable values are
None. No background sampling, affinity changes, or GC policy changes occur.
install_gc(emit, context_getter) optionally records collections; the getter
returns observer frames (dicts with id/rids), string rids, or a mapping with
a 'rids' sequence. Only string rids are retained and copied. close()
unregisters only this probe's callback. Wall clocks use perf_counter_ns.
HostProbe(frequency=True) adds current-CPU sysfs endpoint estimates, not
sustained frequency measurements. A reading is trustworthy only when
frequency_trustworthy is True; even equal CPU endpoints cannot detect a
migration away and back. The default performs no frequency IO or timing.
"""

import ctypes
import gc
import os
import threading
import time

try:
    import resource
except ImportError:
    resource = None


def _load_sched_getcpu():
    try:
        function = ctypes.CDLL(None).sched_getcpu
        function.argtypes = []
        function.restype = ctypes.c_int
        return function
    except (AttributeError, OSError):
        return None


def _run_delay_ns(native_tid):
    try:
        with open(f"/proc/self/task/{native_tid}/schedstat", encoding="ascii") as stream:
            fields = stream.read(256).split()
        if len(fields) != 3:
            return None
        value = int(fields[1])
        return value if value >= 0 else None
    except (OSError, ValueError, UnicodeError):
        return None


def _schedstats_enabled():
    try:
        with open("/proc/sys/kernel/sched_schedstats", encoding="ascii") as stream:
            value = stream.read(16).strip()
        return value == "1" if value in ("0", "1") else None
    except (OSError, UnicodeError):
        return None


def _scaling_cur_freq_khz(cpu):
    if cpu is None:
        return None
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq",
                  encoding="ascii") as stream:
            value = int(stream.read(128).strip())
        return value if value > 0 else None
    except (OSError, ValueError, UnicodeError):
        return None


class HostProbe:
    def __init__(self, frequency=False):
        self._frequency = bool(frequency)
        self._sched_getcpu = _load_sched_getcpu()
        self._schedstats_enabled = _schedstats_enabled()
        self._emit = None
        self._context_getter = None
        self._gc_start = None
        self._callback = self._gc_callback

    def metadata(self):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            affinity = None
        return dict(affinity=affinity, pid=os.getpid(),
                    native_thread_id=threading.get_native_id(),
                    schedstats_enabled=self._schedstats_enabled,
                    gc_threshold=list(gc.get_threshold()),
                    frequency_enabled=self._frequency,
                    frequency_source="/sys/devices/system/cpu/cpu{cpu_before}/cpufreq/scaling_cur_freq",
                    frequency_note=(
                        "Opt-in boundary endpoint estimate in kHz, not sustained frequency. "
                        "The raw reading belongs to frequency_cpu_before; use it only when "
                        "frequency_trustworthy is true. Equal CPU endpoints cannot rule out "
                        "migration away and back. Availability and meaning depend on the driver. "
                        "frequency_sample_start_ns/end_ns bracket CPU-before, sysfs read and "
                        "CPU-after. sample_start_ns/end_ns bracket all host sampling and record "
                        "assembly; sample_overhead_ns excludes final timing-field bookkeeping. "
                        "All timestamps use perf_counter_ns."))

    def _current_cpu(self):
        if self._sched_getcpu is not None:
            try:
                value = self._sched_getcpu()
                return value if value >= 0 else None
            except (OSError, ValueError, TypeError):
                pass
        return None

    def sample(self):
        sample_start = time.perf_counter_ns() if self._frequency else None
        native_tid = threading.get_native_id()
        frequency_start = time.perf_counter_ns() if self._frequency else None
        cpu = self._current_cpu()
        if self._frequency:
            frequency = _scaling_cur_freq_khz(cpu)
            cpu_after = self._current_cpu()
            frequency_end = time.perf_counter_ns()
            stable = cpu == cpu_after if cpu is not None and cpu_after is not None else None
            frequency_fields = dict(
                frequency_sample_start_ns=frequency_start,
                frequency_sample_end_ns=frequency_end,
                frequency_sample_overhead_ns=frequency_end - frequency_start,
                frequency_cpu_before=cpu, frequency_cpu_after=cpu_after,
                scaling_cur_freq_khz=frequency, frequency_cpu_stable=stable,
                frequency_trustworthy=stable is True and frequency is not None,
            )
        usage = None
        if resource is not None and hasattr(resource, "RUSAGE_THREAD"):
            try:
                usage = resource.getrusage(resource.RUSAGE_THREAD)
            except (OSError, ValueError):
                pass
        sample = dict(
            native_thread_id=native_tid, cpu=cpu,
            thread_user_s=usage.ru_utime if usage is not None else None,
            thread_system_s=usage.ru_stime if usage is not None else None,
            voluntary_context_switches=usage.ru_nvcsw if usage is not None else None,
            involuntary_context_switches=usage.ru_nivcsw if usage is not None else None,
            run_delay_ns=_run_delay_ns(native_tid) if self._schedstats_enabled is True else None,
        )
        if self._frequency:
            sample.update(frequency_fields)
            sample_end = time.perf_counter_ns()
            sample.update(sample_start_ns=sample_start, sample_end_ns=sample_end,
                          sample_overhead_ns=sample_end - sample_start)
        return sample

    def install_gc(self, emit, context_getter):
        """emit(kind, **fields); getter must be cheap and use only host data.

        Reinstalling replaces this probe's registration. Callback failures are
        contained so diagnostic sinks cannot change collection behavior.
        """
        self.close()
        self._emit = emit
        self._context_getter = context_getter
        gc.callbacks.append(self._callback)

    def _rids(self):
        try:
            value = self._context_getter()
            if isinstance(value, dict):
                value = value.get("rids")
            if isinstance(value, str):
                return [value]
            if isinstance(value, (list, tuple)):
                rids = []
                for entry in value:
                    if isinstance(entry, str):
                        rids.append(entry)
                    elif isinstance(entry, dict):
                        frame_rids = entry.get("rids")
                        if isinstance(frame_rids, str):
                            rids.append(frame_rids)
                        elif isinstance(frame_rids, (list, tuple)):
                            rids.extend(rid for rid in frame_rids if isinstance(rid, str))
                return list(dict.fromkeys(rids))
        except Exception:
            pass
        return None

    def _gc_callback(self, phase, info):
        if self._emit is None:
            return
        try:
            wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
            native_tid = threading.get_native_id()
            generation = info["generation"]
            if phase == "start":
                self._gc_start = (wall, cpu, native_tid, generation, self._rids())
            elif phase == "stop":
                start, self._gc_start = self._gc_start, None
                if start is None or start[3] != generation:
                    return
                self._emit(
                    "gc_collection", generation=generation,
                    start_ns=start[0], end_ns=wall, wall_ns=wall - start[0],
                    thread_cpu_ns=cpu - start[1] if native_tid == start[2] else None,
                    native_thread_id=start[2],
                    rids_before=start[4], rids_after=self._rids(),
                    collected=info.get("collected"),
                    uncollectable=info.get("uncollectable"),
                )
        except Exception:
            if phase == "stop":
                self._gc_start = None

    def close(self):
        if self._callback in gc.callbacks:
            gc.callbacks.remove(self._callback)
        self._emit = None
        self._context_getter = None
        self._gc_start = None
