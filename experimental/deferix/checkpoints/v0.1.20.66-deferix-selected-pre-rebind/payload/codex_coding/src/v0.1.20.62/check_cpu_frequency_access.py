"""Read-only access checks for CPU frequency evidence; no policy changes."""

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import shutil


def text_file(path):
    try:
        return dict(value=Path(path).read_text().strip(), error=None)
    except OSError as exc:
        return dict(value=None, error=str(exc), errno=exc.errno)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(kernel=platform.release(), machine=platform.machine(), uid=os.getuid(),
                  tools={name: shutil.which(name) for name in
                         ("perf", "turbostat", "cpupower", "trace-cmd", "bpftrace")},
                  files={path: text_file(path) for path in (
                      "/proc/sys/kernel/perf_event_paranoid",
                      "/sys/devices/system/cpu/intel_pstate/status",
                      "/sys/devices/system/cpu/intel_pstate/no_turbo",
                      "/sys/devices/system/cpu/cpu40/cpufreq/scaling_driver",
                      "/sys/devices/system/cpu/cpu40/cpufreq/scaling_governor",
                      "/sys/devices/system/cpu/cpu40/cpufreq/scaling_min_freq",
                      "/sys/devices/system/cpu/cpu40/cpufreq/scaling_max_freq")})
    try:
        fd = os.open("/dev/cpu/40/msr", os.O_RDONLY)
        os.close(fd)
        result["msr_open"] = dict(available=True)
    except OSError as exc:
        result["msr_open"] = dict(available=False, errno=exc.errno, error=str(exc))
    # x86_64 perf_event_attr v0; count only the calling process's userspace cycles.
    if platform.machine() != "x86_64":
        raise RuntimeError("perf_event_open syscall number requires x86_64")
    attr = ctypes.create_string_buffer(64)
    import struct
    struct.pack_into("IIQ", attr, 0, 0, 64, 0)
    struct.pack_into("Q", attr, 40, 1 | (1 << 5) | (1 << 6))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    fd = libc.syscall(ctypes.c_long(298), ctypes.byref(attr), ctypes.c_int(0),
                      ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_ulong(0))
    if fd < 0:
        error = ctypes.get_errno()
        result["perf_event_open"] = dict(available=False, errno=error,
                                          error=errno.errorcode.get(error))
    else:
        os.close(fd)
        result["perf_event_open"] = dict(available=True)
    (args.output / "access.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
