"""Buffered host-clock events for a diagnostic run, with no torch imports."""

import atexit
import json
import os
from pathlib import Path
import time

ROWS = []


def emit(kind, **values):
    row = dict(kind=kind, time_ns=time.perf_counter_ns(), pid=os.getpid())
    row.update(values)
    ROWS.append(row)


def flush():
    if not ROWS:
        return
    path = Path(os.environ["LIFECYCLE_OUTPUT"]) / f"timeline_pid{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in ROWS)
    ROWS.clear()


atexit.register(flush)
