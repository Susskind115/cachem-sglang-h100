"""Owned spawn-process lifecycle for asynchronous ReplaySSM MILP solves."""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from dataclasses import asdict, dataclass

from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMMILPPlanningResult,
    ReplaySSMMILPPlanningSnapshot,
    ReplaySSMMILPWorkerConfig,
)


@dataclass
class ReplaySSMMILPWorkerTelemetry:
    starts: int = 0
    ready_events: int = 0
    submitted: int = 0
    coalesced: int = 0
    completed: int = 0
    errors: int = 0
    unexpected_exits: int = 0
    restarts: int = 0
    shutdown_terminations: int = 0
    worker_pid: int | None = None
    ready: bool = False
    inflight: bool = False
    pending: bool = False
    last_snapshot_epoch: int = 0
    last_status: str = "none"
    last_solve_ms: float = 0.0
    last_roundtrip_ms: float = 0.0
    last_error: str = ""


class ReplaySSMMILPWorkerClient:
    """Keep one solve in flight and coalesce queued work to the latest snapshot."""

    def __init__(
        self, config: ReplaySSMMILPWorkerConfig | None = None
    ) -> None:
        self.config = ReplaySSMMILPWorkerConfig() if config is None else config
        self.telemetry = ReplaySSMMILPWorkerTelemetry()
        self._context = multiprocessing.get_context("spawn")
        self._connection = None
        self._process = None
        self._pending_snapshot: ReplaySSMMILPPlanningSnapshot | None = None
        self._restart_count = 0
        self._closed = False
        self._inflight_started: float | None = None

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("MILP worker client is closed")
        if self._process is not None and self._process.is_alive():
            return
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=_worker_main,
            args=(child, self.config.thread_count),
            name="replayssm-milp-worker",
            daemon=False,
        )
        process.start()
        child.close()
        self._connection = parent
        self._process = process
        self.telemetry.starts += 1
        self.telemetry.worker_pid = process.pid
        self.telemetry.ready = False
        self.telemetry.inflight = False

    def submit(self, snapshot: ReplaySSMMILPPlanningSnapshot) -> None:
        if self._closed:
            raise RuntimeError("MILP worker client is closed")
        if self._pending_snapshot is not None:
            self.telemetry.coalesced += 1
        self._pending_snapshot = snapshot
        self.telemetry.pending = True
        self._ensure_alive()
        self._dispatch_if_possible()

    def poll(self) -> tuple[ReplaySSMMILPPlanningResult, ...]:
        if self._closed:
            return ()
        self._ensure_alive()
        results = []
        connection = self._connection
        while connection is not None and connection.poll():
            kind, payload = connection.recv()
            if kind == "ready":
                self.telemetry.ready_events += 1
                self.telemetry.ready = True
                self.telemetry.worker_pid = int(payload)
            elif kind == "result":
                result = payload
                self.telemetry.completed += 1
                self.telemetry.inflight = False
                self.telemetry.last_snapshot_epoch = result.snapshot_epoch
                self.telemetry.last_status = result.status
                self.telemetry.last_solve_ms = result.solve_ms
                self.telemetry.last_roundtrip_ms = (
                    0.0
                    if self._inflight_started is None
                    else (time.monotonic() - self._inflight_started) * 1000
                )
                self._inflight_started = None
                results.append(result)
            elif kind == "error":
                epoch, message = payload
                self.telemetry.errors += 1
                self.telemetry.inflight = False
                self.telemetry.last_snapshot_epoch = int(epoch)
                self.telemetry.last_status = "error"
                self.telemetry.last_error = str(message)
                self._inflight_started = None
            else:
                raise RuntimeError(f"unknown MILP worker message: {kind}")
        self._dispatch_if_possible()
        return tuple(results)

    def invalidate_pending(self) -> None:
        self._pending_snapshot = None
        self.telemetry.pending = False

    def internal_state(self) -> dict:
        return asdict(self.telemetry)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pending_snapshot = None
        process = self._process
        connection = self._connection
        if process is not None and process.is_alive():
            try:
                if connection is not None:
                    connection.send(("stop", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            process.join(self.config.shutdown_timeout_seconds)
            if process.is_alive():
                process.terminate()
                process.join(self.config.shutdown_timeout_seconds)
                self.telemetry.shutdown_terminations += 1
        if connection is not None:
            connection.close()
        self._connection = None
        self._process = None
        self.telemetry.worker_pid = None
        self.telemetry.ready = False
        self.telemetry.inflight = False
        self.telemetry.pending = False
        self._inflight_started = None

    def _dispatch_if_possible(self) -> None:
        if (
            not self.telemetry.ready
            or self.telemetry.inflight
            or self._pending_snapshot is None
            or self._connection is None
        ):
            return
        snapshot = self._pending_snapshot
        self._pending_snapshot = None
        self.telemetry.pending = False
        self._connection.send(("solve", snapshot))
        self.telemetry.submitted += 1
        self.telemetry.inflight = True
        self._inflight_started = time.monotonic()

    def _ensure_alive(self) -> None:
        process = self._process
        if process is None:
            self.start()
            return
        if process.is_alive():
            return
        self.telemetry.unexpected_exits += 1
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._process = None
        self.telemetry.ready = False
        self.telemetry.inflight = False
        self._inflight_started = None
        if self._restart_count >= self.config.restart_limit:
            self.telemetry.last_status = "disabled"
            self.telemetry.last_error = "MILP worker restart limit exceeded"
            return
        self._restart_count += 1
        self.telemetry.restarts += 1
        self.start()


def _worker_main(connection, thread_count: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(thread_count)
    try:
        from sglang.srt.mem_cache.replayssm_prefix_milp_solver import (
            solve_snapshot,
        )

        connection.send(("ready", os.getpid()))
        while True:
            kind, payload = connection.recv()
            if kind == "stop":
                return
            if kind != "solve":
                raise RuntimeError(f"unknown MILP worker command: {kind}")
            snapshot = payload
            try:
                result = solve_snapshot(snapshot)
                connection.send(("result", result))
            except Exception as error:  # noqa: BLE001
                connection.send(
                    ("error", (snapshot.snapshot_epoch, repr(error)))
                )
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()
