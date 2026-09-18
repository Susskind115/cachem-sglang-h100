"""Standalone ReplaySSM MILP worker that avoids importing the SGLang package."""

from __future__ import annotations

import importlib.util
import os
import signal
import sys
import types
from multiprocessing.connection import Connection
from pathlib import Path


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load MILP worker module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_solver():
    python_root = Path(__file__).resolve().parent
    mem_cache = python_root / "sglang" / "srt" / "mem_cache"
    package_paths = {
        "sglang": python_root / "sglang",
        "sglang.srt": python_root / "sglang" / "srt",
        "sglang.srt.mem_cache": mem_cache,
    }
    for name, path in package_paths.items():
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    _load_module(
        "sglang.srt.mem_cache.replayssm_prefix_cluster_planner",
        mem_cache / "replayssm_prefix_cluster_planner.py",
    )
    _load_module(
        "sglang.srt.mem_cache.replayssm_prefix_milp_protocol",
        mem_cache / "replayssm_prefix_milp_protocol.py",
    )
    solver = _load_module(
        "sglang.srt.mem_cache.replayssm_prefix_milp_solver",
        mem_cache / "replayssm_prefix_milp_solver.py",
    )
    protocol = sys.modules["sglang.srt.mem_cache.replayssm_prefix_milp_protocol"]
    return solver.solve_snapshot, protocol.prepare_milp_candidate, protocol.pack_prepared_result


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: replayssm_milp_worker_entry.py FD THREADS")
    file_descriptor = int(sys.argv[1])
    thread_count = int(sys.argv[2])
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(thread_count)
    connection = Connection(file_descriptor)
    try:
        solve_snapshot, prepare_candidate, pack_prepared = _load_solver()
        connection.send(("ready", os.getpid()))
        while True:
            kind, payload = connection.recv()
            if kind == "stop":
                return
            if kind not in ("solve", "prepare"):
                raise RuntimeError(f"unknown MILP worker command: {kind}")
            try:
                if kind == "solve":
                    connection.send(("result", solve_snapshot(payload)))
                else:
                    connection.send(("prepared", pack_prepared(prepare_candidate(payload))))
            except Exception as error:  # noqa: BLE001
                connection.send(
                    ("error", (payload.snapshot_epoch, repr(error)))
                )
    except (EOFError, BrokenPipeError):
        return
    finally:
        connection.close()


if __name__ == "__main__":
    main()
