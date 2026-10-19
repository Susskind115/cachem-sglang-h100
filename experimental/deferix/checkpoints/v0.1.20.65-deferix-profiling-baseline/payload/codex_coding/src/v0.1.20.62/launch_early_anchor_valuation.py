"""Capture actual dispatched CPU solver snapshots without changing its choices."""

import functools
import os
from pathlib import Path
import pickle
import sys
import time

import launch_anchor_handoff as base
from sglang.srt.mem_cache.convreplay_async_planner import AsyncABWorker
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner

TARGET = "online-73538ac92c77cf58"
MAX_OBSERVED = 320
RECORDS = []
REVISIONS = set()
SETUP = {}


def save():
    if base.hooks.rank() == 0 and SETUP:
        path = Path(os.environ["LIFECYCLE_OUTPUT"]).parent / "solver_snapshots.pkl"
        payload = dict(**SETUP, target=TARGET, records=[pickle.loads(row) for row in RECORDS])
        path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


original_init = AsyncABWorker.__init__


@functools.wraps(original_init)
def initialize(worker, config, cost_path):
    result = original_init(worker, config, cost_path)
    SETUP.update(config=config, cost_path=cost_path)
    return result


AsyncABWorker.__init__ = initialize
original_dispatch = AsyncABWorker._dispatch


@functools.wraps(original_dispatch)
def dispatch(worker):
    job = worker.pending if not worker.busy else None
    result = original_dispatch(worker)
    if job is not None and job["observed"] <= MAX_OBSERVED and TARGET in job["inputs"]:
        REVISIONS.add(job["revision"])
        RECORDS.append(pickle.dumps(dict(kind="dispatch", time_ns=time.perf_counter_ns(), job=job),
                                    protocol=pickle.HIGHEST_PROTOCOL))
    return result


AsyncABWorker._dispatch = dispatch
original_advance = AsyncABWorker.advance


@functools.wraps(original_advance)
def advance(worker):
    result = original_advance(worker)
    if result is not None and result.get("revision") in REVISIONS:
        RECORDS.append(pickle.dumps(dict(kind="result", time_ns=time.perf_counter_ns(), result=result),
                                    protocol=pickle.HIGHEST_PROTOCOL))
    return result


AsyncABWorker.advance = advance
original_accept = ConvReplayOnlinePlanner.accept_async


@functools.wraps(original_accept)
def accept(planner, result):
    envelope = original_accept(planner, result)
    if result.get("revision") in REVISIONS:
        RECORDS.append(pickle.dumps(dict(kind="accepted", time_ns=time.perf_counter_ns(),
            revision=result["revision"], generation=planner.generation, observed=planner._async_observed,
            accepted=envelope is not None, layouts=dict(planner._global_layouts)),protocol=pickle.HIGHEST_PROTOCOL))
    return envelope


ConvReplayOnlinePlanner.accept_async = accept
original_request = base.hooks.Req.init_next_round_input


@functools.wraps(original_request)
def request(req, *args, **kwargs):
    result = original_request(req,*args,**kwargs)
    if (req.sampling_params.custom_params or {}).get("lifecycle_control") == "stop":
        save()
    return result


base.hooks.Req.init_next_round_input = request


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        save()
        base.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
