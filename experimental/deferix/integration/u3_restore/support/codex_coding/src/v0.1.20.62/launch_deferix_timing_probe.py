"""Bounded business-interval timing on the current lazy shared272 launcher.

Keep the baseline CLI/environment, replacing only the launcher filename. Set
LIFECYCLE_OUTPUT to an existing output directory and DEFERIX_TIMING_NSYS=0
for host spans, or =1 under nsys --capture-range=cudaProfilerApi
--capture-range-end=stop --trace=cuda,nvtx. Write the nsys output to a dedicated
/dev/shm directory and inspect its size before copying it to persistent disk.
The unchanged lifecycle start/stop control requests delimit all 132 business
requests. Do not omit the stop request or send it before requests have drained.

events_rank*.jsonl retain LIFE/{name}/{id} joins and timing_process PID/rank
receipts. Times use the host perf_counter clock; host spans are submission and
processing intervals, not GPU kernel durations. No CUDA events are added.
linear_worker_timing_probe.install(entry) receives the baseline launcher module.
"""

import argparse
from contextvars import ContextVar
import functools
import os
import sys
import time


def configure():
    nsys = os.environ.get("DEFERIX_TIMING_NSYS", "0")
    if nsys not in ("0", "1"):
        raise ValueError("DEFERIX_TIMING_NSYS must be 0 or 1")
    os.environ.update(LIFECYCLE_INSTRUMENT="1", LIFECYCLE_NSYS=nsys,
                      LIFECYCLE_TRACE_CONTINUOUS="1", LIFECYCLE_REQUESTS="132")
    # Validate, rather than silently replacing, the baseline's policy inputs.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--convreplay-full-factor-shared-budget", type=int)
    parser.add_argument("--convreplay-state-capture")
    args, _ = parser.parse_known_args(sys.argv[1:])
    if (args.convreplay_full_factor_shared_budget != 272
            or args.convreplay_state_capture != "leftsnap"):
        parser.error("timing probe requires the shared272 leftsnap baseline CLI")
    for key, value in (("FACTOR_MEMORY_METHOD", "full_factor"),
                       ("FULL_FACTOR_STATE_PLANNER", "linear_hull"),
                       ("FULL_FACTOR_RECLAIM_MODE", "tree")):
        if os.environ.get(key) != value:
            raise ValueError(f"timing probe requires {key}={value}")


def _arg(args, kwargs, index, name):
    return args[index] if len(args) > index else kwargs.get(name)


def _batch_metadata(batch):
    ids = getattr(batch, "input_ids", None)
    return dict(batch_id=None if batch is None else id(batch),
                raw_tokens=None if ids is None else int(ids.numel()))


def install(base):
    hooks = base.budget.hooks
    if getattr(hooks, "_deferix_timing_installed", False):
        return
    hooks._deferix_timing_installed = True
    context = ContextVar("deferix_timing_batch", default=None)
    original_emit = hooks.emit

    def emit(row):
        row = dict(row)
        row.update(pid=os.getpid(), rank=hooks.rank())
        batch = context.get()
        if row.get("kind") == "span" and batch is not None:
            # Capture metadata before restore clears the batch's routing fields.
            row.update(batch)
        if row.get("name") == "forward" and "detail" in row:
            row["detail"] = dict(row["detail"])
            if not row["detail"].get("graph"):
                row["detail"]["bucket"] = None
        return original_emit(row)

    hooks.emit = emit
    original_snapshot = hooks.snapshot

    @functools.wraps(original_snapshot)
    def snapshot(runtime):
        row = dict(original_snapshot(runtime))
        for name in ("state_lifecycle", "factor_lifecycle"):
            if name in row:
                row[name] = dict(row[name])
        return row

    hooks.snapshot = snapshot

    def finish(req):
        if not hooks.ENABLED or getattr(req, "_deferix_timing_finished", False):
            return
        stats = getattr(req, "time_stats", None)
        if stats is None or getattr(stats, "completion_time", 0) <= 0:
            return
        req._deferix_timing_finished = True
        fields = {name: float(getattr(stats, name, 0)) for name in
                  ("wait_queue_entry_time", "forward_entry_time", "completion_time")}
        hooks.emit(dict(kind="timing_request", phase="finish", rid=str(req.rid),
                        time_ns=time.perf_counter_ns(), clock="time.perf_counter",
                        **fields, **{name + "_ns": round(value * 1e9)
                                     for name, value in fields.items()}))

    def with_batch(owner, method, argument="batch", result_requests=False):
        original = getattr(owner, method)

        @functools.wraps(original)
        def call(*args, **kwargs):
            if not hooks.ENABLED:
                return original(*args, **kwargs)
            batch = _arg(args, kwargs, 1, argument)
            metadata = _batch_metadata(batch)
            metadata["batch_object_id"] = metadata["batch_id"]
            parent = context.get()
            if parent is not None:
                # ScheduleBatch and ForwardBatch are distinct Python objects.
                metadata["batch_id"] = parent["batch_id"]
            token = context.set(metadata)
            try:
                result = original(*args, **kwargs)
                if result_requests:
                    for req in getattr(batch, "reqs", ()):
                        finish(req)
                return result
            finally:
                context.reset(token)

        setattr(owner, method, call)

    # State preparation has an explicit core boundary after U1 integration.
    # Frozen launchers keep the saved callables; integrated Runtime owns helpers.
    full = base.full
    state_owner, state_method = (
        (hooks.Runtime, "_prepare_state_capture_batch")
        if hasattr(hooks.Runtime, "_prepare_state_capture_batch")
        else (full, "prepare_original")
    )
    hooks.annotate(state_owner, state_method, "state_prepare",
                   lambda a, k: [str(req.rid) for req in
                                 _arg(a, k, 1, "requests")])
    restore_owner, restore_method = (
        (hooks.Runtime, "_restore_runtime_batch")
        if hasattr(hooks.Runtime, "_restore_runtime_batch")
        else (full, "restore_original")
    )
    hooks.annotate(restore_owner, restore_method, "state_restore",
                   lambda a, k: hooks.rids_of(_arg(a, k, 1, "forward_batch")))
    hooks.annotate(full.FullFactorCache, "prepare", "factor_capture_prepare",
                   lambda a, k: [str(req.rid) for req in
                                 _arg(a, k, 1, "requests")])
    hooks.annotate(full.FullFactorCache, "restore", "factor_restore",
                   lambda a, k: hooks.rids_of(_arg(a, k, 1, "batch")))
    with_batch(hooks.Scheduler, "run_batch")
    with_batch(hooks.Scheduler, "process_batch_result", result_requests=True)
    with_batch(hooks.ModelRunner, "forward", "forward_batch")
    with_batch(hooks.Runtime, "restore", "forward_batch")

    original_admit = hooks.Scheduler.get_next_batch_to_run

    @functools.wraps(original_admit)
    def admit(*args, **kwargs):
        result = original_admit(*args, **kwargs)
        if hooks.ENABLED:
            batch = getattr(result, "batch_to_run", result)
            if batch is not None:
                hooks.emit(dict(kind="timing_batch_selected", time_ns=time.perf_counter_ns(),
                                rids=hooks.rids_of(batch), **_batch_metadata(batch)))
        return result

    hooks.Scheduler.get_next_batch_to_run = admit
    original_log = hooks.Req.log_time_stats

    @functools.wraps(original_log)
    def log(req, *args, **kwargs):
        result = original_log(req, *args, **kwargs)
        finish(req)
        return result

    hooks.Req.log_time_stats = log
    original_prepare = hooks.Req.init_next_round_input

    @functools.wraps(original_prepare)
    def prepare(req, *args, **kwargs):
        command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
        if command == "start":
            hooks.emit(dict(kind="timing_process", time_ns=time.perf_counter_ns(),
                            requests=132, nsys=hooks.NSYS, continuous=hooks.CONTINUOUS))
        return original_prepare(req, *args, **kwargs)

    hooks.Req.init_next_round_input = prepare


configure()
# Bootstrap first: it installs the tree storage and shared arena, then replaces
# the generic worker with partial(chunk_prefill_planner.worker, prior=tail2).
import launch_lazy_candidate_pressure as entry

if not (entry.full and entry.linear and entry.options.candidate_maintenance == "lazy"
        and entry.options.planner_execution == "async"
        and entry.options.linear_state_prior == "tail"
        and entry.options.linear_state_prior_strength == 2.0):
    raise ValueError("timing probe requires lazy linear_hull async tail-prior2")
base = entry.base
serving_argv = entry.serving_argv
install(base)
# Install after the baseline worker replacement; never edit the planner probe.
import linear_worker_timing_probe

linear_worker_timing_probe.install(entry)


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(serving_argv))
    finally:
        base.configured.reuse.save()
        base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
