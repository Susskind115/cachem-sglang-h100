"""Opt-in observer for an already bootstrapped diagnostic launcher.

Call install(base) in every launcher process, including __mp_main__, after
bootstrap. DEFERIX_FOCUSED_TAIL_DIR enables recording; unset means no imports
or patches. flush() writes focused_tail_pid<PID>_rank<RANK>.jsonl. stop settles
optional CUDA events once; flush itself never synchronizes. Client timestamps
must use perf_counter_ns on the same host to join this clock.

Ingress event semantics are inherited from factor_timeline_ingress. Host spans
measure Python wall/thread CPU time. GPU spans measure current-stream elapsed
time including submission gaps, not kernel-only time or remote completion.
DEFERIX_FOCUSED_TAIL_CUDA=1 enables events for batches containing life_state_
0..10 or 118..124, including predecessor batches. No tensor values are copied.
"""

import atexit
from contextvars import ContextVar
import functools
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

_observer = None
_FOCUS = frozenset(f"life_state_{i}" for i in (4, 8, 9, 122))
_GPU_RIDS = frozenset(f"life_state_{i}" for i in (*range(11), *range(118, 125)))
_TP_PHASES = frozenset(("scheduler_admit", "scheduler_run", "result_process",
                       "factor_capture_prepare", "factor_publish", "model_forward",
                       "restore", "async_poll"))


def _objects(base):
    pending, seen = [base], set()
    for obj in pending:
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        yield obj
        for name in ("base", "hooks", "budget", "configured", "reuse", "full",
                     "accounting", "coverage", "existing"):
            child = getattr(obj, name, None)
            if child is not None and id(child) not in seen:
                pending.append(child)


def _rids(obj):
    rid = getattr(obj, "rid", None)
    if isinstance(rid, str):
        return [rid]
    values = getattr(obj, "rids", None)
    if values is not None:
        return list(values)
    return [req.rid for req in (getattr(obj, "reqs", None) or ())]


def _arg(args, kwargs, index, name):
    return args[index] if len(args) > index else kwargs.get(name)


def _host(value):
    """Copy JSON-safe host metadata; never call item/tolist on tensors."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_host(item) for item in value]
    return None


def _batch_detail(batch):
    ids = getattr(batch, "input_ids", None)
    return dict(
        raw_tokens=int(ids.numel()) if ids is not None else None,
        B=len(_rids(batch)),
        extend_seq_lens_cpu=_host(getattr(batch, "extend_seq_lens_cpu", None)),
        extend_prefix_lens_cpu=_host(getattr(batch, "extend_prefix_lens_cpu", None)),
        restore_endpoints=_host(getattr(batch, "convreplay_restore_endpoints", None)),
        restore_groups=_host(getattr(batch, "convreplay_restore_groups", None)),
    )


class _Observer:
    def __init__(self, directory, hooks):
        self.directory = Path(directory)
        self.hooks = hooks
        self.rows = []
        self.gpu = []
        self.serial = 0
        self.stack = ContextVar("focused_tail_stack", default=())
        self.cuda = os.environ.get("DEFERIX_FOCUSED_TAIL_CUDA") == "1"
        self.cuda_all = os.environ.get("DEFERIX_FOCUSED_TAIL_CUDA_ALL") == "1"
        self.nsys = os.environ.get("DEFERIX_TP_NSYS") == "1"
        self.host_probe = None
        self.errors = 0

    def rank(self):
        return self.hooks.rank()

    def emit(self, kind, **fields):
        try:
            row = dict(kind=kind, time_ns=time.perf_counter_ns(), pid=os.getpid(),
                       rank=self.rank())
            row.update(fields)
            self.rows.append(row)
        except Exception:
            self.errors += 1

    def flush(self):
        if not self.rows:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            # Rank may become initialized after frontend/launcher events.
            ranks = dict.fromkeys(row["rank"] for row in self.rows)
            for rank in ranks:
                path = self.directory / f"focused_tail_pid{os.getpid()}_rank{rank}.jsonl"
                with path.open("a") as stream:
                    stream.writelines(json.dumps(row, separators=(",", ":")) + "\n"
                                      for row in self.rows if row["rank"] == rank)
            self.rows.clear()
        except Exception as exc:
            self.errors += 1
            print(f"focused_tail flush failed: {exc}", file=sys.stderr)

    def finish(self):
        if self.gpu:
            try:
                sys.modules["torch"].cuda.synchronize()
                for name, serial, rids, first, last, start, end in self.gpu:
                    self.emit("gpu_span", name=name, id=serial, rids=rids,
                              elapsed_ms=first.elapsed_time(last),
                              host_start_ns=start, host_end_ns=end,
                              definition="current-stream span including host submission gaps")
            except Exception as exc:
                self.emit("observer_error", operation="finish_gpu", error=str(exc))
            finally:
                self.gpu.clear()
        self.flush()

    def annotate(self, owner, method, name, selector=None, detail=None, gpu=False):
        original = getattr(owner, method, None)
        if original is None:
            self.emit("hook_missing", name=name, method=method)
            return

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            parent = self.stack.get()
            try:
                obj = selector(args, kwargs) if selector else None
                rids = _rids(obj) if selector else (parent[-1]["rids"] if parent else [])
                metadata = _batch_detail(obj) if name in ("model_forward", "restore", "factor_restore") else {}
            except Exception:
                self.errors += 1
                return original(*args, **kwargs)
            if not any(isinstance(rid, str) and rid.startswith("life_") for rid in rids):
                return original(*args, **kwargs)
            self.serial += 1
            frame = dict(id=self.serial, name=name, rids=rids, child_wall=0, child_cpu=0)
            token = self.stack.set((*parent, frame))
            first = last = None
            nvtx = sys.modules["torch"].cuda.nvtx if self.nsys and name in _TP_PHASES else None
            if nvtx is not None:
                nvtx.range_push(f"TP_PHASE/{name}/{','.join(rids)}/{frame['id']}")
            if gpu and self.cuda and (self.cuda_all or _GPU_RIDS.intersection(rids)):
                try:
                    cuda = sys.modules["torch"].cuda
                    first, last = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
                    first.record()
                except Exception as exc:
                    first = last = None
                    self.emit("observer_error", operation="record_gpu", error=str(exc))
            probe = self.host_probe if name in _TP_PHASES else None
            probe_start = probe.sample() if probe is not None else None
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            result, state = None, "error"
            try:
                result = original(*args, **kwargs)
                state = "returned"
                return result
            finally:
                end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
                if probe is not None:
                    metadata.update(host_probe_start=probe_start, host_probe_end=probe.sample())
                if nvtx is not None:
                    nvtx.range_pop()
                self.stack.reset(token)
                wall_ns, cpu_ns = end - start, cpu_end - cpu
                if parent:
                    parent[-1]["child_wall"] += wall_ns
                    parent[-1]["child_cpu"] += cpu_ns
                if last is not None:
                    try:
                        last.record()
                        self.gpu.append((name, frame["id"], rids, first, last, start, end))
                    except Exception as exc:
                        self.emit("observer_error", operation="record_gpu_end", error=str(exc))
                try:
                    if detail:
                        metadata.update(detail(args, kwargs, result))
                except Exception as exc:
                    self.emit("observer_error", operation=name + "_detail", error=str(exc))
                self.emit("host_span", name=name, id=frame["id"],
                          parent=parent[-1]["id"] if parent else None, rids=rids,
                          start_ns=start, end_ns=end, wall_ms=wall_ns / 1e6,
                          cpu_ms=cpu_ns / 1e6,
                          self_wall_ms=max(0, wall_ns - frame["child_wall"]) / 1e6,
                          self_cpu_ms=max(0, cpu_ns - frame["child_cpu"]) / 1e6,
                          completion_state=state, **metadata)

        setattr(owner, method, wrapped)

    def restore_trace(self, store):
        previous = getattr(store, "trace_restore", None)
        if getattr(previous, "_focused_tail", False):
            return

        def trace(rid, record, endpoint, source, source_route, promote, reused_from=None):
            self.emit("restore_route", rid=rid, source=source, endpoint=endpoint,
                      source_route=_host(source_route), reused_from=reused_from,
                      group=getattr(record, "group", None),
                      generation=getattr(record, "generation", None),
                      promotion_endpoints=list(promote),
                      parent=self.stack.get()[-1]["id"] if self.stack.get() else None)
            if previous is not None:
                return previous(rid, record, endpoint, source, source_route, promote, reused_from)

        trace._focused_tail = True
        store.trace_restore = trace


def _install_ingress(observer):
    # Load only the passive ingress helper, with a private writer binding. Its
    # closures retain the adapter after restoring the existing module entry.
    path = Path(__file__).with_name("factor_timeline_ingress.py")
    spec = importlib.util.spec_from_file_location("_focused_tail_ingress", path)
    ingress = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ingress)
    previous = sys.modules.get("factor_timeline_events")
    sys.modules["factor_timeline_events"] = SimpleNamespace(emit=observer.emit, flush=observer.flush)
    try:
        ingress.install(SimpleNamespace(hooks=observer.hooks))
    finally:
        if previous is None:
            sys.modules.pop("factor_timeline_events", None)
        else:
            sys.modules["factor_timeline_events"] = previous


def _request_times(args, kwargs, result):
    batch = _arg(args, kwargs, 1, "batch")
    return dict(request_times=[dict(rid=req.rid, **{
        field + "_ns": round(getattr(req.time_stats, field, 0) * 1e9)
        for field in ("wait_queue_entry_time", "forward_entry_time", "completion_time")
    }) for req in (getattr(batch, "reqs", None) or ())])


def install(base=None):
    """Return the active observer, or None when disabled; do not import a launcher."""
    global _observer
    directory = os.environ.get("DEFERIX_FOCUSED_TAIL_DIR")
    if not directory:
        return None
    if _observer is not None:
        return _observer
    objects = list(_objects(base))
    hooks = next((obj for obj in objects if callable(getattr(obj, "rank", None))
                  and all(hasattr(obj, name) for name in ("Scheduler", "Req", "ModelRunner", "Runtime"))), None)
    if hooks is None:
        raise ValueError("install(base) requires bootstrap's existing lifecycle hooks")
    observer = _Observer(directory, hooks)
    _install_ingress(observer)
    batch = lambda a, k: _arg(a, k, 1, "batch")
    forward_batch = lambda a, k: _arg(a, k, 1, "forward_batch")
    observer.annotate(hooks.Scheduler, "get_next_batch_to_run", "scheduler_admit",
                      lambda a, k: SimpleNamespace(reqs=a[0].waiting_queue),
                      lambda a, k, r: dict(selected_rids=_rids(getattr(r, "batch_to_run", r))))
    observer.annotate(hooks.Scheduler, "run_batch", "scheduler_run", batch)
    observer.annotate(hooks.Scheduler, "process_batch_result", "result_process", batch, _request_times)
    observer.annotate(hooks.Scheduler, "_commit_replayssm_planner_observations", "commit_observations")
    observer.annotate(hooks.Runtime, "poll_async_plan", "async_poll")
    observer.annotate(hooks.ModelRunner, "forward", "model_forward", forward_batch,
                      lambda a, k, r: dict(graph=bool(getattr(r, "can_run_graph", False)),
                          bucket=_host(getattr(getattr(a[0], "prefill_cuda_graph_runner", None),
                                              "last_replay_num_tokens", None))), gpu=True)
    observer.annotate(hooks.Runtime, "restore", "restore", forward_batch, gpu=True)
    cache_class = next((getattr(obj, "FullFactorCache") for obj in objects
                        if hasattr(obj, "FullFactorCache")), None)
    if cache_class is not None:
        observer.annotate(cache_class, "restore", "factor_restore", batch, gpu=True)
        observer.annotate(cache_class, "prepare", "factor_capture_prepare")
        observer.annotate(cache_class, "publish", "factor_publish",
                          lambda a, k: _arg(a, k, 2, "req"))
        observer.annotate(cache_class, "_maintain_candidates", "maintain_candidates")
        original_init = cache_class.__init__

        @functools.wraps(original_init)
        def initialize(store, *args, **kwargs):
            original_init(store, *args, **kwargs)
            observer.restore_trace(store)

        cache_class.__init__ = initialize
        for obj in objects:
            store = getattr(obj, "STORE", None)
            if store is not None and isinstance(store, cache_class):
                observer.restore_trace(store)
    else:
        observer.emit("hook_missing", name="factor_restore", method="FullFactorCache.restore")
    original_prepare = hooks.Req.init_next_round_input

    @functools.wraps(original_prepare)
    def prepare(req, *args, **kwargs):
        command = (getattr(req.sampling_params, "custom_params", None) or {}).get("lifecycle_control")
        result = original_prepare(req, *args, **kwargs)
        if command == "start":
            if os.environ.get("DEFERIX_TP_HOST_PROBE") == "1":
                from tp_host_probe import HostProbe

                if observer.host_probe is not None:
                    observer.host_probe.close()
                observer.host_probe = HostProbe(
                    frequency=os.environ.get("DEFERIX_TP_CPU_FREQUENCY") == "1")
                observer.host_probe.install_gc(observer.emit, lambda: observer.stack.get())
                observer.emit("host_probe_metadata", **observer.host_probe.metadata())
            if observer.nsys and observer.rank() == 0:
                sys.modules["torch"].cuda.cudart().cudaProfilerStart()
        if command in ("start", "stop"):
            observer.emit("control_boundary", command=command)
        if command == "stop":
            observer.finish()
            if observer.host_probe is not None:
                observer.host_probe.close()
                observer.host_probe = None
            if observer.nsys and observer.rank() == 0:
                sys.modules["torch"].cuda.cudart().cudaProfilerStop()
        return result

    hooks.Req.init_next_round_input = prepare
    observer.emit("observer_installed", clock="time.perf_counter_ns", cuda=observer.cuda,
                  cuda_all=observer.cuda_all,
                  focus_rids=sorted(_FOCUS), gpu_rids=sorted(_GPU_RIDS))
    _observer = observer
    atexit.register(observer.flush)
    return observer


def flush():
    if _observer is not None:
        _observer.flush()


def finish():
    """Explicit fallback for a drained runner without lifecycle stop."""
    if _observer is not None:
        _observer.finish()
