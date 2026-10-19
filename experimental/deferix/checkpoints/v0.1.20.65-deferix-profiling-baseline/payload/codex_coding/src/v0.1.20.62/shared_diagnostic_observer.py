"""Passive host diagnostics shared by the existing SPC and Full launch paths.

Call install(base, directory, arm) after bootstrap in every launcher process.
An empty directory (or no install call) leaves serving untouched. Output uses
focused_tail_pid<PID>_rank<RANK>.jsonl and the focused-tail host-span schema.
All life_* requests are included, with no RID sampling. Clocks are host
perf_counter_ns/thread_time_ns; spans do not measure GPU completion. No tensor
values are read and no CUDA events or synchronization calls are introduced.

DEFERIX_TP_NSYS=1 enables NVTX and cudaProfilerStart/Stop at the existing
lifecycle start/stop request boundaries. LIFECYCLE_NSYS=1 leaves profiler
ownership with the preexisting lifecycle hooks. Internal copy_done waits and
Tensor.tolist calls remain unchanged: result_process/result_prefill totals
include them, and nsys can identify CUDA API waits within those ranges.

Factor instrumentation may call annotate(owner, method, name, selector=None,
detail=None, gpu=False). A selector returns a request, batch, or host RID list;
detail(args, kwargs, result) returns extra JSON-safe fields. gpu is accepted
for interface compatibility but never enables CUDA events.
"""

import atexit
from contextvars import ContextVar
import functools
import os
from pathlib import Path
import sys
import threading
import time

_observer = None


def _arg(args, kwargs, index, name):
    return args[index] if len(args) > index else kwargs.get(name)


def _host(value):
    if value is None or type(value) in (str, int, float, bool):
        return value
    if type(value) in (list, tuple):
        return [_host(item) for item in value]
    if type(value) is dict:
        return {key: _host(item) for key, item in value.items() if type(key) is str}
    return None


def _rids(obj):
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, (list, tuple)):
        return list(dict.fromkeys(rid for item in obj for rid in _rids(item)))
    rid = getattr(obj, "rid", None)
    if isinstance(rid, str):
        return [rid]
    values = getattr(obj, "rids", None)
    if isinstance(values, (list, tuple)):
        return [rid for rid in values if isinstance(rid, str)]
    return _rids(getattr(obj, "reqs", None)) if getattr(obj, "reqs", None) is not None else []


def _life(rids):
    return [rid for rid in rids if rid.startswith("life_")]


def _metadata(obj):
    if obj is None:
        return {}
    fields = ("forward_iter", "batch_id", "extend_num_tokens", "extend_seq_lens_cpu",
              "extend_prefix_lens_cpu", "convreplay_restore_endpoints",
              "convreplay_restore_groups")
    data = {name: _host(getattr(obj, name, None)) for name in fields}
    is_batch = getattr(obj, "reqs", None) is not None or getattr(obj, "rids", None) is not None
    if is_batch and data["batch_id"] is None:
        data["batch_id"] = f"{os.getpid()}:{id(obj)}"
    reqs = getattr(obj, "reqs", None)
    if reqs is None and isinstance(getattr(obj, "rid", None), str):
        reqs = [obj]
    data["chunk"] = [dict(rid=req.rid, **{
        key: _host(getattr(req, key, None))
        for key in ("is_chunked", "chunk_id", "extend_input_len", "cached_tokens",
                    "already_computed", "is_retracted")
    }, **{
        key + "_len": len(value) if type(value) in (list, tuple) else None
        for key in ("fill_ids", "prefix_indices", "output_ids")
        for value in (getattr(req, key, None),)
    }) for req in (reqs or ()) if isinstance(getattr(req, "rid", None), str)]
    return data


class Observer:
    def __init__(self, directory, arm, hooks):
        self.directory, self.arm, self.hooks = Path(directory), arm, hooks
        self.pid = os.getpid()
        self.rows, self.errors, self.serial = [], 0, 0
        self.stack = ContextVar("shared_diagnostic_stack", default=())
        self.nsys = os.environ.get("DEFERIX_TP_NSYS") == "1"
        self.profiler_active = False
        self.patched = set()

    def rank(self):
        return self.hooks.rank()

    def emit(self, kind, **fields):
        try:
            stack = self.stack.get()
            if stack:
                fields.setdefault("parent", stack[-1]["id"])
                stack[-1]["rids"] = list(dict.fromkeys([
                    *stack[-1]["rids"], *_life(_rids(fields.get("rid"))),
                    *_life(_rids(fields.get("rids")))]))
            self.rows.append(dict(fields, kind=kind, time_ns=time.perf_counter_ns(),
                                  pid=os.getpid(), tid=threading.get_native_id(),
                                  rank=self.rank(), arm=self.arm))
        except Exception:
            self.errors += 1

    def flush(self):
        """Persist buffered host rows without waiting for device completion."""
        if not self.rows:
            return
        import json

        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            for rank in dict.fromkeys(row["rank"] for row in self.rows):
                path = self.directory / f"focused_tail_pid{os.getpid()}_rank{rank}.jsonl"
                with path.open("a") as stream:
                    for row in self.rows:
                        if row["rank"] == rank:
                            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            self.rows.clear()
        except Exception as exc:
            self.errors += 1
            print(f"shared diagnostic flush failed: {exc}", file=sys.stderr)

    def _nvtx_push(self, name, serial, rids):
        if not self.nsys:
            return None
        try:
            nvtx = sys.modules["torch"].cuda.nvtx
            nvtx.range_push(f"TP_PHASE/{name}/{','.join(rids)}/{serial}")
            return nvtx
        except Exception:
            self.errors += 1
            return None

    def annotate(self, owner, method, name, selector=None, detail=None, gpu=False,
                 *, result_selector=False):
        original = getattr(owner, method, None)
        if original is None:
            self.emit("hook_missing", name=name, method=method)
            return
        key = (id(owner), method)
        if key in self.patched:
            return
        self.patched.add(key)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            parent = self.stack.get()
            obj, metadata = None, {}
            rids = list(parent[-1]["rids"]) if parent else []
            batch_id = parent[-1]["batch_id"] if parent else None
            try:
                if selector:
                    obj = selector(args, kwargs)
                    rids = _life(_rids(obj))
                metadata = _metadata(obj)
                batch_id = batch_id or metadata.get("batch_id")
            except Exception:
                self.errors += 1
            self.serial += 1
            frame = dict(id=self.serial, rids=rids, batch_id=batch_id,
                         child_wall=0, child_cpu=0)
            token = self.stack.set((*parent, frame))
            nvtx = self._nvtx_push(name, frame["id"], rids)
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            result, state = None, "error"
            try:
                result = original(*args, **kwargs)
                state = "returned"
                return result
            finally:
                end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
                self.stack.reset(token)
                if nvtx is not None:
                    try:
                        nvtx.range_pop()
                    except Exception:
                        self.errors += 1
                wall, thread_cpu = end - start, cpu_end - cpu
                if parent:
                    parent[-1]["child_wall"] += wall
                    parent[-1]["child_cpu"] += thread_cpu
                try:
                    if result_selector:
                        frame["rids"] = list(dict.fromkeys([*frame["rids"], *_life(_rids(result))]))
                    after = _metadata(obj)
                    metadata.update(after)
                    if detail:
                        metadata.update(_host(detail(args, kwargs, result)) or {})
                    metadata["batch_id"] = batch_id or metadata.get("batch_id")
                except Exception:
                    self.errors += 1
                if frame["rids"]:
                    if parent:
                        parent[-1]["rids"] = list(dict.fromkeys([*parent[-1]["rids"], *frame["rids"]]))
                    self.emit("host_span", name=name, id=frame["id"],
                              parent=parent[-1]["id"] if parent else None,
                              rids=frame["rids"], start_ns=start, end_ns=end,
                              wall_ms=wall / 1e6, cpu_ms=thread_cpu / 1e6,
                              self_wall_ms=max(0, wall - frame["child_wall"]) / 1e6,
                              self_cpu_ms=max(0, thread_cpu - frame["child_cpu"]) / 1e6,
                              completion_state=state, **metadata)

        setattr(owner, method, wrapped)

    def control(self, command):
        self.emit("control_boundary", command=command)
        owns_profiler = self.nsys and os.environ.get("LIFECYCLE_NSYS") != "1"
        if owns_profiler and self.rank() == 0:
            try:
                if command == "start" and not self.profiler_active:
                    sys.modules["torch"].cuda.cudart().cudaProfilerStart()
                    self.profiler_active = True
                elif command == "stop" and self.profiler_active:
                    sys.modules["torch"].cuda.cudart().cudaProfilerStop()
                    self.profiler_active = False
            except Exception as exc:
                self.emit("observer_error", operation="profiler_" + command, error=str(exc))
        if command == "stop":
            self.flush()


def install(base, directory=None, arm="unknown"):
    """Install once per process; a missing output directory is a strict no-op."""
    global _observer
    if not directory:
        return None
    if _observer is not None and _observer.pid == os.getpid():
        if _observer.directory != Path(directory) or _observer.arm != arm:
            raise ValueError("shared diagnostics already installed for another directory/arm")
        return _observer
    from focused_tail_observer import _objects, _install_ingress

    objects = list(_objects(base))
    hooks = next((obj for obj in objects if callable(getattr(obj, "rank", None))
                  and all(hasattr(obj, key) for key in ("Scheduler", "Req", "ModelRunner"))), None)
    if hooks is None:
        raise ValueError("install requires the existing Scheduler/Req/ModelRunner lifecycle hooks")
    observer = Observer(directory, arm, hooks)
    _install_ingress(observer)

    def owner(name, modules):
        """Find an already bootstrapped class before consulting loaded modules."""
        modules = (modules,) if isinstance(modules, str) else tuple(modules)
        for obj in objects:
            value = getattr(obj, name, None)
            if value is not None:
                return value
        for module in modules:
            value = getattr(sys.modules.get(module), name, None)
            if value is not None:
                return value
        return None

    batch = lambda a, k: _arg(a, k, 1, "batch")
    req = lambda a, k: _arg(a, k, 1, "req")

    def admission_input(args, kwargs):
        scheduler = args[0]
        return [getattr(scheduler, "waiting_queue", ()),
                getattr(scheduler, "chunked_req", None),
                getattr(scheduler, "running_batch", None)]

    def admission_detail(args, kwargs, result):
        selected = getattr(result, "batch_to_run", result)
        return dict(selected_rids=_life(_rids(selected)), **_metadata(selected))

    observer.annotate(hooks.Scheduler, "handle_generate_request", "scheduler_handle", req)
    observer.annotate(hooks.Scheduler, "get_next_batch_to_run", "scheduler_admit",
                      admission_input, admission_detail)
    observer.annotate(hooks.Scheduler, "run_batch", "scheduler_run", batch)
    observer.annotate(hooks.Scheduler, "process_batch_result", "result_process", batch)
    observer.annotate(hooks.Scheduler, "_commit_replayssm_planner_observations", "commit_observations")
    observer.annotate(hooks.Req, "init_next_round_input", "request_init", lambda a, k: a[0])
    observer.annotate(owner("ConvReplayOnlinePlanner", "sglang.srt.mem_cache.convreplay_online_planner"),
                      "observe", "observe")
    observer.annotate(owner("ScheduleBatch", ("sglang.srt.managers.schedule_batch",
                                               "sglang.srt.managers.scheduler")),
                      "prepare_for_extend", "batch_prepare_for_extend", lambda a, k: a[0])
    observer.annotate(hooks.ModelRunner, "forward", "model_forward",
                      lambda a, k: _arg(a, k, 1, "forward_batch"),
                      lambda a, k, r: dict(graph=bool(getattr(r, "can_run_graph", False))))
    observer.annotate(getattr(hooks, "Runtime", None), "restore", "restore",
                      lambda a, k: _arg(a, k, 1, "forward_batch"))
    observer.annotate(getattr(hooks, "Runtime", None), "poll_async_plan", "async_poll")
    observer.annotate(owner("UnifiedRadixCache", ("sglang.srt.mem_cache.unified_radix_cache",
                                                  "sglang.srt.managers.scheduler")),
                      "cache_finished_req", "cache_finish", req)
    processor = owner("SchedulerBatchResultProcessor",
                      "sglang.srt.managers.scheduler_components.batch_result_processor")
    for suffix in ("prefill", "decode", "idle"):
        observer.annotate(processor, "process_batch_result_" + suffix, "result_" + suffix, batch)
    receiver = sys.modules["sglang.srt.managers.scheduler_components.request_receiver"]
    observer.annotate(receiver, "sock_recv", "scheduler_socket_recv", result_selector=True)
    observer.annotate(receiver.SchedulerRequestReceiver, "recv_requests", "scheduler_recv",
                      result_selector=True)
    sender = sys.modules["sglang.srt.managers.scheduler_components.output_sender"]
    observer.annotate(sender.SenderWrapper, "send_output", "scheduler_output",
                      lambda a, k: _arg(a, k, 1, "output"))

    original_init = hooks.Req.init_next_round_input

    @functools.wraps(original_init)
    def initialize(request, *args, **kwargs):
        custom = getattr(getattr(request, "sampling_params", None), "custom_params", None)
        command = (custom or {}).get("lifecycle_control")
        result = original_init(request, *args, **kwargs)
        if command in ("start", "stop"):
            observer.control(command)
        return result

    hooks.Req.init_next_round_input = initialize
    observer.emit("observer_installed", clock="time.perf_counter_ns", cuda=False,
                  nsys=observer.nsys, all_life_requests=True,
                  result_wait_detail="unchanged copy_done/tolist inside result_process; inspect nsys CUDA API")
    _observer = observer
    atexit.register(observer.flush)
    return observer
