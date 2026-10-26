"""Prepare-only CPU snapshot phases, with identity-preserving call-site probes.

install(entry) accepts launch_lazy_candidate_pressure, without importing it.
No helper, service, calibration, hashing or policy callable is wrapped. Only
_capture, _capture_snapshot, the actual entry.base.full cache prepare and
hooks.flush are replaced. uninstall() restores these slots for CPU comparisons.

The generated snapshot body comes entirely from inspect.getsource. A pinned
source digest, exact call signatures/counts and an inverse AST comparison guard
the transformation. There is no copied snapshot algorithm or fallback version.
"""

import ast
from collections import Counter
from contextvars import ContextVar
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import time


SCHEMA_VERSION = 1
SOURCE_SHA256 = "f3aa8e44360ba2f86032687f392c1f307e13e3f7d6b9928aae068c110199a913"
# expression: (phase, number of positional arguments, keyword names, occurrences)
CALLS = {
    "get_facts": ("tree_facts", 0, (), 1),
    "self._capture_records": ("records", 1, (), 1),
    "self._capture_demand": ("demand", 2, (), 1),
    "self._capture_ready": ("READY", 1, (), 1),
    "self._calibration": ("calibration", 1, (), 1),
    "_identity": ("identity_hash", 1, (), 1),
    "facts.prefix_identity": ("identity_lookup", 2, (), 1),
    "facts.matching_lengths": ("coverage_query", 2, (), 1),
    "self._service": ("service_fallback", 4, (), 2),
    "local.prepare": ("local.prepare", 4, (), 1),
    "local.get": ("local.get", 3, (), 1),
    "local.build": ("local.build", 4, (), 1),
    "coverage.summary": ("local.summary", 1, (), 1),
    "local.ordered_matches": ("local.ordered_matches", 2, (), 2),
    "reuse.group_rows": ("group_rows", 9, ("proven_summary",), 1),
    "self._reclaim_reuse.release_contexts": ("release_contexts", 0, (), 1),
    "reuse.retain_groups": ("retain_groups", 1, (), 1),
}
PHASES = tuple(value[0] for value in CALLS.values())
DEFINITIONS = dict(
    wall_clock="time.perf_counter_ns", thread_cpu_clock="time.thread_time_ns",
    scope="hooks.ENABLED and entry.base.full.FullFactorCache.prepare, same adapter.store",
    capture="_capture including its cleanup on error; stats and row assembly outside",
    exclusive="inclusive minus direct children, without clamping; sums close to capture",
    self_remainder="capture exclusive: untimed business body/assembly/cleanup plus probe boundary overhead",
    READY="_capture_ready inclusive, including planner_inventory; no separate inventory clock",
    group_rows="native group_rows inclusive, including native service memo and cost queries",
    identity_hash="actual _identity calls only; argument slicing and inline matching remain self remainder",
    identity_lookup="actual facts.prefix_identity calls only; callee identity unchanged",
    coverage_query="actual facts.matching_lengths calls only; no per-record probe",
    service_fallback="two inline _service call sites, outside group_rows; not an unsupported-policy counter",
    probe_outside_capture="measured envelope minus capture; excludes internal timer/call overhead",
    stats_delta="integer counters only, read before start and after end; no report() calls",
    tree_facts="active store._reclaim_tree_facts._stats, not yet merged at scope exit",
    tree_facts_aggregated="store.reclaim_fact_stats; normally unchanged inside one capture",
    tree_stats="store.tree_stats raw integer counters",
    drops="no eviction/drop policy; buffered until hooks.flush, retained on failed write",
)


def _instrument(original, timed_call):
    source = textwrap.dedent(inspect.getsource(original))
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"snapshot source contract changed: {digest}; no probe installed")
    module = ast.parse(source)
    function = module.body[0]
    if (len(module.body) != 1 or not isinstance(function, ast.FunctionDef)
            or function.name != "_capture_snapshot" or function.decorator_list
            or original.__closure__ or original.__defaults__ or original.__kwdefaults__
            or ast.unparse(function.args) != "self, runtime, planner, epoch"):
        raise ValueError("Unsupported snapshot function structure")
    original_ast = ast.dump(module, include_attributes=False)
    counts = Counter()
    helper = "__snapshot_phase_timed_call"
    if any(isinstance(n, ast.Name) and n.id == helper for n in ast.walk(module)):
        raise ValueError("Snapshot probe name collision")

    class Insert(ast.NodeTransformer):
        def visit_Call(self, node):
            expression = ast.unparse(node.func)
            self.generic_visit(node)
            if expression not in CALLS:
                return node
            phase, nargs, keywords, _ = CALLS[expression]
            if (len(node.args) != nargs or any(isinstance(a, ast.Starred) for a in node.args)
                    or tuple(k.arg for k in node.keywords) != keywords):
                raise ValueError(f"Snapshot call contract changed: {expression}")
            counts[expression] += 1
            return ast.copy_location(ast.Call(
                func=ast.Name(id=helper, ctx=ast.Load()),
                args=[ast.Constant(phase), node.func, *node.args], keywords=node.keywords), node)

    Insert().visit(module)
    if dict(counts) != {name: spec[3] for name, spec in CALLS.items()}:
        raise ValueError(f"Snapshot call counts changed: {dict(counts)}")

    # Independently undo just the inserted calls; all business AST must survive.
    class Remove(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == helper:
                return ast.copy_location(ast.Call(func=node.args[1], args=node.args[2:],
                                                 keywords=node.keywords), node)
            return node

    inverse = Remove().visit(ast.parse(ast.unparse(module)))
    if ast.dump(inverse, include_attributes=False) != original_ast:
        raise ValueError("Snapshot AST inverse check failed")
    factory = ast.parse(f"def _factory({helper}):\n    pass\n").body[0]
    factory.body = [function, ast.Return(value=ast.Name(id=function.name, ctx=ast.Load()))]
    generated = ast.fix_missing_locations(ast.Module(body=[factory], type_ignores=[]))
    namespace = {}
    exec(compile(generated, inspect.getsourcefile(original) + "<snapshot_phase_probe>", "exec"),
         original.__globals__, namespace)
    result = namespace["_factory"](timed_call)
    functools.update_wrapper(result, original)
    return result, dict(source_sha256=digest, calls=dict(counts), inverse_ast_equal=True)


def _node(path, parent):
    return dict(path=path, parent=parent, calls=0, errors=0, wall_ns=0,
                thread_cpu_ns=0, exclusive_wall_ns=0, exclusive_thread_cpu_ns=0)


def _stats(adapter):
    store = adapter.store
    static = getattr(store, "_reclaim_static_facts", None)
    transaction = getattr(store, "_reclaim_tree_facts", None)
    sources = dict(adapter=getattr(adapter, "_stats", {}),
                   tree_facts=getattr(transaction, "_stats", {}),
                   tree_facts_aggregated=getattr(store, "reclaim_fact_stats", {}),
                   tree_stats=getattr(store, "tree_stats", {}),
                   static_facts=getattr(static, "_stats", {}))
    return {name: {key: value for key, value in values.items() if type(value) is int}
            for name, values in sources.items()}


class SnapshotPhaseProbe:
    def __init__(self, entry):
        self.hooks = entry.base.budget.hooks
        self.cache_class = entry.base.full.FullFactorCache
        from factor_reclaim_value import FactorReclaimValueAdapter

        self.adapter_class = FactorReclaimValueAdapter
        directory = os.environ.get("LIFECYCLE_OUTPUT")
        if not directory:
            raise ValueError("snapshot phase probe requires LIFECYCLE_OUTPUT")
        self.output_dir = Path(directory).resolve()
        self.rows = []
        self.prepare_context = ContextVar("snapshot_phase_prepare", default=None)
        self.capture_context = ContextVar("snapshot_phase_capture", default=None)
        self.prepare_serial = 0
        self.counts = dict(captures=0, capture_errors=0, phase_errors=0,
                           dropped_captures=0, flush_errors=0)
        self.flushed_captures = 0
        self._patches = []
        self.generated, self.contract = _instrument(
            self.adapter_class._capture_snapshot, self._timed_call)
        self._install()

    def _patch(self, owner, name, value):
        owned = name in vars(owner)
        original = getattr(owner, name)
        self._patches.append((owner, name, owned, original, value))
        setattr(owner, name, value)

    def _timed_call(self, phase, function, *args, **kwargs):
        frame = self.capture_context.get()
        if frame is None:
            return function(*args, **kwargs)
        node = frame["nodes"][phase]
        start_wall, start_cpu = time.perf_counter_ns(), time.thread_time_ns()
        failed = True
        try:
            result = function(*args, **kwargs)
            failed = False
            return result
        finally:
            end_cpu, end_wall = time.thread_time_ns(), time.perf_counter_ns()
            wall, cpu = end_wall - start_wall, end_cpu - start_cpu
            node["calls"] += 1
            node["errors"] += int(failed)
            node["wall_ns"] += wall
            node["thread_cpu_ns"] += cpu
            node["exclusive_wall_ns"] += wall
            node["exclusive_thread_cpu_ns"] += cpu
            self.counts["phase_errors"] += int(failed)

    def _install(self):
        original_prepare = self.cache_class.prepare

        @functools.wraps(original_prepare)
        def prepare(store, requests):
            if not self.hooks.ENABLED:
                return original_prepare(store, requests)
            # Baseline prepare already requires a reusable request sequence.
            if any((getattr(getattr(r, "sampling_params", None), "custom_params", None)
                    or {}).get("lifecycle_control") for r in requests):
                token = self.prepare_context.set(None)
            else:
                self.prepare_serial += 1
                context = dict(store=store, prepare_id=self.prepare_serial,
                               rids=[str(r.rid) for r in requests])
                token = self.prepare_context.set(context)
            try:
                return original_prepare(store, requests)
            finally:
                self.prepare_context.reset(token)

        original_snapshot = self.adapter_class._capture_snapshot

        @functools.wraps(original_snapshot)
        def snapshot(adapter, runtime, planner, epoch):
            frame = self.capture_context.get()
            if frame is None or frame["adapter"] is not adapter:
                return original_snapshot(adapter, runtime, planner, epoch)
            return self.generated(adapter, runtime, planner, epoch)

        original_capture = self.adapter_class._capture

        @functools.wraps(original_capture)
        def capture(adapter, runtime, planner, epoch):
            context = self.prepare_context.get()
            if (not self.hooks.ENABLED or context is None
                    or context["store"] is not adapter.store):
                return original_capture(adapter, runtime, planner, epoch)
            return self._capture(original_capture, context, adapter, runtime, planner, epoch)

        original_flush = self.hooks.flush

        @functools.wraps(original_flush)
        def flush(*args, **kwargs):
            try:
                return original_flush(*args, **kwargs)
            finally:
                self.flush()

        self._patch(self.cache_class, "prepare", prepare)
        self._patch(self.adapter_class, "_capture_snapshot", snapshot)
        self._patch(self.adapter_class, "_capture", capture)
        self._patch(self.hooks, "flush", flush)

    def _capture(self, original, context, adapter, runtime, planner, epoch):
        outer_wall, outer_cpu = time.perf_counter_ns(), time.thread_time_ns()
        before = _stats(adapter)
        self.counts["captures"] += 1
        capture_id = self.counts["captures"]
        nodes = {phase: _node("capture/" + phase, "capture") for phase in PHASES}
        token = self.capture_context.set(dict(nodes=nodes, adapter=adapter))
        error = None
        start_wall, start_cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            return original(adapter, runtime, planner, epoch)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            end_cpu, end_wall = time.thread_time_ns(), time.perf_counter_ns()
            self.capture_context.reset(token)
            after = _stats(adapter)
            self.counts["capture_errors"] += int(error is not None)
            root = _node("capture", None)
            root.update(calls=1, errors=int(error is not None),
                        wall_ns=end_wall-start_wall, thread_cpu_ns=end_cpu-start_cpu,
                        exclusive_wall_ns=end_wall-start_wall-sum(n["wall_ns"] for n in nodes.values()),
                        exclusive_thread_cpu_ns=end_cpu-start_cpu-sum(
                            n["thread_cpu_ns"] for n in nodes.values()))
            row = dict(schema_version=SCHEMA_VERSION, kind="snapshot_phases",
                       pid=os.getpid(), rank=self.hooks.rank(), capture_id=capture_id,
                       prepare_id=context["prepare_id"], rids=list(context["rids"]),
                       time_ns=end_wall, start_wall_ns=start_wall, end_wall_ns=end_wall,
                       start_thread_cpu_ns=start_cpu, end_thread_cpu_ns=end_cpu,
                       capture_wall_ns=root["wall_ns"], capture_thread_cpu_ns=root["thread_cpu_ns"],
                       status="error" if error else "ok", error_type=error,
                       nodes=[root, *nodes.values()],
                       stats_delta={name: {key: value-before[name].get(key, 0)
                                           for key, value in values.items()}
                                    for name, values in after.items()},
                       probe_counts=dict(self.counts), definitions=DEFINITIONS,
                       source_contract=self.contract)
            self.rows.append(row)
            outer_cpu_end, outer_wall_end = time.thread_time_ns(), time.perf_counter_ns()
            row["probe_outside_capture_wall_ns"] = outer_wall_end-outer_wall-root["wall_ns"]
            row["probe_outside_capture_thread_cpu_ns"] = outer_cpu_end-outer_cpu-root["thread_cpu_ns"]

    def flush(self):
        """No serialization or filesystem activity happens before this call."""
        if not self.rows:
            return
        try:
            # One rank per serving process; do not relabel buffered rows at flush.
            ranks = {row["rank"] for row in self.rows}
            if len(ranks) != 1:
                raise RuntimeError("snapshot rank changed within a buffered interval")
            rank = next(iter(ranks))
            data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in self.rows)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"snapshot_phases_rank{rank}.jsonl"
            with path.open("a") as stream:
                offset = stream.tell()
                try:
                    stream.write(data)
                    stream.flush()
                except BaseException:
                    # Avoid duplicated partial lines if the retained buffer is retried.
                    stream.seek(offset)
                    stream.truncate()
                    raise
        except BaseException:
            self.counts["flush_errors"] += 1
            raise
        self.flushed_captures += len(self.rows)
        self.rows.clear()

    def report(self):
        return dict(self.counts, buffered_captures=len(self.rows),
                    flushed_captures=self.flushed_captures, source_contract=self.contract)

    def uninstall(self):
        for owner, name, owned, original, installed in reversed(self._patches):
            if getattr(owner, name) is not installed:
                raise RuntimeError(f"Cannot restore changed probe slot: {name}")
            if owned:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        self._patches.clear()
        if getattr(self.hooks, "_snapshot_phase_probe", None) is self:
            delattr(self.hooks, "_snapshot_phase_probe")


def install(entry):
    """Install once on the baseline entry module, not its observer/base module."""
    hooks = entry.base.budget.hooks
    previous = getattr(hooks, "_snapshot_phase_probe", None)
    if previous is not None:
        if previous.output_dir != Path(os.environ["LIFECYCLE_OUTPUT"]).resolve():
            raise ValueError("Cannot change installed snapshot output directory")
        return previous
    probe = SnapshotPhaseProbe(entry)
    hooks._snapshot_phase_probe = probe
    return probe
