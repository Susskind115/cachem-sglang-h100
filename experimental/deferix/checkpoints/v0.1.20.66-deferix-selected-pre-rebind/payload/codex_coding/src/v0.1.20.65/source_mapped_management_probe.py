"""Opt-in, source-bound management regions; no business algorithm changes.

Explicit install(entry) accepts launch_native_information_reuse.bootstrap's
entry. Only hooks.ENABLED controls recording; hooks.flush drains buffered roots
and a cumulative summary. This module never calls hooks.instrument or CUDA.
Unknown provenance is explicit, never inferred from absent mutation events.
"""

SCHEMA_VERSION = 1
ROOT_FIELDS = (
    "kind", "schema_version", "rank", "pid", "root_id", "operation", "origin",
    "rids", "scope", "business", "status", "errors", "work_counts", "nodes",
)
NODE_FIELDS = (
    "path", "parent", "stage", "source_id", "calls", "errors", "wall_ns",
    "thread_cpu_ns", "exclusive_wall_ns", "exclusive_thread_cpu_ns",
)
SOURCE_FIELDS = (
    "stage", "file", "line_start", "line_end", "function", "source_sha256",
    "file_sha256", "callsites",
)
# kind=root: the unique parent=None node is the inclusive root envelope.
# scope=business/control/external; business=True/False/None respectively.
# kind=summary: cumulative=True, roots/errors/dropped_rows=0/by_scope;
# never add checkpoints to the root event stream a second time.
# sources_rank manifest: sources={source_id: SOURCE_FIELDS}, frozen_files,
# contracts. callsites entries contain file,line,function; [] means unknown.

import ast
import __future__
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import time

_HELPER = "_source_mapped_runtime_65"

# Calls are timed at their original call sites; callable objects are not rebound.
# High-frequency scalar service queries remain inside the group_rows envelope.
CALL_STAGES = {
    "self._valuation_facts": "snapshot.tree_facts",
    "self._calibration": "snapshot.calibration",
    "self._capture_records": "snapshot.records",
    "self._capture_demand": "snapshot.demand",
    "self._capture_ready": "snapshot.ready_inventory",
    "self._ready_positions": "snapshot.ready_positions",
    "facts.prefix_identity": "ready.identity_lookup",
    "_identity": "ready.identity_hash",
    "facts.matching_lengths": "coverage.query",
    "local.prepare": "coverage.prepare",
    "local.get": "coverage.get",
    "local.build": "coverage.build",
    "local.ordered_matches": "coverage.materialize",
    "coverage.summary_by_key": "coverage.summary",
    "reuse.group_rows": "snapshot.group_rows",
    "adapter.refresh": "candidate.refresh",
    "self._eligible": "candidate.eligibility",
    "self._proof": "candidate.proof",
    "adapter.loss": "candidate.loss",
    "store.candidates.replace": "candidate.replace",
    "store.candidates.rebase": "candidate.rebase",
    "self._information_insert_path": "publish.insert_path",
    "self._information_finalize_insert_match": "publish.finalize",
    "self.pool.mark_ready": "publish.mark_ready",
    "self._boundary_memo": "factor.boundary_memo",
    "self._slice_owner": "publish.slice_owner",
    "self._new_interval": "publish.new_interval",
    "self._release_record": "factor.release_record",
    "self._release_owner": "factor.release_owner",
    "self._changed": "factor.changed",
    "self._frontier_event": "factor.frontier_event",
    "self._drain": "factor.deferred_drain",
    "self._bind": "publish.bind",
    "self._index_record": "publish.coverage_index",
    "self._record_prefix": "publish.prefix_tuple",
    "self._descriptor": "factor.descriptor",
    "_token_prefix_identity": "factor.identity_hash",
    "self.pool.publish_page_view": "factor.page_view",
    "tree.tree_core._match_post_processor": "publish.native_postprocess",
    "tree._apply_cache_actions": "publish.native_actions",
    "component.finalize_match_result_in_cache": "publish.component_finalize",
    "self._registrations": "refresh.registrations",
    "self._capture": "refresh.snapshot",
}


def _expr(method, *args):
    return ast.Call(ast.Attribute(ast.Name(_HELPER, ast.Load()), method, ast.Load()), list(args), [])


class SourceMappedProbe:
    def __init__(self, entry):
        self.entry, self.hooks = entry, entry.base.budget.hooks
        self.output = Path(os.environ["LIFECYCLE_OUTPUT"]).resolve()
        self.stack = ContextVar("source_mapped_stack", default=None)
        self.rows, self.sources, self.contracts, self.codes, self.globals = [], {}, {}, [], []
        self.counts = Counter(roots=0, errors=0, dropped_rows=0, metadata_wall_ns=0,
                              metadata_thread_cpu_ns=0, flushed_roots=0)
        self.by_scope = Counter()
        self.installed = False
        self._original_flush = self.hooks.flush
        self._source_files = {}
        self._source_lines = {}

    def source(self, function, node, stage, first, file, whole_hash):
        start = first + node.lineno - 1
        end = first + getattr(node, "end_lineno", node.lineno) - 1
        ident = f"{function.__module__}.{function.__qualname__}:{stage}:{start}:{end}"
        lines = self._source_lines[file]
        self.sources[ident] = dict(stage=stage, file=file, line_start=start, line_end=end,
            function=f"{function.__module__}.{function.__qualname__}",
            source_sha256=hashlib.sha256("".join(lines[start - 1:end]).encode()).hexdigest(),
            function_sha256=whole_hash, file_sha256=self._source_files[file],
            callsites=[dict(file=file, line=start, function=function.__qualname__)]
                      if isinstance(node, ast.Call) else [])
        return ident

    def compile(self, original, stage, *, calls=True, loops=False):
        source_lines, first = inspect.getsourcelines(original.__code__)
        source = textwrap.dedent("".join(source_lines))
        file = str(Path(inspect.getsourcefile(original)).resolve())
        self._source_files[file] = hashlib.sha256(Path(file).read_bytes()).hexdigest()
        self._source_lines[file] = Path(file).read_text().splitlines(keepends=True)
        digest = hashlib.sha256(source.encode()).hexdigest()
        module = ast.parse(source)
        require(len(module.body) == 1 and isinstance(module.body[0], ast.FunctionDef), "Not a sync function")
        function = module.body[0]
        function.decorator_list = []
        baseline = ast.dump(module, include_attributes=False)
        old_body = copy.deepcopy(function.body)
        outer_id = self.source(original, function, stage, first, file, digest)
        owner = self

        class Regions(ast.NodeTransformer):
            loop_depth = 0

            def visit_Call(self, node):
                label = CALL_STAGES.get(ast.unparse(node.func)) if calls else None
                self.generic_visit(node)
                if label is None:
                    return node
                sid = owner.source(original, node, label, first, file, digest)
                return ast.copy_location(ast.Call(
                    ast.Attribute(ast.Name(_HELPER, ast.Load()), "call", ast.Load()),
                    [ast.Constant(sid), node.func, *node.args], node.keywords), node)

            def visit_For(self, node):
                outer = self.loop_depth == 0
                self.loop_depth += 1
                self.generic_visit(node)
                self.loop_depth -= 1
                if not loops or not outer:
                    return node
                # One timer around an entire loop, never around every iteration.
                label = stage + ".loop." + ast.unparse(node.target).replace(" ", "")
                sid = owner.source(original, node, label, first, file, digest)
                return ast.copy_location(ast.With([ast.withitem(_expr("region", ast.Constant(sid)), None)], [node]), node)

        modified = Regions().visit(copy.deepcopy(function))

        class Undo(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and (
                        node.func.value.id == _HELPER and node.func.attr == "call"):
                    return ast.copy_location(ast.Call(node.args[1], node.args[2:], node.keywords), node)
                return node

            def visit_With(self, node):
                call = node.items[0].context_expr
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and (
                        isinstance(call.func.value, ast.Name) and call.func.value.id == _HELPER):
                    return [self.visit(n) for n in node.body]
                return self.generic_visit(node)

        inverse = Undo().visit(copy.deepcopy(modified))
        require(ast.dump(ast.Module([inverse], []), include_attributes=False) == baseline,
                f"Probe inverse differs: {stage}")
        cold = ast.UnaryOp(ast.Not(), _expr("enabled"))
        context = _expr("enter", ast.Constant(outer_id), ast.Call(ast.Name("locals", ast.Load()), [], []))
        function.body = [ast.If(cold, old_body, [ast.With([ast.withitem(context, None)], modified.body)])]
        # Avoid turning recursive global lookups into local closure cells.
        function.name = "_source_mapped_generated"
        function.returns = None
        for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
            arg.annotation = None
        for arg in (function.args.vararg, function.args.kwarg):
            if arg is not None:
                arg.annotation = None
        function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
        function.args.kw_defaults = [None if x is None else ast.Constant(None) for x in function.args.kw_defaults]
        freevars = original.__code__.co_freevars
        factory = ast.parse("def _factory(" + ",".join(freevars) + "):\n    pass\n").body[0]
        factory.body = [function, ast.Return(ast.Name(function.name, ast.Load()))]
        namespace = {}
        future_mask = sum(getattr(__future__, name).compiler_flag for name in __future__.all_feature_names)
        flags = original.__code__.co_flags & future_mask
        exec(compile(ast.fix_missing_locations(ast.Module([factory], [])), file + "<source_mapped>", "exec",
                     flags=flags, dont_inherit=True),
             original.__globals__, namespace)
        generated = namespace["_factory"](*(cell.cell_contents for cell in original.__closure__ or ()))
        old, new = original.__code__, generated.__code__
        for name in ("co_freevars", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount"):
            require(getattr(old, name) == getattr(new, name), f"Code contract differs: {stage}/{name}")
        require(old.co_flags & ~inspect.CO_NESTED == new.co_flags & ~inspect.CO_NESTED, "Code flags differ")
        new = new.replace(co_flags=old.co_flags, co_name=old.co_name, co_qualname=old.co_qualname)
        self.contracts[stage] = dict(source_sha256=digest, inverse_ast_equal=True,
                                    freevars=list(freevars), file=file)
        return new

    def enabled(self):
        return self.installed and bool(getattr(self.hooks, "ENABLED", False))

    def call(self, source_id, function, *args, **kwargs):
        with self.region(source_id):
            return function(*args, **kwargs)

    @contextmanager
    def region(self, source_id):
        frame = self.stack.get()
        if frame is None:
            yield
            return
        parent = frame["stack"][-1] if frame["stack"] else None
        # Source IDs disambiguate call sites sharing a human-readable stage.
        path = (parent["node"]["path"] + "/" if parent else "") + source_id
        node = frame["nodes"].setdefault(path, dict(path=path,
            parent=parent["node"]["path"] if parent else None,
            stage=self.sources[source_id]["stage"], source_id=source_id,
            calls=0, errors=0, wall_ns=0, thread_cpu_ns=0,
            exclusive_wall_ns=0, exclusive_thread_cpu_ns=0))
        active = dict(node=node, wall_children=0, cpu_children=0)
        frame["stack"].append(active)
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        failed = True
        try:
            yield
            failed = False
        finally:
            end_cpu, end_wall = time.thread_time_ns(), time.perf_counter_ns()
            frame["stack"].pop()
            dw, dc = end_wall - wall, end_cpu - cpu
            node["calls"] += 1
            node["errors"] += int(failed)
            node["wall_ns"] += dw
            node["thread_cpu_ns"] += dc
            node["exclusive_wall_ns"] += dw - active["wall_children"]
            node["exclusive_thread_cpu_ns"] += dc - active["cpu_children"]
            if parent is not None:
                parent["wall_children"] += dw
                parent["cpu_children"] += dc

    def store_of(self, values):
        obj = values.get("self", values.get("store", values.get("runtime")))
        if hasattr(obj, "value_adapter"):
            return obj
        if hasattr(obj, "store"):
            return obj.store
        store = getattr(self.entry.base.full, "STORE", None)
        if store is not None and getattr(store, "runtime", None) is obj:
            return store
        return None

    @staticmethod
    def work(store):
        if store is None:
            return {}
        result = {"records": len(store.records), "intervals": len(getattr(store, "_node_records", {}))}
        for prefix, values in (("value", getattr(store.value_adapter, "_stats", {})),
                               ("tree", getattr(store, "tree_stats", {})),
                               ("tree_facts", getattr(store, "reclaim_fact_stats", {})),
                               ("information", getattr(store, "information_stats", {}))):
            for key, value in values.items():
                if type(value) is int:
                    result[prefix + "." + key] = value
        return result

    @contextmanager
    def enter(self, source_id, values):
        frame = self.stack.get()
        if frame is not None:
            with self.region(source_id):
                yield
            return
        mw, mc = time.perf_counter_ns(), time.thread_time_ns()
        requests = values.get("requests")
        req = values.get("req", values.get("request"))
        batch = values.get("batch")
        rids = ([str(r.rid) for r in requests] if requests is not None else
                [str(req.rid)] if req is not None else
                [str(r) for r in getattr(batch, "rids", [])])
        rids = list(dict.fromkeys(rids))
        scope = ("control" if any(r.startswith("control_") or r.startswith("warm") for r in rids)
                 else "business" if rids and all(r.startswith("life_") for r in rids) else "external")
        store = self.store_of(values)
        before = self.work(store)
        self.counts["roots"] += 1
        ident = self.counts["roots"]
        operation = self.sources[source_id]["stage"]
        frame = dict(stack=[], nodes={})
        token = self.stack.set(frame)
        row = dict(kind="root", schema_version=1, rank=self.hooks.rank(), pid=os.getpid(),
            root_id=ident, operation=operation, origin=operation, rids=rids, scope=scope,
            business={"business": True, "control": False, "external": None}[scope],
            status="ok", errors=0, first_later="unknown", invalidation_reason="unknown")
        self.counts["metadata_wall_ns"] += time.perf_counter_ns() - mw
        self.counts["metadata_thread_cpu_ns"] += time.thread_time_ns() - mc
        try:
            with self.region(source_id):
                yield
        except BaseException as error:
            row["status"], row["errors"] = "error", 1
            row["error_type"] = type(error).__name__
            self.counts["errors"] += 1
            raise
        finally:
            mw, mc = time.perf_counter_ns(), time.thread_time_ns()
            self.stack.reset(token)
            after = self.work(store)
            row["work_counts"] = dict(before=before, after=after,
                delta={k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()},
                affected_records="unknown")
            row["nodes"] = list(frame["nodes"].values())
            self.rows.append(row)
            self.by_scope[scope] += 1
            self.counts["metadata_wall_ns"] += time.perf_counter_ns() - mw
            self.counts["metadata_thread_cpu_ns"] += time.thread_time_ns() - mc

    def report(self):
        return dict(self.counts, buffered_roots=len(self.rows), by_scope=dict(self.by_scope),
                    source_count=len(self.sources), installed=self.installed)

    def flush(self):
        rank = self.hooks.rank()
        if not self.rows:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        manifest = self.output / f"source_mapped_sources_rank{rank}.json"
        if not manifest.exists():
            manifest.write_text(json.dumps(dict(schema_version=1, rank=rank,
                sources=self.sources, frozen_files=self._source_files,
                contracts=self.contracts, sampling="all instrumented calls"), indent=2) + "\n")
        summary = dict(kind="summary", schema_version=1, rank=rank, pid=os.getpid(),
                       cumulative=True, **self.report())
        path = self.output / f"source_mapped_rank{rank}.jsonl"
        payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in [*self.rows, summary])
        with path.open("a") as stream:
            offset = stream.tell()
            try:
                stream.write(payload)
                stream.flush()
            except BaseException:
                stream.seek(offset)
                stream.truncate()
                raise
        self.counts["flushed_roots"] += len(self.rows)
        self.rows.clear()

    def uninstall(self):
        for fn, old, new in self.codes:
            require(fn.__code__ is new, "Installed code replaced externally")
        require(self.hooks.flush is self._flush, "Flush callback changed")
        for fn, old, _ in reversed(self.codes):
            fn.__code__ = old
        for namespace in self.globals:
            namespace.pop(_HELPER, None)
        self.hooks.flush = self._original_flush
        self.installed = False
        if getattr(self.hooks, "_source_mapped_probe", None) is self:
            del self.hooks._source_mapped_probe

    def install(self):
        from factor_reclaim_value import FactorReclaimValueAdapter as Value
        from cold_tail_value import ColdTailValueAdapter
        from reclaim_candidate_reuse import ReclaimCandidateReuse
        from tree_factor_cache import TreeFullFactorCache as Tree
        import tree_factor_facts as facts
        from native_information_prepare import NativeInformationPrepareMixin as Prepare
        from native_information_tree import NativeInformationTreeMixin as Publish
        from full_factor_cache import FullFactorCache

        targets = [
            (self.entry.base.full.Runtime.prepare_state_only_batch, "runtime.prepare", False, False),
            (Prepare.prepare, "prepare", True, False),
            (FullFactorCache.restore, "restore", False, False),
            (ReclaimCandidateReuse.maintain, "candidate.maintain", True, True),
            (ReclaimCandidateReuse._proof, "candidate.proof_body", False, True),
            (ReclaimCandidateReuse._eligible, "candidate.eligible_body", False, True),
            (ReclaimCandidateReuse.selected, "candidate.selected", True, False),
            (Value._registrations, "value.registrations", False, True),
            (Value._capture_snapshot_body, "value.snapshot", True, False),
            (Value._ready_positions, "value.ready_positions", True, False),
            (Value._capture_records, "value.records", False, False),
            (Value._refresh, "value.refresh", True, False),
            (ColdTailValueAdapter.refresh, "value.cold_refresh", False, False),
            (facts._build_tree_factor_facts, "tree.build", False, True),
            (facts._reuse_transaction_topology, "tree.reuse", False, True),
            (Publish.publish_from_insert, "publish", True, False),
            (Publish._information_finalize_insert_match, "publish.finalize_body", True, False),
            (Tree._new_interval, "publish.new_interval_body", True, False),
            (Tree._slice_owner, "factor.slice_owner_body", True, False),
            (Tree._descriptor, "factor.descriptor_body", True, False),
        ]
        prepared, namespaces = [], {}
        for function, stage, calls, loops in targets:
            if id(function) in {id(item[0]) for item in prepared}:
                continue
            code = self.compile(function, stage, calls=calls, loops=loops)
            prepared.append((function, function.__code__, code))
            namespaces[id(function.__globals__)] = function.__globals__
        require(all(_HELPER not in ns for ns in namespaces.values()), "Probe helper collision")
        def flush():
            self._original_flush()
            self.flush()
        self._flush = flush
        try:
            for namespace in namespaces.values():
                namespace[_HELPER] = self
                self.globals.append(namespace)
            for fn, old, new in prepared:
                fn.__code__ = new
                self.codes.append((fn, old, new))
            self.hooks.flush = flush
            self.hooks._source_mapped_probe = self
            self.installed = True
        except BaseException:
            for fn, old, _ in reversed(self.codes):
                fn.__code__ = old
            for namespace in self.globals:
                namespace.pop(_HELPER, None)
            raise
        return self


def require(condition, message):
    if not condition:
        raise ValueError(message)


def install(entry):
    hooks = entry.base.budget.hooks
    previous = getattr(hooks, "_source_mapped_probe", None)
    if previous is not None:
        return previous
    return SourceMappedProbe(entry).install()
