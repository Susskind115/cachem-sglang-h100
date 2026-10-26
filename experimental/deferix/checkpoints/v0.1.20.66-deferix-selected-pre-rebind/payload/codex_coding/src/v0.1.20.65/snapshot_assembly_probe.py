"""Diagnostic-only outer regions and constant-time assembly work receipts.

No per-record clocks, constructor wrappers, token comparisons or retained
record registry. Existing source-mapped trees account inclusive/exclusive time.
"""

import ast
import __future__
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import hashlib
import inspect
import json
import textwrap
import time

import source_mapped_management_probe as base
from native_sequence_phase_probe import NativeSequencePhaseProbe


CUSTOM = {"tree.build", "value.snapshot", "value.refresh", "assembly.records",
          "assembly.group_rows", "assembly.calculate_group_rows", "assembly.tree_capture",
          "assembly.event"}


def _call(method, *args):
    return base._expr(method, *args)


class AssemblyProbe(NativeSequencePhaseProbe):
    def __init__(self, entry):
        super().__init__(entry)
        self.assembly_rows = []
        self.pending_events = Counter()
        self.capture_id = 0
        self.last_transaction = None
        self.assembly_counts = Counter()
        self.assembly_context = ContextVar("assembly_context", default={})

    @contextmanager
    def enter(self, source_id, values):
        token = None
        if self.stack.get() is None:
            requests, batch = values.get("requests"), values.get("batch")
            req = values.get("req", values.get("request"))
            rids = ([str(r.rid) for r in requests] if requests is not None else
                    [str(req.rid)] if req is not None else [str(r) for r in getattr(batch, "rids", ())])
            scope = "business" if rids and all(r.startswith("life_") for r in rids) else "control" if rids else "external"
            token = self.assembly_context.set(dict(rids=rids, scope=scope, operation=self.sources[source_id]["stage"]))
        try:
            with super().enter(source_id, values):
                yield
        finally:
            if token is not None:
                self.assembly_context.reset(token)

    def call(self, source_id, function, *args, **kwargs):
        result = super().call(source_id, function, *args, **kwargs)
        stage = self.sources[source_id]["stage"]
        if result is not None and stage in ("snapshot.group_rows", "group.calculate"):
            self.note("group_end", dict(result=result, stage=stage))
        return result

    def note(self, label, values):
        if not self.enabled():
            return
        started = time.perf_counter_ns()
        try:
            row = dict(kind=label, capture_id=self.capture_id, rank=self.hooks.rank())
            row.update(self.assembly_context.get())
            if label == "event":
                self.pending_events[str(values["event"])] += 1
                return
            if label == "tree_capture_start":
                self.prior_dynamic_facts = values["self"]._previous_facts
                return
            if label == "capture_start":
                self.capture_id += 1
                adapter = values["self"]
                transaction = adapter.store._reclaim_tree_facts
                events = dict(self.pending_events)
                self.pending_events.clear()
                category = ("first" if self.capture_id == 1 else "split_publish" if
                            events.get("split") or events.get("new_interval") else
                            "withdraw" if events.get("withdraw") else "no_geometry_event")
                row.update(capture_id=self.capture_id, events=events, category=category,
                           scope_first=transaction is not self.last_transaction,
                           live_records=len(adapter.store._node_records))
                self.last_transaction = transaction
                frame = self.stack.get()
                self.active_category = category
                self.capture_counts_before = dict(adapter._stats)
            elif label == "tree_end":
                facts = values["result"]
                saved = values["saved"]
                local = values["local_seed"]
                row.update(mode="local" if local is not None else "reuse" if saved is not None else "full",
                           input_records=len(values["records"]), live_edges=len(values["needed"]) if saved is not None else len(facts._edges),
                           output_edges=len(facts._edges), dynamic_record_objects=len(facts._records),
                           owner_checks=len(values["owners"]), static_payload_reuses=values["local_hits"] if local is not None else
                           len(values["needed"]) if saved is not None else 0,
                           static_record_objects=values["misses"], static_edge_tokens=values["local_rebuilt_tokens"] if local is not None else
                           0 if saved is not None else facts.rebuilt_tokens,
                           edge_wrappers=0 if saved is not None else len(facts._edges),
                           source_stop_buckets=len(facts._records_by_stop))
            elif label == "tree_capture_end":
                transaction, facts = values["self"], values["facts"]
                if facts is None:
                    row.update(mode="unsupported")
                else:
                    row.update(mode="withdraw" if transaction._delta_reused else "local" if transaction._local_static_reused
                               else "reuse" if transaction._reused else "full",
                               record_outputs=len(facts._records), edge_outputs=len(facts._edges),
                               dynamic_record_objects=0 if transaction._delta_reused else len(facts._records))
                    previous = getattr(self, "prior_dynamic_facts", None)
                    row["dynamic_comparison"] = "same_transaction_previous_capture" if previous is not None else "unknown_cross_scope"
                    if previous is not None:
                        changed = new = unchanged = 0
                        for key, fact in facts._records.items():
                            old = previous._records.get(key)
                            if old is None or old.record is not fact.record:
                                new += 1
                                continue
                            edge, old_edge = facts._edges[fact.edge], previous._edges[old.edge]
                            same = ((fact.valid, fact.identity, fact.evidence, edge.start, edge.stop)
                                    == (old.valid, old.identity, old.evidence, old_edge.start, old_edge.stop))
                            unchanged += same
                            changed += not same
                        row.update(dynamic_values_unchanged=unchanged, dynamic_values_changed=changed, dynamic_values_new=new)
                    self.prior_dynamic_facts = None
            elif label == "capture_end":
                adapter, snapshot = values["self"], values["snapshot"]
                before = getattr(self, "capture_counts_before", {})
                selected = ("reclaim_reuse_group_hits", "reclaim_reuse_group_misses", "reclaim_reuse_groups_rebuilt",
                    "reclaim_record_snapshot_reuses", "reclaim_record_snapshot_builds", "records_capture_visits",
                    "records_static_checks", "records_dynamic_checks", "records_full_scan_visits", "records_output_records")
                delta = {key: adapter._stats.get(key, 0) - before.get(key, 0) for key in selected}
                delta.update({key: value - before.get(key, 0) for key, value in adapter._stats.items()
                              if key.startswith("reclaim_reuse_group_miss_")})
                row.update(category=getattr(self, "active_category", "unknown"), records=len(snapshot.records),
                           output_row_containers=len(values["indexed"]), logical_demand_rows=values["rows"],
                           output_groups=len(adapter._demand), counters=delta)
            elif label == "group_end":
                result = values["result"]
                row.update(stage=values["stage"], cost_rows=len(result.rows), mass_rows=len(result.masses))
            else:
                return
            frame = self.stack.get()
            if frame and frame["stack"]:
                row["phase_path"] = frame["stack"][-1]["node"]["path"]
            self.assembly_rows.append(row)
        except Exception:
            self.assembly_counts["errors"] += 1
        finally:
            self.assembly_counts["metadata_ns"] += time.perf_counter_ns() - started

    def compile(self, original, stage, *, calls=True, loops=False):
        if stage not in CUSTOM:
            return super().compile(original, stage, calls=calls, loops=loops)
        source_lines, first = inspect.getsourcelines(original.__code__)
        file = str(inspect.getsourcefile(original))
        source = textwrap.dedent("".join(source_lines))
        self._source_files[file] = hashlib.sha256(__import__("pathlib").Path(file).read_bytes()).hexdigest()
        self._source_lines[file] = __import__("pathlib").Path(file).read_text().splitlines(keepends=True)
        digest = hashlib.sha256(source.encode()).hexdigest()
        module = ast.parse(source)
        function = module.body[0]
        function.decorator_list = []
        unmodified = copy.deepcopy(function)
        outer_id = self.source(original, function, stage, first, file, digest)
        owner = self
        labels = dict(base.CALL_STAGES)
        labels.pop("tuple", None)
        labels.update({"self._capture_records_body": "records.body", "calculate_group_rows": "group.calculate"})

        def note(label):
            return ast.Expr(_call("note", ast.Constant(label), ast.Call(ast.Name("locals", ast.Load()), [], [])))

        class Regions(ast.NodeTransformer):
            depth = 0
            def visit_Call(self, node):
                label = labels.get(ast.unparse(node.func)) if calls else None
                self.generic_visit(node)
                if label is None:
                    return node
                sid = owner.source(original, node, label, first, file, digest)
                return ast.copy_location(ast.Call(ast.Attribute(ast.Name(base._HELPER, ast.Load()), "call", ast.Load()),
                    [ast.Constant(sid), node.func, *node.args], node.keywords), node)
            def visit_For(self, node):
                outer = self.depth == 0
                mass_loop = stage == "value.snapshot" and ast.unparse(node.iter) == "result.masses"
                self.depth += 1
                self.generic_visit(node)
                self.depth -= 1
                if not mass_loop and (not outer or not loops):
                    return node
                label = "assembly.mass_accounting" if mass_loop else stage + ".loop." + ast.unparse(node.target).replace(" ", "")
                sid = owner.source(original, node, label, first, file, digest)
                return ast.copy_location(ast.With([ast.withitem(_call("region", ast.Constant(sid)), None)], [node]), node)
            def visit_If(self, node):
                distribution = stage == "value.snapshot" and ast.unparse(node.test) == "result.rows"
                self.generic_visit(node)
                if distribution:
                    sid = owner.source(original, node, "assembly.winner_distribution", first, file, digest)
                    return ast.copy_location(ast.With([ast.withitem(_call("region", ast.Constant(sid)), None)], [node]), node)
                return node
            def visit_Assign(self, node):
                target = ast.unparse(node.targets[0])
                label = None
                if stage == "value.snapshot":
                    if target == "indexed": label = "assembly.dense_lists"
                    if target == "snapshot": label = "assembly.snapshot_freeze"
                elif stage == "value.refresh" and target == "self._indices": label = "assembly.record_index"
                elif stage == "tree.build":
                    if target == "frozen_edges": label = "assembly.edges_freeze"
                    if target == "_transaction._topology": label = "assembly.topology_freeze"
                    if target == "result": label = "assembly.facts_freeze"
                self.generic_visit(node)
                if label is None:
                    return node
                sid = owner.source(original, node, label, first, file, digest)
                return ast.copy_location(ast.With([ast.withitem(_call("region", ast.Constant(sid)), None)], [node]), node)
            def visit_Return(self, node):
                label = None
                if stage == "tree.build" and isinstance(node.value, ast.Name) and node.value.id == "result": label = "tree_end"
                if stage == "assembly.tree_capture" and isinstance(node.value, ast.Name) and node.value.id == "facts": label = "tree_capture_end"
                if stage == "value.snapshot" and isinstance(node.value, ast.Name) and node.value.id == "snapshot": label = "capture_end"
                self.generic_visit(node)
                if stage == "assembly.calculate_group_rows" and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "GroupRows":
                    sid = owner.source(original, node, "assembly.group_freeze", first, file, digest)
                    return ast.copy_location(ast.With([ast.withitem(_call("region", ast.Constant(sid)), None)], [node]), node)
                return [note(label), node] if label else node

        modified = Regions().visit(copy.deepcopy(function))
        if stage == "value.snapshot": modified.body.insert(0, note("capture_start"))
        if stage == "assembly.event": modified.body.insert(0, note("event"))
        if stage == "assembly.tree_capture": modified.body.insert(0, note("tree_capture_start"))

        class Undo(ast.NodeTransformer):
            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == base._HELPER and node.func.attr == "call":
                    return ast.copy_location(ast.Call(node.args[1], node.args[2:], node.keywords), node)
                return node
            def visit_Expr(self, node):
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == base._HELPER and node.value.func.attr == "note":
                    return None
                return self.generic_visit(node)
            def visit_With(self, node):
                call = node.items[0].context_expr
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == base._HELPER:
                    return [self.visit(item) for item in node.body]
                return self.generic_visit(node)
        inverse = Undo().visit(copy.deepcopy(modified))
        base.require(ast.dump(inverse, include_attributes=False) == ast.dump(unmodified, include_attributes=False), "Assembly inverse differs: " + stage)
        context = (_call("region", ast.Constant(outer_id)) if stage == "assembly.event" else
                   _call("enter", ast.Constant(outer_id), ast.Call(ast.Name("locals", ast.Load()), [], [])))
        function.body = [ast.If(ast.UnaryOp(ast.Not(), _call("enabled")), unmodified.body,
            [ast.With([ast.withitem(context, None)], modified.body)])]
        function.name = "_source_mapped_generated"
        function.returns = None
        for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs): arg.annotation = None
        for arg in (function.args.vararg, function.args.kwarg):
            if arg is not None: arg.annotation = None
        function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
        function.args.kw_defaults = [None if item is None else ast.Constant(None) for item in function.args.kw_defaults]
        freevars = original.__code__.co_freevars
        factory = ast.parse("def _factory(" + ",".join(freevars) + "):\n    pass\n").body[0]
        factory.body = [function, ast.Return(ast.Name(function.name, ast.Load()))]
        namespace = {}
        mask = sum(getattr(__future__, name).compiler_flag for name in __future__.all_feature_names)
        exec(compile(ast.fix_missing_locations(ast.Module([factory], [])), file + "<source_mapped>", "exec", flags=original.__code__.co_flags & mask, dont_inherit=True), original.__globals__, namespace)
        generated = namespace["_factory"](*(cell.cell_contents for cell in original.__closure__ or ()))
        old, new = original.__code__, generated.__code__
        for name in ("co_freevars", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount"):
            base.require(getattr(old, name) == getattr(new, name), "Code contract: " + stage + "/" + name)
        base.require(old.co_flags & ~inspect.CO_NESTED == new.co_flags & ~inspect.CO_NESTED, "Code flags")
        self.contracts[stage] = dict(source_sha256=digest, inverse_ast_equal=True, file=file, freevars=list(freevars))
        return new.replace(co_flags=old.co_flags, co_name=old.co_name, co_qualname=old.co_qualname)

    def install(self):
        from factor_reclaim_value import FactorReclaimValueAdapter
        from reclaim_group_reuse import ReclaimGroupReuse, calculate_group_rows
        from reclaim_tree_facts import TransactionTreeFacts
        from tree_factor_cache import TreeFullFactorCache
        super().install()
        try:
            for function, stage, calls, loops in (
                (FactorReclaimValueAdapter._capture_records_body, "assembly.records", False, True),
                (ReclaimGroupReuse.group_rows, "assembly.group_rows", True, False),
                (calculate_group_rows, "assembly.calculate_group_rows", False, True),
                (TransactionTreeFacts.capture, "assembly.tree_capture", False, False),
                (TreeFullFactorCache._frontier_event, "assembly.event", False, False),
            ):
                old = function.__code__
                code = self.compile(function, stage, calls=calls, loops=loops)
                namespace = function.__globals__
                if base._HELPER not in namespace:
                    namespace[base._HELPER] = self
                    self.globals.append(namespace)
                else:
                    base.require(namespace[base._HELPER] is self, "Helper collision")
                function.__code__ = code
                self.codes.append((function, old, code))
            return self
        except BaseException:
            self.uninstall()
            raise

    def flush(self):
        super().flush()
        if not self.assembly_rows:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / f"assembly_rank{self.hooks.rank()}.jsonl").open("a") as stream:
            for row in self.assembly_rows:
                stream.write(json.dumps(row) + "\n")
        self.assembly_rows.clear()

    def report(self):
        return dict(super().report(), assembly=dict(self.assembly_counts), assembly_captures=self.capture_id)


def install(entry):
    if getattr(entry.base.budget.hooks, "_source_mapped_probe", None) is not None:
        raise ValueError("Install only one source probe")
    return AssemblyProbe(entry).install()
