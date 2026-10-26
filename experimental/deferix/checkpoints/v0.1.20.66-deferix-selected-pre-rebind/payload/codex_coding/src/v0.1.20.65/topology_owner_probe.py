"""Opt-in CPU-only owner/topology diagnostics for the .62 builder.

Call install(entry) AFTER the other profiling installers. Installation records
history even outside hooks.ENABLED windows; importing this module does nothing.
JSONL v1 kinds: mutation, topology_saved, reuse_attempt, builder, summary.
Object IDs are process-local receipts, not content identities. No token content,
hash, tensor data, matching API, or production validity decision is inspected.
Uninstall in reverse installation order. Buffered output is written by hooks.flush.

Timing is observational: measured diagnostic intervals are subtracted once from
inclusive builder clocks. Sum exclusive_normal_ns, never nested inclusive clocks.
Python dispatch/timer cost and other installed profilers remain in normal_ns;
subtraction cannot reconstruct uninstrumented performance or remove cache effects.
"""

import ast
from collections import Counter
from contextvars import ContextVar
import functools
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType
from weakref import WeakKeyDictionary


SCHEMA_VERSION = 1
_HELPER = "_topology_owner_runtime_65"
LIMITATIONS = [
    "CPU metadata only; token content equivalence is unknown",
    "new_to_saved_partition does not prove node creation",
    "mutation association is temporal evidence, not proof of causation",
    "normal clocks retain timer/dispatch and other profiler overhead",
    "sum exclusive_normal_ns only; inclusive nested clocks overlap",
    "history starts at install; direct unwrapped writes have unknown origin",
    "object IDs are process-local and can be reused after object destruction",
]


def _oid(value):
    return None if value is None else id(value)


def _scalar(value):
    return value if type(value) in (str, int, bool, float, type(None)) else "unknown"


def _binding(value):
    return dict(object_id=_oid(value), **{
        key: _scalar(getattr(value, key, None)) for key in
        ("group", "source", "stop", "generation", "source_generation")})


def _record(record):
    ref = getattr(record, "ref", None)
    pages = getattr(ref, "pages", None)
    # Read only an existing CPU page tuple, never a tensor or token sequence.
    page_values = ([{key: _scalar(getattr(page, key, None)) for key in
                     ("namespace", "source_token_length", "page_index", "generation")}
                    if type(page) is not int else page for page in pages]
                   if type(pages) is tuple else "unknown")
    return dict(record_id=id(record), node_id=_scalar(getattr(record, "node_id", None)),
        node_object=_oid(getattr(record, "node", None)),
        group=_scalar(getattr(record, "group", None)),
        tokens_object=_oid(getattr(record, "tokens", None)),
        edge_receipt_object=_oid(getattr(record, "_tree_edge_key", None)),
        endpoint_object=_oid(getattr(ref, "stop", None)),
        binding=_binding(getattr(record, "binding", None)),
        ref_object=_oid(ref), pages=page_values,
        **{key: _scalar(getattr(record, key, None)) for key in
           ("valid", "generation", "readers", "span_start", "span_stop")})


def _node(node):
    key = getattr(node, "key", None)
    return dict(node_object=id(node), node_id=_scalar(getattr(node, "id", None)),
        parent_object=_oid(getattr(node, "parent", None)), key_object=_oid(key),
        edge_length=None if key is None else len(key),
        namespace=_scalar(getattr(key, "extra_key", None)),
        is_bigram=_scalar(getattr(key, "is_bigram", None)))


def _snapshot(store, saved=None):
    owners = {str(key): _record(record) for key, record in store._node_records.items()}
    nodes = {}
    pending = [record.node for record in store._node_records.values()]
    if saved is not None:
        pending.extend(saved.nodes)
    for node in pending:
        while node is not None and str(id(node)) not in nodes:
            nodes[str(id(node))] = _node(node)
            node = node.parent
    tree = next((r.tree for r in store._node_records.values()), None)
    core = getattr(tree, "tree_core", getattr(saved, "core", None))
    arena = getattr(core, "_node_arena", None)
    all_nodes = ({str(id(node)): _node(node) for node in arena.values()}
                 if isinstance(arena, dict) else None)
    return dict(owners=owners, nodes=nodes, core_id=_oid(core), arena_nodes=all_nodes)


def _delta(before, after):
    return [dict(key=key, before=before.get(key), after=after.get(key))
            for key in sorted(before.keys() | after.keys())
            if before.get(key) != after.get(key)]


def _trampoline(function, target):
    """Preserve function identity, signature/defaults and existing bound aliases."""
    code = function.__code__
    names = code.co_varnames
    n, k = code.co_argcount, code.co_kwonlyargcount
    pos = [ast.arg(name) for name in names[:n]]
    cursor = n + k
    var = names[cursor] if code.co_flags & 4 else None
    cursor += bool(var)
    kw = names[cursor] if code.co_flags & 8 else None
    arguments = ast.arguments(pos[:code.co_posonlyargcount], pos[code.co_posonlyargcount:],
        ast.arg(var) if var else None, [ast.arg(name) for name in names[n:n+k]],
        [None] * k, ast.arg(kw) if kw else None, [])
    args = [ast.Name(name, ast.Load()) for name in names[:n]]
    if var:
        args.append(ast.Starred(ast.Name(var, ast.Load()), ast.Load()))
    keywords = [ast.keyword(name, ast.Name(name, ast.Load())) for name in names[n:n+k]]
    if kw:
        keywords.append(ast.keyword(None, ast.Name(kw, ast.Load())))
    call = ast.Call(ast.Attribute(ast.Name(_HELPER, ast.Load()), "invoke", ast.Load()),
                    [ast.Constant(target), *args], keywords)
    body = [ast.Return(call)]
    if code.co_freevars:
        body.insert(0, ast.If(ast.Constant(False), [ast.Expr(ast.Tuple(
            [ast.Name(name, ast.Load()) for name in code.co_freevars], ast.Load()))], []))
    function_ast = ast.FunctionDef("_wrapped", arguments, body, [])
    factory = ast.parse("def _factory(" + ",".join(code.co_freevars) + "):\n    pass\n").body[0]
    factory.body = [function_ast, ast.Return(ast.Name("_wrapped", ast.Load()))]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module([factory], [])), __file__, "exec"),
         function.__globals__, namespace)
    generated = namespace["_factory"](*(cell.cell_contents for cell in function.__closure__ or ()))
    if generated.__code__.co_freevars != code.co_freevars:
        raise ValueError("Probe closure contract changed")
    return generated.__code__.replace(co_name=code.co_name, co_qualname=code.co_qualname)


class TopologyOwnerProbe:
    def __init__(self, entry):
        self.entry, self.hooks = entry, entry.base.budget.hooks
        self.output = Path(os.environ["LIFECYCLE_OUTPUT"]).resolve()
        self.rows, self.targets, self.codes, self.namespaces = [], [], [], []
        self.counts, self.overhead = Counter(), Counter()
        self.seq = 0
        self.stack = ContextVar("topology_owner_stack", default=())
        self.context = ContextVar("topology_owner_context", default=None)
        self.states, self.history, self.last_saved = WeakKeyDictionary(), WeakKeyDictionary(), WeakKeyDictionary()
        self.installed = False

    def tick(self):
        self.seq += 1
        return self.seq

    def clocks(self):
        return self.clock.perf_counter_ns(), self.clock.thread_time_ns()

    def diagnostic(self, function, *args):
        # Diagnostic calls never wrap business calls: these intervals are disjoint.
        wall, cpu = self.clocks()
        try:
            return function(*args)
        except Exception as error:
            self.counts["diagnostic_errors"] += 1
            self.counts["diagnostic_error_" + type(error).__name__] += 1
            return None
        finally:
            ew, ec = self.clocks()
            self.overhead["wall_ns"] += ew - wall
            self.overhead["thread_cpu_ns"] += ec - cpu

    def current_context(self):
        result = dict(rids=[], phase="unknown", scope="unknown", business=None,
                      capture_id=None, prepare_id=None, lifecycle_id=None)
        stack = getattr(self.hooks, "STACK", None)
        frames = stack.get() if stack is not None else ()
        if frames:
            frame = frames[-1]
            result.update(rids=list(frame.get("rids", ())), phase=frame.get("name", "unknown"),
                          lifecycle_id=frame.get("id"))
        own = self.context.get()
        if own is not None:
            result.update(own)
        management = getattr(self.hooks, "_management_detail_probe", None)
        if management is not None:
            prepare = management.prepare_context.get()
            if prepare is not None:
                result.update(rids=list(prepare["rids"]), scope=prepare["scope"],
                              prepare_id=prepare["prepare_id"])
        module = sys.modules.get("management_detail_probe")
        receipt = module.current_capture_context() if module is not None else None
        if receipt:
            result.update(receipt)
        rids = result["rids"]
        if result["scope"] in ("control", "control_prepare"):
            result.update(scope="control", business=False)
        elif result["scope"] == "business_prepare":
            result.update(scope="business", business=True)
        elif rids:
            scope = ("control" if any(r.startswith(("control_", "warm")) for r in rids)
                     else "business" if all(r.startswith("life_") for r in rids) else "external")
            result.update(scope=scope, business={"control": False, "business": True, "external": None}[scope])
        result["hooks_enabled"] = bool(getattr(self.hooks, "ENABLED", False))
        return result

    def row(self, kind, **fields):
        row = dict(schema_version=1, kind=kind, seq=self.tick(), rank=self.hooks.rank(),
                   pid=os.getpid(), context=self.current_context(), **fields)
        self.rows.append(row)
        self.counts[kind] += 1
        return row

    def window(self, store, saved_seq):
        events = [event for event in (*self.history.get(store, ()), *self.history.get(self, ()))
                  if event["seq"] > (saved_seq or 0) or (event.get("end_seq") or self.seq) > (saved_seq or 0)]
        return dict(after_seq=saved_seq, through_seq=self.seq,
            mutation_seqs=[event["seq"] for event in events],
            counts=dict(Counter(event["operation"] for event in events)),
            completeness="observed_wrapped_entries_since_save" if saved_seq else "unknown_before_install",
            unattributed_mutation_seqs=[e["seq"] for e in events if e["store_id"] is None],
            unwrapped_writes="unknown")

    def store_of(self, values):
        obj = values.get("store", values.get("self"))
        if hasattr(obj, "_node_records"):
            return obj
        store = getattr(self.entry.base.full, "STORE", None)
        if store is not None and (getattr(store, "runtime", None) is obj or
                                  any(record.tree is obj or getattr(record.tree, "tree_core", None) is obj
                                      for record in store._node_records.values())):
            return store
        return None

    def begin(self, mode, operation, values):
        if mode == "context":
            requests = values.get("requests")
            batch = values.get("batch", values.get("forward_batch"))
            req = values.get("req")
            rids = ([str(req.rid) for req in requests] if requests is not None else
                    [str(req.rid)] if req is not None else
                    [str(rid) for rid in getattr(batch, "rids", ())]
                    or [str(r.rid) for r in getattr(batch, "reqs", ())])
            old = self.current_context()
            return self.context.set(dict(rids=rids or old["rids"], phase=operation))
        store = self.store_of(values)
        if mode == "mutation":
            active = self.stack.get()
            row = self.row("mutation", operation=operation,
                parent_seq=active[-1]["row"]["seq"] if active else None,
                depth=len(active), start_ns=self.clocks()[0], end_ns=None, end_seq=None,
                status="running", store_id=_oid(store), inputs={key: _scalar(value)
                    for key, value in values.items() if key in ("node_id", "split_len", "group")}, output=None)
            for key in ("record", "new_parent", "child", "node", "binding"):
                obj = values.get(key)
                if obj is not None:
                    row["inputs"][key] = (_record(obj) if key == "record" else
                                             _binding(obj) if key == "binding" else _node(obj))
            # Record all entries, including tree-only events outside a store/root.
            self.history.setdefault(store if store is not None else self, []).append(row)
            return row
        if mode == "builder":
            transaction = values.get("_transaction")
            old = self.states.get(transaction) if transaction is not None else None
            return self.row("builder", store_id=_oid(store), transaction_id=_oid(transaction),
                            topology_id=old["topology_id"] if old else None)
        if mode == "reuse":
            saved = values["saved"]
            state = next((s for s in self.states.values() if s["object_id"] == id(saved)), None)
            if state is None:
                retained = self.last_saved.get(store)
                if retained is not None and retained["object_id"] == id(saved):
                    state = retained
            return dict(saved=saved, state=state, store=store)

    def finish(self, mode, operation, values, receipt, result, error):
        if mode == "context":
            if receipt is not None:
                self.context.reset(receipt)
        elif mode == "mutation" and receipt is not None:
            receipt.update(end_ns=self.clocks()[0], end_seq=self.tick(),
                status="error" if error else "ok", error_type=type(error).__name__ if error else None,
                output=_record(result) if hasattr(result, "node_id") else _scalar(result))
        elif mode == "builder" and receipt is not None:
            receipt.update(status="error" if error else "ok", supported=result is not None)
            store, transaction = values["store"], values.get("_transaction")
            saved = getattr(transaction, "_topology", None)
            if error is None and result is not None and saved is not None:
                previous = self.states.get(transaction) or self.last_saved.get(store)
                row = self.row("topology_saved", topology_id=self.counts["topology_saved"] + 1,
                    store_id=id(store), transaction_id=id(transaction), snapshot=_snapshot(store, saved),
                    event_window=self.window(store, previous["saved_seq"] if previous else None))
                state = dict(object_id=id(saved), topology_id=row["topology_id"],
                             saved_seq=row["seq"], snapshot=row["snapshot"])
                self.states[transaction] = state
                self.last_saved[store] = state
                receipt["saved_topology_id"] = row["topology_id"]
        elif mode == "reuse" and receipt is not None:
            self.reuse_output(receipt, result, error)

    def reuse_output(self, receipt, reason, error):
        state, store = receipt["state"], receipt["store"]
        row = self.row("reuse_attempt", reason=reason, status="error" if error else "ok",
            topology_id=state["topology_id"] if state else None,
            saved_seq=state["saved_seq"] if state else None,
            owner_diff=None, static_diff=None, dynamic_diff=None,
            event_window=self.window(store, state["saved_seq"] if state else None))
        row["builder_seq"] = next((f["row"]["seq"] for f in reversed(self.stack.get())
                                   if f["mode"] == "builder"), None)
        if state is None:
            row.update(owner_diff="unknown", static_diff="unknown", dynamic_diff="unknown")
            return
        before, after = state["snapshot"], _snapshot(store)
        old, new = before["owners"], after["owners"]
        common = old.keys() & new.keys()
        row["owner_diff"] = dict(
            added=[new[key] for key in sorted(new.keys() - old.keys())],
            removed=[old[key] for key in sorted(old.keys() - new.keys())],
            replaced=[dict(node_id=key, before=old[key], after=new[key]) for key in sorted(common)
                      if old[key]["record_id"] != new[key]["record_id"]],
            binding_changed=[dict(node_id=key, before=old[key]["binding"], after=new[key]["binding"])
                             for key in sorted(common) if old[key]["binding"] != new[key]["binding"]])
        nodes_old, nodes_new = before["nodes"], after["nodes"]
        arena_old, arena_new = before.get("arena_nodes"), after.get("arena_nodes")
        if arena_old is not None and arena_new is not None and before["core_id"] == after["core_id"]:
            # Check relevant current paths against the old native arena, not
            # merely against the old owner partition.
            comparison_old = arena_old
            known_arena = True
        else:
            comparison_old = nodes_old
            known_arena = False
        shared = comparison_old.keys() & nodes_new.keys()
        structural = ("node_id", "parent_object", "edge_length", "namespace", "is_bigram")
        changed = [dict(node_object=key, before=comparison_old[key], after=nodes_new[key])
                   for key in sorted(shared)
                   if any(comparison_old[key][field] != nodes_new[key][field] for field in structural)]
        added = [nodes_new[key] for key in sorted(nodes_new.keys() - nodes_old.keys())]
        created = [nodes_new[key] for key in sorted(nodes_new.keys() - comparison_old.keys())]
        status = "changed" if changed or (known_arena and created) else "unknown" if created else "unchanged"
        row["static_diff"] = dict(status=status,
            topology_changed=True if status == "changed" else "unknown" if status == "unknown" else False,
            added_nodes=added, new_to_saved_partition=added,
            native_arena_compared=known_arena, newly_created_relevant_nodes=created if known_arena else "unknown",
            existing_nodes_new_to_partition=[n for n in added if str(n["node_object"]) in comparison_old],
            removed_from_live_closure=[nodes_old[key] for key in sorted(nodes_old.keys() - nodes_new.keys())],
            changed_nodes=changed, content_status="unknown_no_token_scan",
            actual_topology_event=True if changed else "unknown",
            key_identity_changes=[dict(before=comparison_old[key], after=nodes_new[key])
                                  for key in sorted(shared)
                                  if comparison_old[key]["key_object"] != nodes_new[key]["key_object"]])
        fields = ("binding", "ref_object", "pages", "valid", "generation", "readers", "span_start", "span_stop")
        row["dynamic_diff"] = dict(changed_records=[dict(node_id=key,
            fields=_delta({field: old[key][field] for field in fields},
                          {field: new[key][field] for field in fields}))
            for key in sorted(common) if any(old[key][field] != new[key][field] for field in fields)])

    def invoke(self, target, *args, **kwargs):
        original, mode, operation, names = self.targets[target]
        values = dict(zip(names, args))
        values.update(kwargs)
        mutation_context = None
        if mode == "mutation" and getattr(values.get("req"), "rid", None) is not None:
            req = values["req"]
            context = dict(rids=[str(req.rid)], phase=operation)
            custom = getattr(getattr(req, "sampling_params", None), "custom_params", None) or {}
            if custom.get("lifecycle_control"):
                context.update(scope="control", business=False)
            mutation_context = self.diagnostic(self.context.set, context)
        receipt = self.diagnostic(self.begin, mode, operation, values)
        active = self.stack.get()
        frame = dict(row=receipt if isinstance(receipt, dict) and "seq" in receipt else {"seq": None},
                     mode=mode, children=Counter())
        token = self.stack.set((*active, frame))
        before = dict(self.overhead)
        wall, cpu = self.clocks()
        result, error = None, None
        try:
            result = original(*args, **kwargs)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            ew, ec = self.clocks()
            self.stack.reset(token)
            timing = {}
            for clock, elapsed in (("wall_ns", ew-wall), ("thread_cpu_ns", ec-cpu)):
                probe = self.overhead[clock] - before.get(clock, 0)
                normal = elapsed - probe
                timing[clock] = dict(raw_ns=elapsed, probe_ns=probe, normal_ns=normal,
                                     exclusive_normal_ns=normal-frame["children"][clock])
                # Only nested builder envelopes participate in builder exclusivity.
                if mode == "builder":
                    parent = next((f for f in reversed(active) if f["mode"] == "builder"), None)
                    if parent is not None:
                        parent["children"][clock] += normal
            self.diagnostic(self.finish, mode, operation, values, receipt, result, error)
            if mode == "builder" and receipt is not None:
                receipt["timing"] = timing
            if mutation_context is not None:
                self.diagnostic(self.context.reset, mutation_context)

    def report(self):
        return dict(schema_version=1, installed=self.installed, counts=dict(self.counts),
                    buffered_rows=len(self.rows), probe_overhead=dict(self.overhead),
                    history_policy="all calls after install including hooks.ENABLED=false",
                    limitations=list(LIMITATIONS))

    def flush(self):
        if not self.rows:
            return
        summary = dict(kind="summary", seq=self.tick(), rank=self.hooks.rank(),
                       pid=os.getpid(), context=self.current_context(), cumulative=True, **self.report())
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f"topology_owner_rank{self.hooks.rank()}.jsonl"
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
        self.counts["flushed_rows"] += len(self.rows)
        self.rows.clear()

    def install(self):
        import tree_factor_facts as facts
        from tree_factor_cache import TreeFullFactorCache as Tree
        from full_factor_cache import FullFactorCache
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

        self.clock = getattr(self.hooks, "time", time)
        targets = [(facts._build_tree_factor_facts, "builder", "tree.build"),
                   (facts._reuse_transaction_topology, "reuse", "tree.reuse")]
        for owner, name, mode in [
            (Tree, "prepare", "context"), (FullFactorCache, "restore", "context"),
            (Tree, "publish", "context"),
            (Tree, "publish", "mutation"), (Tree, "_new_interval", "mutation"),
            (Tree, "on_node_split", "mutation"), (Tree, "_withdraw", "mutation"),
            (Tree, "_bind", "mutation"),
            (UnifiedRadixCache, "register_convreplay_logical_span", "mutation"),
            (UnifiedRadixCache, "track_convreplay_logical_binding", "mutation"),
            (UnifiedRadixCache, "unregister_convreplay_logical_span", "mutation"),
            (UnifiedTreeCore, "_split_node", "mutation"),
            (UnifiedTreeCore, "_register_node", "mutation"),
        ]:
            # publish is a mutation; its Req is also used for local context below.
            if name == "publish" and mode == "context":
                continue
            targets.append((getattr(owner, name), mode, owner.__name__ + "." + name))
        runtime = getattr(self.entry.base.full, "Runtime", None)
        if runtime is not None:
            targets.append((runtime.prepare_state_only_batch, "context", "runtime.prepare"))
        native = sys.modules.get("native_information_tree")
        if native is not None:
            for name in ("on_node_split", "publish_from_insert"):
                targets.append((getattr(native.NativeInformationTreeMixin, name), "mutation", "native." + name))
        for function, mode, operation in targets:
            if any(function is old[0] for old in self.codes):
                continue
            clone = FunctionType(function.__code__, function.__globals__, function.__name__,
                                 function.__defaults__, function.__closure__)
            clone.__kwdefaults__ = function.__kwdefaults__
            index = len(self.targets)
            self.targets.append((clone, mode, operation,
                                 function.__code__.co_varnames[:function.__code__.co_argcount]))
            self.codes.append((function, function.__code__, _trampoline(function, index)))
        namespaces = {id(fn.__globals__): fn.__globals__ for fn, *_ in self.codes}
        if any(_HELPER in ns for ns in namespaces.values()):
            raise ValueError("Topology owner helper already installed")
        self.original_flush = self.hooks.flush

        @functools.wraps(self.original_flush)
        def flush(*args, **kwargs):
            result = self.original_flush(*args, **kwargs)
            self.flush()
            return result

        self.flush_wrapper = flush
        try:
            for ns in namespaces.values():
                ns[_HELPER] = self
                self.namespaces.append(ns)
            for fn, _, new in self.codes:
                fn.__code__ = new
            self.hooks.flush = flush
            self.installed = True
        except BaseException:
            for fn, old, _ in self.codes:
                fn.__code__ = old
            for ns in self.namespaces:
                ns.pop(_HELPER, None)
            raise
        return self

    def uninstall(self):
        if self.hooks.flush is not self.flush_wrapper or any(fn.__code__ is not new for fn, _, new in self.codes):
            raise RuntimeError("Uninstall later profilers before topology owner probe")
        for fn, old, _ in reversed(self.codes):
            fn.__code__ = old
        for ns in self.namespaces:
            ns.pop(_HELPER, None)
        self.hooks.flush = self.original_flush
        self.hooks._topology_owner_probe = None
        self.installed = False


def install(entry):
    """Explicit installation only; no GPU, service, policy or cache mutations."""
    previous = getattr(entry.base.budget.hooks, "_topology_owner_probe", None)
    if previous is not None:
        return previous
    handle = TopologyOwnerProbe(entry).install()
    entry.base.budget.hooks._topology_owner_probe = handle
    return handle
