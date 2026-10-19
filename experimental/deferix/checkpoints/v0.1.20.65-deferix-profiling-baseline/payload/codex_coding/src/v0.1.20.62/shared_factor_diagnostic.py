"""Passive Full Factor extension: install(base, observer) -> observer.

The observer contract is focused_tail._Observer's annotate/emit API; None is a
no-op. Install after shared_diagnostic_observer.install(base, directory, arm).
Only already loaded classes/modules and actual stores are inspected. Nothing
reads tensor values, queries physical eligibility, or synchronizes a device.

Coarse calls use host_span and the observer's nested wall/thread CPU accounting.
Each span has scope_id, parent_scope_id, entry (prepare/state_promotion/publish),
reclaim_scope_id, reclaim_iteration and reclaim_pass (first/subsequent/outside).
An allocation's reclaim_scope is measured over enter, body and exit, not over
the contextmanager factory. Its row is factor_diagnostic_scope, and its duration
contains its body. Scope IDs are local to this installation/process.

Hot methods produce one factor_diagnostic_aggregate per method/pass/scope,
including count, error_count and inclusive wall_ms/cpu_ms. These durations are
already inside host spans; do not sum them into host time. Their self_* subtract
nested aggregated calls only, and may still include nested coarse host spans.
Likewise host_span self_* includes aggregated work. No record payloads are logged.

Identity-guarded loss/_service/cost prefill/restore are deliberately untouched.
GAPS records loop sections without a callable boundary. Missing hooks are
reported at install/bind time, never replaced with extra scans or evaluation.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import itertools
import sys
import time
from types import SimpleNamespace



def _arg(args, kwargs, index, name):
    return args[index] if len(args) > index else kwargs.get(name)


def _objects(base):
    """Walk bootstrap containers without importing or changing a launcher."""
    pending, seen = [base], set()
    for obj in pending:
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        yield obj
        for name in ("base", "hooks", "budget", "configured", "reuse", "full",
                     "accounting", "coverage", "existing", "runtime"):
            child = getattr(obj, name, None)
            if child is not None and id(child) not in seen:
                pending.append(child)


GAPS = (
    "candidate maintain physical-eligibility loop has no standalone boundary; "
    "only existing _reclaim_pages/_factor_leaf/can_retire_shared calls are timed",
    "snapshot matching/service/coverage loops without callable boundaries remain "
    "in _capture_snapshot self time",
    "proof per-record dependency checks remain in _proof self time",
    "identity-guarded loss/_service/cost prefill/restore are not wrapped",
    "host submission timing only; no GPU completion timing",
)

_CACHE_STAGES = (
    "_maintain_candidates", "select_reclaim_record", "reclaim_record",
    "_reclaim_for_pages", "valuation_facts", "on_node_split", "retire_node",
)
_CACHE_AGGREGATES = (
    "_reclaim_pages", "_factor_leaf", "_reclaim_snapshot", "_select_tail",
    "_withdraw", "_release_owner", "_slice_owner", "_descriptor",
    "_new_interval", "_drain",
)
_VALUE_STAGES = (
    "refresh", "_registrations", "_calibration", "_capture", "_capture_snapshot",
    "_capture_records", "_capture_demand", "_capture_ready",
)


class _Diagnostic:
    def __init__(self, observer):
        self.observer = observer
        self.scope = ContextVar("shared_factor_diagnostic_scope", default=None)
        self.aggregate_stack = ContextVar("shared_factor_aggregate_stack", default=())
        self.serial = itertools.count(1)
        self.installed = set()
        self.missing = set()

    def emit(self, kind, **fields):
        # Diagnostics must not replace an original return value or exception.
        try:
            self.observer.emit(kind, **fields)
        except Exception:
            pass

    def metadata(self):
        scope = self.scope.get()
        if scope is None:
            return {}
        iteration = scope["iteration"]
        return dict(scope_id=scope["id"], parent_scope_id=scope["parent"],
                    entry=scope["entry"], reclaim_scope_id=scope["reclaim"],
                    reclaim_iteration=iteration,
                    reclaim_pass=("first" if iteration == 1 else
                                  "subsequent" if iteration > 1 else "outside"))

    def detail(self, args, kwargs, result):
        return self.metadata()

    def missing_hook(self, owner, method):
        key = (id(owner), method)
        if key not in self.missing:
            self.missing.add(key)
            self.emit("hook_missing", name="factor_diagnostic", method=method,
                      owner=getattr(owner, "__name__", type(owner).__name__))

    @contextmanager
    def context(self, entry, *, reclaim=False):
        previous = self.scope.get()
        serial = next(self.serial)
        scope = dict(id=serial, parent=previous["id"] if previous else None,
                     entry=previous["entry"] if reclaim and previous else entry,
                     reclaim=serial if reclaim else None, iteration=0, totals={})
        token = self.scope.set(scope)
        start, cpu = time.perf_counter_ns(), time.thread_time_ns()
        failed = True
        try:
            yield scope
            failed = False
        finally:
            end, cpu_end = time.perf_counter_ns(), time.thread_time_ns()
            metadata = self.metadata()
            self.scope.reset(token)
            for (name, phase), totals in scope["totals"].items():
                count, errors, wall, thread, self_wall, self_thread = totals
                self.emit("factor_diagnostic_aggregate", name=name,
                          **{**metadata, "reclaim_pass": phase}, count=count,
                          error_count=errors, wall_ms=wall / 1e6, cpu_ms=thread / 1e6,
                          self_wall_ms=self_wall / 1e6, self_cpu_ms=self_thread / 1e6,
                          definition="inclusive; self excludes nested aggregates only")
            self.emit("factor_diagnostic_scope", name="reclaim_scope" if reclaim else entry,
                      **metadata, start_ns=start, end_ns=end,
                      wall_ms=(end - start) / 1e6, cpu_ms=(cpu_end - cpu) / 1e6,
                      completion_state="error" if failed else "returned")

    def hook(self, owner, method, name, *, aggregate=False, entry=None,
             selector=None, publish_only=False):
        if owner is None:
            return
        key = (id(owner), method)
        if key in self.installed:
            return
        original = getattr(owner, method, None)
        if not callable(original):
            self.missing_hook(owner, method)
            return
        self.installed.add(key)
        if not aggregate:
            self.observer.annotate(owner, method, name, selector=selector,
                                   detail=self.detail, gpu=False)
            annotated = getattr(owner, method)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            current = self.scope.get()
            if entry is not None:
                store = args[0]
                self.bind_store(store)
                if entry == "publish":
                    tree = _arg(args, kwargs, 1, "tree")
                    if tree is not None:
                        self.bind_tree(type(tree))
                with self.context(entry):
                    return annotated(*args, **kwargs)
            if current is None or (publish_only and current["entry"] != "publish"):
                return original(*args, **kwargs)
            if method == "select_reclaim_record" and current["reclaim"] is not None:
                current["iteration"] += 1
            if not aggregate:
                return annotated(*args, **kwargs)
            parent = self.aggregate_stack.get()
            frame = [0, 0]
            token = self.aggregate_stack.set((*parent, frame))
            phase = self.metadata()["reclaim_pass"]
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            failed = True
            try:
                result = original(*args, **kwargs)
                failed = False
                return result
            finally:
                wall, thread = time.perf_counter_ns() - start, time.thread_time_ns() - cpu
                self.aggregate_stack.reset(token)
                if parent:
                    parent[-1][0] += wall
                    parent[-1][1] += thread
                totals = current["totals"].setdefault((name, phase), [0] * 6)
                for index, value in enumerate((1, int(failed), wall, thread,
                                                max(0, wall - frame[0]),
                                                max(0, thread - frame[1]))):
                    totals[index] += value

        setattr(owner, method, wrapped)

    def bind_tree(self, owner):
        self.hook(owner, "match_prefix", "factor_publish_tree_match", publish_only=True)
        self.hook(owner, "split_node_for_maintenance", "factor_tree_split")

    def bind_store(self, store):
        for attribute, stages, aggregates, prefix in (
            ("value_adapter", _VALUE_STAGES, (), "factor_value"),
            ("_reclaim_candidate_reuse", ("maintain", "selected", "_proof"), (),
             "factor_candidate_reuse"),
            ("candidates", ("select",), ("replace", "discard", "rebase"),
             "factor_candidate"),
            ("pool", (), ("can_retire_shared", "retire_shared", "reserve_prefix",
                          "publish_page_view", "mark_ready"), "factor_physical"),
            ("runtime", ("planner_inventory",), (), "factor_runtime"),
        ):
            value = getattr(store, attribute, None)
            if value is not None:
                for method in stages:
                    self.hook(type(value), method, prefix + "." + method)
                for method in aggregates:
                    self.hook(type(value), method, prefix + "." + method, aggregate=True)

    def bind_loaded(self):
        for module_name, class_name, stages, aggregates in (
            ("factor_reclaim_value", "FactorReclaimValueAdapter", _VALUE_STAGES, ()),
            ("reclaim_candidate_reuse", "ReclaimCandidateReuse", ("maintain", "selected", "_proof"), ()),
            ("reclaim_tree_facts", "TransactionTreeFacts", ("capture",), ()),
            ("tree_factor_facts", "TreeFactorFacts", (),
             ("valid_record", "matching_lengths", "prefix_identity")),
        ):
            module = sys.modules.get(module_name)
            owner = getattr(module, class_name, None)
            for method in stages:
                self.hook(owner, method, "factor_" + class_name + "." + method)
            for method in aggregates:
                self.hook(owner, method, "factor_" + class_name + "." + method, aggregate=True)
        facts = sys.modules.get("tree_factor_facts")
        if facts is not None:
            self.hook(facts, "build_tree_factor_facts", "factor_tree_facts_build")

    def install_cache(self, owner):
        for method, entry in (("prepare", "prepare"), ("publish", "publish"),
                              ("reclaim_for_state", "state_promotion")):
            selector = None
            if method == "publish":
                selector = lambda a, k: _arg(a, k, 2, "req")
            elif method == "prepare":
                selector = lambda a, k: SimpleNamespace(reqs=_arg(a, k, 1, "requests"))
            self.hook(owner, method, "factor_diagnostic_" + entry, entry=entry,
                      selector=selector)
        for method in _CACHE_STAGES:
            self.hook(owner, method, "factor_cache." + method)
        for method in _CACHE_AGGREGATES:
            self.hook(owner, method, "factor_cache." + method, aggregate=True)

        original_scope = getattr(owner, "reclaim_scope", None)
        if callable(original_scope):
            @functools.wraps(original_scope)
            @contextmanager
            def reclaim_scope(*args, **kwargs):
                # Both factories remain lazy. The real context handles exceptions
                # and suppression before diagnostic scope finalization.
                with self.context("external", reclaim=True):
                    with original_scope(*args, **kwargs) as value:
                        yield value

            owner.reclaim_scope = reclaim_scope
        else:
            self.missing_hook(owner, "reclaim_scope")
        original_init = owner.__init__

        @functools.wraps(original_init)
        def initialize(store, *args, **kwargs):
            original_init(store, *args, **kwargs)
            self.bind_store(store)
            self.bind_loaded()

        owner.__init__ = initialize


def install(base, observer):
    """Extend A's observer, preserving its writer and return it; None disables."""
    if observer is None:
        return None
    if getattr(observer, "_shared_factor_diagnostic", None) is not None:
        return observer
    objects = list(_objects(base))
    owner = next((obj.FullFactorCache for obj in objects
                  if isinstance(getattr(obj, "FullFactorCache", None), type)), None)
    diagnostic = _Diagnostic(observer)
    if owner is None:
        diagnostic.missing_hook(base, "FullFactorCache")
        return observer
    diagnostic.install_cache(owner)
    diagnostic.bind_loaded()
    for obj in objects:
        store = getattr(obj, "STORE", None)
        if isinstance(store, owner):
            diagnostic.bind_store(store)
    hooks = getattr(observer, "hooks", None)
    tree = getattr(hooks, "UnifiedRadixCache", None)
    if tree is not None:
        diagnostic.bind_tree(tree)
    observer._shared_factor_diagnostic = diagnostic
    diagnostic.emit("factor_diagnostic_installed", schema_version=1,
                    gaps=list(GAPS), timing="host wall/thread CPU; gpu=False")
    return observer
