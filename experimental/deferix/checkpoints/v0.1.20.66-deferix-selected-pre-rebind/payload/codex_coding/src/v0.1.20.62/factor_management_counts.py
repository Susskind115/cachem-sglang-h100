"""Counts only: install(base, observer) after focused_tail_observer.

Detail observation must be off. One event per life_state prepare/publish root;
counts belong to the nearest root, while shared-store stat deltas are inclusive
of nested calls. No report(), registrations, payload copies, or new timers.
Capture reasons overlap: initial/dirty/epoch, each changed epoch component,
and ownership operations since the last successful capture are independent.
"""

from collections import Counter
from contextvars import ContextVar
import functools
import sys

from focused_tail_observer import _arg, _objects


EPOCH_COMPONENTS = ("demand", "records", "transition_counts", "tickets",
                    "replicas", "states", "state_identities")
STAT_SOURCES = ("stats", "tree_stats", "tail_stats")


def _snapshot(store):
    result = {}
    for name in STAT_SOURCES:
        result[name] = {k: v for k, v in getattr(store, name, {}).items()
                        if type(v) in (int, float)}
    value = getattr(store, "value_adapter", None)
    result["value_stats"] = {k: v for k, v in getattr(value, "_stats", {}).items()
                             if type(v) in (int, float)}
    return result


def _delta(before, after):
    return {name: {key: values.get(key, 0) - before[name].get(key, 0)
                   for key in values.keys() | before[name].keys()}
            for name, values in after.items()}


def install(base, observer):
    """None is a strict no-op; repeated installation returns the observer."""
    if observer is None:
        return None
    assert not getattr(observer, "_factor_management_installed", False), (
        "factor_management_counts requires factor_management_observer detail OFF")
    if getattr(observer, "_factor_management_counts_installed", False):
        return observer
    objects = list(_objects(base))
    cache_class = next((obj.FullFactorCache for obj in objects
                        if hasattr(obj, "FullFactorCache")), None)
    if cache_class is None:
        return observer
    scope_var = ContextVar("factor_management_counts_scope", default=None)
    operation_var = ContextVar("factor_management_counts_operation", default=())
    maintenance_var = ContextVar("factor_management_counts_maintenance", default=None)
    installed = set()

    def safe(fn, *args):
        try:
            return fn(*args)
        except Exception as exc:
            observer.errors += 1
            try:
                observer.emit("observer_error", operation="factor_management_counts",
                              error=str(exc))
            except Exception:
                pass
            return None

    def active(store=None):
        scope = scope_var.get()
        if scope is None or (store is not None and scope["store"] is not store):
            return None
        for frame in reversed(observer.stack.get()[scope["depth"]:]):
            if frame["name"] in ("factor_capture_prepare", "factor_publish"):
                scope["root"] = frame
                return scope
        return None

    def state(store):
        diagnostic = getattr(store, "_management_counts_state", None)
        if diagnostic is None:
            diagnostic = dict(changes=Counter(), operations=Counter())
            store._management_counts_state = diagnostic
        return diagnostic

    def patch(owner, method, factory):
        key = (id(owner), method)
        original = getattr(owner, method, None)
        if key not in installed and callable(original):
            installed.add(key)
            setattr(owner, method, factory(original))

    def capture_hook(original):
        @functools.wraps(original)
        def capture(adapter, *args, **kwargs):
            def count():
                scope = active(adapter.store)
                if scope is None:
                    return
                counts = scope["counts"]
                incoming = _arg(args, kwargs, 2, "epoch")
                previous = adapter._epoch
                counts["capture_calls"] += 1
                counts["capture_initial"] += int(previous is None)
                counts["capture_dirty"] += int(adapter._dirty)
                counts["capture_epoch"] += int(incoming != previous)
                # Initial and unknown snapshots have no comparable components.
                if (isinstance(previous, tuple) and isinstance(incoming, tuple)
                        and len(previous) == len(incoming) == len(EPOCH_COMPONENTS)):
                    for index, name in enumerate(EPOCH_COMPONENTS):
                        counts["capture_" + name] += int(incoming[index] != previous[index])
                pending = state(adapter.store)
                counts["capture_after_ownership"] += int(bool(pending["changes"]))
                for name in pending["operations"].keys() | pending["changes"].keys():
                    counts["capture_after_" + name] += 1
                for name in pending["changes"]:
                    counts["capture_changed_" + name] += 1

            safe(count)
            result = original(adapter, *args, **kwargs)
            safe(lambda: state(adapter.store)["changes"].clear())
            safe(lambda: state(adapter.store)["operations"].clear())
            return result
        return capture

    def refresh_hook(original):
        @functools.wraps(original)
        def refresh(adapter, *args, **kwargs):
            scope = safe(active, adapter.store)
            if scope is not None:
                scope["counts"]["refresh_calls"] += 1
            result = original(adapter, *args, **kwargs)
            if scope is not None:
                scope["counts"]["refresh_skips"] += int(result is False)
            maintenance = maintenance_var.get()
            if maintenance is not None and maintenance["store"] is adapter.store and result is True:
                maintenance["rebuild"] = True
            return result
        return refresh

    def bind(store):
        state(store)
        adapter = getattr(store, "value_adapter", None)
        if adapter is not None:
            patch(type(adapter), "_capture", capture_hook)
            patch(type(adapter), "refresh", refresh_hook)

    def operation_hook(name):
        def factory(original):
            @functools.wraps(original)
            def operation(store, *args, **kwargs):
                def count():
                    state(store)["operations"][name] += 1
                    scope = active(store)
                    if scope is not None:
                        scope["counts"][name + "_calls"] += 1
                safe(count)
                token = operation_var.set((*operation_var.get(), (store, name)))
                try:
                    return original(store, *args, **kwargs)
                finally:
                    operation_var.reset(token)
            return operation
        return factory

    def changed_hook(original):
        @functools.wraps(original)
        def changed(store, *args, **kwargs):
            def count():
                name = next((name for owner, name in reversed(operation_var.get())
                             if owner is store), "other")
                state(store)["changes"][name] += 1
                scope = active(store)
                if scope is not None:
                    scope["counts"]["changed_calls"] += 1
                    scope["counts"]["changed_" + name] += 1
            safe(count)
            return original(store, *args, **kwargs)
        return changed

    def clear_hook(original):
        @functools.wraps(original)
        def clear(store, *args, **kwargs):
            result = original(store, *args, **kwargs)
            def reset():
                pending = state(store)
                pending["changes"].clear()
                pending["operations"].clear()
            safe(reset)
            return result
        return clear

    def maintenance_hook(original):
        @functools.wraps(original)
        def maintain(store, *args, **kwargs):
            scope = safe(active, store)
            dirty = bool(getattr(store, "_dirty", False))
            if scope is not None:
                scope["counts"]["maintenance_calls"] += 1
                scope["counts"]["maintenance_dirty"] += int(dirty)
            maintenance = dict(store=store, rebuild=dirty)
            token = maintenance_var.set(maintenance)
            try:
                result = original(store, *args, **kwargs)
                if scope is not None:
                    scope["counts"]["maintenance_rebuilds"] += int(maintenance["rebuild"])
                return result
            finally:
                maintenance_var.reset(token)
        return maintain

    def select_hook(original):
        @functools.wraps(original)
        def select(store, *args, **kwargs):
            def count():
                scope = active(store)
                if scope is not None:
                    counts = scope["counts"]
                    pages = _arg(args, kwargs, 0, "required_pages")
                    counts["select_calls"] += 1
                    counts["required_pages"] += pages
                    counts["required_pages_max"] = max(counts["required_pages_max"], pages)
            safe(count)
            return original(store, *args, **kwargs)
        return select

    def hash_hook(alias):
        def factory(original):
            @functools.wraps(original)
            def hashed(*args, **kwargs):
                def count():
                    scope = active()
                    if scope is not None:
                        counts = scope["counts"]
                        counts["hash_" + alias + "_calls"] += 1
                        counts["hash_" + alias + "_tokens"] += len(_arg(args, kwargs, 0, "token_ids"))
                safe(count)
                return original(*args, **kwargs)
            return hashed
        return factory

    def root_hook(phase):
        def factory(original):
            @functools.wraps(original)
            def root(store, *args, **kwargs):
                safe(bind, store)
                parent = observer.stack.get()
                if phase == "publish":
                    req = _arg(args, kwargs, 1, "req")
                    rids = [getattr(req, "rid", None)]
                else:
                    rids = parent[-1]["rids"] if parent else []
                traced = any(isinstance(rid, str) and rid.startswith("life_state_") for rid in rids)
                scope = None
                if traced:
                    scope = dict(store=store, depth=len(parent), root=None, counts=Counter(),
                                 before=safe(_snapshot, store), rids=rids,
                                 free_before=getattr(getattr(store, "pool", None), "available_pages", None),
                                 rank=safe(observer.rank), serial=observer.serial + 1)
                token = scope_var.set(scope)
                op_token = operation_var.set((*operation_var.get(), (store, phase)))
                completion = "error"
                try:
                    result = original(store, *args, **kwargs)
                    completion = "returned"
                    return result
                finally:
                    operation_var.reset(op_token)
                    scope_var.reset(token)
                    if scope is not None:
                        def emit():
                            after = _snapshot(store)
                            frame = scope["root"]
                            # No inner hooks on an early return: focused annotate
                            # reserves this serial before executing the business call.
                            root_id = frame["id"] if frame is not None else scope["serial"]
                            observer.emit("factor_management_counts", schema_version=1,
                                          phase=phase, parent=root_id,
                                          caller_parent=parent[-1]["id"] if parent else None,
                                          rids=frame["rids"] if frame is not None else scope["rids"],
                                          rank=scope["rank"], completion_state=completion,
                                          counts=dict(scope["counts"]), stats=after,
                                          deltas=_delta(scope["before"], after),
                                          free_pages_before=scope["free_before"],
                                          free_pages_after=getattr(getattr(store, "pool", None), "available_pages", None))
                        safe(emit)
            return root
        return factory

    patch(cache_class, "_changed", changed_hook)
    patch(cache_class, "clear", clear_hook)
    patch(cache_class, "_maintain_candidates", maintenance_hook)
    patch(cache_class, "select_reclaim_record", select_hook)
    for method in ("_withdraw", "_new_interval", "_release_owner", "_slice_owner"):
        patch(cache_class, method, operation_hook(method.lstrip("_")))
    for module_name, alias in (("tree_factor_cache", "tree"), ("full_factor_paged_cache", "paged")):
        module = sys.modules.get(module_name)
        if module is not None:
            patch(module, "_token_prefix_identity", hash_hook(alias))
    original_init = cache_class.__init__

    @functools.wraps(original_init)
    def initialize(store, *args, **kwargs):
        original_init(store, *args, **kwargs)
        safe(bind, store)

    cache_class.__init__ = initialize
    for obj in objects:
        store = getattr(obj, "STORE", None)
        if store is not None and isinstance(store, cache_class):
            safe(bind, store)
    patch(cache_class, "prepare", root_hook("prepare"))
    patch(cache_class, "publish", root_hook("publish"))
    observer._factor_management_counts_installed = True
    return observer
