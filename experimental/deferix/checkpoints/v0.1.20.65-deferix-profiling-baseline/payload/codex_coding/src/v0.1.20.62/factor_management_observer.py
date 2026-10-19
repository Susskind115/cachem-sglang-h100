"""Host-only detail for focused_tail_observer; call install(base, observer).

Disabled observer (None) is a no-op. Uses the existing writer and root spans
factor_capture_prepare / factor_publish. No launcher imports or CUDA operations.

Schema v1:
  host_span: existing name/id/parent/rids/start_ns/end_ns, wall_ms/cpu_ms,
    self_wall_ms/self_cpu_ms, completion_state (returned/error).
  factor_management_aggregate: name, scope (prepare/publish), parent (root id),
    rids, count, error_count, wall_ms, cpu_ms. One row per name per root call.
  Both inherit time_ns/pid/rank from observer.emit. Aggregate durations are
    inclusive and already contained in host spans: do not add them again.
  Uninstrumented mapping and other prepare work remains in the root self_*.
  Hash/loss/candidate updates are aggregated; no per-token hooks or payloads.

All hooks are gated to a traced prepare/publish call. match_prefix is gated to
publish only, including splits it triggers. CPU timing is host submission time,
not device completion. install is idempotent for the same observer.
"""

from contextvars import ContextVar
import functools
import sys
import time

from focused_tail_observer import _arg, _objects


STAGE_NAMES = (
    "factor_value_refresh", "factor_value_registrations", "factor_value_capture",
    "factor_value_calibration", "factor_planner_inventory", "factor_candidate_select",
    "factor_physical_reserve", "factor_publish_match_prefix", "factor_descriptor",
    "factor_slice_owner", "factor_new_interval", "factor_release_owner",
    "factor_drain", "factor_pool_mark_ready", "factor_pool_publish_page_view",
    "factor_tree_facts_build", "factor_tree_facts_matching",
    "factor_snapshot_records", "factor_snapshot_demand", "factor_snapshot_ready",
)
AGGREGATE_NAMES = (
    "factor_value_loss", "factor_prefix_hash", "factor_candidate_replace",
    "factor_candidate_discard",
    "factor_tree_facts_valid", "factor_tree_facts_identity",
    "factor_cost_prefill", "factor_cost_restore",
    "factor_value_prefix_hash",
)


def install(base, observer):
    """Extend the already installed focused observer and return it (or None)."""
    if observer is None:
        return None
    if getattr(observer, "_factor_management_installed", False):
        return observer
    objects = list(_objects(base))
    cache_class = next((obj.FullFactorCache for obj in objects
                        if hasattr(obj, "FullFactorCache")), None)
    if cache_class is None:
        observer.emit("hook_missing", name="factor_management", method="FullFactorCache")
        return observer
    scope_var = ContextVar("factor_management_scope", default=None)
    installed = set()

    def active(publish_only=False):
        scope = scope_var.get()
        stack = observer.stack.get()
        if (scope is None or len(stack) <= scope["depth"]
                or (publish_only and scope["scope"] != "publish")):
            return None
        if scope["root"] is None:
            scope["root"] = stack[scope["depth"]]
        return scope

    def hook(owner, method, name, *, aggregate=False, publish_only=False):
        if owner is None or (id(owner), method) in installed:
            return
        original = getattr(owner, method, None)
        if not callable(original):
            observer.emit("hook_missing", name=name, method=method)
            return
        installed.add((id(owner), method))
        if not aggregate:
            observer.annotate(owner, method, name, gpu=False)
            annotated = getattr(owner, method)

            @functools.wraps(original)
            def gated(*args, **kwargs):
                if active(publish_only) is None:
                    return original(*args, **kwargs)
                return annotated(*args, **kwargs)

            setattr(owner, method, gated)
            return

        @functools.wraps(original)
        def accumulated(*args, **kwargs):
            scope = active(publish_only)
            if scope is None:
                return original(*args, **kwargs)
            frame = observer.stack.get()[-1]
            depths = scope["aggregate_depths"]
            depth = depths.get(frame["id"], 0)
            depths[frame["id"]] = depth + 1
            child_wall, child_cpu = frame["child_wall"], frame["child_cpu"]
            start, cpu = time.perf_counter_ns(), time.thread_time_ns()
            failed = True
            try:
                result = original(*args, **kwargs)
                failed = False
                return result
            finally:
                wall_ns = time.perf_counter_ns() - start
                cpu_ns = time.thread_time_ns() - cpu
                depths[frame["id"]] = depth
                # Only the outer aggregate charges this frame. Normal nested
                # spans have already charged it, so subtract those as well.
                if depth == 0:
                    frame["child_wall"] += max(0, wall_ns - (frame["child_wall"] - child_wall))
                    frame["child_cpu"] += max(0, cpu_ns - (frame["child_cpu"] - child_cpu))
                totals = scope["totals"].setdefault(name, [0, 0, 0, 0])
                totals[0] += 1
                totals[1] += int(failed)
                totals[2] += wall_ns
                totals[3] += cpu_ns

        setattr(owner, method, accumulated)

    def bind_store(store):
        value = getattr(store, "value_adapter", None)
        if value is not None:
            value_hooks(type(value))
        pool = getattr(store, "pool", None)
        if pool is not None:
            pool_hooks(type(pool))
        candidates = getattr(store, "candidates", None)
        if candidates is not None:
            candidate_hooks(type(candidates))
        runtime = getattr(store, "runtime", None)
        if runtime is not None and callable(getattr(type(runtime), "planner_inventory", None)):
            hook(type(runtime), "planner_inventory", "factor_planner_inventory")

    def value_hooks(owner):
        for method, name in (("refresh", "factor_value_refresh"),
                             ("_registrations", "factor_value_registrations"),
                             ("_capture", "factor_value_capture"),
                             ("_calibration", "factor_value_calibration")):
            hook(owner, method, name)
        hook(owner, "loss", "factor_value_loss", aggregate=True)
        for method, name in (("_capture_records", "factor_snapshot_records"),
                             ("_capture_demand", "factor_snapshot_demand"),
                             ("_capture_ready", "factor_snapshot_ready")):
            if hasattr(owner, method):
                hook(owner, method, name)

    def pool_hooks(owner):
        hook(owner, "reserve_prefix", "factor_physical_reserve")
        hook(owner, "mark_ready", "factor_pool_mark_ready")
        hook(owner, "publish_page_view", "factor_pool_publish_page_view")

    def candidate_hooks(owner):
        hook(owner, "select", "factor_candidate_select")
        hook(owner, "replace", "factor_candidate_replace", aggregate=True)
        hook(owner, "discard", "factor_candidate_discard", aggregate=True)

    for method, name in (("_descriptor", "factor_descriptor"),
                         ("_slice_owner", "factor_slice_owner"),
                         ("_new_interval", "factor_new_interval"),
                         ("_release_owner", "factor_release_owner"),
                         ("_drain", "factor_drain")):
        hook(cache_class, method, name)
    hooks = observer.hooks
    if hasattr(cache_class, "valuation_facts"):
        from tree_factor_facts import TreeFactorFacts

        hook(cache_class, "valuation_facts", "factor_tree_facts_build")
        hook(TreeFactorFacts, "matching_lengths", "factor_tree_facts_matching")
        hook(TreeFactorFacts, "valid_record", "factor_tree_facts_valid", aggregate=True)
        hook(TreeFactorFacts, "prefix_identity", "factor_tree_facts_identity", aggregate=True)
    hook(getattr(hooks, "Runtime", None), "planner_inventory", "factor_planner_inventory")
    hook(getattr(hooks, "UnifiedRadixCache", None), "match_prefix",
         "factor_publish_match_prefix", publish_only=True)
    # Bootstrap has imported these modules already. Do not import serving code
    # here; actual store types are also bound after construction below.
    for module_name in ("tree_factor_cache", "full_factor_paged_cache"):
        module = sys.modules.get(module_name)
        if module is not None:
            hook(module, "_token_prefix_identity", "factor_prefix_hash", aggregate=True)
    tree_module = sys.modules.get("tree_factor_cache")
    if tree_module is not None:
        value_hooks(getattr(tree_module, "FactorReclaimValueAdapter", None))
    value_module = sys.modules.get("factor_reclaim_value")
    if value_module is not None:
        hook(value_module, "_identity", "factor_value_prefix_hash", aggregate=True)
    calibration = getattr(value_module, "CostCalibration", None)
    if calibration is not None:
        hook(calibration, "prefill", "factor_cost_prefill", aggregate=True)
        hook(calibration, "restore", "factor_cost_restore", aggregate=True)
    pool_module = sys.modules.get("sglang.srt.mem_cache.replayssm_convreplay_factor")
    if pool_module is not None:
        pool_hooks(getattr(pool_module, "ReplaySSMConvReplayPhysicalFactorPool", None))
    candidate_module = sys.modules.get("factor_reclaim_candidates")
    if candidate_module is not None:
        candidate_hooks(getattr(candidate_module, "CandidateTable", None))

    original_init = cache_class.__init__

    @functools.wraps(original_init)
    def initialize(store, *args, **kwargs):
        original_init(store, *args, **kwargs)
        bind_store(store)

    cache_class.__init__ = initialize
    for obj in objects:
        store = getattr(obj, "STORE", None)
        if store is not None and isinstance(store, cache_class):
            bind_store(store)

    def root_hook(method, scope_name):
        original = getattr(cache_class, method)

        @functools.wraps(original)
        def scoped(*args, **kwargs):
            if scope_name == "publish":
                tree = _arg(args, kwargs, 1, "tree")
                if tree is not None:
                    hook(type(tree), "match_prefix", "factor_publish_match_prefix", publish_only=True)
            scope = dict(scope=scope_name, depth=len(observer.stack.get()), root=None,
                         totals={}, aggregate_depths={})
            token = scope_var.set(scope)
            try:
                return original(*args, **kwargs)
            finally:
                scope_var.reset(token)
                root = scope["root"]
                if root is not None:
                    for name, (count, errors, wall, cpu) in scope["totals"].items():
                        observer.emit("factor_management_aggregate", name=name,
                                      scope=scope_name, parent=root["id"], rids=root["rids"],
                                      count=count, error_count=errors,
                                      wall_ms=wall / 1e6, cpu_ms=cpu / 1e6)

        setattr(cache_class, method, scoped)

    root_hook("prepare", "prepare")
    root_hook("publish", "publish")
    observer._factor_management_installed = True
    observer.emit("factor_management_installed", schema_version=1,
                  stage_names=list(STAGE_NAMES), aggregate_names=list(AGGREGATE_NAMES))
    return observer
