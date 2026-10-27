"""Opt-in, per-planner reuse of immutable unified runtime plan templates.

Call ``install(ConvReplayOnlinePlanner)`` before creating planners. This wraps
only plan construction and async invalidation; acceptance, prefix checks, and
allocation remain in the original planner. No runtime plan is installed here.
"""

from dataclasses import dataclass, replace
from functools import wraps

from sglang.srt.mem_cache.convreplay_runtime_plan import (
    ConvReplayExpectedBenefit,
    stable_plan_id,
)


@dataclass(frozen=True)
class _Entry:
    key: tuple
    plan: object


def _key(planner, family, option, logical_states=None):
    anchor = min(logical_states or option.states)
    prefix = family.planning_prefix or family.common_prefix
    # Only the prefix consumed by _prefix_hash affects the plan. Taking a tuple
    # also detects in-place edits; a request count cannot certify immutability.
    identity = tuple(prefix[: min(anchor, len(prefix))])
    # dict insertion order may cause extra misses, but never a false hit. Avoid
    # sorting the large history on every hit as the original builder does.
    histogram = tuple(family.endpoint_suffix_counts.items())
    factors = tuple(
        (item.source, item.stop, item.pages, tuple(item.logical_stops))
        for item in option.factors
    )
    return (family.family_id, identity, tuple(logical_states or option.states),
            tuple(option.states), factors, histogram, planner.enable_factors)


def _benefit(option):
    return ConvReplayExpectedBenefit(
        objective_mode="strict-online-unified",
        planned_value_ms=abs(float(option.score_ms)),
        state_only_value_ms=0.0,
        gain_ms=max(0.0, -float(option.score_ms)),
        active_tokens=int(option.layout_active_tokens),
        restore_once_ms=float(option.restore_ms),
    )


def prune_removed_groups(planner):
    """Drop entries for groups no longer owned by the planner (including frontier)."""
    cache = planner._runtime_plan_reuse
    frontier = planner._discovered_frontier
    keep = set(planner.families)
    if frontier is not None:
        keep.add(frontier.family_id)
    for group in cache["groups"].keys() - keep:
        del cache["groups"][group]


def get_report(planner):
    """Return a fresh snapshot of counters and resident group count."""
    cache = planner._runtime_plan_reuse
    prune_removed_groups(planner)
    return {**cache["stats"], "cachedgroups": len(cache["groups"])}


def build_cached_plan(planner, family, option, *, logical_states=None, original_build):
    cache = planner._runtime_plan_reuse
    stats, groups = cache["stats"], cache["groups"]
    stats["calls"] += 1
    prune_removed_groups(planner)
    if not option.states:
        stats["misses"] += 1
        stats["builds"] += 1
        return original_build(planner, family, option)
    key = _key(planner, family, option, logical_states)
    entry = groups.get(family.family_id)
    if entry is not None and entry.key == key:
        stats["hits"] += 1
        generation = planner.generation + 1
        return replace(
            entry.plan,
            generation=generation,
            plan_id=stable_plan_id(
                generation, family.family_id, "strict-online-unified",
                tuple(logical_states or option.states),
                tuple(option.states),
                tuple((item.source, item.stop) for item in option.factors),
            ),
            expected_benefit=_benefit(option),
        )
    stats["misses"] += 1
    stats["builds"] += 1
    plan = original_build(planner, family, option, logical_states=logical_states)
    if plan is not None:
        groups[family.family_id] = _Entry(key, plan)
    else:
        groups.pop(family.family_id, None)
    return plan


def install(planner_class):
    """Install once on a planner class; new planner instances own their caches."""
    if planner_class.__dict__.get("_runtime_plan_reuse_installed", False):
        return planner_class
    original_init = planner_class.__init__
    original_build = planner_class._build_unified_plan
    original_invalidate = planner_class.invalidate_async

    @wraps(original_init)
    def initialize(planner, *args, **kwargs):
        original_init(planner, *args, **kwargs)
        planner._runtime_plan_reuse = {
            "groups": {}, "stats": dict(hits=0, misses=0, builds=0, calls=0),
        }

    @wraps(original_build)
    def build(planner, family, option, *, logical_states=None):
        return build_cached_plan(
            planner, family, option, logical_states=logical_states,
            original_build=original_build,
        )

    @wraps(original_invalidate)
    def invalidate(planner, *args, **kwargs):
        result = original_invalidate(planner, *args, **kwargs)
        planner._runtime_plan_reuse["groups"].clear()
        return result

    planner_class.__init__ = initialize
    planner_class._build_unified_plan = build
    planner_class.invalidate_async = invalidate
    planner_class._runtime_plan_reuse_installed = True
    return planner_class
