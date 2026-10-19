"""Optional lifecycle facts for the first physical checkpoints, without D2H."""

import functools
import time


def install(hooks, cache_class):
    from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner

    def emit(kind, **values):
        if hooks.ENABLED and hooks.MEASURE:
            hooks.emit(dict(kind=kind, time_ns=time.perf_counter_ns(), **values))

    original_init = cache_class.__init__

    @functools.wraps(original_init)
    def initialize(cache, *args, **kwargs):
        original_init(cache, *args, **kwargs)

        def route(rid, record, endpoint, source, source_route, promote, reused_from):
            emit("cold_restore", rid=rid, record=record.group,
                 generation=record.generation, endpoint=endpoint, source=source,
                 source_route=source_route, reused_from=reused_from,
                 promotions={str(p): [r for r, _ in rows]
                                                       for p, rows in promote.items()})

        cache.trace_restore = route

    cache_class.__init__ = initialize
    original_publish = cache_class.publish

    @functools.wraps(original_publish)
    def publish(cache, tree, req, tokens):
        record = cache.pending.get(req.rid)
        result = original_publish(cache, tree, req, tokens)
        if record is not None:
            emit("cold_factor_publish", rid=req.rid, record=record.group,
                 generation=record.generation, endpoint=len(record.tokens), valid=record.valid)
        return result

    cache_class.publish = publish
    original_update = StatePlanTransition.update

    @functools.wraps(original_update)
    def update(transition, generation, desired):
        result = original_update(transition, generation, desired)
        emit("cold_desired", generation=generation,
             desired=[dict(route=route, identity=identity) for route, identity in desired.items()])
        return result

    StatePlanTransition.update = update
    original_observe = ConvReplayOnlinePlanner.observe

    @functools.wraps(original_observe)
    def observe(planner, *args, **kwargs):
        result = original_observe(planner, *args, **kwargs)
        stack = hooks.STACK.get()
        emit("cold_observation", rids=stack[-1]["rids"] if stack else [],
             event=dict(planner.last_event))
        return result

    ConvReplayOnlinePlanner.observe = observe
