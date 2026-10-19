"""Opt-in transaction boundary around the existing Factor prepare call."""

import functools
from focused_tail_observer import _objects
from factor_reclaim_value import FactorReclaimValueAdapter


def install(base, enabled):
    FactorReclaimValueAdapter.use_reclaim_group_reuse=bool(enabled)
    if not enabled:
        return
    cache_type=next(obj.FullFactorCache for obj in _objects(base) if hasattr(obj,"FullFactorCache"))
    original=cache_type.prepare
    if getattr(original,"_reclaim_group_reuse_scope",False):
        return

    @functools.wraps(original)
    def prepare(store,*args,**kwargs):
        with store.value_adapter.reclaim_reuse_scope():
            return original(store,*args,**kwargs)

    prepare._reclaim_group_reuse_scope=True
    cache_type.prepare=prepare
