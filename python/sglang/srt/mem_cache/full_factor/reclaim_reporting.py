"""Existing bounded reclaim receipts, called explicitly around tree reclaim."""


def reclaim(store, record, required_pages, callback):
    handoff = store._selected_reclaims.get(record.group)
    action = handoff[0] if handoff is not None else store._selected_action
    parent = record.node.parent
    tail = dict(group=record.group, node_id=record.node_id,
        prefix_identity=record.ref.stop.prefix_hash, before_start=record.span_start,
        before_stop=record.span_stop, tree_parent_id=parent.id if parent is not None else None,
        required_pages=required_pages, keep_tokens=action.keep_tokens if action else 0,
        expected_pages=action.expected_pages if action else None,
        loss_ms=action.loss_ms if action else None)
    details = store.value_adapter.cached_loss_details(record, action.keep_tokens) if action else None
    cold = dict(group=record.group, start=record.span_start, stop=record.span_stop,
        prefix_identity=record.ref.stop.prefix_hash, required_pages=required_pages,
        loss_ms=action.loss_ms if action else None,
        empirical_ms=details["empirical_ms"] if details else None,
        cold_ms=details["cold_ms"] if details else None,
        witnesses=details["witnesses"] if details else [],
        expected_pages=action.expected_pages if action else None)
    if not store._cold_trace:
        cold["remaining_candidates"] = [dict(group=a.group, loss_ms=a.loss_ms,
            expected_pages=a.expected_pages) for entry in store.candidates._groups.values()
            for a in entry.actions]
    demand = dict(group=record.group, start=record.span_start, stop=record.span_stop,
        loss_ms=action.loss_ms if action else None,
        expected_pages=action.expected_pages if action else None,
        required_pages=required_pages, mode=store.value_adapter.demand_config.mode)
    before = store.pool.available_pages
    observer = getattr(store.runtime, "_deferix_observer", None)
    result = (observer.invoke(store, "reclaim", callback, record, required_pages)
              if observer is not None else callback(record, required_pages))
    freed = store.pool.available_pages - before
    demand["freed_pages"] = cold["freed_pages"] = tail["freed_pages"] = freed
    tail["action"] = "trim" if tail["keep_tokens"] > 0 else "whole"
    tail["trim_start"] = tail["keep_tokens"] if tail["action"] == "trim" else tail["before_start"]
    tail["trim_stop"] = tail["before_stop"]
    receipt = getattr(store, "tail_reclaim_last_trim", None)
    tail["trim_receipt"] = dict(receipt) if tail["action"] == "trim" and receipt is not None else None
    tail["after_tree_parent_id"] = record.node.parent.id if record.node.parent is not None else None
    for row, field, dropped in ((demand, "_demand_reclaims", "_demand_reclaims_dropped"),
                                (cold, "_cold_trace", "_cold_dropped"),
                                (tail, "_tail_trace", "_tail_dropped")):
        rows = getattr(store, field)
        if len(rows) < 256:
            rows.append(row)
        else:
            setattr(store, dropped, getattr(store, dropped) + 1)
    return result
