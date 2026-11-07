"""Candidate maintenance and selection for tree-owned Factors.

This module owns no persistent state. The store retains the candidate table,
valuation adapter and selected-action state consumed by the executor. Existing
store entry points retain observation and override hooks. Resource mutation and
execution validation remain in TreeFullFactorCache; pressure loops remain in
PagedFullFactorCache.
"""

from dataclasses import replace
import math
import time

from sglang.srt.mem_cache.full_factor.factor_reclaim_candidates import ReclaimAction


def maintain_candidates(store):
    start = time.perf_counter()
    if store._reclaim_candidate_reuse is not None:
        try:
            store._reclaim_candidate_reuse.maintain()
        finally:
            store.tree_stats["candidate_maintenance_ms"] += (time.perf_counter()-start)*1000
        return
    if store.value_adapter.refresh():
        store._cost_version += 1
        store._dirty = True
    if store._dirty:
        live = set()
        for record in store._node_records.values():
            live.add(record.group)
            pages = store._reclaim_pages(record)
            if not store._factor_leaf(record) or not pages or not store.pool.can_retire_shared(record.ref):
                store.candidates.discard(record.group)
                continue
            action = ReclaimAction(record.group, record.generation, 0, pages,
                                   store.value_adapter.loss(record, 0),
                                   store._cost_version, record.last_used)
            store.candidates.replace(record.group, (action,))
            store.tree_stats["candidate_updates"] += 1
        store._dirty = False
    store.tree_stats["candidate_maintenance_ms"] += (time.perf_counter()-start)*1000


def select_tail(store, record, action, required_pages):
    store.tail_stats["attempts"] += 1
    tree = record.tree
    can_split = getattr(tree, "can_split_node_for_maintenance", None)
    split = getattr(tree, "split_node_for_maintenance", None)
    if not callable(can_split) or not callable(split):
        store._tail_fallback("capability")
        return action
    if action.loss_ms is None:
        store._tail_fallback("unknown_loss")
        return action
    alignment = math.lcm(16, tree.page_size)
    desired = min(required_pages + store.tail_reclaim_headroom_pages, action.expected_pages)
    # k is an absolute endpoint; the facade receives an edge-relative length.
    pages = 0
    for offset in range(len(record.ref.pages) - 1, -1, -1):
        page = record.ref.pages[offset]
        pages += int(store.pool._cache_refs[page] == 1 and store.pool._reader_refs[page] == 0)
        k = record.ref.source.token_length + offset * 16
        if record.span_start < k < record.span_stop and k % alignment == 0 and pages >= desired:
            if not can_split(record.node_id, k - record.span_start):
                store._tail_fallback("split_rejected")
                return action
            loss = store.value_adapter.loss(record, k)
            if loss is None:
                store._tail_fallback("unknown_loss")
                return action
            if not math.isfinite(loss) or loss < 0:
                store._tail_fallback("invalid_loss")
                return action
            if loss > action.loss_ms:
                store._tail_fallback("higher_loss")
                return action
            store.tail_stats["selected"] += 1
            store.tail_reclaim_reason = "selected"
            store._selected_tail_request = (required_pages, desired, store.tail_reclaim_headroom_pages)
            return replace(action, keep_tokens=k, expected_pages=pages, loss_ms=loss)
    store._tail_fallback("geometry")
    return action


def select_record(store, required_pages):
    store._clear_reclaim_selection()
    store.tail_reclaim_reason = None
    if required_pages <= 0:
        return None
    store._maintain_candidates()

    def valid(action):
        return store.validate_reclaim_action(action)

    try:
        store._selected_action = store.candidates.select(required_pages, valid)
    except BaseException:
        if store._reclaim_candidate_reuse is not None:
            store._reclaim_candidate_reuse.clear()
            store._dirty = True
        raise
    if store._selected_action is not None:
        record = store.records[store._selected_action.group]
        if store._reclaim_candidate_reuse is not None:
            try:
                store._reclaim_candidate_reuse.selected(record, store._selected_action)
            except BaseException:
                store._clear_reclaim_selection()
                raise
        if not store.tail_reclaim_enabled:
            return record
        store._selected_whole_action = store._selected_action
        snapshot = store._reclaim_snapshot(record)
        if store.tail_reclaim_enabled and store._selected_action.expected_pages > required_pages:
            store._selected_action = store._select_tail(record, store._selected_action, required_pages)
        if snapshot != store._reclaim_snapshot(record):
            store._reject_reclaim("Tree Factor candidate changed during selection")
        store._selected_snapshot = snapshot
        store._selected_plan = store._selected_action
        return record
    # Boundary pages can be jointly owned by an unlocked leaf and parent.
    # Removing a zero-yield leaf may expose the parent as the next candidate.
    for record in sorted(store._node_records.values(), key=lambda r: (r.last_used, r.node_id)):
        if (store._factor_leaf(record) and not store.pool.has_readers(record.ref)
                and (not store.tail_reclaim_enabled or store._reclaim_pages(record) == 0)):
            store.tree_stats["zero_yield_fallbacks"] += 1
            if store.tail_reclaim_enabled:
                store._selected_snapshot = store._reclaim_snapshot(record)
            return record
    return None


def select_records(store, required_pages):
    """Select one bounded cover transaction, falling back to one action.

    All actions in a cover consume one score snapshot. The executor still
    validates identity, leaf status, readers, snapshots and page counts before
    every withdrawal; valuation refresh is deferred until the transaction ends.
    """
    store._clear_reclaim_selection()
    store.tail_reclaim_reason = None
    if required_pages <= 0:
        return ()
    store._maintain_candidates()

    def valid(action):
        return store.validate_reclaim_action(action)

    actions = ()
    try:
        if store.candidates.selection_mode == "bounded_cover":
            actions = store.candidates.select_cover(required_pages, valid, max_actions=4)
        if not actions:
            action = store.candidates.select(required_pages, valid)
            actions = (action,) if action is not None else ()
    except BaseException:
        if store._reclaim_candidate_reuse is not None:
            store._reclaim_candidate_reuse.clear()
            store._dirty = True
        raise

    output = []
    remaining = required_pages
    try:
        for whole_action in actions:
            record = store.records.get(whole_action.group)
            if record is None:
                raise RuntimeError("Tree Factor cover selected a missing record")
            if store._reclaim_candidate_reuse is not None:
                store._reclaim_candidate_reuse.selected(record, whole_action)
            selected = store._install_reclaim_handoff(record, whole_action, remaining)
            output.append((record, remaining))
            remaining -= selected.expected_pages
            if remaining <= 0:
                break
    except BaseException:
        store._clear_reclaim_selection()
        store._dirty = True
        raise
    return tuple(output)
