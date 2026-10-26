"""Temporary whole-path ablation, installed only by the common_off launcher.

common_off combines diagnostics_off with install(cache_class). The two copied
bodies omit only ownership_version increment and split candidate discard.
Tail-enabled instances delegate to the captured original methods. This assumes
the tail switch is fixed at construction; it does not change the switch, shared
CandidateTable methods, retirement, reports, or the baseline engine.
"""

import ast
import inspect
import textwrap


def _whole_changed(self):
    self._dirty = True
    callback = getattr(self.value_adapter, "coverage_changed", None)
    if callback is not None:
        callback()


def _whole_on_node_split(self, new_parent, child):
    self._frontier_event("split", new_parent, child)
    record = self._node_records.get(child.id)
    if record is None:
        return
    start, stop, middle = record.span_start, record.span_stop, self._depth(new_parent)
    if not start < middle < stop or len(child.key) != stop-middle:
        raise RuntimeError("Factor/tree split interval mismatch")
    old_ref = record.ref
    left = self._slice_owner(old_ref, record.tokens, start, middle, f"edge-{new_parent.id}")
    try:
        right = self._slice_owner(old_ref, record.tokens, middle, stop, f"edge-{child.id}")
    except Exception:
        self.pool.retire_shared(left)
        raise
    # Core split copied the child's old binding into the new parent. Remove
    # those owners together, then publish two canonical edge bindings.
    record.tree.unregister_convreplay_logical_span(record.binding)
    record.span_start, record.ref = middle, right
    record._tree_edge_key = child.key
    self._new_interval(record.tree, new_parent, record.tokens, start, middle,
                       left, record._extra_key, age=record.last_used)
    self._bind(record)
    self._index_record(record)
    self._release_owner(old_ref)
    self.tree_stats["split_intervals"] += 1
    self._changed()
    self._frontier_event("settled")


def validate_source_structure(cache_class):
    """Fail before installation if copies differ beyond the two omitted lines."""
    pairs = (
        (cache_class._changed, _whole_changed, "self._ownership_version += 1"),
        (cache_class.on_node_split, _whole_on_node_split,
         "self.candidates.discard(record.group)"),
    )
    for original, copied, omitted in pairs:
        source = ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
        target = ast.parse(textwrap.dedent(inspect.getsource(copied))).body[0]
        statement = ast.dump(ast.parse(omitted).body[0], include_attributes=False)
        matches = [i for i, node in enumerate(source.body)
                   if ast.dump(node, include_attributes=False) == statement]
        if len(matches) != 1:
            raise ValueError(f"Whole common ablation source changed: {original.__name__}")
        del source.body[matches[0]]
        source.name = target.name
        if ast.dump(source, include_attributes=False) != ast.dump(target, include_attributes=False):
            raise ValueError(f"Whole common ablation copy drift: {original.__name__}")


def install(cache_class):
    """Install after diagnostics_off setup; leave tail-enabled behavior intact."""
    if cache_class.__dict__.get("_whole_common_fastpath_installed", False):
        return cache_class
    validate_source_structure(cache_class)
    original_changed = cache_class._changed
    original_split = cache_class.on_node_split

    def changed(self):
        if self.tail_reclaim_enabled:
            return original_changed(self)
        return _whole_changed(self)

    def on_node_split(self, new_parent, child):
        if self.tail_reclaim_enabled:
            return original_split(self, new_parent, child)
        return _whole_on_node_split(self, new_parent, child)

    cache_class._changed = changed
    cache_class.on_node_split = on_node_split
    cache_class._whole_common_fastpath_installed = True
    return cache_class
