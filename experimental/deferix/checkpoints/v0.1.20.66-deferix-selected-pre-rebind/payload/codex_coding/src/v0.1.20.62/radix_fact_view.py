"""Read-only view over existing UnifiedTree facts for Full Factor consumers.

This module deliberately does not build a second tree, cache dynamic validity,
or decide physical retirement. It exposes existing node/key/component metadata
and the canonical Full Factor record association for a later P3 integration.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RadixRecordFact:
    record: object
    node: object
    parent: object
    key: object
    token_ids: object
    component_data: object
    metadata: object


class RadixFactView:
    """A non-owning view; all returned objects belong to the live tree/store."""

    def __init__(self, store):
        self.store = store
        self.tree = self._tree()
        self.core = getattr(self.tree, "tree_core", None)

    def _tree(self):
        records = getattr(self.store, "_node_records", {})
        for record in records.values():
            tree = getattr(record, "tree", None)
            if tree is not None:
                return tree
        return None

    def records(self):
        """Return the live canonical record objects without sorting or copying."""
        return tuple(getattr(self.store, "_node_records", {}).values())

    def record_fact(self, record):
        node = getattr(record, "node", None)
        if node is None or self.core is None:
            return None
        node_id = getattr(record, "node_id", node.id)
        try:
            canonical_node = self.core.node_by_id(node_id)
        except (AttributeError, KeyError, IndexError, TypeError):
            return None
        if canonical_node is not node:
            return None
        component_data = getattr(node, "component_data", None)
        metadata = None
        try:
            from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

            metadata = component_data[ComponentType.MAMBA].metadata
        except (AttributeError, KeyError, IndexError, TypeError):
            metadata = None
        if metadata is None and isinstance(component_data, (tuple, list)):
            try:
                metadata = component_data[1].metadata
            except (AttributeError, IndexError):
                metadata = None
        key = getattr(canonical_node, "key", None)
        return RadixRecordFact(
            record=record,
            node=canonical_node,
            parent=getattr(canonical_node, "parent", None),
            key=key,
            token_ids=getattr(key, "token_ids", None),
            component_data=component_data,
            metadata=metadata,
        )

    def node(self, node_id):
        if self.core is None:
            return None
        return self.core.node_by_id(node_id)

    def prefix_hashes(self, node):
        if self.core is None or node is None:
            return ()
        getter = getattr(self.core, "get_prefix_hash_values", None)
        if getter is None:
            return ()
        return tuple(getter(node.id))
