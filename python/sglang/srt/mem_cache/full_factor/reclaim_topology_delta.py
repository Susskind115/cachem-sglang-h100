"""Bounded, speculative leaf appends after record_set_changed.

The entry hook must remain opt-in via store.use_topology_delta. This helper
never publishes a topology or retains validity. A successful result has passed
the ordinary structural validator; the caller must still build fresh dynamic
facts. Old partition reuse, an append, and a full build are distinct outcomes.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TopologyDelta:
    topology: object = None
    reason: str | None = None
    needed: frozenset = frozenset()
    delta_new_edges: int = 0
    delta_reused_edges: int = 0


def try_append_topology(saved, store, tree, core, namespace, records, owners):
    """Return a checked temporary partition, or a reason to fully rebuild.

    Call only after ordinary reuse rejects record_set_changed. Parents must
    belong to the original saved partition, never another appended node.
    delta_reused_edges counts needed old edges (including the root), not dormant
    retained edges or avoided dynamic checks. No result mutates saved or store.
    """
    if getattr(store, "use_topology_delta", False) is not True:
        return TopologyDelta(reason="disabled")

    from sglang.srt.mem_cache.full_factor.full_factor_cache import Record
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.full_factor.tree_factor_facts import (
        _Edge, _RecordStaticFact, _TransactionTopology, _endpoint_identity,
        _reuse_transaction_topology,
    )

    try:
        if type(saved) is not _TransactionTopology or saved.store is not store:
            return TopologyDelta(reason="store_changed")
        if saved.tree is not tree or saved.core is not core:
            return TopologyDelta(reason="tree_changed")
        if saved.namespace != namespace:
            return TopologyDelta(reason="namespace_changed")
        limit = store.value_adapter.limits.records
        if type(limit) is not int or limit <= 0:
            return TopologyDelta(reason="invalid_limit")
        if (len(owners) != len(store._node_records) or len(records) != len(owners)
                or any(a is not b for a, b in zip(records, owners.values()))):
            return TopologyDelta(reason="noncanonical_records")

        added = []
        for node_id, record in owners.items():
            if (type(record) is not Record or record.tree is not tree
                    or record.node_id != node_id or record.node.id != node_id
                    or store._node_records.get(node_id) is not record
                    or store.records.get(record.group) is not record
                    or type(record.tokens) is not tuple
                    or record.tokens is not getattr(record, "_tree_prefix_tokens", None)
                    or record._extra_key != namespace):
                return TopologyDelta(reason="record_receipt_changed")
            previous = saved.owners.get(node_id)
            if previous is not None:
                if previous is not record:
                    return TopologyDelta(reason="owner_replaced")
            elif id(record.node) in saved.indices:
                return TopologyDelta(reason="node_already_saved")
            else:
                added.append(record)
        if not added:
            return TopologyDelta(reason="no_new_records")
        if len(saved.edges) + len(added) > 2 * limit + 1:
            return TopologyDelta(reason="edge_limit")

        nodes, edges = list(saved.nodes), list(saved.edges)
        static_facts, indices = list(saved.static_facts), dict(saved.indices)
        for record in added:
            node = record.node
            if type(node) is not UnifiedTreeNode or core.node_by_id(node.id) is not node:
                return TopologyDelta(reason="new_node_changed")
            parent = saved.indices.get(id(node.parent))
            if parent is None or saved.nodes[parent] is not node.parent:
                return TopologyDelta(reason="parent_not_saved")
            # A tail's retired right child remains a KV child of the new leaf.
            if any(child.id in owners for child in node.children.values()):
                return TopologyDelta(reason="new_node_not_leaf")
            key = node.key
            if (type(key) is not RadixKey or key.is_bigram or key.extra_key != namespace
                    or len(key) <= 0 or key is not getattr(record, "_tree_edge_key", None)
                    or node.parent.children.get(key.child_key(core.page_size)) is not node):
                return TopologyDelta(reason="new_key_receipt_changed")
            start, stop = saved.edges[parent].stop, saved.edges[parent].stop + len(key)
            if (type(record.span_start) is not int or type(record.span_stop) is not int
                    or (record.span_start, record.span_stop) != (start, stop)
                    or len(record.tokens) != stop):
                return TopologyDelta(reason="new_bounds_changed")
            endpoint = record.ref.stop
            if (type(endpoint) is not ReplaySSMLogicalNodeId
                    or type(endpoint.token_length) is not int
                    or type(endpoint.prefix_hash) is not str):
                return TopologyDelta(reason="unsupported_endpoint")
            identity = _endpoint_identity(record, stop)
            if identity is None:
                return TopologyDelta(reason="invalid_endpoint")
            tokens = record.tokens[start:stop]
            if any(current != frozen for current, frozen in zip(key, tokens)):
                return TopologyDelta(reason="new_edge_content_changed")
            indices[id(node)] = len(nodes)
            nodes.append(node)
            edges.append(_Edge(parent, start, stop, tokens))
            static_facts.append(_RecordStaticFact(
                record.tokens, key, start, stop, endpoint, tokens, identity,
            ))

        candidate = _TransactionTopology(
            store, tree, core, namespace, dict(owners), tuple(nodes), tuple(edges),
            indices, tuple(static_facts),
        )
        needed = set()
        reason = _reuse_transaction_topology(
            candidate, store, tree, core, namespace, records, owners, RadixKey, needed,
        )
        if reason is not None:
            return TopologyDelta(reason="live_" + reason)
        return TopologyDelta(
            topology=candidate, needed=frozenset(needed), delta_new_edges=len(added),
            delta_reused_edges=sum(index < len(saved.edges) for index in needed),
        )
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return TopologyDelta(reason="invalid_delta_input")


def try_extend(saved, store, tree, core, namespace, records, owners):
    """Public entry point for the bounded append attempt.

    Unexpected helper failures are ordinary delta rejection. The caller keeps
    the legacy full builder path and never publishes a partial topology.
    """
    try:
        return try_append_topology(saved, store, tree, core, namespace, records, owners)
    except Exception:
        return TopologyDelta(reason="exception")
