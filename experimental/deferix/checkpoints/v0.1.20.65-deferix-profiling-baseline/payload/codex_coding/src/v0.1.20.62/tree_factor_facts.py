"""Tree-read-only facts for one serving-thread Factor valuation capture.

The producer's _tree_prefix_tokens receipt proves immutable endpoint content.
Each build reads the current ancestor closure and freezes existing radix edges
in parent-before-child order; it creates no tree and calls no matching API.
Validity is inherited once per ancestor. LCP reads each frozen edge at most
once per query, shared by every canonical record. Only a matched endpoint can
lend its existing SHA256 uint64-LE identity; interior positions fall back.

Keep this object local to _capture, never in FactorCostSnapshot or across
captures. Versions are evidence only: FULL residency and readers can change
without advancing the ownership version. Unsupported stores/records return
None so the caller retains its original validation and content computation.
Only receipt-proven immutable edge content and endpoint format may be memoized
on a canonical record. An explicit transaction may retain validated topology;
validity and query matches always remain capture-local.
"""

from dataclasses import dataclass, field
import sys
from types import MappingProxyType


# The measured candidate lowers snapshot cost but regresses online TTFT.
use_record_fact_cache = False


@dataclass(frozen=True)
class _Edge:
    parent: int
    start: int
    stop: int
    tokens: tuple


@dataclass(frozen=True)
class _RecordStaticFact:
    prefix_tokens: tuple
    key: object
    start: int
    stop: int
    endpoint: object
    edge_tokens: tuple
    identity: str | None


@dataclass(frozen=True)
class _RecordFact:
    record: object
    edge: int
    valid: bool
    identity: str | None
    evidence: tuple


@dataclass(frozen=True)
class _TransactionTopology:
    store: object
    tree: object
    core: object
    namespace: str | None
    owners: dict
    nodes: tuple
    edges: tuple
    indices: dict
    static_facts: tuple


@dataclass(frozen=True)
class TreeFactorFacts:
    """Snapshot-local lookup; record identity, not group/id reuse, is required."""

    token_identity_compatible = True

    ownership_version: object
    cost_version: object
    namespace: str | None
    _edges: tuple
    _records: object
    _records_by_stop: object
    _matches: dict = field(default_factory=dict, repr=False, compare=False)
    static_cache_hits: int = 0
    static_cache_misses: int = 0
    static_cache_tokens: int = 0
    _needed_edges: frozenset | None = field(default=None, repr=False, compare=False)

    def _record(self, record):
        fact = self._records.get(id(record))
        return fact if fact is not None and fact.record is record else None

    def valid_record(self, record) -> bool | None:
        fact = self._record(record)
        return None if fact is None else fact.valid

    def _matching_edges(self, prefix):
        if type(prefix) is not tuple:
            return None
        cached = self._matches.get(id(prefix))
        if cached is not None and cached[0] is prefix:
            return cached[1]
        lengths = []
        for index, edge in enumerate(self._edges):
            if self._needed_edges is not None and index not in self._needed_edges:
                lengths.append(0)
                continue
            if edge.parent < 0:
                lengths.append(0)
                continue
            matched = lengths[edge.parent]
            if matched == edge.start:
                limit = max(0, min(len(edge.tokens), len(prefix) - edge.start))
                if edge.tokens[:limit] == prefix[edge.start:edge.start + limit]:
                    matched += limit
                else:
                    low, high = 0, limit - 1
                    while low < high:
                        middle = (low + high + 1) // 2
                        if edge.tokens[:middle] == prefix[edge.start:edge.start + middle]:
                            low = middle
                        else:
                            high = middle - 1
                    matched += low
            lengths.append(matched)
        result = tuple(lengths)
        # Keep the prefix itself alive, preventing id reuse within this capture.
        self._matches[id(prefix)] = prefix, result
        return result

    def matching_lengths(self, prefix: tuple, records) -> tuple[int, ...] | None:
        selected = tuple(self._record(record) for record in records)
        if any(fact is None for fact in selected):
            return None
        lengths = self._matching_edges(prefix)
        if lengths is None:
            return None
        return tuple(lengths[fact.edge] for fact in selected)

    def prefix_identity(self, prefix, position) -> str | None:
        if type(position) is not int or position <= 0:
            return None
        candidates = self._records_by_stop.get(position)
        if not candidates or type(prefix) is not tuple or position > len(prefix):
            return None
        lengths = self._matching_edges(prefix)
        if lengths is None:
            return None
        for fact in candidates:
            if lengths[fact.edge] == position and fact.identity is not None:
                return fact.identity
        return None


def _endpoint_identity(record, stop):
    endpoint = record.ref.stop
    identity = endpoint.prefix_hash
    if (endpoint.token_length != stop or type(identity) is not str
            or not identity.startswith("sha256:") or len(identity) != 71
            or any(c not in "0123456789abcdef" for c in identity[7:])):
        return None
    return identity


def build_tree_factor_facts(store) -> TreeFactorFacts | None:
    """Freeze canonical owners without Tree/LRU/store-stat writes.

    _tree_prefix_tokens and _tree_edge_key are set by the producer after
    publication/split proves the endpoint and edge. Split keeps the child's
    tuple and node identity while this build follows its *current* parent/key. Missing
    Factor ancestors or FULL holes are supported negative validity facts.
    Fake stores, mixed namespaces, changed receipts and incompatible topology
    use the legacy fallback. Capture and consumption must be on one thread.
    With use_record_fact_cache enabled, each record holds at most one
    _tree_fact_static_cache entry, replaced on changed receipts/bounds/endpoint.
    Hits/misses count eligible records; static_cache_tokens counts edge token
    references in canonical caches used by this capture, including misses.
    It does not measure total host memory. Disabling retains the original path.
    """
    return _build_tree_factor_facts(store)


def _reuse_transaction_topology(saved, store, tree, core, namespace, records, owners,
                                RadixKey, needed):
    """Validate current structure before lending any cached edge or index.

    Receipts prove content, not residency or binding validity. Unproven edges
    and mutable endpoints deliberately take the full builder path.
    """
    if saved.store is not store:
        return "store_changed"
    if saved.tree is not tree or saved.core is not core:
        return "tree_changed"
    if saved.namespace != namespace:
        return "namespace_changed"
    # Withdrawals keep the existing flattened partition. Only live owners are
    # emitted below; a retired ancestor cannot lend validity or an endpoint.
    if any(saved.owners.get(record.node_id) is not record for record in records):
        return "record_set_changed"
    # Walk immutable parent indices once per needed edge. Dormant branches
    # cannot affect a live record, so neither their KV nor tokens are read.
    for record in records:
        index = saved.indices.get(id(record.node))
        if index is None or saved.nodes[index] is not record.node:
            return "record_node_changed"
        while index >= 0 and index not in needed:
            needed.add(index)
            index = saved.edges[index].parent
    for index, node in enumerate(saved.nodes):
        if index not in needed:
            continue
        edge = saved.edges[index]
        if core.node_by_id(node.id) is not node:
            return "node_changed"
        if edge.parent < 0:
            if node is not core.root_node or node.parent is not None:
                return "root_changed"
            continue
        if node.parent is not saved.nodes[edge.parent]:
            return "parent_changed"
        static = saved.static_facts[index]
        if static is None:
            return "unproven_static_fact"
        owner = owners.get(node.id)
        if owner is not None and owner.node is not node:
            return "owner_changed"
        key = node.key
        if key is not static.key:
            return "key_changed"
        if (not isinstance(key, RadixKey) or key.is_bigram
                or key.extra_key != namespace or len(key) != edge.stop - edge.start
                or node.parent.children.get(key.child_key(core.page_size)) is not node):
            return "key_topology_changed"
        if owner is None:
            # The publication receipt no longer belongs to a live owner. Check
            # the current KV edge content without allocating another tuple.
            if any(current != frozen for current, frozen in zip(key, edge.tokens)):
                return "retired_edge_content_changed"
        else:
            if (static.prefix_tokens is not owner.tokens
                    or key is not getattr(owner, "_tree_edge_key", None)):
                return "content_receipt_changed"
            if owner.ref.stop is not static.endpoint:
                return "endpoint_changed"
    return None


def _build_tree_factor_facts(store, *, _transaction=None) -> TreeFactorFacts | None:
    module = sys.modules.get("tree_factor_cache")
    cache_type = getattr(module, "TreeFullFactorCache", None)
    if cache_type is None or not isinstance(store, cache_type):
        return None
    from full_factor_cache import Record
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
        ComponentType, UnifiedTreeCore, UnifiedTreeNode,
    )

    try:
        owners = dict(store._node_records)
        records = tuple(owners.values())
        namespaces = {record._extra_key for record in records}
        if len(namespaces) > 1 or any(ns is not None and type(ns) is not str
                                      for ns in namespaces):
            return None
        namespace = next(iter(namespaces), None)
        tree = records[0].tree if records else None
        core = tree.tree_core if tree is not None else None
        if core is not None and not isinstance(core, UnifiedTreeCore):
            return None
        for node_id, record in owners.items():
            if (not isinstance(record, Record) or record.tree is not tree
                    or record.node_id != node_id or record.node.id != node_id
                    or store.records.get(record.group) is not record
                    or type(record.tokens) is not tuple
                    or record.tokens is not getattr(record, "_tree_prefix_tokens", None)):
                return None
        # Include only canonical owners. Captures and request leases are not
        # nodes and deliberately remain unsupported by valid_record().
        edges, indices, path_valid, facts, by_stop = [], {}, [], {}, {}
        nodes = []
        static_facts = []
        hits = misses = cached_tokens = 0
        needed = set()
        saved = _transaction._topology if _transaction is not None else None
        if saved is not None:
            reason = _reuse_transaction_topology(
                saved, store, tree, core, namespace, records, owners, RadixKey, needed,
            )
            if reason is not None:
                _transaction._fallback_reason = reason
                saved = None
        if saved is not None:
            edges, indices = saved.edges, saved.indices
            nodes, static_facts = saved.nodes, saved.static_facts
            for index, node in enumerate(nodes):
                if index not in needed:
                    path_valid.append(False)
                    continue
                edge = edges[index]
                owner = owners.get(node.id)
                good = (True if edge.parent < 0 else bool(
                    path_valid[edge.parent] and owner is not None and owner.valid
                    and node.component_data[ComponentType.FULL].value is not None
                    and owner.span_start == edge.start and owner.span_stop == edge.stop
                ))
                path_valid.append(good)
            _transaction._reused = True
        for record in (() if saved is not None else records):
            chain, pending = [], set()
            node = record.node
            while id(node) not in indices:
                if (not isinstance(node, UnifiedTreeNode) or id(node) in pending
                        or core.node_by_id(node.id) is not node):
                    return None
                pending.add(id(node))
                chain.append(node)
                if node.parent is None:
                    if node is not core.root_node:
                        return None
                    break
                node = node.parent
            for node in reversed(chain):
                static = None
                if node is core.root_node:
                    edge, good = _Edge(-1, 0, 0, ()), True
                else:
                    key = node.key
                    if (not isinstance(key, RadixKey) or key.is_bigram
                            or key.extra_key != namespace or len(key) <= 0
                            or node.parent.children.get(key.child_key(core.page_size)) is not node):
                        return None
                    parent = indices[id(node.parent)]
                    start = edges[parent].stop
                    stop = start + len(key)
                    owner = owners.get(node.id)
                    # The paired producer receipts prove these int objects
                    # already represent this edge; avoid reboxing its array.
                    if (owner is not None
                            and owner.node is node
                            and owner.tokens is getattr(owner, "_tree_prefix_tokens", None)
                            and key is getattr(owner, "_tree_edge_key", None)):
                        endpoint = owner.ref.stop
                        # Exact frozen endpoint and immutable scalar fields only.
                        # Mutable duck types/subclasses retain legacy validation.
                        if ((_transaction is not None or use_record_fact_cache)
                                and type(endpoint) is ReplaySSMLogicalNodeId
                                and type(endpoint.token_length) is int
                                and type(endpoint.prefix_hash) is str):
                            cached = (getattr(owner, "_tree_fact_static_cache", None)
                                      if _transaction is None else None)
                            if (type(cached) is _RecordStaticFact
                                    and cached.prefix_tokens is owner.tokens
                                    and cached.key is key
                                    and cached.start == start and cached.stop == stop
                                    and cached.endpoint is endpoint):
                                static = cached
                                hits += 1
                            else:
                                static = _RecordStaticFact(
                                    owner.tokens, key, start, stop, endpoint,
                                    owner.tokens[start:stop], _endpoint_identity(owner, stop),
                                )
                                misses += 1
                            tokens = static.edge_tokens
                            cached_tokens += len(tokens)
                        else:
                            tokens = owner.tokens[start:stop]
                    else:
                        tokens = tuple(key)
                    edge = _Edge(parent, start, stop, tokens)
                    good = bool(path_valid[parent] and owner is not None
                                and owner.valid
                                and node.component_data[ComponentType.FULL].value is not None
                                and owner.span_start == start and owner.span_stop == edge.stop)
                indices[id(node)] = len(edges)
                edges.append(edge)
                if _transaction is not None:
                    nodes.append(node)
                path_valid.append(good)
                static_facts.append(static)
        for record in records:
            index = indices[id(record.node)]
            edge = edges[index]
            static = static_facts[index]
            if (edge.parent < 0 or len(record.tokens) != edge.stop
                    or record.span_start != edge.start or record.span_stop != edge.stop
                    or (static is None
                        and record.tokens[edge.start:edge.stop] != edge.tokens)):
                return None
            binding = record.binding
            if binding.group != record.group:
                return None
            valid = bool(record.valid and path_valid[index]
                         and binding.generation == record.generation
                         and binding.source == 0 and edge.stop <= binding.stop)
            if static is not None and _transaction is None:
                record._tree_fact_static_cache = static
            fact = _RecordFact(
                record, index, valid,
                static.identity if static is not None else _endpoint_identity(record, edge.stop),
                (record.group, record.generation, record.readers,
                 record.span_start, record.span_stop),
            )
            facts[id(record)] = fact
            by_stop.setdefault(edge.stop, []).append(fact)
        frozen_edges = tuple(edges)
        if _transaction is not None:
            _transaction._topology = _TransactionTopology(
                store, tree, core, namespace, owners, tuple(nodes), frozen_edges,
                indices, tuple(static_facts),
            )
        return TreeFactorFacts(store._ownership_version, store._cost_version, namespace,
                               frozen_edges, MappingProxyType(facts),
                               MappingProxyType({stop: tuple(candidates)
                                                 for stop, candidates in by_stop.items()}),
                               static_cache_hits=hits if _transaction is None else 0,
                               static_cache_misses=misses if _transaction is None else 0,
                               static_cache_tokens=cached_tokens if _transaction is None else 0,
                               _needed_edges=frozenset(needed) if saved is not None else None)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None
