"""Read-only facts for one serving-thread Factor valuation capture.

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
"""

from dataclasses import dataclass, field
import sys
from types import MappingProxyType


@dataclass(frozen=True)
class _Edge:
    parent: int
    start: int
    stop: int
    tokens: tuple


@dataclass(frozen=True)
class _RecordFact:
    record: object
    edge: int
    valid: bool
    identity: str | None
    evidence: tuple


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
        for edge in self._edges:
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
    """Freeze supported canonical owners; no cache, validation or LRU writes.

    _tree_prefix_tokens and _tree_edge_key are set by the producer after
    publication/split proves the endpoint and edge. Split keeps the child's
    tuple and node identity while this build follows its *current* parent/key. Missing
    Factor ancestors or FULL holes are supported negative validity facts.
    Fake stores, mixed namespaces, changed receipts and incompatible topology
    use the legacy fallback. Capture and consumption must be on one thread.
    """
    module = sys.modules.get("tree_factor_cache")
    cache_type = getattr(module, "TreeFullFactorCache", None)
    if cache_type is None or not isinstance(store, cache_type):
        return None
    from full_factor_cache import Record
    from sglang.srt.mem_cache.radix_cache import RadixKey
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
        for record in records:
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
                            and owner.tokens is getattr(owner, "_tree_prefix_tokens", None)
                            and key is getattr(owner, "_tree_edge_key", None)):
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
                path_valid.append(good)
        for record in records:
            index = indices[id(record.node)]
            edge = edges[index]
            if (edge.parent < 0 or len(record.tokens) != edge.stop
                    or record.span_start != edge.start or record.span_stop != edge.stop
                    or record.tokens[edge.start:edge.stop] != edge.tokens):
                return None
            binding = record.binding
            if binding.group != record.group:
                return None
            valid = bool(record.valid and path_valid[index]
                         and binding.generation == record.generation
                         and binding.source == 0 and edge.stop <= binding.stop)
            fact = _RecordFact(
                record, index, valid, _endpoint_identity(record, edge.stop),
                (record.group, record.generation, record.readers,
                 record.span_start, record.span_stop),
            )
            facts[id(record)] = fact
            by_stop.setdefault(edge.stop, []).append(fact)
        return TreeFactorFacts(store._ownership_version, store._cost_version, namespace,
                               tuple(edges), MappingProxyType(facts),
                               MappingProxyType({stop: tuple(candidates)
                                                 for stop, candidates in by_stop.items()}))
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None
