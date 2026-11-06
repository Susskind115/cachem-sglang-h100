"""Tree-read-only facts for one serving-thread Factor valuation capture.

The producer's _tree_prefix_tokens receipt proves immutable endpoint content.
Each build reads the current ancestor closure and freezes existing radix edges
in parent-before-child order; it creates no tree and calls no matching API.
Validity is inherited once per ancestor. LCP computes requested edges and their
ancestors on demand, shared by every canonical record. Only a matched endpoint can
lend its existing canonical flat-token SHA256 identity; interior positions fall back.

Keep this object out of FactorCostSnapshot. Versions are evidence only:
FULL residency and readers can change
without advancing the ownership version. Unsupported stores/records return
None so the caller retains its original validation and content computation.
Only receipt-proven immutable edge content and endpoint format may be memoized
on a canonical record. An explicit transaction may retain validated topology;
validity always remains capture-local. Explicit snapshot reuse may lend query
matches across a validated, unchanged partition with shrinking live coverage.
"""

from dataclasses import dataclass, field
from array import array
import sys
import time
from types import MappingProxyType


# The measured candidate lowers snapshot cost but regresses online TTFT.
use_record_fact_cache = False


def _legacy_record_sources(store):
    """Return the original owner snapshot without consulting the radix view."""
    owners = dict(store._node_records)
    records = tuple(store._node_records.values())
    return owners, records, {}, {}


def _radix_record_sources(store, owners, records):
    """Return validated canonical records and their existing node/key objects."""
    from sglang.srt.mem_cache.full_factor.radix_fact_view import RadixFactView

    view = RadixFactView(store)
    canonical_records = view.records()
    if type(canonical_records) is not tuple or len(canonical_records) != len(owners):
        return None
    if any(left is not right for left, right in zip(canonical_records, records)):
        return None

    nodes, keys, seen = {}, {}, set()
    for record in canonical_records:
        node_id = getattr(record, "node_id", None)
        if node_id in seen or owners.get(node_id) is not record:
            return None
        seen.add(node_id)
        fact = view.record_fact(record)
        if fact is None or fact.record is not record:
            return None
        node, key = fact.node, fact.key
        if (node is None or key is None or getattr(node, "id", None) != node_id
                or getattr(record, "node", None) is not node
                or getattr(node, "key", None) is not key
                or store._node_records.get(node_id) is not record):
            return None
        nodes[id(record)] = node
        keys[id(record)] = key
    if len(seen) != len(records):
        return None
    return owners, canonical_records, nodes, keys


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
class _NodeStaticFact:
    """Static facts for one edge in a transaction-local radix view."""

    node: object
    parent: object
    key: object
    start: int
    stop: int
    edge_tokens: tuple
    record_fact: _RecordStaticFact | None


@dataclass(frozen=True)
class _RecordFact:
    record: object
    edge: int
    valid: bool
    identity: str | None
    evidence: tuple
    input_proof: object = field(default=None, repr=False, compare=False)
    # Guarantees only tuple/int/nonnegative tokens, not FULL residency or reader validity.
    validated_tokens: tuple | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _SourceIdentityFact:
    edge: int
    identity: str
    stats: object = field(repr=False, compare=False)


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
    node_static_facts: tuple = ()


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
    static_hits: int = 0
    static_misses: int = 0
    rebuilt_edges: int = 0
    rebuilt_tokens: int = 0
    dynamic_reused: int = 0
    dynamic_rebuilt: int = 0
    _needed_edges: frozenset | None = field(default=None, repr=False, compare=False)
    _input_token: object = field(default=None, repr=False, compare=False)

    def _record(self, record):
        fact = self._records.get(id(record))
        return fact if fact is not None and fact.record is record else None

    def valid_record(self, record) -> bool | None:
        fact = self._record(record)
        return None if fact is None else fact.valid

    def _matching_edges(self, prefix, indices=None):
        if type(prefix) is not tuple:
            return None
        cached = self._matches.get(id(prefix))
        # None is uncomputed; zero is a computed empty match. Inherited tuples
        # stay immutable when another capture fills a previously unqueried edge.
        lengths = (cached[1] if cached is not None and cached[0] is prefix
                   else (None,) * len(self._edges))
        pending = None
        for index in range(len(self._edges)) if indices is None else indices:
            if (lengths if pending is None else pending)[index] is not None:
                continue
            if pending is None:
                pending = list(lengths)
            ancestors = []
            while pending[index] is None:
                if self._needed_edges is not None and index not in self._needed_edges:
                    pending[index] = 0
                    break
                edge = self._edges[index]
                if edge.parent < 0:
                    pending[index] = 0
                    break
                ancestors.append(index)
                index = edge.parent
            while ancestors:
                index = ancestors.pop()
                edge = self._edges[index]
                matched = pending[edge.parent]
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
                pending[index] = matched
        if pending is None and cached is not None and cached[0] is prefix:
            return lengths
        result = tuple(pending) if pending is not None else lengths
        # Keep the prefix itself alive, preventing id reuse within this capture.
        self._matches[id(prefix)] = prefix, result
        return result

    def matching_lengths(self, prefix: tuple, records) -> tuple[int, ...] | None:
        selected = tuple(self._record(record) for record in records)
        if any(fact is None for fact in selected):
            return None
        lengths = self._matching_edges(prefix, (fact.edge for fact in selected))
        if lengths is None:
            return None
        return tuple(lengths[fact.edge] for fact in selected)

    def prefix_identity(self, prefix, position) -> str | None:
        if type(position) is not int or position <= 0:
            return None
        candidates = self._records_by_stop.get(position)
        if not candidates or type(prefix) is not tuple or position > len(prefix):
            return None
        lengths = self._matching_edges(prefix, (fact.edge for fact in candidates))
        if lengths is None:
            return None
        for fact in candidates:
            if type(fact) is _SourceIdentityFact:
                # An aligned source can precede this record's radix edge. The
                # complete inherited LCP proves the query shares that prefix.
                if lengths[fact.edge] >= position:
                    fact.stats["reclaim_tree_source_identity_hits"] += 1
                    return fact.identity
            elif lengths[fact.edge] == position and fact.identity is not None:
                return fact.identity
        return None

    def excludes_identity(self, prefix, position, expected) -> bool:
        """Use an already computed LCP to exclude one current endpoint identity."""
        if (type(prefix) is not tuple or type(position) is not int
                or not 0 < position <= len(prefix) or not expected):
            return False
        cached = self._matches.get(id(prefix))
        if cached is None or cached[0] is not prefix:
            return False
        for fact in self._records_by_stop.get(position, ()):
            if (type(fact) is not _RecordFact or not fact.valid
                    or fact.identity != expected or self._record(fact.record) is not fact
                    or self._edges[fact.edge].stop != position
                    or (self._needed_edges is not None and fact.edge not in self._needed_edges)):
                continue
            # Covered current endpoints inherit covered ancestors. A dormant
            # edge's zero sentinel must never serve as negative evidence.
            matched = cached[1][fact.edge]
            if matched is not None and 0 <= matched < position:
                return True
        return False


def _add_source_identity(store, record, edge, by_stop, endpoint_type, ref_type):
    """Index only an immutable source already proven by the tree producer."""
    if getattr(store, "use_reclaim_snapshot_reuse", False) is not True:
        return
    ref = record.ref
    if type(ref) is not ref_type:
        return
    source, stop = ref.source, ref.stop
    if (type(source) is not endpoint_type or type(stop) is not endpoint_type
            or type(source.token_length) is not int
            or type(stop.token_length) is not int
            or type(source.namespace) is not str
            or type(stop.namespace) is not str
            or source.namespace != stop.namespace
            or not 0 < source.token_length < stop.token_length
            or not store._has_boundary_receipt(record)):
        return
    identity = source.prefix_hash
    if (type(identity) is not str or not identity.startswith("sha256:")
            or len(identity) != 71
            or any(c not in "0123456789abcdef" for c in identity[7:])):
        return
    by_stop.setdefault(source.token_length, []).append(
        _SourceIdentityFact(edge, identity, store.reclaim_fact_stats))
    store.reclaim_fact_stats["reclaim_tree_source_identity_candidates"] += 1


def _endpoint_identity(record, stop):
    endpoint = record.ref.stop
    identity = endpoint.prefix_hash
    if (endpoint.token_length != stop or type(identity) is not str
            or not identity.startswith("sha256:") or len(identity) != 71
            or any(c not in "0123456789abcdef" for c in identity[7:])):
        return None
    return identity


_P3_FULL_FALLBACK = object()


def _record_static_fact(owner, key, start, stop, endpoint_type):
    """Return a proven owner fact, or None when the producer receipt is absent."""
    if (owner is None or owner.tokens is not getattr(owner, "_tree_prefix_tokens", None)
            or key is not getattr(owner, "_tree_edge_key", None)):
        return None
    endpoint = owner.ref.stop
    if (type(endpoint) is not endpoint_type or type(endpoint.token_length) is not int
            or type(endpoint.prefix_hash) is not str):
        return None
    return _RecordStaticFact(
        owner.tokens, key, start, stop, endpoint,
        owner.tokens[start:stop], _endpoint_identity(owner, stop),
    )


def _same_key_content(key, tokens):
    """Check an existing Radix key without allocating a token tuple."""
    try:
        return len(key) == len(tokens) and all(
            actual == expected for actual, expected in zip(key, tokens)
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _dynamic_receipt(record, node, component_type):
    """Capture the mutable fields needed before reusing one dynamic fact."""
    return (
        record.valid, record.generation, record.readers,
        record.span_start, record.span_stop, record.ref, record.binding,
        node.component_data[component_type].value,
    )


def _dynamic_receipt_matches(previous, current):
    """Use identity for mutable objects and value equality for scalar fields."""
    if type(previous) is not tuple or len(previous) != 8:
        return False
    if previous[:5] != current[:5]:
        return False
    return (previous[5] is current[5]
            and previous[6] is current[6]
            and previous[7] is current[7])


def _radix_transaction_facts(
    store, transaction, owners, records, record_node, node_key, tree, core, namespace,
    Record, RadixKey, ComponentType, UnifiedTreeNode, endpoint_type, capture,
    proof_module,
):
    """Build fresh dynamic facts while reusing unchanged radix edge facts.

    The return sentinel requests the ordinary complete builder. It is used for
    unknown topology or an unproven producer receipt; no partial result escapes.
    """
    from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayFactorRef

    saved = transaction._topology
    current_nodes, current_indices, parent_indices = [], {}, {}
    for record in records:
        chain, pending = [], set()
        node = record_node(record)
        while id(node) not in current_indices:
            if (not isinstance(node, UnifiedTreeNode) or id(node) in pending
                    or core.node_by_id(node.id) is not node):
                return _P3_FULL_FALLBACK
            pending.add(id(node))
            chain.append(node)
            if node.parent is None:
                if node is not core.root_node:
                    return _P3_FULL_FALLBACK
                break
            node = node.parent
        for node in reversed(chain):
            current_indices[id(node)] = len(current_nodes)
            current_nodes.append(node)

    for index, node in enumerate(current_nodes):
        if node is core.root_node:
            parent_indices[index] = -1
            continue
        parent = current_indices.get(id(node.parent))
        if parent is None:
            return _P3_FULL_FALLBACK
        parent_indices[index] = parent

    saved_context = (
        saved is not None
        and saved.store is store
        and saved.tree is tree
        and saved.core is core
        and saved.namespace == namespace
        and type(saved.node_static_facts) is tuple
        and len(saved.node_static_facts) == len(saved.nodes)
    )
    topology_exact = (saved_context and tuple(current_nodes) == saved.nodes
                      and all(saved.owners.get(record.node_id) is record
                              for record in records)
                      and len(saved.owners) == len(owners))

    direct_dirty = set()
    current_keys = []
    current_starts = []
    current_stops = []
    for index, node in enumerate(current_nodes):
        if node is core.root_node:
            current_keys.append(None)
            current_starts.append(0)
            current_stops.append(0)
            continue
        key = node_key(node)
        parent = node.parent
        if (not isinstance(key, RadixKey) or key.is_bigram
                or key.extra_key != namespace or len(key) <= 0
                or not isinstance(parent, UnifiedTreeNode)
                or parent.children.get(key.child_key(core.page_size)) is not node):
            return _P3_FULL_FALLBACK
        parent_index = parent_indices[index]
        start = current_stops[parent_index]
        current_keys.append(key)
        current_starts.append(start)
        current_stops.append(start + len(key))
        if not saved_context:
            continue
        old_index = saved.indices.get(id(node))
        if old_index is None:
            direct_dirty.add(index)
            continue
        old = saved.node_static_facts[old_index]
        owner = owners.get(node.id)
        old_owner = saved.owners.get(node.id)
        endpoint = getattr(getattr(owner, "ref", None), "stop", None)
        owner_static = _record_static_fact(owner, key, start, current_stops[index], endpoint_type)
        if (old.node is not node or old.parent is not parent or old.key is not key
                or old.start != start or old.stop != current_stops[index]
                or not _same_key_content(key, old.edge_tokens)
                or old_owner is not owner
                or (owner_static is None) != (old.record_fact is None)
                or (owner_static is not None and (
                    old.record_fact is None
                    or owner_static.prefix_tokens is not old.record_fact.prefix_tokens
                    or owner_static.key is not old.record_fact.key
                    or owner_static.start != old.record_fact.start
                    or owner_static.stop != old.record_fact.stop
                    or owner_static.endpoint is not old.record_fact.endpoint
                ))):
            direct_dirty.add(index)

    dirty = set(direct_dirty)
    for index in tuple(direct_dirty):
        ancestor = parent_indices[index]
        while ancestor >= 0:
            dirty.add(ancestor)
            ancestor = parent_indices[ancestor]
        # A changed edge changes the matching context for its descendants.
        for child in range(index + 1, len(current_nodes)):
            ancestor = parent_indices[child]
            while ancestor >= 0:
                if ancestor == index:
                    dirty.add(child)
                    break
                ancestor = parent_indices[ancestor]

    edges, static_facts, node_static_facts = [], [], []
    path_valid = []
    static_hits = static_misses = rebuilt_tokens = 0
    record_hits = record_misses = cached_tokens = 0
    static_sources = {}
    if saved_context:
        for index, node in enumerate(current_nodes):
            old_index = saved.indices.get(id(node))
            if old_index is not None and index not in dirty:
                static_sources[index] = old_index
    for index, node in enumerate(current_nodes):
        parent_index = parent_indices[index]
        owner = owners.get(node.id)
        old_index = static_sources.get(index)
        old_edge = saved.edges[old_index] if old_index is not None else None
        can_reuse_edge = (old_edge is not None
                          and old_edge.parent == parent_index
                          and old_edge.start == current_starts[index]
                          and old_edge.stop == current_stops[index])
        if old_index is not None and can_reuse_edge:
            edge = old_edge
            static = saved.static_facts[old_index]
            node_static = saved.node_static_facts[old_index]
            static_hits += 1
            if static is not None:
                record_hits += 1
            cached_tokens += len(edge.tokens)
        else:
            static_misses += 1
            if node is core.root_node:
                edge = _Edge(-1, 0, 0, ())
                static = None
                tokens = ()
                good = True
            else:
                key = current_keys[index]
                start, stop = current_starts[index], current_stops[index]
                old_static = (saved.static_facts[old_index]
                              if old_index is not None else None)
                static = (_record_static_fact(owner, key, start, stop, endpoint_type)
                           if old_static is None else old_static)
                if owner is not None and static is None:
                    return _P3_FULL_FALLBACK
                tokens = static.edge_tokens if static is not None else tuple(key)
                good = bool(path_valid[parent_index] and owner is not None
                            and owner.valid
                            and node.component_data[ComponentType.FULL].value is not None
                            and owner.span_start == start and owner.span_stop == stop)
                if static is not None:
                    record_misses += 1
                rebuilt_tokens += len(tokens)
                edge = _Edge(parent_index, start, stop, tokens)
            node_static = _NodeStaticFact(
                node, node.parent, current_keys[index], edge.start, edge.stop,
                edge.tokens, static,
            )
            if node is core.root_node:
                good = True
        if node is core.root_node:
            good = True
        else:
            # Dynamic validity is deliberately recomputed even for a static hit.
            good = bool(path_valid[parent_index] and owner is not None
                        and owner.valid
                        and node.component_data[ComponentType.FULL].value is not None
                        and owner.span_start == edge.start and owner.span_stop == edge.stop)
        edges.append(edge)
        static_facts.append(static)
        node_static_facts.append(node_static)
        path_valid.append(good)

    facts, by_stop = {}, {}
    previous_facts = getattr(transaction, "_previous_facts", None)
    events = getattr(transaction, "_events", None)
    dynamic_reuse_allowed = bool(
        topology_exact and not dirty and events is not None
        and previous_facts is not None and previous_facts._edges is saved.edges
    )
    affected_groups = transaction.affected_groups if dynamic_reuse_allowed else frozenset()
    dynamic_reused = dynamic_rebuilt = 0
    for record in records:
        index = current_indices.get(id(record_node(record)))
        if index is None:
            return _P3_FULL_FALLBACK
        edge, static = edges[index], static_facts[index]
        if (edge.parent < 0 or len(record.tokens) != edge.stop
                or record.span_start != edge.start or record.span_stop != edge.stop
                or (static is None and record.tokens[edge.start:edge.stop] != edge.tokens)):
            return _P3_FULL_FALLBACK
        binding = record.binding
        if binding.group != record.group:
            return _P3_FULL_FALLBACK
        node = record_node(record)
        previous = (previous_facts._records.get(id(record))
                    if dynamic_reuse_allowed and record.group not in affected_groups
                    else None)
        current_receipt = _dynamic_receipt(record, node, ComponentType.FULL)
        if (previous is not None and previous.record is record
                and previous.edge == index
                and _dynamic_receipt_matches(previous.evidence, current_receipt)):
            valid = previous.valid
            identity = previous.identity
            evidence = current_receipt
            dynamic_reused += 1
        else:
            valid = bool(record.valid and path_valid[index]
                         and binding.generation == record.generation
                         and binding.source == 0 and edge.stop <= binding.stop)
            identity = (static.identity if static is not None
                        else _endpoint_identity(record, edge.stop))
            evidence = current_receipt
            dynamic_rebuilt += 1
        input_proof = None
        if capture is not None and capture.active:
            input_proof = proof_module.RecordInputProof(
                capture.token, record, record.group, record.generation, record.tokens,
                namespace, (binding.group, binding.source, binding.stop,
                            binding.generation, binding.source_generation), record.tree,
            )
            capture.adapter._stats["record_input_proofs_produced"] += 1
        tokens = record.tokens
        fact = _RecordFact(
            record, index, valid, identity, evidence, input_proof,
            validated_tokens=(tokens if getattr(store, "use_native_prefix_invariants", False)
                              and type(record) is Record and type(tokens) is tuple
                              and getattr(record, "_validated_tokens", None) is tokens else None),
        )
        facts[id(record)] = fact
        by_stop.setdefault(edge.stop, []).append(fact)
        _add_source_identity(store, record, index, by_stop, endpoint_type,
                             ReplaySSMConvReplayFactorRef)

    if topology_exact and not dirty:
        frozen_edges = saved.edges
        frozen_nodes = saved.nodes
        frozen_indices = saved.indices
        frozen_static = saved.static_facts
        frozen_node_static = saved.node_static_facts
    else:
        frozen_edges = tuple(edges)
        frozen_nodes = tuple(current_nodes)
        frozen_indices = dict(current_indices)
        frozen_static = tuple(static_facts)
        frozen_node_static = tuple(node_static_facts)
    transaction._topology = _TransactionTopology(
        store, tree, core, namespace, owners, frozen_nodes, frozen_edges,
        frozen_indices, frozen_static, frozen_node_static,
    )
    transaction._reused = topology_exact and not dirty
    return TreeFactorFacts(
        store._ownership_version, store._cost_version, namespace,
        frozen_edges, MappingProxyType(facts),
        MappingProxyType({stop: tuple(candidates)
                          for stop, candidates in by_stop.items()}),
        static_cache_hits=record_hits,
        static_cache_misses=record_misses,
        static_cache_tokens=cached_tokens,
        static_hits=static_hits,
        static_misses=static_misses,
        rebuilt_edges=static_misses,
        rebuilt_tokens=rebuilt_tokens,
        dynamic_reused=dynamic_reused,
        dynamic_rebuilt=dynamic_rebuilt,
        _needed_edges=frozenset(range(len(frozen_edges))),
        _input_token=capture.token if capture is not None and capture.active else None,
    )


def build_tree_factor_facts(store) -> TreeFactorFacts | None:
    """Freeze canonical owners without Tree/LRU writes.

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
    Explicit snapshot reuse records source candidate/hit counts on the store;
    these are not also aggregated through the transaction report.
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


def _build_tree_factor_facts(
    store, *, _transaction=None, _skip_radix_reuse=False,
) -> TreeFactorFacts | None:
    module = sys.modules.get("sglang.srt.mem_cache.full_factor.tree_factor_cache")
    cache_type = getattr(module, "TreeFullFactorCache", None)
    if cache_type is None or not isinstance(store, cache_type):
        return None
    from sglang.srt.mem_cache.full_factor.full_factor_cache import Record
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.base_prefix_cache import ConvReplayLogicalSpanBinding
    from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayFactorRef
    from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
        ComponentType, UnifiedTreeCore, UnifiedTreeNode,
    )

    proof_module = sys.modules.get("sglang.srt.mem_cache.full_factor.reclaim_validation")
    capture = proof_module.record_input_capture.get() if proof_module is not None else None
    if capture is not None and (not capture.active or capture.store is not store
                                or not capture.adapter.use_record_input_proof):
        capture = None

    try:
        owners, records, canonical_nodes, canonical_keys = _legacy_record_sources(store)
        radix_enabled = getattr(store, "use_radix_fact_view", False) is True
        event_reuse_enabled = getattr(store, "use_fact_event_ledger", False) is True
        transactional_facts_enabled = radix_enabled or event_reuse_enabled
        radix_sources_valid = False
        if radix_enabled:
            try:
                radix_sources = _radix_record_sources(store, owners, records)
            except Exception:
                radix_sources = None
            if radix_sources is not None:
                owners, records, canonical_nodes, canonical_keys = radix_sources
                radix_sources_valid = True

        def record_node(record):
            return canonical_nodes.get(id(record), record.node)

        def node_key(node):
            return canonical_keys.get(id(node), node.key)

        namespaces = {record._extra_key for record in records}
        if len(namespaces) > 1 or any(ns is not None and type(ns) is not str
                                      for ns in namespaces):
            return None
        namespace = next(iter(namespaces), None)
        tree = records[0].tree if records else None
        core = tree.tree_core if tree is not None else None
        if core is not None and not isinstance(core, UnifiedTreeCore):
            return None
        if capture is not None and core is not None and (
                type(core) is not UnifiedTreeCore
                or getattr(core.node_by_id, "__func__", None) is not proof_module._NODE_BY_ID):
            capture.invalidate()
        for node_id, record in owners.items():
            if capture is not None and capture.active:
                binding = record.binding
                ref = record.ref
                if (type(record) is not Record or type(record.group) is not str
                        or type(record.generation) is not int or type(record.valid) is not bool
                        or type(record.slots) is not range
                        or type(binding) is not ConvReplayLogicalSpanBinding
                        or type(binding.group) is not str
                        or any(type(value) is not int for value in (
                            binding.source, binding.stop, binding.generation,
                            binding.source_generation, record.span_start, record.span_stop))
                        or type(ref) is not ReplaySSMConvReplayFactorRef
                        or type(ref.stop) is not ReplaySSMLogicalNodeId
                        or type(ref.stop.token_length) is not int
                        or type(ref.stop.prefix_hash) is not str):
                    capture.invalidate()
            node = record_node(record)
            if (not isinstance(record, Record) or record.tree is not tree
                    or record.node_id != node_id or node.id != node_id
                    or store.records.get(record.group) is not record
                    or type(record.tokens) is not tuple
                    or record.tokens is not getattr(record, "_tree_prefix_tokens", None)):
                return None
        if (_transaction is not None and radix_enabled and not radix_sources_valid
                and not _skip_radix_reuse):
            _transaction._topology = None
            _transaction._fallback_reason = "radix_view_unknown"
            return _build_tree_factor_facts(
                store, _transaction=_transaction, _skip_radix_reuse=True,
            )
        if (_transaction is not None and transactional_facts_enabled
                and (radix_sources_valid or event_reuse_enabled)
                and not _skip_radix_reuse):
            try:
                candidate = _radix_transaction_facts(
                    store, _transaction, owners, records, record_node, node_key,
                    tree, core, namespace, Record, RadixKey, ComponentType,
                    UnifiedTreeNode, ReplaySSMLogicalNodeId, capture, proof_module,
                )
            except Exception as exc:
                candidate = _P3_FULL_FALLBACK
                _transaction._fallback_reason = "static_exception_" + type(exc).__name__
            if candidate is not _P3_FULL_FALLBACK:
                if candidate is not None and capture is not None and capture.active:
                    capture.facts = candidate
                return candidate
            _transaction._topology = None
            if _transaction._fallback_reason is None:
                _transaction._fallback_reason = "static_unknown"
            return _build_tree_factor_facts(
                store, _transaction=_transaction, _skip_radix_reuse=True,
            )
        # Include only canonical owners. Captures and request leases are not
        # nodes and deliberately remain unsupported by valid_record().
        edges, indices, path_valid, facts, by_stop = [], {}, [], {}, {}
        nodes = []
        static_facts = []
        hits = misses = cached_tokens = 0
        needed = set()
        saved = _transaction._topology if _transaction is not None else None
        local_seed = None
        static_manager = getattr(_transaction, "_static_manager", None)
        if (saved is not None and static_manager is not None
                and static_manager.local_changes(_transaction)
                and saved.store is store and saved.tree is tree and saved.core is core
                and saved.namespace == namespace and not transactional_facts_enabled):
            # Reassemble the current ancestor closure once. Events select this
            # path; existing per-edge receipts below still bound content reuse.
            local_seed, saved = saved, None
        local_hits = local_rebuilt_tokens = 0
        local_started = time.perf_counter() if local_seed is not None else 0
        if saved is not None:
            reason = _reuse_transaction_topology(
                saved, store, tree, core, namespace, records, owners, RadixKey, needed,
            )
            if (reason == "record_set_changed"
                    and getattr(store, "use_topology_delta", False) is True):
                from sglang.srt.mem_cache.full_factor.reclaim_topology_delta import try_extend

                delta = try_extend(
                    saved, store, tree, core, namespace, records, owners,
                )
                if _transaction is not None:
                    note_delta = getattr(_transaction, "note_delta", None)
                    if note_delta is not None:
                        note_delta(delta)
                if delta.topology is not None:
                    saved = delta.topology
                    needed = set(delta.needed)
                    reason = None
                    if _transaction is not None:
                        _transaction._delta_reused = True
                else:
                    saved = None
                    reason = "delta_" + str(delta.reason)
            if reason is not None:
                if saved is not None:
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
                if capture is not None and capture.active and (
                        type(node) is not UnifiedTreeNode or type(node.key) is not RadixKey
                        or type(node.key.token_ids) is not array):
                    capture.invalidate()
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
            node = record_node(record)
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
                if capture is not None and capture.active and (
                        type(node) is not UnifiedTreeNode or type(node.key) is not RadixKey
                        or type(node.key.token_ids) is not array):
                    capture.invalidate()
                static = None
                reused_static = False
                if node is core.root_node:
                    edge, good = _Edge(-1, 0, 0, ()), True
                else:
                    key = node_key(node)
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
                            if (local_seed is not None
                                    and node.id not in static_manager.changed_node_ids):
                                old_index = local_seed.indices.get(id(node))
                                if (old_index is not None
                                        and local_seed.nodes[old_index] is node
                                        and local_seed.owners.get(node.id) is owner):
                                    cached = local_seed.static_facts[old_index]
                            if (type(cached) is _RecordStaticFact
                                    and cached.prefix_tokens is owner.tokens
                                    and cached.key is key
                                    and cached.start == start and cached.stop == stop
                                    and cached.endpoint is endpoint):
                                static = cached
                                hits += 1
                                if local_seed is not None:
                                    local_hits += 1
                                    reused_static = True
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
                    if local_seed is not None and not reused_static:
                        local_rebuilt_tokens += len(tokens)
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
        if local_seed is not None:
            local_output_started = time.perf_counter()
            _transaction._stats["reclaim_tree_local_geometry_ms"] += (
                local_output_started - local_started) * 1000
        for record in records:
            index = indices[id(record_node(record))]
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
            input_proof = None
            if capture is not None and capture.active:
                input_proof = proof_module.RecordInputProof(
                    capture.token, record, record.group, record.generation, record.tokens,
                    namespace, (binding.group, binding.source, binding.stop,
                                binding.generation, binding.source_generation), record.tree,
                )
                capture.adapter._stats["record_input_proofs_produced"] += 1
            tokens = record.tokens
            fact = _RecordFact(
                record, index, valid,
                static.identity if static is not None else _endpoint_identity(record, edge.stop),
                (record.group, record.generation, record.readers,
                 record.span_start, record.span_stop),
                input_proof,
                validated_tokens=(tokens if getattr(store, "use_native_prefix_invariants", False)
                                  and type(record) is Record and type(tokens) is tuple
                                  and getattr(record, "_validated_tokens", None) is tokens else None),
            )
            facts[id(record)] = fact
            by_stop.setdefault(edge.stop, []).append(fact)
            _add_source_identity(store, record, index, by_stop,
                                 ReplaySSMLogicalNodeId, ReplaySSMConvReplayFactorRef)
        frozen_edges = tuple(edges)
        if _transaction is not None:
            _transaction._topology = _TransactionTopology(
                store, tree, core, namespace, owners, tuple(nodes), frozen_edges,
                indices, tuple(static_facts),
            )
        if local_seed is not None:
            rebuilt_edges = len(frozen_edges) - local_hits
            rebuilt_tokens = local_rebuilt_tokens
        else:
            rebuilt_edges = len(frozen_edges) if _transaction is not None else 0
            rebuilt_tokens = (sum(len(edge.tokens) for edge in frozen_edges)
                              if _transaction is not None else 0)
        result = TreeFactorFacts(store._ownership_version, store._cost_version, namespace,
                               frozen_edges, MappingProxyType(facts),
                               MappingProxyType({stop: tuple(candidates)
                                                 for stop, candidates in by_stop.items()}),
                               static_cache_hits=hits if _transaction is None else 0,
                               static_cache_misses=misses if _transaction is None else 0,
                               static_cache_tokens=cached_tokens if _transaction is None else 0,
                               static_hits=local_hits,
                               static_misses=0 if _transaction is None else rebuilt_edges,
                               rebuilt_edges=rebuilt_edges,
                               rebuilt_tokens=rebuilt_tokens,
                               _needed_edges=frozenset(needed) if saved is not None else None,
                               _input_token=capture.token if capture is not None and capture.active else None)
        if local_seed is not None:
            _transaction._local_static_reused = True
            _transaction._stats["reclaim_tree_local_record_output_ms"] += (
                time.perf_counter() - local_output_started) * 1000
            _transaction._stats["reclaim_tree_local_dense_edges"] += len(frozen_edges)
        if capture is not None and capture.active:
            capture.facts = result
        return result
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None
