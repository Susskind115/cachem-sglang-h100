"""Runtime contracts for block-aligned ReplaySSM prefix reconstruction."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Protocol, Self, TypeAlias


class ReplaySSMReplicaTier(str, Enum):
    HBM = "hbm"
    DRAM = "dram"


class ReplaySSMReplicaKind(str, Enum):
    STATE = "state"
    FACTOR = "factor"


@dataclass(frozen=True)
class ReplaySSMCompatibilityKey:
    """Facts that must match before a recurrent payload can be reused."""

    model_id: str
    model_revision: str
    tp_rank: int
    tp_size: int
    dtype: str
    layer_group: str
    layout_version: int = 1

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_revision:
            raise ValueError("model identity must be non-empty")
        if self.tp_size < 1 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("TP rank must be within the TP group")
        if not self.dtype or not self.layer_group:
            raise ValueError("dtype and layer group must be non-empty")
        if self.layout_version < 1:
            raise ValueError("layout version must be positive")


@dataclass(frozen=True, order=True)
class ReplaySSMLogicalNodeId:
    """Stable identity of one canonical prefix state."""

    namespace: str
    prefix_hash: str
    token_length: int

    def __post_init__(self) -> None:
        if not self.namespace or not self.prefix_hash:
            raise ValueError("logical node identity must be non-empty")
        if self.token_length < 0:
            raise ValueError("logical node token length must be non-negative")


@dataclass(frozen=True, order=True)
class ReplaySSMNativeFactorEndpoint:
    """Pool endpoint without a content digest or a native-tree identity.

    Callers allocate a distinct namespace for every independent owner/view.
    Native-tree bindings remain separate, even when owners share a tree endpoint.
    """

    namespace: str
    token_length: int
    prefix_hash: None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.namespace, str) or not self.namespace:
            raise ValueError("native Factor namespace must be non-empty")
        if (
            not isinstance(self.token_length, int)
            or isinstance(self.token_length, bool)
            or self.token_length < 0
        ):
            raise ValueError("native Factor token length must be a non-negative integer")


@dataclass(frozen=True)
class ReplaySSMPrefixStateBinding:
    """Stable Radix identity resolved to a current physical State at restore time."""

    node: ReplaySSMLogicalNodeId
    compatibility: ReplaySSMCompatibilityKey

    def __post_init__(self) -> None:
        if isinstance(self.node, ReplaySSMNativeFactorEndpoint):
            raise ValueError("State binding cannot use a native Factor endpoint")


@dataclass(frozen=True)
class ReplaySSMDeferredPrefixBinding:
    """Logical target reconstructed from an earlier Planner-owned State."""

    target: ReplaySSMPrefixStateBinding
    source: ReplaySSMPrefixStateBinding

    def __post_init__(self) -> None:
        if self.target.compatibility != self.source.compatibility:
            raise ValueError("deferred prefix bindings must be compatible")
        if self.target.node.namespace != self.source.node.namespace:
            raise ValueError("deferred prefix bindings must share a namespace")
        if self.target.node.token_length <= self.source.node.token_length:
            raise ValueError("deferred prefix target must follow its source State")


@dataclass(frozen=True)
class ReplaySSMRadixRetirementResult:
    retired: tuple[ReplaySSMPrefixStateBinding, ...] = ()
    blocked: tuple[ReplaySSMPrefixStateBinding, ...] = ()
    missing: tuple[ReplaySSMPrefixStateBinding, ...] = ()
    supported: bool = True

    @property
    def complete(self) -> bool:
        return self.supported and not self.blocked


class ReplaySSMRadixBindingOwner(Protocol):
    """Detach Planner-owned bindings through the Radix lifecycle machinery."""

    def detach_planner_state_bindings(
        self, bindings: Sequence[ReplaySSMPrefixStateBinding]
    ) -> ReplaySSMRadixRetirementResult: ...


@dataclass(frozen=True)
class ReplaySSMLogicalEdgeId:
    """Canonical transition between two prefix states."""

    parent: ReplaySSMLogicalNodeId
    child: ReplaySSMLogicalNodeId

    def __post_init__(self) -> None:
        if self.parent.namespace != self.child.namespace:
            raise ValueError("logical edge endpoints must share a namespace")
        if self.child.token_length <= self.parent.token_length:
            raise ValueError("logical edge must advance the token trajectory")

    @property
    def token_length(self) -> int:
        return self.child.token_length - self.parent.token_length


ReplaySSMLogicalObjectId: TypeAlias = ReplaySSMLogicalNodeId | ReplaySSMLogicalEdgeId


@dataclass(frozen=True)
class ReplaySSMPrefixBlockConfig:
    block_size: int
    state_stride: int | None = None

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError("Factor block size must be positive")
        state_stride = (
            self.block_size if self.state_stride is None else self.state_stride
        )
        if state_stride < 1:
            raise ValueError("State candidate stride must be positive")
        if state_stride % self.block_size != 0:
            raise ValueError(
                "State candidate stride must be divisible by Factor block size"
            )
        object.__setattr__(self, "state_stride", state_stride)

    @property
    def factor_block_size(self) -> int:
        return self.block_size

    def is_boundary(self, node: ReplaySSMLogicalNodeId) -> bool:
        """Return whether a node is aligned to a Factor edge boundary."""
        return node.token_length % self.block_size == 0

    def is_state_candidate(self, node: ReplaySSMLogicalNodeId) -> bool:
        assert self.state_stride is not None
        return node.token_length % self.state_stride == 0

    def validate_factor_block(self, edge: ReplaySSMLogicalEdgeId) -> None:
        if not self.is_boundary(edge.parent) or not self.is_boundary(edge.child):
            raise ValueError("factor block endpoints must be prefix-block aligned")
        if edge.token_length != self.block_size:
            raise ValueError("factor block must span exactly one prefix block")


@dataclass(frozen=True)
class ReplaySSMDesiredLayout:
    """Versioned desired replicas; it contains no scheduling implementation."""

    epoch: int
    namespace: str
    compatibility: ReplaySSMCompatibilityKey
    block: ReplaySSMPrefixBlockConfig
    state_replicas: Mapping[ReplaySSMLogicalNodeId, frozenset[ReplaySSMReplicaTier]]
    factor_replicas: Mapping[ReplaySSMLogicalEdgeId, frozenset[ReplaySSMReplicaTier]]
    endpoint_states: frozenset[ReplaySSMLogicalNodeId] = frozenset()
    endpoint_factors: frozenset[ReplaySSMLogicalEdgeId] = frozenset()
    factor_page_groups: tuple[tuple[ReplaySSMLogicalEdgeId, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.epoch < 0:
            raise ValueError("desired layout epoch must be non-negative")
        if not self.namespace:
            raise ValueError("desired layout namespace must be non-empty")
        states = dict(self.state_replicas)
        factors = dict(self.factor_replicas)
        endpoints = frozenset(self.endpoint_states)
        endpoint_factors = frozenset(self.endpoint_factors)
        for node, tiers in states.items():
            if node.namespace != self.namespace:
                raise ValueError("desired State belongs to another namespace")
            if not tiers:
                raise ValueError("desired State entry must request at least one tier")
            if not self.block.is_state_candidate(node) and node not in endpoints:
                raise ValueError(
                    "persistent State must be State candidate block-aligned or an endpoint"
                )
        for edge, tiers in factors.items():
            if edge.parent.namespace != self.namespace:
                raise ValueError("desired Factor belongs to another namespace")
            if not tiers:
                raise ValueError("desired Factor entry must request at least one tier")
            if edge in endpoint_factors:
                if not self.block.is_boundary(edge.parent):
                    raise ValueError(
                        "partial endpoint Factor must start at a block boundary"
                    )
                if edge.token_length >= self.block.block_size:
                    raise ValueError(
                        "partial endpoint Factor must be shorter than one block"
                    )
            else:
                self.block.validate_factor_block(edge)
        if not endpoint_factors.issubset(factors):
            raise ValueError(
                "endpoint Factors must also appear in desired Factor replicas"
            )
        page_groups = tuple(tuple(group) for group in self.factor_page_groups)
        grouped_edges = set()
        for group in page_groups:
            if not group:
                raise ValueError("Factor page group cannot be empty")
            if any(edge not in factors for edge in group):
                raise ValueError("Factor page group contains an undesired Factor")
            if len({edge.parent for edge in group}) != 1:
                raise ValueError("Factor page group cannot cross block parents")
            if grouped_edges.intersection(group):
                raise ValueError("a desired Factor belongs to multiple page groups")
            grouped_edges.update(group)
        object.__setattr__(self, "state_replicas", MappingProxyType(states))
        object.__setattr__(self, "factor_replicas", MappingProxyType(factors))
        object.__setattr__(self, "endpoint_states", endpoints)
        object.__setattr__(self, "endpoint_factors", endpoint_factors)
        object.__setattr__(self, "factor_page_groups", page_groups)


class ReplaySSMDesiredLayoutStore:
    """Authoritative desired layouts, independent from physical convergence."""

    def __init__(self) -> None:
        self._layouts: dict[
            tuple[str, ReplaySSMCompatibilityKey], ReplaySSMDesiredLayout
        ] = {}

    def publish(self, layout: ReplaySSMDesiredLayout) -> bool:
        key = layout.namespace, layout.compatibility
        current = self._layouts.get(key)
        if current is not None and layout.epoch < current.epoch:
            raise ReplaySSMCatalogEpochError(
                f"desired layout moved backwards: {layout.epoch} < {current.epoch}"
            )
        if current is not None and layout.epoch == current.epoch:
            if layout != current:
                raise ReplaySSMCatalogEpochError(
                    f"desired layout epoch {layout.epoch} was reused with new content"
                )
            return False
        self._layouts[key] = layout
        return True

    def get(
        self, namespace: str, compatibility: ReplaySSMCompatibilityKey
    ) -> ReplaySSMDesiredLayout | None:
        return self._layouts.get((namespace, compatibility))

    def clear(self) -> None:
        self._layouts.clear()


@dataclass(frozen=True)
class ReplaySSMReplicaHandle:
    slot_id: int
    generation: int
    kind: ReplaySSMReplicaKind
    tier: ReplaySSMReplicaTier


@dataclass(frozen=True)
class ReplaySSMReplicaSpec:
    kind: ReplaySSMReplicaKind
    logical_id: ReplaySSMLogicalObjectId
    tier: ReplaySSMReplicaTier
    compatibility: ReplaySSMCompatibilityKey
    payload: Hashable

    def __post_init__(self) -> None:
        expected_type = (
            ReplaySSMLogicalNodeId
            if self.kind == ReplaySSMReplicaKind.STATE
            else ReplaySSMLogicalEdgeId
        )
        if not isinstance(self.logical_id, expected_type):
            raise TypeError(f"{self.kind.value} replica has the wrong logical identity")


@dataclass(frozen=True)
class ReplaySSMReplicaRecord:
    handle: ReplaySSMReplicaHandle
    logical_id: ReplaySSMLogicalObjectId
    compatibility: ReplaySSMCompatibilityKey
    payload: Hashable


@dataclass(frozen=True)
class ReplaySSMReplicaUpdate:
    publishes: tuple[ReplaySSMReplicaSpec, ...] = ()
    retires: tuple[ReplaySSMReplicaHandle, ...] = ()


@dataclass(frozen=True)
class ReplaySSMReplicaCommit:
    epoch: int
    published: tuple[ReplaySSMReplicaHandle, ...]
    retired: tuple[ReplaySSMReplicaHandle, ...]


class ReplaySSMCatalogEpochError(RuntimeError):
    pass


class ReplaySSMCatalogCapacityError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReplaySSMReplicaSnapshot:
    epoch: int
    records: tuple[ReplaySSMReplicaRecord, ...]
    _by_key: Mapping[
        tuple[ReplaySSMReplicaKind, ReplaySSMLogicalObjectId, ReplaySSMReplicaTier],
        ReplaySSMReplicaRecord,
    ] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_key = {
            (record.handle.kind, record.logical_id, record.handle.tier): record
            for record in self.records
        }
        object.__setattr__(self, "_by_key", MappingProxyType(by_key))

    def find(
        self,
        kind: ReplaySSMReplicaKind,
        logical_id: ReplaySSMLogicalObjectId,
        tier: ReplaySSMReplicaTier,
        compatibility: ReplaySSMCompatibilityKey,
    ) -> ReplaySSMReplicaRecord | None:
        record = self._by_key.get((kind, logical_id, tier))
        if record is None or record.compatibility != compatibility:
            return None
        return record


class ReplaySSMReplicaLease:
    """Reader pins acquired atomically from one catalog."""

    def __init__(
        self,
        catalog: ReplaySSMReplicaCatalog,
        records: tuple[ReplaySSMReplicaRecord, ...],
    ) -> None:
        self._catalog = catalog
        self.records = records
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._catalog._release_many(record.handle for record in self.records)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()


class ReplaySSMReplicaCatalog:
    """Atomic metadata catalog for State and Factor replicas across tiers."""

    def __init__(
        self,
        *,
        capacity: int,
        release_payload: Callable[[ReplaySSMReplicaRecord], None] | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("replica catalog capacity must be positive")
        self.capacity = capacity
        self._release_payload = release_payload
        self._generation = [0] * (capacity + 1)
        self._epoch = 0
        self._snapshot_cache: ReplaySSMReplicaSnapshot | None = None
        self._records: list[ReplaySSMReplicaRecord | None] = [None] * (capacity + 1)
        self._cache_owned = [False] * (capacity + 1)
        self._reader_refs = [0] * (capacity + 1)
        self._free_slots = list(range(1, capacity + 1))
        self._by_key: dict[
            tuple[ReplaySSMReplicaKind, ReplaySSMLogicalObjectId, ReplaySSMReplicaTier],
            ReplaySSMReplicaHandle,
        ] = {}

    @property
    def epoch(self) -> int:
        return self._epoch

    def snapshot(self) -> ReplaySSMReplicaSnapshot:
        if self._snapshot_cache is not None:
            return self._snapshot_cache
        records = tuple(
            record
            for slot, record in enumerate(self._records)
            if slot and record is not None and self._cache_owned[slot]
        )
        self._snapshot_cache = ReplaySSMReplicaSnapshot(epoch=self._epoch, records=records)
        return self._snapshot_cache

    def clear(self) -> None:
        if any(self._reader_refs):
            raise RuntimeError("cannot clear replica catalog with active readers")
        self._snapshot_cache = None
        for slot in range(1, self.capacity + 1):
            if self._records[slot] is not None:
                self._reclaim(slot)
            self._generation[slot] += 1
        self._epoch = 0
        self._by_key.clear()
        self._free_slots = list(range(1, self.capacity + 1))

    def apply(
        self,
        update: ReplaySSMReplicaUpdate,
        *,
        expected_epoch: int | None = None,
    ) -> ReplaySSMReplicaCommit:
        if expected_epoch is not None and expected_epoch != self._epoch:
            raise ReplaySSMCatalogEpochError(
                f"catalog epoch changed: expected {expected_epoch}, got {self._epoch}"
            )
        retire_slots = self._validate_retires(update.retires)
        publish_keys = [self._spec_key(spec) for spec in update.publishes]
        if len(set(publish_keys)) != len(publish_keys):
            raise ValueError("one transaction cannot publish the same replica twice")
        replaced = {
            self._by_key[key].slot_id for key in publish_keys if key in self._by_key
        }
        retire_slots.update(replaced)
        reusable = [slot for slot in retire_slots if self._reader_refs[slot] == 0]
        available = len(self._free_slots) + len(reusable)
        if len(update.publishes) > available:
            raise ReplaySSMCatalogCapacityError(
                f"replica catalog needs {len(update.publishes)} slots, has {available}"
            )

        retired_handles = tuple(
            self._records[slot].handle
            for slot in sorted(retire_slots)
            if self._records[slot] is not None and self._cache_owned[slot]
        )
        self._snapshot_cache = None
        for slot in sorted(retire_slots):
            self._retire_slot(slot)
        for slot in reusable:
            self._reclaim(slot)

        published = []
        for spec in update.publishes:
            slot = self._free_slots.pop()
            self._generation[slot] += 1
            handle = ReplaySSMReplicaHandle(
                slot_id=slot,
                generation=self._generation[slot],
                kind=spec.kind,
                tier=spec.tier,
            )
            record = ReplaySSMReplicaRecord(
                handle=handle,
                logical_id=spec.logical_id,
                compatibility=spec.compatibility,
                payload=spec.payload,
            )
            self._records[slot] = record
            self._cache_owned[slot] = True
            self._by_key[self._record_key(record)] = handle
            published.append(handle)
        self._epoch += 1
        return ReplaySSMReplicaCommit(
            epoch=self._epoch,
            published=tuple(published),
            retired=retired_handles,
        )

    def acquire_many(
        self, handles: Sequence[ReplaySSMReplicaHandle]
    ) -> ReplaySSMReplicaLease:
        records = tuple(self._resolve(handle) for handle in handles)
        for record in records:
            if not self._cache_owned[record.handle.slot_id]:
                raise ValueError("cannot acquire a retired replica")
        for record in records:
            self._reader_refs[record.handle.slot_id] += 1
        return ReplaySSMReplicaLease(self, records)

    def reader_count(self, handle: ReplaySSMReplicaHandle) -> int:
        record = self._resolve(handle, allow_retired=True)
        return self._reader_refs[record.handle.slot_id]

    def _release_many(self, handles: Iterable[ReplaySSMReplicaHandle]) -> None:
        for handle in handles:
            record = self._resolve(handle, allow_retired=True)
            slot = record.handle.slot_id
            if self._reader_refs[slot] == 0:
                raise ValueError("replica reader released twice")
            self._reader_refs[slot] -= 1
            if not self._cache_owned[slot] and self._reader_refs[slot] == 0:
                self._reclaim(slot)

    def _validate_retires(self, handles: Sequence[ReplaySSMReplicaHandle]) -> set[int]:
        slots = set()
        for handle in handles:
            record = self._resolve(handle)
            if not self._cache_owned[record.handle.slot_id]:
                raise ValueError("replica is already retired")
            slots.add(record.handle.slot_id)
        return slots

    def _resolve(
        self, handle: ReplaySSMReplicaHandle, *, allow_retired: bool = False
    ) -> ReplaySSMReplicaRecord:
        if not 1 <= handle.slot_id <= self.capacity:
            raise ValueError("replica handle is out of range")
        record = self._records[handle.slot_id]
        if record is None or record.handle != handle:
            raise ValueError("stale replica handle")
        if not allow_retired and not self._cache_owned[handle.slot_id]:
            raise ValueError("replica is retired")
        return record

    @staticmethod
    def _spec_key(spec: ReplaySSMReplicaSpec):
        return spec.kind, spec.logical_id, spec.tier

    @staticmethod
    def _record_key(record: ReplaySSMReplicaRecord):
        return record.handle.kind, record.logical_id, record.handle.tier

    def _retire_slot(self, slot: int) -> None:
        record = self._records[slot]
        if record is None or not self._cache_owned[slot]:
            return
        self._cache_owned[slot] = False
        self._by_key.pop(self._record_key(record), None)
        if self._reader_refs[slot] == 0:
            self._reclaim(slot)

    def _reclaim(self, slot: int) -> None:
        record = self._records[slot]
        if record is None:
            return
        if self._release_payload is not None:
            self._release_payload(record)
        self._records[slot] = None
        self._cache_owned[slot] = False
        self._reader_refs[slot] = 0
        if slot not in self._free_slots:
            self._free_slots.append(slot)


class ReplaySSMStaticPolicy(str, Enum):
    ALL_STATE = "all_state"
    ALL_FACTOR = "all_factor"
    PREFIX_FACTOR_HALF = "prefix_factor_half"
    PERIODIC = "periodic"
    RECOMPUTE = "recompute"


class ReplaySSMStaticLayoutAdapter:
    """Deterministic control policies used before a scheduler is connected."""

    @staticmethod
    def build(
        *,
        policy: ReplaySSMStaticPolicy,
        epoch: int,
        block: ReplaySSMPrefixBlockConfig,
        edges: Sequence[ReplaySSMLogicalEdgeId],
        compatibility: ReplaySSMCompatibilityKey,
        tier: ReplaySSMReplicaTier = ReplaySSMReplicaTier.HBM,
        state_period_blocks: int = 1,
        materialize_endpoint: bool = False,
        factor_prefix_blocks: int | None = None,
    ) -> ReplaySSMDesiredLayout:
        edges = tuple(edges)
        if not edges:
            raise ValueError("a static layout requires at least one edge")
        ReplaySSMRestoreProgramCompiler._validate_chain(edges[0].parent, edges)
        namespace = edges[0].parent.namespace
        if state_period_blocks < 1:
            raise ValueError("State period must be positive")
        if factor_prefix_blocks is not None and factor_prefix_blocks < 0:
            raise ValueError("Factor prefix block limit must be non-negative")

        states = {}
        factors = {}
        endpoint_states = set()
        endpoint_factors = set()
        factor_prefix_end = (
            edges[-1].child.token_length // 2
            if factor_prefix_blocks is None
            else edges[0].parent.token_length + factor_prefix_blocks * block.block_size
        )
        for edge in edges:
            partial = edge.token_length < block.block_size
            if edge.token_length > block.block_size:
                raise ValueError("static policy edge exceeds one prefix block")
            state_candidate = not partial and block.is_state_candidate(edge.child)
            assert block.state_stride is not None
            state_candidate_index = edge.child.token_length // block.state_stride
            use_state = (
                policy == ReplaySSMStaticPolicy.ALL_STATE
                and (state_candidate or partial)
            ) or (
                policy == ReplaySSMStaticPolicy.PERIODIC
                and state_candidate
                and state_candidate_index % state_period_blocks == 0
            )
            if partial and materialize_endpoint:
                use_state = True
            if use_state:
                states[edge.child] = frozenset({tier})
                if partial:
                    endpoint_states.add(edge.child)
            elif policy != ReplaySSMStaticPolicy.RECOMPUTE and (
                policy != ReplaySSMStaticPolicy.PREFIX_FACTOR_HALF
                or edge.child.token_length <= factor_prefix_end
            ):
                factors[edge] = frozenset({tier})
                if partial:
                    endpoint_factors.add(edge)
        return ReplaySSMDesiredLayout(
            epoch=epoch,
            namespace=namespace,
            compatibility=compatibility,
            block=block,
            state_replicas=states,
            factor_replicas=factors,
            endpoint_states=frozenset(endpoint_states),
            endpoint_factors=frozenset(endpoint_factors),
        )


@dataclass(frozen=True)
class ReplaySSMRealizationRequest:
    kind: ReplaySSMReplicaKind
    logical_id: ReplaySSMLogicalObjectId
    tier: ReplaySSMReplicaTier
    compatibility: ReplaySSMCompatibilityKey
    source: ReplaySSMReplicaRecord | None


@dataclass(frozen=True)
class ReplaySSMRealizationDiff:
    creates: tuple[ReplaySSMRealizationRequest, ...]
    retires: tuple[ReplaySSMReplicaHandle, ...]
    retains: tuple[ReplaySSMReplicaHandle, ...]


@dataclass(frozen=True)
class ReplaySSMRealizationResult:
    desired_epoch: int
    catalog_epoch: int
    complete: bool
    pending: tuple[ReplaySSMRealizationRequest, ...] = ()
    commit: ReplaySSMReplicaCommit | None = None
    commits: tuple[ReplaySSMReplicaCommit, ...] = ()


class ReplaySSMRealizationAdapter(Protocol):
    """Prepare and validate one new replica without publishing it."""

    def prepare(
        self,
        request: ReplaySSMRealizationRequest,
        snapshot: ReplaySSMReplicaSnapshot,
    ) -> ReplaySSMReplicaSpec | None: ...

    def validate(self, spec: ReplaySSMReplicaSpec) -> bool: ...

    def release(self, spec: ReplaySSMReplicaSpec) -> None: ...


class ReplaySSMRealizationManager:
    """Incrementally converge the Catalog to an authoritative desired layout."""

    def __init__(
        self,
        *,
        catalog: ReplaySSMReplicaCatalog,
        adapter: ReplaySSMRealizationAdapter,
        desired_store: ReplaySSMDesiredLayoutStore | None = None,
    ) -> None:
        self.catalog = catalog
        self.adapter = adapter
        self.desired_store = (
            ReplaySSMDesiredLayoutStore() if desired_store is None else desired_store
        )
        self._completed: dict[
            tuple[str, ReplaySSMCompatibilityKey],
            tuple[int, int, ReplaySSMRealizationResult],
        ] = {}

    def diff(
        self,
        layout: ReplaySSMDesiredLayout,
        snapshot: ReplaySSMReplicaSnapshot | None = None,
    ) -> ReplaySSMRealizationDiff:
        snapshot = self.catalog.snapshot() if snapshot is None else snapshot
        desired = self._desired_keys(layout)
        current = {
            (record.handle.kind, record.logical_id, record.handle.tier): record
            for record in snapshot.records
            if self._in_scope(record, layout)
        }
        retains = tuple(
            sorted(
                (current[key].handle for key in desired.keys() & current.keys()),
                key=lambda handle: handle.slot_id,
            )
        )
        retires = tuple(
            sorted(
                (
                    record.handle
                    for key, record in current.items()
                    if key not in desired
                ),
                key=lambda handle: handle.slot_id,
            )
        )
        creates = []
        for key in desired.keys() - current.keys():
            kind, logical_id, tier = key
            source = next(
                (
                    record
                    for source_key, record in current.items()
                    if source_key[0] == kind and source_key[1] == logical_id
                ),
                None,
            )
            creates.append(
                ReplaySSMRealizationRequest(
                    kind=kind,
                    logical_id=logical_id,
                    tier=tier,
                    compatibility=layout.compatibility,
                    source=source,
                )
            )
        order = lambda request: (
            request.logical_id.child.token_length
            if isinstance(request.logical_id, ReplaySSMLogicalEdgeId)
            else request.logical_id.token_length,
            request.kind.value,
            request.tier.value,
        )
        return ReplaySSMRealizationDiff(
            creates=tuple(sorted(creates, key=order)),
            retires=retires,
            retains=retains,
        )

    def reconcile(self, layout: ReplaySSMDesiredLayout) -> ReplaySSMRealizationResult:
        self.desired_store.publish(layout)
        scope = layout.namespace, layout.compatibility
        completed = self._completed.get(scope)
        if completed is not None:
            desired_epoch, catalog_epoch, result = completed
            if desired_epoch == layout.epoch and catalog_epoch == self.catalog.epoch:
                return result
        commits = []
        desired = self._desired_keys(layout)
        snapshot = self.catalog.snapshot()
        current = self._current_records(snapshot, layout)
        object_keys = {(kind, logical_id) for kind, logical_id, _tier in desired} | {
            (kind, logical_id) for kind, logical_id, _tier in current
        }
        for kind, logical_id in sorted(object_keys, key=self._object_order):
            snapshot = self.catalog.snapshot()
            current = self._current_records(snapshot, layout)
            desired_tiers = {
                tier
                for desired_kind, desired_id, tier in desired
                if desired_kind == kind and desired_id == logical_id
            }
            records = {
                tier: record
                for (record_kind, record_id, tier), record in current.items()
                if record_kind == kind and record_id == logical_id
            }
            missing = sorted(
                desired_tiers - records.keys(), key=lambda tier: tier.value
            )
            obsolete = tuple(
                record.handle
                for tier, record in records.items()
                if tier not in desired_tiers
            )
            source = next(iter(records.values()), None)
            prepared = []
            pending = []
            try:
                for tier in missing:
                    request = ReplaySSMRealizationRequest(
                        kind=kind,
                        logical_id=logical_id,
                        tier=tier,
                        compatibility=layout.compatibility,
                        source=source,
                    )
                    spec = self.adapter.prepare(request, snapshot)
                    if spec is None:
                        pending.append(request)
                        continue
                    try:
                        self._validate_prepared(request, spec)
                        if not self.adapter.validate(spec):
                            raise ValueError(
                                "prepared replica failed Adapter validation"
                            )
                    except Exception:
                        self.adapter.release(spec)
                        raise
                    prepared.append(spec)

                if pending:
                    while prepared:
                        spec = prepared.pop(0)
                        try:
                            commit = self.catalog.apply(
                                ReplaySSMReplicaUpdate(publishes=(spec,)),
                                expected_epoch=self.catalog.epoch,
                            )
                        except Exception:
                            self.adapter.release(spec)
                            raise
                        commits.append(commit)
                elif prepared or obsolete:
                    commit = self.catalog.apply(
                        ReplaySSMReplicaUpdate(
                            publishes=tuple(prepared), retires=obsolete
                        ),
                        expected_epoch=self.catalog.epoch,
                    )
                    prepared.clear()
                    commits.append(commit)
            except Exception:
                for spec in prepared:
                    self.adapter.release(spec)
                raise

        final_snapshot = self.catalog.snapshot()
        final_diff = self.diff(layout, final_snapshot)
        complete = not final_diff.creates and not final_diff.retires
        result = ReplaySSMRealizationResult(
            desired_epoch=layout.epoch,
            catalog_epoch=final_snapshot.epoch,
            complete=complete,
            pending=final_diff.creates,
            commit=commits[0] if len(commits) == 1 else None,
            commits=tuple(commits),
        )
        if result.complete:
            stable_result = ReplaySSMRealizationResult(
                desired_epoch=layout.epoch,
                catalog_epoch=final_snapshot.epoch,
                complete=True,
            )
            self._completed[scope] = (
                layout.epoch,
                final_snapshot.epoch,
                stable_result,
            )
        else:
            self._completed.pop(scope, None)
        return result

    def clear(self) -> None:
        self.desired_store.clear()
        self._completed.clear()

    @staticmethod
    def _desired_keys(layout: ReplaySSMDesiredLayout) -> dict:
        result = {}
        for node, tiers in layout.state_replicas.items():
            for tier in tiers:
                result[(ReplaySSMReplicaKind.STATE, node, tier)] = None
        for edge, tiers in layout.factor_replicas.items():
            for tier in tiers:
                result[(ReplaySSMReplicaKind.FACTOR, edge, tier)] = None
        return result

    @classmethod
    def _current_records(cls, snapshot, layout):
        return {
            (record.handle.kind, record.logical_id, record.handle.tier): record
            for record in snapshot.records
            if cls._in_scope(record, layout)
        }

    @staticmethod
    def _object_order(object_key):
        kind, logical_id = object_key
        token_length = (
            logical_id.child.token_length
            if isinstance(logical_id, ReplaySSMLogicalEdgeId)
            else logical_id.token_length
        )
        return token_length, kind.value, repr(logical_id)

    @staticmethod
    def _in_scope(
        record: ReplaySSMReplicaRecord, layout: ReplaySSMDesiredLayout
    ) -> bool:
        logical_id = record.logical_id
        namespace = (
            logical_id.parent.namespace
            if isinstance(logical_id, ReplaySSMLogicalEdgeId)
            else logical_id.namespace
        )
        return (
            namespace == layout.namespace
            and record.compatibility == layout.compatibility
        )

    @staticmethod
    def _validate_prepared(
        request: ReplaySSMRealizationRequest, spec: ReplaySSMReplicaSpec
    ) -> None:
        if (
            spec.kind != request.kind
            or spec.logical_id != request.logical_id
            or spec.tier != request.tier
            or spec.compatibility != request.compatibility
        ):
            raise ValueError("Adapter prepared a replica for the wrong request")


class ReplaySSMRestoreMode(str, Enum):
    ROOT_STATE = "root_state"
    LOAD_STATE = "load_state"
    FOLD_FACTORS = "fold_factors"
    RECOMPUTE = "recompute"


@dataclass(frozen=True)
class ReplaySSMRestoreStep:
    mode: ReplaySSMRestoreMode
    start: ReplaySSMLogicalNodeId
    end: ReplaySSMLogicalNodeId
    tier: ReplaySSMReplicaTier | None = None
    replicas: tuple[ReplaySSMReplicaHandle, ...] = ()
    edges: tuple[ReplaySSMLogicalEdgeId, ...] = ()


@dataclass(frozen=True)
class ReplaySSMRestoreProgram:
    catalog_epoch: int
    compatibility: ReplaySSMCompatibilityKey
    target: ReplaySSMLogicalNodeId
    steps: tuple[ReplaySSMRestoreStep, ...]
    expected_cost: float

    @property
    def replica_handles(self) -> tuple[ReplaySSMReplicaHandle, ...]:
        return tuple(handle for step in self.steps for handle in step.replicas)


@dataclass(frozen=True)
class ReplaySSMRestoreCosts:
    state_hbm: float
    state_dram: float
    factor_hbm: float
    factor_dram: float
    recompute: float

    def __post_init__(self) -> None:
        if (
            min(
                self.state_hbm,
                self.state_dram,
                self.factor_hbm,
                self.factor_dram,
                self.recompute,
            )
            < 0
        ):
            raise ValueError("restore costs must be non-negative")

    def state(self, tier: ReplaySSMReplicaTier) -> float:
        return self.state_hbm if tier == ReplaySSMReplicaTier.HBM else self.state_dram

    def factor(self, tier: ReplaySSMReplicaTier) -> float:
        return self.factor_hbm if tier == ReplaySSMReplicaTier.HBM else self.factor_dram


@dataclass(frozen=True)
class ReplaySSMRestoreIndex:
    catalog_epoch: int
    compatibility: ReplaySSMCompatibilityKey
    costs: ReplaySSMRestoreCosts
    root: ReplaySSMLogicalNodeId
    edges: tuple[ReplaySSMLogicalEdgeId, ...]
    edge_choices: tuple[
        tuple[
            ReplaySSMRestoreMode,
            ReplaySSMReplicaTier | None,
            ReplaySSMReplicaHandle | None,
        ],
        ...,
    ]
    edge_prefix_cost: tuple[float, ...]
    best_source: tuple[int, ...]
    best_source_tier: tuple[ReplaySSMReplicaTier | None, ...]
    best_source_handle: tuple[ReplaySSMReplicaHandle | None, ...]
    best_cost: tuple[float, ...]


class ReplaySSMRestoreProgramCompiler:
    """Compile the cheapest legal reconstruction from realized replicas."""

    def __init__(self, costs: ReplaySSMRestoreCosts) -> None:
        self.costs = costs

    def compile(
        self,
        *,
        snapshot: ReplaySSMReplicaSnapshot,
        root: ReplaySSMLogicalNodeId,
        edges: Sequence[ReplaySSMLogicalEdgeId],
        compatibility: ReplaySSMCompatibilityKey,
        index: ReplaySSMRestoreIndex | None = None,
    ) -> ReplaySSMRestoreProgram:
        edges = tuple(edges)
        self._validate_chain(root, edges)
        target = edges[-1].child if edges else root
        nodes = (root,) + tuple(edge.child for edge in edges)
        if index is None:
            index = self.build_index(
                snapshot=snapshot,
                root=root,
                edges=edges,
                compatibility=compatibility,
            )
        self._validate_index(index, snapshot, root, edges, compatibility)
        source_index = index.best_source[-1]
        state_tier = index.best_source_tier[-1]
        state_handle = index.best_source_handle[-1]
        choices = index.edge_choices[source_index:]
        total_cost = index.best_cost[-1]
        source = nodes[source_index]
        steps = [
            ReplaySSMRestoreStep(
                mode=(
                    ReplaySSMRestoreMode.ROOT_STATE
                    if state_handle is None
                    else ReplaySSMRestoreMode.LOAD_STATE
                ),
                start=source,
                end=source,
                tier=state_tier,
                replicas=(() if state_handle is None else (state_handle,)),
            )
        ]
        steps.extend(self._coalesce(edges[source_index:], choices))
        return ReplaySSMRestoreProgram(
            catalog_epoch=snapshot.epoch,
            compatibility=compatibility,
            target=target,
            steps=tuple(steps),
            expected_cost=total_cost,
        )

    def build_index(
        self,
        *,
        snapshot: ReplaySSMReplicaSnapshot,
        root: ReplaySSMLogicalNodeId,
        edges: Sequence[ReplaySSMLogicalEdgeId],
        compatibility: ReplaySSMCompatibilityKey,
    ) -> ReplaySSMRestoreIndex:
        edges = tuple(edges)
        self._validate_chain(root, edges)
        nodes = (root,) + tuple(edge.child for edge in edges)
        prefix_cost = [0.0]
        edge_choices = []
        for edge in edges:
            edge_cost, choice = self._select_edge(snapshot, edge, compatibility)
            prefix_cost.append(prefix_cost[-1] + edge_cost)
            edge_choices.append(choice)

        best_phi_key = (0.0, 0, 0)
        source_index = 0
        source_tier = None
        source_handle = None
        best_source = [0]
        best_source_tier = [None]
        best_source_handle = [None]
        best_cost = [0.0]
        tier_priority = {
            ReplaySSMReplicaTier.HBM: 0,
            ReplaySSMReplicaTier.DRAM: 1,
        }
        for node_index, node in enumerate(nodes[1:], start=1):
            for tier in ReplaySSMReplicaTier:
                record = snapshot.find(
                    ReplaySSMReplicaKind.STATE, node, tier, compatibility
                )
                if record is None:
                    continue
                phi = self.costs.state(tier) - prefix_cost[node_index]
                candidate = (phi, -node_index, tier_priority[tier])
                if candidate < best_phi_key:
                    best_phi_key = candidate
                    source_index = node_index
                    source_tier = tier
                    source_handle = record.handle
            best_source.append(source_index)
            best_source_tier.append(source_tier)
            best_source_handle.append(source_handle)
            best_cost.append(prefix_cost[node_index] + best_phi_key[0])
        return ReplaySSMRestoreIndex(
            catalog_epoch=snapshot.epoch,
            compatibility=compatibility,
            costs=self.costs,
            root=root,
            edges=edges,
            edge_choices=tuple(edge_choices),
            edge_prefix_cost=tuple(prefix_cost),
            best_source=tuple(best_source),
            best_source_tier=tuple(best_source_tier),
            best_source_handle=tuple(best_source_handle),
            best_cost=tuple(best_cost),
        )

    def _validate_index(self, index, snapshot, root, edges, compatibility) -> None:
        if index.catalog_epoch != snapshot.epoch:
            raise ValueError("RestoreIndex belongs to another Catalog generation")
        if (
            index.compatibility != compatibility
            or index.costs != self.costs
            or index.root != root
            or index.edges != edges
        ):
            raise ValueError("RestoreIndex does not match the requested chain")

    def _traversal(self, snapshot, edges, compatibility):
        cost = 0.0
        choices = []
        for edge in edges:
            edge_cost, choice = self._select_edge(snapshot, edge, compatibility)
            cost += edge_cost
            choices.append(choice)
        return cost, tuple(choices)

    def _select_edge(self, snapshot, edge, compatibility):
        selected = (
            self.costs.recompute,
            0,
            ReplaySSMRestoreMode.RECOMPUTE,
            None,
            None,
        )
        tier_priority = {
            ReplaySSMReplicaTier.DRAM: 1,
            ReplaySSMReplicaTier.HBM: 2,
        }
        for tier in ReplaySSMReplicaTier:
            record = snapshot.find(
                ReplaySSMReplicaKind.FACTOR, edge, tier, compatibility
            )
            if record is None:
                continue
            candidate = (
                self.costs.factor(tier),
                tier_priority[tier],
                ReplaySSMRestoreMode.FOLD_FACTORS,
                tier,
                record.handle,
            )
            if candidate[:2] < selected[:2]:
                selected = candidate
        return selected[0], (selected[2], selected[3], selected[4])

    @staticmethod
    def _validate_chain(root, edges) -> None:
        current = root
        for edge in edges:
            if edge.parent != current:
                raise ValueError("restore edges must form one canonical chain")
            current = edge.child

    @staticmethod
    def _coalesce(edges, choices) -> list[ReplaySSMRestoreStep]:
        if not edges:
            return []
        result = []
        run_start = 0
        for index in range(1, len(edges) + 1):
            same_run = (
                index < len(edges) and choices[index][:2] == choices[run_start][:2]
            )
            if same_run:
                continue
            mode, tier, _ = choices[run_start]
            handles = tuple(
                choice[2]
                for choice in choices[run_start:index]
                if choice[2] is not None
            )
            result.append(
                ReplaySSMRestoreStep(
                    mode=mode,
                    start=edges[run_start].parent,
                    end=edges[index - 1].child,
                    tier=tier,
                    replicas=handles,
                    edges=tuple(edges[run_start:index]),
                )
            )
            run_start = index
        return result
