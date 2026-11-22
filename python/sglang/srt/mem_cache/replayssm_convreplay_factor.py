"""Typed control-plane storage for Arm C ConvReplay Factors.

Arm C Factors do not use the Arm A D/K/G payload contract. They store only the
conv replay inputs, base convolution window, gate, and beta, then rebuild K/V/D
during a GDN-local restore. This module provides the smallest runtime-safe
representation and ownership contract before the tensor executor is connected.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, TypeAlias

import torch

from sglang.srt.mem_cache.replayssm_convreplay_conv_window import (
    ReplaySSMConvReplayConvWindowPool,
    ReplaySSMConvReplayWindowId,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ConvReplayCapacityError,
    ReplaySSMConvReplayHotArena,
)

from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMLogicalNodeId,
    ReplaySSMNativeFactorEndpoint,
    ReplaySSMPrefixStateBinding,
)

ReplaySSMConvReplayFactorEndpoint: TypeAlias = (
    ReplaySSMLogicalNodeId | ReplaySSMNativeFactorEndpoint
)


def _validate_factor_endpoints(
    source: ReplaySSMConvReplayFactorEndpoint,
    stop: ReplaySSMConvReplayFactorEndpoint,
) -> None:
    if isinstance(source, ReplaySSMNativeFactorEndpoint) != isinstance(
        stop, ReplaySSMNativeFactorEndpoint
    ):
        raise ValueError("ConvReplay Factor cannot mix native and legacy endpoints")


ARM_C_PAGE_TOKENS = 16
ARM_C_PAGES_PER_STATE = 8
ARM_C_PAYLOAD_COMPONENTS = frozenset(
    {
        "conv_inputs",
        "base_conv",
        "factor_g",
        "factor_beta",
    }
)


class ReplaySSMConvReplayLifecycle(str, Enum):
    """Publish/restore lifecycle shared by the runtime and planner."""

    CAPTURED = "captured"
    READY = "ready"
    RESTORING = "restoring"
    MATERIALIZING = "materializing"
    STATE_READY = "state_ready"
    FAILED = "failed"
    RETIRED = "retired"


class ReplaySSMConvReplayStatePoolProtocol(Protocol):
    """Minimal interface needed to validate a materialized State."""

    def is_live(self, ref: Hashable) -> bool: ...


@dataclass(frozen=True)
class ReplaySSMConvReplayPageId:
    """Stable identity of one immutable 16-token Arm C page."""

    namespace: str
    source_token_length: int
    page_index: int
    generation: int

    # Not a dataclass field: preserve equality, repr and the four-field wire schema.
    _cached_key_hash = None

    def __post_init__(self) -> None:
        self._cache_key_hash()

    def _cache_key_hash(self) -> None:
        object.__setattr__(self, "_cached_key_hash", None)
        fields = (self.namespace, self.source_token_length, self.page_index, self.generation)
        if type(self.namespace) is str and all(type(value) is int for value in fields[1:]):
            object.__setattr__(self, "_cached_key_hash", hash(fields))

    def __hash__(self) -> int:
        cached = self._cached_key_hash
        if cached is not None:
            return cached
        return hash((self.namespace, self.source_token_length, self.page_index, self.generation))

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_cached_key_hash", None)
        return state

    def __setstate__(self, state):
        for name, value in state.items():
            if name != "_cached_key_hash":
                object.__setattr__(self, name, value)
        # String hashing is process-salted; never transport a cached hash value.
        ReplaySSMConvReplayPageId._cache_key_hash(self)


@dataclass(frozen=True)
class ReplaySSMConvReplayFactorRef:
    """One immutable Arm C Factor chain with typed page ownership."""

    pages: tuple[ReplaySSMConvReplayPageId, ...]
    source: ReplaySSMConvReplayFactorEndpoint
    stop: ReplaySSMConvReplayFactorEndpoint
    lifecycle: ReplaySSMConvReplayLifecycle
    restore_count: int = 0
    materialized_state: ReplaySSMPrefixStateBinding | None = None
    materialized_state_ref: Hashable | None = None
    source_window: ReplaySSMConvReplayWindowId | None = None

    def __post_init__(self) -> None:
        _validate_factor_endpoints(self.source, self.stop)
        if not self.pages:
            raise ValueError("ConvReplay Factor requires at least one page")
        if self.stop.namespace != self.source.namespace:
            raise ValueError("ConvReplay Factor must stay in one namespace")
        if self.stop.token_length <= self.source.token_length:
            raise ValueError("ConvReplay stop must follow its source State")
        token_length = self.stop.token_length - self.source.token_length
        expected_pages = (token_length + ARM_C_PAGE_TOKENS - 1) // ARM_C_PAGE_TOKENS
        if len(self.pages) != expected_pages:
            raise ValueError("ConvReplay page count does not match token span")
        if (
            self.lifecycle
            == ReplaySSMConvReplayLifecycle.CAPTURED
            and self.restore_count != 0
        ):
            raise ValueError("restore count must remain zero before restore starts")

    @property
    def token_length(self) -> int:
        return self.stop.token_length - self.source.token_length

    @property
    def memory_state_equivalents(self) -> float:
        return len(self.pages) / ARM_C_PAGES_PER_STATE


@dataclass(frozen=True)
class ReplaySSMConvReplayFactorDescriptor:
    """Wire format describing what a ConvReplay page must contain."""

    source: ReplaySSMConvReplayFactorEndpoint
    stop: ReplaySSMConvReplayFactorEndpoint
    representation: str = "CONVREPLAY"
    payload_components: frozenset[str] = ARM_C_PAYLOAD_COMPONENTS
    restore: str = "grouped_convreplay"

    def __post_init__(self) -> None:
        _validate_factor_endpoints(self.source, self.stop)
        if self.representation != "CONVREPLAY":
            raise ValueError("Arm C descriptor must use CONVREPLAY representation")
        if self.payload_components != ARM_C_PAYLOAD_COMPONENTS:
            raise ValueError(
                "ConvReplay payload must contain conv_inputs/base_conv/g/beta only"
            )
        if self.stop.namespace != self.source.namespace:
            raise ValueError("ConvReplay descriptor must stay in one namespace")
        if self.stop.token_length <= self.source.token_length:
            raise ValueError("ConvReplay stop must follow its source State")

    @property
    def token_length(self) -> int:
        return self.stop.token_length - self.source.token_length

    @property
    def page_count(self) -> int:
        return (self.token_length + ARM_C_PAGE_TOKENS - 1) // ARM_C_PAGE_TOKENS

    def ref(
        self,
        generation: int,
        *,
        lifecycle: ReplaySSMConvReplayLifecycle = ReplaySSMConvReplayLifecycle.READY,
    ) -> ReplaySSMConvReplayFactorRef:
        pages = tuple(
            ReplaySSMConvReplayPageId(
                namespace=self.source.namespace,
                source_token_length=self.source.token_length,
                page_index=index,
                generation=generation,
            )
            for index in range(self.page_count)
        )
        return ReplaySSMConvReplayFactorRef(
            pages=pages,
            source=self.source,
            stop=self.stop,
            lifecycle=lifecycle,
        )


@dataclass(frozen=True)
class ReplaySSMConvReplayMemoryReport:
    factor_chains: int
    factor_pages: int
    factor_state_equivalents: float
    cache_refs: int
    reader_refs: int
    restore_once_chains: int
    materialized_state_chains: int
    failed_chains: int
    retired_chains: int


@dataclass(frozen=True)
class ReplaySSMConvReplayTensorSpec:
    """Physical shape and dtype contract for one Arm C page pool."""

    layers: int
    conv_dim: int
    heads_v: int
    head_dim: int = 128
    conv_window: int = 3
    page_tokens: int = ARM_C_PAGE_TOKENS
    conv_dtype: torch.dtype = torch.bfloat16
    gate_dtype: torch.dtype = torch.float32
    beta_dtype: torch.dtype = torch.bfloat16
    gate_dim: int | None = None

    def __post_init__(self) -> None:
        if min(self.layers, self.conv_dim, self.heads_v, self.conv_window) < 1:
            raise ValueError("ConvReplay tensor dimensions must be positive")
        if self.page_tokens != ARM_C_PAGE_TOKENS:
            raise ValueError("Arm C physical pages must contain 16 tokens")
        if self.conv_dtype != torch.bfloat16:
            raise ValueError("ConvReplay conv payload must use BF16")
        if self.gate_dtype != torch.float32:
            raise ValueError("ConvReplay gate payload must use FP32")
        if self.beta_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("ConvReplay beta payload must use BF16 or FP32")
        if self.gate_dim is not None and (type(self.gate_dim) is not int or self.gate_dim < 1):
            raise ValueError("ConvReplay gate dimension must be positive")

    @property
    def gate_channels(self) -> int:
        return self.heads_v if self.gate_dim is None else self.gate_dim

    @property
    def component_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "conv_inputs": (self.layers, self.conv_dim, self.page_tokens),
            "base_conv": (self.layers, self.conv_dim, self.conv_window),
            "factor_g": (self.layers, self.gate_channels, self.page_tokens),
            "factor_beta": (self.layers, self.heads_v, self.page_tokens),
        }

    @property
    def bytes_per_page(self) -> int:
        dtypes = (
            self.conv_dtype,
            self.conv_dtype,
            self.gate_dtype,
            self.beta_dtype,
        )
        return sum(
            dimension_product(shape) * dtype.itemsize
            for shape, dtype in zip(self.component_shapes.values(), dtypes)
        )


class ReplaySSMConvReplayFactorPool:
    """Own typed Arm C pages and enforce restore-once State materialization.

    The pool deliberately does not copy or interpret tensor payloads. Capture
    code must publish live page payloads separately; this object owns identity,
    memory accounting, refcounts, and lifecycle transitions.
    """

    def __init__(self, *, page_capacity: int) -> None:
        if page_capacity < 0:
            raise ValueError("ConvReplay page capacity must be non-negative")
        self.page_capacity = page_capacity
        self._generations: dict[ReplaySSMConvReplayPageId, int] = {}
        self._available_pages = page_capacity
        self._cache_refs: dict[ReplaySSMConvReplayPageId, int] = {}
        self._reader_refs: dict[ReplaySSMConvReplayPageId, int] = {}
        self._own_reader_refs: dict[
            tuple[
                ReplaySSMConvReplayFactorEndpoint,
                ReplaySSMConvReplayFactorEndpoint,
                tuple[ReplaySSMConvReplayPageId, ...],
            ],
            int,
        ] = {}
        self._page_slots: dict[ReplaySSMConvReplayPageId, int] = {}
        self._gate_slots: dict[ReplaySSMConvReplayPageId, int] = {}
        self._free_slots = list(range(page_capacity))
        self._generation_counters: dict[tuple[str, int], int] = {}
        self._refs: dict[
            tuple[ReplaySSMConvReplayFactorEndpoint, ReplaySSMConvReplayFactorEndpoint],
            ReplaySSMConvReplayFactorRef,
        ] = {}
        self._conv_windows: ReplaySSMConvReplayConvWindowPool | None = None
        self._hot_arena: ReplaySSMConvReplayHotArena | None = None
        self._mutation_observers = ()

    @contextmanager
    def observe_mutations(self, callback):
        """Subscribe invalidation-only callbacks on the serving thread.

        Notifications precede writes, including writes which may later fail.
        Callbacks must only invalidate their own derived data, never inspect
        or mutate the pool. Page identities include allocation generations;
        ref keys also invalidate references republished under the same key.
        """
        entry = (object(), callback)
        self._mutation_observers = (*getattr(self, "_mutation_observers", ()), entry)
        try:
            yield
        finally:
            self._mutation_observers = tuple(
                item for item in self._mutation_observers if item is not entry
            )

    def _notify_mutation(self, kind, pages=(), ref_key=None):
        for _, callback in getattr(self, "_mutation_observers", ()):
            callback(kind, pages, ref_key)

    def attach_conv_window_pool(
        self, pool: ReplaySSMConvReplayConvWindowPool
    ) -> None:
        if self._conv_windows is not None and self._conv_windows is not pool:
            raise RuntimeError("ConvReplay ConvWindow pool is already attached")
        self._conv_windows = pool

    def attach_hot_arena(self, arena: ReplaySSMConvReplayHotArena) -> None:
        if self._hot_arena is not None and self._hot_arena is not arena:
            raise RuntimeError("ConvReplay HotArena is already attached")
        self._hot_arena = arena

    def _allocate_page_slots(
        self, count: int
    ) -> tuple[int, ...] | tuple[tuple[int, ...], tuple[int, ...]]:
        if count > len(self._free_slots):
            raise ConvReplayCapacityError(
                "ConvReplay page pool is exhausted",
                reason="factor_handles",
                required=count,
                available=len(self._free_slots),
            )
        if self._hot_arena is None:
            slots = tuple(self._free_slots[:count])
            del self._free_slots[:count]
            return slots
        gate_slots = tuple(self._free_slots[:count])
        hot_slots = self._hot_arena.reserve_factor_pages(count)
        del self._free_slots[:count]
        return hot_slots, gate_slots

    def _release_page_slot(self, page: ReplaySSMConvReplayPageId) -> None:
        gate_slot = self._gate_slots.pop(page)
        hot_slot = self._page_slots[page]
        if self._hot_arena is None:
            self._free_slots.append(hot_slot)
        else:
            self._hot_arena.release_factor_pages((hot_slot,))
            self._free_slots.append(gate_slot)

    def _rollback_allocated_pages(
        self, pages: tuple[ReplaySSMConvReplayPageId, ...]
    ) -> None:
        self._notify_mutation("rollback", pages)
        for page in pages:
            if page not in self._page_slots:
                continue
            self._release_page_slot(page)
            self._cache_refs.pop(page, None)
            self._reader_refs.pop(page, None)
            self._generations.pop(page, None)
            del self._page_slots[page]

    @property
    def uses_shared_conv_windows(self) -> bool:
        return self._conv_windows is not None

    def publish(
        self,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        *,
        payload_validator=None,
    ) -> ReplaySSMConvReplayFactorRef:
        return self._publish(
            descriptor,
            lifecycle=ReplaySSMConvReplayLifecycle.READY,
            payload_validator=payload_validator,
        )

    def reserve(
        self,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        *,
        payload_validator=None,
    ) -> ReplaySSMConvReplayFactorRef:
        """Reserve fixed pages while the producer payload is still pending."""
        return self._publish(
            descriptor,
            lifecycle=ReplaySSMConvReplayLifecycle.CAPTURED,
            payload_validator=payload_validator,
        )

    def _publish(
        self,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        *,
        lifecycle: ReplaySSMConvReplayLifecycle,
        payload_validator=None,
    ) -> ReplaySSMConvReplayFactorRef:
        key = descriptor.source, descriptor.stop
        self._notify_mutation("publish_key", ref_key=key)
        if key in self._refs:
            if self._refs[key].lifecycle != ReplaySSMConvReplayLifecycle.RETIRED:
                raise ValueError("ConvReplay Factor already exists")
            del self._refs[key]
        if descriptor.page_count > len(self._free_slots):
            raise ConvReplayCapacityError(
                "ConvReplay page pool is exhausted",
                reason="factor_handles",
                required=descriptor.page_count,
                available=len(self._free_slots),
            )
        if payload_validator is not None:
            payload_validator(descriptor)

        source_window = None
        if self._conv_windows is not None:
            source_window = self._conv_windows.borrow_source_window(
                namespace=descriptor.source.namespace,
                token_length=descriptor.source.token_length,
            )

        counter_key = (
            descriptor.source.namespace,
            descriptor.source.token_length,
        )
        generation = self._generation_counters.get(counter_key, 0) + 1
        self._generation_counters[counter_key] = generation
        try:
            ref = ReplaySSMConvReplayFactorRef(
                pages=descriptor.ref(generation, lifecycle=lifecycle).pages,
                source=descriptor.source,
                stop=descriptor.stop,
                lifecycle=lifecycle,
                source_window=source_window,
            )
            self._notify_mutation("allocate", ref.pages, key)
            allocation = self._allocate_page_slots(len(ref.pages))
            if self._hot_arena is None:
                page_slots = allocation
                gate_slots = allocation
            else:
                page_slots, gate_slots = allocation
            for page, slot, gate_slot in zip(
                ref.pages, page_slots, gate_slots, strict=True
            ):
                self._generations[page] = generation
                self._cache_refs[page] = 1
                self._reader_refs[page] = 0
                self._page_slots[page] = slot
                self._gate_slots[page] = gate_slot
        except Exception:
            self._rollback_allocated_pages(ref.pages)
            if source_window is not None:
                self._conv_windows.release_borrower(source_window)
            raise
        self._available_pages -= len(ref.pages)
        self._refs[key] = ref
        return ref

    def mark_ready(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMConvReplayFactorRef:
        self._validate(ref)
        lifecycle = self._lifecycle(ref)
        if lifecycle == ReplaySSMConvReplayLifecycle.READY:
            return self._refs[(ref.source, ref.stop)]
        if lifecycle != ReplaySSMConvReplayLifecycle.CAPTURED:
            raise RuntimeError(
                f"ConvReplay Factor cannot become ready from {lifecycle.value}"
            )
        return self._replace(ref, lifecycle=ReplaySSMConvReplayLifecycle.READY)

    def publish_view(
        self,
        parent: ReplaySSMConvReplayFactorRef,
        stop: ReplaySSMConvReplayFactorEndpoint,
    ) -> ReplaySSMConvReplayFactorRef:
        """Publish an endpoint lifecycle view over shared prefix pages.

        A long Factor chain can restore several arbitrary stops. Each stop has
        its own restore/materialization lifecycle, while the parent and views
        share one set of immutable physical pages.
        """
        self._validate(parent)
        _validate_factor_endpoints(parent.source, stop)
        parent_lifecycle = self._lifecycle(parent)
        if parent_lifecycle == ReplaySSMConvReplayLifecycle.CAPTURED:
            view_lifecycle = ReplaySSMConvReplayLifecycle.CAPTURED
        elif parent_lifecycle in (
            ReplaySSMConvReplayLifecycle.READY,
            ReplaySSMConvReplayLifecycle.RESTORING,
            ReplaySSMConvReplayLifecycle.MATERIALIZING,
            ReplaySSMConvReplayLifecycle.STATE_READY,
        ):
            # Payload readiness is shared; endpoint work and State bindings are not.
            view_lifecycle = ReplaySSMConvReplayLifecycle.READY
        else:
            raise RuntimeError(
                f"ConvReplay view cannot be published from {parent_lifecycle.value}"
            )
        if stop.namespace != parent.source.namespace:
            raise ValueError("ConvReplay view must stay in one namespace")
        if not parent.source.token_length < stop.token_length <= parent.stop.token_length:
            raise ValueError("ConvReplay view stop is outside the parent chain")
        key = parent.source, stop
        self._notify_mutation("publish_key", ref_key=key)
        if key in self._refs:
            if self._refs[key].lifecycle != ReplaySSMConvReplayLifecycle.RETIRED:
                raise ValueError("ConvReplay view already exists")
            # A retired view owns no cache or reader references and may be
            # recreated over a newly published parent after a cache flush.
            del self._refs[key]
        token_length = stop.token_length - parent.source.token_length
        page_count = (token_length + ARM_C_PAGE_TOKENS - 1) // ARM_C_PAGE_TOKENS
        pages = parent.pages[:page_count]
        source_window = parent.source_window
        if self._conv_windows is not None:
            if source_window is None:
                if parent.source.token_length != 0:
                    raise RuntimeError("ConvReplay parent lost its source ConvWindow")
            else:
                source_window = self._conv_windows.borrow_source_window(
                    namespace=parent.source.namespace,
                    token_length=parent.source.token_length,
                )
        view = ReplaySSMConvReplayFactorRef(
            pages=pages,
            source=parent.source,
            stop=stop,
            lifecycle=view_lifecycle,
            source_window=source_window,
        )
        self._notify_mutation("publish_view", pages, key)
        for page in pages:
            self._cache_refs[page] += 1
        self._refs[key] = view
        return view

    def publish_page_view(
        self,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        pages: Sequence[ReplaySSMConvReplayPageId],
    ) -> ReplaySSMConvReplayFactorRef:
        """Own existing immutable pages without allocation or payload copying.

        The caller verifies ready payloads, token provenance, ordering, and
        valid tail lengths. For an interval, select pages starting at an aligned
        source plus offset. Nonzero-source intervals are ownership refs, not
        direct restore inputs: assemble a source-zero prefix for paged kernels
        and reserve_prefix. restore_span instead takes an explicit convolution
        window; a source-zero prefix may use the implicit zero window.
        """
        if descriptor.source.token_length % ARM_C_PAGE_TOKENS:
            raise ValueError("ConvReplay page view source must be page-aligned")
        pages = tuple(pages)
        if descriptor.page_count != len(pages):
            raise ValueError("ConvReplay page count does not match token span")
        if len(set(pages)) != len(pages):
            raise ValueError("ConvReplay page view contains duplicate pages")
        key = descriptor.source, descriptor.stop
        current = self._refs.get(key)
        if (
            current is not None
            and current.lifecycle != ReplaySSMConvReplayLifecycle.RETIRED
        ):
            raise ValueError("ConvReplay Factor already exists")
        for page in pages:
            if self._generations.get(page) != page.generation:
                raise ValueError("stale ConvReplay page generation")
            if (
                page not in self._page_slots
                or page not in self._gate_slots
                or self._cache_refs.get(page, 0) <= 0
                or page not in self._reader_refs
            ):
                raise ValueError("unknown or retired ConvReplay page")
        view = ReplaySSMConvReplayFactorRef(
            pages=pages,
            source=descriptor.source,
            stop=descriptor.stop,
            lifecycle=ReplaySSMConvReplayLifecycle.READY,
        )
        self._notify_mutation("publish_page_view", pages, key)
        for page in pages:
            self._cache_refs[page] += 1
        self._refs[key] = view
        return view

    def _own_readers(self):
        # Older runtime-created pools may predate per-ref reader accounting.
        if not hasattr(self, "_own_reader_refs"):
            self._own_reader_refs = {}
        return self._own_reader_refs

    def acquire(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        self._validate(ref)
        self._notify_mutation("acquire", ref.pages, (ref.source, ref.stop))
        key = ref.source, ref.stop, ref.pages
        readers = self._own_readers()
        readers[key] = readers.get(key, 0) + 1
        for page in ref.pages:
            self._reader_refs[page] += 1

    def has_readers(self, ref: ReplaySSMConvReplayFactorRef) -> bool:
        self._validate(ref)
        return any(self._reader_refs[page] for page in ref.pages)

    def release_reader(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        self._validate(ref, allow_retired=True)
        key = ref.source, ref.stop, ref.pages
        readers = self._own_readers()
        if readers.get(key, 0) == 0 or any(
            self._reader_refs[page] == 0 for page in ref.pages
        ):
            raise ValueError("ConvReplay reader released twice")
        self._notify_mutation("release_reader", ref.pages, (ref.source, ref.stop))
        for page in ref.pages:
            self._reader_refs[page] -= 1
        if readers[key] == 1:
            del readers[key]
        else:
            readers[key] -= 1

    def release_cache(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        self._validate(ref)
        self._notify_mutation("release_cache", ref.pages, (ref.source, ref.stop))
        for page in ref.pages:
            if self._cache_refs[page] == 0:
                raise ValueError("ConvReplay cache released twice")
            self._cache_refs[page] -= 1
        self._maybe_retire(ref)

    def is_live(self, ref: ReplaySSMConvReplayFactorRef) -> bool:
        try:
            self._validate(ref, allow_retired=True)
        except ValueError:
            return False
        return self._lifecycle(ref) != ReplaySSMConvReplayLifecycle.RETIRED

    def begin_restore(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMConvReplayFactorRef:
        self._validate(ref)
        lifecycle = self._lifecycle(ref)
        if lifecycle == ReplaySSMConvReplayLifecycle.STATE_READY:
            return ref
        if lifecycle != ReplaySSMConvReplayLifecycle.READY:
            raise RuntimeError(
                f"ConvReplay Factor cannot start restore from {lifecycle.value}"
            )
        current = self._refs[(ref.source, ref.stop)]
        return self._replace(
            current,
            lifecycle=ReplaySSMConvReplayLifecycle.RESTORING,
            restore_count=current.restore_count + 1,
        )

    def finish_restore(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMConvReplayFactorRef:
        self._validate(ref)
        if self._lifecycle(ref) != ReplaySSMConvReplayLifecycle.RESTORING:
            raise RuntimeError("ConvReplay Factor is not being restored")
        return self._replace(ref, lifecycle=ReplaySSMConvReplayLifecycle.READY)

    def finish_materialization(
        self,
        ref: ReplaySSMConvReplayFactorRef,
        *,
        state_binding: ReplaySSMPrefixStateBinding,
        state_ref: Hashable | None = None,
        state_pool: ReplaySSMConvReplayStatePoolProtocol | None = None,
    ) -> ReplaySSMConvReplayFactorRef:
        self._validate(ref)
        lifecycle = self._lifecycle(ref)
        if lifecycle == ReplaySSMConvReplayLifecycle.RESTORING:
            ref = self.begin_materialization(
                ref,
                state_binding=state_binding,
                state_ref=state_ref,
                state_pool=state_pool,
            )
        elif lifecycle != ReplaySSMConvReplayLifecycle.MATERIALIZING:
            raise RuntimeError(
                f"ConvReplay Factor cannot materialize from {lifecycle.value}"
            )
        elif (
            ref.materialized_state != state_binding
            or ref.materialized_state_ref != state_ref
        ):
            raise ValueError("pending ConvReplay materialization binding changed")
        return self._replace(
            ref,
            lifecycle=ReplaySSMConvReplayLifecycle.STATE_READY,
        )

    def begin_materialization(
        self,
        ref: ReplaySSMConvReplayFactorRef,
        *,
        state_binding: ReplaySSMPrefixStateBinding,
        state_ref: Hashable | None = None,
        state_pool: ReplaySSMConvReplayStatePoolProtocol | None = None,
    ) -> ReplaySSMConvReplayFactorRef:
        self._validate(ref)
        lifecycle = self._lifecycle(ref)
        if lifecycle != ReplaySSMConvReplayLifecycle.RESTORING:
            raise RuntimeError(
                f"ConvReplay Factor cannot begin materialization from "
                f"{lifecycle.value}"
            )
        if state_binding.node != ref.stop:
            raise ValueError("materialized State must match the Factor stop")
        if state_pool is not None and state_ref is None:
            raise ValueError("State pool validation requires a State replica ref")
        if state_pool is not None and not state_pool.is_live(state_ref):
            raise ValueError("materialized State is not live")
        return self._replace(
            ref,
            lifecycle=ReplaySSMConvReplayLifecycle.MATERIALIZING,
            materialized_state=state_binding,
            materialized_state_ref=state_ref,
        )

    def fail_restore(
        self, ref: ReplaySSMConvReplayFactorRef, *, retain: bool
    ) -> ReplaySSMConvReplayFactorRef:
        self._validate(ref)
        lifecycle = self._lifecycle(ref)
        if lifecycle == ReplaySSMConvReplayLifecycle.FAILED:
            if retain:
                return ref
            return self.retire(ref)
        if lifecycle not in (
            ReplaySSMConvReplayLifecycle.READY,
            ReplaySSMConvReplayLifecycle.RESTORING,
        ):
            raise RuntimeError(f"ConvReplay Factor cannot fail from {lifecycle.value}")
        failed = self._replace(ref, lifecycle=ReplaySSMConvReplayLifecycle.FAILED)
        if not retain:
            return self.retire(failed)
        return failed

    def retire(self, ref: ReplaySSMConvReplayFactorRef) -> ReplaySSMConvReplayFactorRef:
        self._validate(ref)
        if any(self._reader_refs[page] for page in ref.pages):
            raise RuntimeError("cannot retire a ConvReplay Factor with readers")
        return self._retire_pages(ref)

    def retire_shared(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMConvReplayFactorRef:
        """Retire this owner while preserving pages read through other refs."""
        self._check_retire_shared(ref)
        return self._retire_pages(ref)

    def can_retire_shared(self, ref: ReplaySSMConvReplayFactorRef) -> bool:
        """Check retirement without mutation; retire_shared rechecks before freeing."""
        try:
            self._check_retire_shared(ref)
        except (ValueError, RuntimeError):
            return False
        return True

    def _check_retire_shared(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        self._validate(ref)
        if getattr(self, "_own_reader_refs", {}).get((ref.source, ref.stop, ref.pages), 0):
            raise RuntimeError("cannot retire a ConvReplay Factor with own readers")
        if any(
            self._cache_refs[page] <= 1 and self._reader_refs[page]
            for page in ref.pages
        ):
            raise RuntimeError("cannot retire a sole ConvReplay page with readers")

    def _retire_pages(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMConvReplayFactorRef:
        key = ref.source, ref.stop
        retired = self._replace(ref, lifecycle=ReplaySSMConvReplayLifecycle.RETIRED)
        freed_pages = 0
        for page in ref.pages:
            if self._cache_refs[page] > 1:
                self._cache_refs[page] -= 1
                continue
            self._cache_refs[page] = 0
            if self._hot_arena is None:
                self._free_slots.append(self._page_slots[page])
            else:
                self._hot_arena.release_factor_pages(
                    (self._page_slots[page],)
                )
                self._free_slots.append(self._gate_slots[page])
            del self._page_slots[page]
            del self._gate_slots[page]
            del self._cache_refs[page]
            del self._reader_refs[page]
            del self._generations[page]
            freed_pages += 1
        self._available_pages += freed_pages
        self._refs[key] = retired
        self._own_readers().pop((ref.source, ref.stop, ref.pages), None)
        if self._conv_windows is not None and ref.source_window is not None:
            self._conv_windows.release_borrower(ref.source_window)
        return retired

    def state_binding(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMPrefixStateBinding | None:
        return self._refs[(ref.source, ref.stop)].materialized_state

    def memory_report(self) -> ReplaySSMConvReplayMemoryReport:
        refs = tuple(self._refs.values())
        live = [ref for ref in refs if self.is_live(ref)]
        live_pages = {
            page for ref in live for page in ref.pages
        }
        return ReplaySSMConvReplayMemoryReport(
            factor_chains=len(live),
            factor_pages=len(live_pages),
            factor_state_equivalents=len(live_pages) / getattr(
                getattr(self, "_hot_arena", None), "state_frames", ARM_C_PAGES_PER_STATE),
            cache_refs=sum(self._cache_refs.values()),
            reader_refs=sum(self._reader_refs.values()),
            restore_once_chains=sum(ref.restore_count for ref in live),
            materialized_state_chains=sum(
                self._lifecycle(ref) == ReplaySSMConvReplayLifecycle.STATE_READY
                for ref in live
            ),
            failed_chains=sum(
                self._lifecycle(ref) == ReplaySSMConvReplayLifecycle.FAILED
                for ref in live
            ),
            retired_chains=sum(
                self._lifecycle(ref) == ReplaySSMConvReplayLifecycle.RETIRED
                for ref in refs
            ),
        )

    @property
    def available_pages(self) -> int:
        return self._available_pages

    def page_slot(self, page: ReplaySSMConvReplayPageId) -> int:
        try:
            return self._page_slots[page]
        except KeyError as error:
            raise ValueError("unknown or retired ConvReplay page") from error

    def gate_slot(self, page: ReplaySSMConvReplayPageId) -> int:
        try:
            return self._gate_slots[page]
        except KeyError as error:
            raise ValueError("unknown or retired ConvReplay gate page") from error

    def _replace(
        self, ref: ReplaySSMConvReplayFactorRef, **changes
    ) -> ReplaySSMConvReplayFactorRef:
        from dataclasses import replace

        updated = replace(ref, **changes)
        self._notify_mutation("replace", ref.pages, (ref.source, ref.stop))
        self._refs[(ref.source, ref.stop)] = updated
        return updated

    def _lifecycle(self, ref: ReplaySSMConvReplayFactorRef):
        return self._refs[(ref.source, ref.stop)].lifecycle

    def _validate(
        self, ref: ReplaySSMConvReplayFactorRef, *, allow_retired: bool = False
    ) -> None:
        current = self._refs.get((ref.source, ref.stop))
        if current is None or current.pages != ref.pages:
            raise ValueError("stale or unknown ConvReplay Factor reference")
        if (
            not allow_retired
            and current.lifecycle == ReplaySSMConvReplayLifecycle.RETIRED
        ):
            raise ValueError("retired ConvReplay Factor reference")
        for page in ref.pages:
            if self._generations.get(page) != page.generation:
                raise ValueError("stale ConvReplay page generation")

    def _maybe_retire(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        if all(self._cache_refs[page] == 0 for page in ref.pages):
            if any(self._reader_refs[page] for page in ref.pages):
                raise RuntimeError("orphan ConvReplay Factor still has a reader")
            self.retire(ref)


def dimension_product(shape: tuple[int, ...]) -> int:
    result = 1
    for value in shape:
        result *= value
    return result


@dataclass(frozen=True)
class ReplaySSMConvReplayGatheredPayload:
    """Contiguous typed payload consumed by the grouped ConvReplay executor."""

    conv_inputs: torch.Tensor
    base_conv: torch.Tensor
    factor_g: torch.Tensor
    factor_beta: torch.Tensor
    token_length: int


class ReplaySSMConvReplayPhysicalFactorPool(ReplaySSMConvReplayFactorPool):
    """Own fixed-address Arm C tensors and the typed page control plane.

    The pool intentionally has no Factor D/K storage. A restore first gathers
    immutable typed pages into a contiguous payload, then the grouped GDN-local
    executor reconstructs K/V/D from these inputs.
    """

    def __init__(
        self,
        *,
        page_capacity: int,
        spec: ReplaySSMConvReplayTensorSpec,
        device: torch.device | str,
        conv_window_pool: ReplaySSMConvReplayConvWindowPool | None = None,
        hot_arena: ReplaySSMConvReplayHotArena | None = None,
    ) -> None:
        super().__init__(page_capacity=page_capacity)
        self.spec = spec
        self.device = torch.device(device)
        if hot_arena is not None:
            if hot_arena.spec != spec:
                raise ValueError("ConvReplay HotArena tensor spec mismatch")
            if hot_arena.backing.device != self.device:
                raise ValueError("ConvReplay HotArena device mismatch")
            self.attach_hot_arena(hot_arena)
        if conv_window_pool is not None:
            if conv_window_pool.windows.shape[1:] != spec.component_shapes["base_conv"]:
                raise ValueError("ConvReplay ConvWindow geometry mismatch")
            if conv_window_pool.windows.dtype != spec.conv_dtype:
                raise ValueError("ConvReplay ConvWindow dtype mismatch")
            if conv_window_pool.windows.device != self.device:
                raise ValueError("ConvReplay ConvWindow device mismatch")
            self.attach_conv_window_pool(conv_window_pool)
        shapes = spec.component_shapes
        self.conv_inputs = (
            hot_arena.factor_conv_inputs
            if hot_arena is not None
            else torch.zeros(
                (page_capacity, *shapes["conv_inputs"]),
                dtype=spec.conv_dtype,
                device=self.device,
            )
        )
        self.base_conv = torch.zeros(
            (
                page_capacity if conv_window_pool is None else 0,
                *shapes["base_conv"],
            ),
            dtype=spec.conv_dtype,
            device=self.device,
        )
        self.factor_g = torch.zeros(
            (page_capacity, *shapes["factor_g"]),
            dtype=spec.gate_dtype,
            device=self.device,
        )
        self.factor_beta = torch.zeros(
            (page_capacity, *shapes["factor_beta"]),
            dtype=spec.beta_dtype,
            device=self.device,
        )

    @property
    def capacity_bytes(self) -> int:
        return self.page_capacity * self.stored_bytes_per_page

    def reserve_interval(self, descriptor):
        """Capture an aligned interval; restore requires an external State/window."""
        if descriptor.source.token_length % ARM_C_PAGE_TOKENS:
            raise ValueError("Interval capture source must be page-aligned")
        key = descriptor.source, descriptor.stop
        existing = self._refs.get(key)
        if existing is not None and existing.lifecycle != ReplaySSMConvReplayLifecycle.RETIRED:
            raise ValueError("Interval capture identity is already live")
        counter_key = descriptor.source.namespace, descriptor.source.token_length
        generation = self._generation_counters.get(counter_key, 0) + 1
        ref = descriptor.ref(generation, lifecycle=ReplaySSMConvReplayLifecycle.CAPTURED)
        self._notify_mutation("reserve_interval", ref.pages, key)
        try:
            allocation = self._allocate_page_slots(len(ref.pages))
            page_slots, gate_slots = ((allocation, allocation) if self._hot_arena is None else allocation)
            for page, slot, gate in zip(ref.pages, page_slots, gate_slots, strict=True):
                self._generations[page] = generation
                self._cache_refs[page], self._reader_refs[page] = 1, 0
                self._page_slots[page], self._gate_slots[page] = slot, gate
        except Exception:
            self._rollback_allocated_pages(ref.pages)
            raise
        self._available_pages -= len(ref.pages)
        self._generation_counters[counter_key] = generation
        self._refs[key] = ref
        return ref

    def reserve_prefix(
        self,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        *,
        parent: ReplaySSMConvReplayFactorRef | None = None,
        prefix_tokens: int = 0,
    ) -> ReplaySSMConvReplayFactorRef:
        """Reserve an implicit-zero-source chain over immutable prefix pages.

        The caller verifies shared token content, including across namespaces.
        Only complete prefix pages are shared; a partial page is copied before
        the producer writes the suffix through page_slot/gate_slot. The caller
        must mark_ready after capture and defer retirement while has_readers is
        true, since readers are counted globally on shared pages.
        """
        if descriptor.source.token_length != 0:
            raise ValueError("ConvReplay prefix reservation requires source zero")
        if (
            not isinstance(prefix_tokens, int)
            or isinstance(prefix_tokens, bool)
            or prefix_tokens < 0
        ):
            raise ValueError("ConvReplay prefix_tokens must be a non-negative integer")
        if prefix_tokens > descriptor.token_length:
            raise ValueError("ConvReplay prefix exceeds the new Factor length")
        if parent is None:
            if prefix_tokens:
                raise ValueError("ConvReplay nonempty prefix requires a parent")
        else:
            self._validate(parent)
            _validate_factor_endpoints(descriptor.source, parent.source)
            if parent.source.token_length != 0:
                raise ValueError("ConvReplay prefix parent requires source zero")
            if self._lifecycle(parent) not in (
                ReplaySSMConvReplayLifecycle.READY,
                ReplaySSMConvReplayLifecycle.RESTORING,
                ReplaySSMConvReplayLifecycle.MATERIALIZING,
                ReplaySSMConvReplayLifecycle.STATE_READY,
            ):
                raise RuntimeError("ConvReplay prefix parent payload is not ready")
            if prefix_tokens > parent.token_length:
                raise ValueError("ConvReplay prefix exceeds the parent Factor length")

        key = descriptor.source, descriptor.stop
        current = self._refs.get(key)
        if (
            current is not None
            and current.lifecycle != ReplaySSMConvReplayLifecycle.RETIRED
        ):
            raise ValueError("ConvReplay Factor already exists")
        shared_count, partial_tokens = divmod(prefix_tokens, ARM_C_PAGE_TOKENS)
        shared_pages = parent.pages[:shared_count] if parent is not None else ()
        new_count = descriptor.page_count - shared_count
        counter_key = descriptor.source.namespace, descriptor.source.token_length
        generation = self._generation_counters.get(counter_key, 0) + 1
        new_pages = tuple(
            ReplaySSMConvReplayPageId(
                namespace=descriptor.source.namespace,
                source_token_length=0,
                page_index=index,
                generation=generation,
            )
            for index in range(shared_count, descriptor.page_count)
        )
        ref = ReplaySSMConvReplayFactorRef(
            pages=shared_pages + new_pages,
            source=descriptor.source,
            stop=descriptor.stop,
            lifecycle=ReplaySSMConvReplayLifecycle.CAPTURED,
        )
        self._notify_mutation("reserve_prefix", ref.pages, key)
        try:
            if new_count:
                allocation = self._allocate_page_slots(new_count)
                if self._hot_arena is None:
                    page_slots = gate_slots = allocation
                else:
                    page_slots, gate_slots = allocation
                for page, slot, gate_slot in zip(
                    new_pages, page_slots, gate_slots, strict=True
                ):
                    self._generations[page] = generation
                    self._cache_refs[page] = 1
                    self._reader_refs[page] = 0
                    self._page_slots[page] = slot
                    self._gate_slots[page] = gate_slot
                if partial_tokens:
                    parent_page = parent.pages[shared_count]
                    child_page = new_pages[0]
                    for tensor, slot_accessor in (
                        (self.conv_inputs, self.page_slot),
                        (self.factor_g, self.gate_slot),
                        (self.factor_beta, self.gate_slot),
                    ):
                        tensor[slot_accessor(child_page), ..., :partial_tokens].copy_(
                            tensor[slot_accessor(parent_page), ..., :partial_tokens]
                        )
                if shared_count == 0 and self._conv_windows is None:
                    self.base_conv[self.gate_slot(new_pages[0])].zero_()
        except Exception:
            self._rollback_allocated_pages(new_pages)
            raise

        # Commit ownership only after allocation and partial-page copying succeed.
        for page in shared_pages:
            self._cache_refs[page] += 1
        self._available_pages -= new_count
        self._generation_counters[counter_key] = generation
        self._refs[key] = ref
        return ref

    @property
    def stored_bytes_per_page(self) -> int:
        legacy = self.spec.bytes_per_page
        if self._hot_arena is not None:
            return (
                self.spec.layers
                * self.spec.page_tokens
                * (self.spec.gate_channels * self.spec.gate_dtype.itemsize
                   + self.spec.heads_v * self.spec.beta_dtype.itemsize)
            )
        if self._conv_windows is None:
            return legacy
        base = (
            self.spec.layers
            * self.spec.conv_dim
            * self.spec.conv_window
            * self.spec.conv_dtype.itemsize
        )
        return legacy - base

    def publish_captured(
        self,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        *,
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
        factor_g: torch.Tensor,
        factor_beta: torch.Tensor,
    ) -> ReplaySSMConvReplayFactorRef:
        ref = self.publish(descriptor)
        token_length = descriptor.token_length
        expected = {
            "conv_inputs": (self.spec.layers, self.spec.conv_dim, token_length),
            "base_conv": (
                self.spec.layers,
                self.spec.conv_dim,
                self.spec.conv_window,
            ),
            "factor_g": (self.spec.layers, self.spec.gate_channels, token_length),
            "factor_beta": (self.spec.layers, self.spec.heads_v, token_length),
        }
        supplied = {
            "conv_inputs": tuple(conv_inputs.shape),
            "base_conv": tuple(base_conv.shape),
            "factor_g": tuple(factor_g.shape),
            "factor_beta": tuple(factor_beta.shape),
        }
        if supplied != expected:
            raise ValueError(f"ConvReplay capture shape mismatch: {supplied} != {expected}")
        if conv_inputs.dtype != self.spec.conv_dtype or base_conv.dtype != self.spec.conv_dtype:
            raise ValueError("ConvReplay conv payload dtype mismatch")
        if factor_g.dtype != self.spec.gate_dtype:
            raise ValueError("ConvReplay gate dtype mismatch")
        if factor_beta.dtype != self.spec.beta_dtype:
            raise ValueError("ConvReplay beta dtype mismatch")
        if (
            conv_inputs.device != self.device
            or base_conv.device != self.device
            or factor_g.device != self.device
            or factor_beta.device != self.device
        ):
            raise ValueError("ConvReplay capture device mismatch")

        if self._conv_windows is not None:
            if ref.source_window is None:
                raise RuntimeError("ConvReplay Factor lost its source ConvWindow")
            if not torch.equal(
                self._conv_windows.window(ref.source_window), base_conv
            ):
                raise ValueError("ConvReplay source ConvWindow content mismatch")
            for page in ref.pages:
                slot = self.page_slot(page)
                gate_slot = self.gate_slot(page)
                start = page.page_index * self.spec.page_tokens
                stop = min(start + self.spec.page_tokens, token_length)
                width = stop - start
                self.conv_inputs[slot, :, :, :width].copy_(
                    conv_inputs[:, :, start:stop]
                )
                self.factor_g[gate_slot, :, :, :width].copy_(factor_g[:, :, start:stop])
                self.factor_beta[gate_slot, :, :, :width].copy_(
                    factor_beta[:, :, start:stop]
                )
            return ref

        for page in ref.pages:
            slot = self.page_slot(page)
            gate_slot = self.gate_slot(page)
            start = page.page_index * self.spec.page_tokens
            stop = min(start + self.spec.page_tokens, token_length)
            width = stop - start
            self.conv_inputs[slot, :, :, :width].copy_(
                conv_inputs[:, :, start:stop]
            )
            self.factor_g[gate_slot, :, :, :width].copy_(factor_g[:, :, start:stop])
            self.factor_beta[gate_slot, :, :, :width].copy_(
                factor_beta[:, :, start:stop]
            )
            if page.page_index == 0:
                self.base_conv[slot].copy_(base_conv)
            else:
                preceding_start = max(0, start - self.spec.conv_window)
                preceding = conv_inputs[:, :, preceding_start:start]
                if preceding.shape[-1] < self.spec.conv_window:
                    padded = torch.zeros(
                        self.base_conv[slot].shape,
                        dtype=conv_inputs.dtype,
                        device=conv_inputs.device,
                    )
                    padded[:, :, self.spec.conv_window - preceding.shape[-1] :].copy_(
                        preceding
                    )
                    preceding = padded
                self.base_conv[slot].copy_(preceding)
        return ref

    def write_layer(
        self,
        ref: ReplaySSMConvReplayFactorRef,
        *,
        layer_id: int,
        conv_inputs: torch.Tensor,
        base_conv: torch.Tensor,
        factor_g: torch.Tensor,
        factor_beta: torch.Tensor,
    ) -> None:
        """Write one live GDN layer into an already-published Factor chain."""
        self._validate(ref)
        if not 0 <= layer_id < self.spec.layers:
            raise ValueError("ConvReplay layer id is outside the tensor pool")
        token_length = ref.token_length
        expected = {
            "conv_inputs": (self.spec.conv_dim, token_length),
            "base_conv": (self.spec.conv_dim, self.spec.conv_window),
            "factor_g": (self.spec.gate_channels, token_length),
            "factor_beta": (self.spec.heads_v, token_length),
        }
        supplied = {
            "conv_inputs": tuple(conv_inputs.shape),
            "base_conv": tuple(base_conv.shape),
            "factor_g": tuple(factor_g.shape),
            "factor_beta": tuple(factor_beta.shape),
        }
        if supplied != expected:
            raise ValueError(
                f"ConvReplay layer shape mismatch: {supplied} != {expected}"
            )
        if conv_inputs.dtype != self.spec.conv_dtype or base_conv.dtype != self.spec.conv_dtype:
            raise ValueError("ConvReplay conv layer dtype mismatch")
        if factor_g.dtype != self.spec.gate_dtype:
            raise ValueError("ConvReplay gate layer dtype mismatch")
        if factor_beta.dtype != self.spec.beta_dtype:
            raise ValueError("ConvReplay beta layer dtype mismatch")

        if self._conv_windows is not None:
            if ref.source_window is None:
                raise RuntimeError("ConvReplay Factor lost its source ConvWindow")
            if not torch.equal(
                self._conv_windows.window(ref.source_window)[layer_id],
                base_conv,
            ):
                raise ValueError("ConvReplay source ConvWindow layer mismatch")
            for page in ref.pages:
                slot = self.page_slot(page)
                gate_slot = self.gate_slot(page)
                start = page.page_index * self.spec.page_tokens
                stop = min(start + self.spec.page_tokens, token_length)
                width = stop - start
                self.conv_inputs[slot, layer_id, :, :width].copy_(
                    conv_inputs[:, start:stop]
                )
                self.factor_g[gate_slot, layer_id, :, :width].copy_(
                    factor_g[:, start:stop]
                )
                self.factor_beta[gate_slot, layer_id, :, :width].copy_(
                    factor_beta[:, start:stop]
                )
            return

        for page in ref.pages:
            slot = self.page_slot(page)
            gate_slot = self.gate_slot(page)
            start = page.page_index * self.spec.page_tokens
            stop = min(start + self.spec.page_tokens, token_length)
            width = stop - start
            self.conv_inputs[slot, layer_id, :, :width].copy_(
                conv_inputs[:, start:stop]
            )
            self.factor_g[gate_slot, layer_id, :, :width].copy_(
                factor_g[:, start:stop]
            )
            self.factor_beta[gate_slot, layer_id, :, :width].copy_(
                factor_beta[:, start:stop]
            )
            if page.page_index == 0:
                self.base_conv[slot, layer_id].copy_(base_conv)
            else:
                preceding_start = max(0, start - self.spec.conv_window)
                preceding = conv_inputs[:, preceding_start:start]
                if preceding.shape[-1] < self.spec.conv_window:
                    padded = torch.zeros(
                        self.base_conv[slot, layer_id].shape,
                        dtype=conv_inputs.dtype,
                        device=conv_inputs.device,
                    )
                    padded[:, self.spec.conv_window - preceding.shape[-1] :].copy_(
                        preceding
                    )
                    preceding = padded
                self.base_conv[slot, layer_id].copy_(preceding)

    def gather(
        self,
        ref: ReplaySSMConvReplayFactorRef,
        *,
        token_length: int | None = None,
    ) -> ReplaySSMConvReplayGatheredPayload:
        self._validate(ref)
        length = ref.token_length if token_length is None else int(token_length)
        if length <= 0 or length > ref.token_length:
            raise ValueError("ConvReplay gather length is outside the Factor span")
        page_count = (length + self.spec.page_tokens - 1) // self.spec.page_tokens
        slots = [self.page_slot(page) for page in ref.pages[:page_count]]
        gate_slots = [self.gate_slot(page) for page in ref.pages[:page_count]]

        def gather_component(tensor: torch.Tensor, component: str) -> torch.Tensor:
            gathered = tensor[
                slots if component == "conv_inputs" else gate_slots
            ].contiguous()
            if component == "base_conv":
                return gathered[0]
            return gathered.permute(1, 2, 0, 3).reshape(
                self.spec.layers,
                gathered.shape[2],
                page_count * self.spec.page_tokens,
            )[:, :, :length].contiguous()

        if self._conv_windows is not None and ref.source_window is not None:
            base_conv = self._conv_windows.window(ref.source_window)
        elif self._conv_windows is not None and ref.source.token_length == 0:
            # Prefix reservations use the implicit zero State without a borrower.
            base_conv = torch.zeros(
                self.spec.component_shapes["base_conv"],
                dtype=self.spec.conv_dtype,
                device=self.device,
            )
        else:
            base_conv = gather_component(self.base_conv, "base_conv")

        return ReplaySSMConvReplayGatheredPayload(
            conv_inputs=gather_component(self.conv_inputs, "conv_inputs"),
            base_conv=base_conv,
            factor_g=gather_component(self.factor_g, "factor_g"),
            factor_beta=gather_component(self.factor_beta, "factor_beta"),
            token_length=length,
        )
