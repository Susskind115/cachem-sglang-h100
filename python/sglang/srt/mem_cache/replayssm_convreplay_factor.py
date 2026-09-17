"""Typed control-plane storage for Arm C ConvReplay Factors.

Arm C Factors do not use the Arm A D/K/G payload contract. They store only the
conv replay inputs, base convolution window, gate, and beta, then rebuild K/V/D
during a GDN-local restore. This module provides the smallest runtime-safe
representation and ownership contract before the tensor executor is connected.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixStateBinding,
)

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


@dataclass(frozen=True)
class ReplaySSMConvReplayFactorRef:
    """One immutable Arm C Factor chain with typed page ownership."""

    pages: tuple[ReplaySSMConvReplayPageId, ...]
    source: ReplaySSMLogicalNodeId
    stop: ReplaySSMLogicalNodeId
    lifecycle: ReplaySSMConvReplayLifecycle
    restore_count: int = 0
    materialized_state: ReplaySSMPrefixStateBinding | None = None
    materialized_state_ref: Hashable | None = None

    def __post_init__(self) -> None:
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
            in (
                ReplaySSMConvReplayLifecycle.CAPTURED,
                ReplaySSMConvReplayLifecycle.READY,
            )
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

    source: ReplaySSMLogicalNodeId
    stop: ReplaySSMLogicalNodeId
    representation: str = "CONVREPLAY"
    payload_components: frozenset[str] = ARM_C_PAYLOAD_COMPONENTS
    restore: str = "grouped_convreplay"

    def __post_init__(self) -> None:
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

    def ref(self, generation: int) -> ReplaySSMConvReplayFactorRef:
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
            lifecycle=ReplaySSMConvReplayLifecycle.READY,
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
        self._refs: dict[
            tuple[ReplaySSMLogicalNodeId, ReplaySSMLogicalNodeId],
            ReplaySSMConvReplayFactorRef,
        ] = {}

    def publish(
        self,
        descriptor: ReplaySSMConvReplayFactorDescriptor,
        *,
        payload_validator=None,
    ) -> ReplaySSMConvReplayFactorRef:
        key = descriptor.source, descriptor.stop
        if key in self._refs:
            raise ValueError("ConvReplay Factor already exists")
        if descriptor.page_count > self._available_pages:
            raise RuntimeError("ConvReplay page pool is exhausted")
        if payload_validator is not None:
            payload_validator(descriptor)

        generation = 1 + max(
            (
                page.generation
                for page in self._generations
                if page.namespace == descriptor.source.namespace
                and page.source_token_length == descriptor.source.token_length
            ),
            default=0,
        )
        ref = descriptor.ref(generation)
        for page in ref.pages:
            self._generations[page] = generation
            self._cache_refs[page] = 1
            self._reader_refs[page] = 0
        self._available_pages -= len(ref.pages)
        self._refs[key] = ref
        return ref

    def acquire(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        self._validate(ref)
        for page in ref.pages:
            self._reader_refs[page] += 1

    def release_reader(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        self._validate(ref, allow_retired=True)
        for page in ref.pages:
            if self._reader_refs[page] == 0:
                raise ValueError("ConvReplay reader released twice")
            self._reader_refs[page] -= 1

    def release_cache(self, ref: ReplaySSMConvReplayFactorRef) -> None:
        self._validate(ref)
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
        return self._replace(
            ref,
            lifecycle=ReplaySSMConvReplayLifecycle.RESTORING,
            restore_count=1,
        )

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
        if lifecycle != ReplaySSMConvReplayLifecycle.RESTORING:
            raise RuntimeError(
                f"ConvReplay Factor cannot materialize from {lifecycle.value}"
            )
        if state_binding.node != ref.stop:
            raise ValueError("materialized State must match the Factor stop")
        if state_pool is not None and state_ref is None:
            raise ValueError("State pool validation requires a State replica ref")
        if state_pool is not None and not state_pool.is_live(state_ref):
            raise ValueError("materialized State is not live")
        return self._replace(
            ref,
            lifecycle=ReplaySSMConvReplayLifecycle.STATE_READY,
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
        key = ref.source, ref.stop
        retired = self._replace(ref, lifecycle=ReplaySSMConvReplayLifecycle.RETIRED)
        for page in ref.pages:
            self._cache_refs[page] = 0
        self._available_pages += len(ref.pages)
        self._refs[key] = retired
        return retired

    def state_binding(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMPrefixStateBinding | None:
        return self._refs[(ref.source, ref.stop)].materialized_state

    def memory_report(self) -> ReplaySSMConvReplayMemoryReport:
        refs = tuple(self._refs.values())
        live = [ref for ref in refs if self.is_live(ref)]
        return ReplaySSMConvReplayMemoryReport(
            factor_chains=len(live),
            factor_pages=sum(len(ref.pages) for ref in live),
            factor_state_equivalents=sum(ref.memory_state_equivalents for ref in live),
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

    def _replace(
        self, ref: ReplaySSMConvReplayFactorRef, **changes
    ) -> ReplaySSMConvReplayFactorRef:
        from dataclasses import replace

        updated = replace(ref, **changes)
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
