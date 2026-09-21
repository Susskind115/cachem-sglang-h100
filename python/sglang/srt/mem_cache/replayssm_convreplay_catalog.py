"""Typed catalog for materialized Arm C endpoint States."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorPool,
    ReplaySSMConvReplayFactorRef,
    ReplaySSMConvReplayLifecycle,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMPrefixStateBinding,
    ReplaySSMRadixRetirementResult,
)


class ReplaySSMConvReplayStatePoolProtocol(Protocol):
    def is_live(self, state_ref: object) -> bool: ...


@dataclass(frozen=True)
class ReplaySSMConvReplayCatalogEntry:
    binding: ReplaySSMPrefixStateBinding
    factor_ref: ReplaySSMConvReplayFactorRef
    state_ref: object
    catalog_generation: int
    pool: ReplaySSMConvReplayFactorPool


class ReplaySSMConvReplayEndpointCatalog:
    """Publish lookupable bindings for transient materialized endpoint States."""

    def __init__(
        self,
        *,
        pool: ReplaySSMConvReplayFactorPool,
        state_pool: ReplaySSMConvReplayStatePoolProtocol | None = None,
    ) -> None:
        self.pool = pool
        self.state_pool = state_pool
        self._extra_pools: dict[int, ReplaySSMConvReplayFactorPool] = {}
        self._entries: dict[
            ReplaySSMPrefixStateBinding,
            ReplaySSMConvReplayCatalogEntry,
        ] = {}
        self._catalog_generation = 0
        self._radix_binding_owner = None
        self.hits = 0
        self.acquisitions = 0

    def attach_radix_binding_owner(self, owner) -> None:
        if self._radix_binding_owner is not None and self._radix_binding_owner is not owner:
            raise RuntimeError("ConvReplay Radix binding owner is already attached")
        self._radix_binding_owner = owner

    def attach_pool(self, pool: ReplaySSMConvReplayFactorPool) -> None:
        """Register a live-capture pool that owns long Factor chains."""
        if pool is self.pool:
            return
        self._extra_pools[id(pool)] = pool

    def detach_pool(self, pool: ReplaySSMConvReplayFactorPool) -> None:
        if pool is not self.pool:
            self._extra_pools.pop(id(pool), None)

    def _owner_pool(
        self, ref: ReplaySSMConvReplayFactorRef
    ) -> ReplaySSMConvReplayFactorPool:
        pools = (self.pool, *self._extra_pools.values())
        for pool in pools:
            if pool.is_live(ref):
                return pool
        raise ValueError("ConvReplay endpoint Factor is not live")

    def publish(
        self,
        ref: ReplaySSMConvReplayFactorRef,
        *,
        state_ref: object,
    ) -> ReplaySSMConvReplayCatalogEntry:
        binding = ref.materialized_state
        if binding is None:
            raise ValueError("ConvReplay endpoint has no materialized binding")
        owner_pool = self._owner_pool(ref)
        current = owner_pool.state_binding(ref)
        if current != binding:
            raise ValueError("ConvReplay catalog binding does not match the pool")
        if not owner_pool.is_live(ref):
            raise ValueError("cannot publish a retired ConvReplay endpoint")
        if self.state_pool is not None and not self.state_pool.is_live(state_ref):
            raise ValueError("materialized ConvReplay State is not live")
        if binding in self._entries:
            raise ValueError("ConvReplay endpoint binding is already published")
        self._catalog_generation += 1
        entry = ReplaySSMConvReplayCatalogEntry(
            binding=binding,
            factor_ref=ref,
            state_ref=state_ref,
            catalog_generation=self._catalog_generation,
            pool=owner_pool,
        )
        self._entries[binding] = entry
        return entry

    def lookup(
        self, binding: ReplaySSMPrefixStateBinding
    ) -> ReplaySSMConvReplayCatalogEntry | None:
        entry = self._entries.get(binding)
        if entry is None:
            return None
        if not entry.pool.is_live(entry.factor_ref):
            del self._entries[binding]
            return None
        if self.state_pool is not None and not self.state_pool.is_live(
            entry.state_ref
        ):
            del self._entries[binding]
            return None
        self.hits += 1
        return entry

    def acquire(
        self, binding: ReplaySSMPrefixStateBinding
    ) -> ReplaySSMConvReplayCatalogEntry:
        entry = self.lookup(binding)
        if entry is None:
            raise KeyError("ConvReplay endpoint binding is not published")
        entry.pool.acquire(entry.factor_ref)
        self.acquisitions += 1
        return entry

    def release(self, entry: ReplaySSMConvReplayCatalogEntry) -> None:
        entry.pool.release_reader(entry.factor_ref)

    def invalidate(
        self, binding: ReplaySSMPrefixStateBinding
    ) -> ReplaySSMConvReplayCatalogEntry:
        entry = self._entries.get(binding)
        if entry is None:
            raise KeyError("ConvReplay endpoint binding is not published")
        owner = self._radix_binding_owner
        if owner is not None:
            result: ReplaySSMRadixRetirementResult = (
                owner.detach_planner_state_bindings((binding,))
            )
            if not result.complete or binding not in result.retired:
                raise RuntimeError("Radix blocked ConvReplay endpoint retirement")
        # Retire this lifecycle view while its parent retains ownership of the
        # shared immutable pages. Direct retirement is required because a view's
        # cache refcount can remain positive through the parent.
        entry.pool.retire(entry.factor_ref)
        del self._entries[binding]
        return entry

    def snapshot(self) -> tuple[ReplaySSMConvReplayCatalogEntry, ...]:
        return tuple(self._entries.values())

    def clear(self) -> None:
        """Drop all lookup entries while the caller retires their owners."""
        self._entries.clear()
        self._extra_pools.clear()
