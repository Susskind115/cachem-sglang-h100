"""Shared temporal checkpoints for exact-endpoint ReplaySSM recovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Optional, Protocol

import torch

from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan


class _FactorPageAllocator(Protocol):
    def acquire(self, span: ReplaySSMFactorSpan) -> None: ...

    def release_reader(self, span: ReplaySSMFactorSpan) -> None: ...

    def release_cache(self, span: ReplaySSMFactorSpan) -> None: ...

    def is_live(self, span: ReplaySSMFactorSpan) -> bool: ...


@dataclass(frozen=True)
class ReplaySSMCheckpointRef:
    """Generation-checked reference to one shared temporal checkpoint."""

    slot_id: int
    generation: int


@dataclass(frozen=True)
class ReplaySSMRecoveryBundle:
    """Immutable exact-endpoint recovery descriptor.

    The endpoint id addresses its private conv snapshot. The checkpoint and
    factor span supply the older temporal state and the deferred suffix.
    """

    endpoint_id: int
    generation: int
    checkpoint: ReplaySSMCheckpointRef
    factor_span: ReplaySSMFactorSpan


class ReplaySSMRecoveryBundlePool:
    """Own shared temporal checkpoints and endpoint-private conv snapshots.

    One cache reference is created by ``commit``. Readers may outlive cache
    eviction; storage is reclaimed only after both reference classes reach zero.
    """

    def __init__(
        self,
        *,
        checkpoint_capacity: int,
        endpoint_capacity: int,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        factor_allocator: _FactorPageAllocator,
    ) -> None:
        if checkpoint_capacity < 1:
            raise ValueError("checkpoint capacity must be at least one")
        if endpoint_capacity < 1:
            raise ValueError("endpoint capacity must be at least one")
        if active_temporal.ndim < 3:
            raise ValueError("active temporal state must include layer and slot axes")
        if not active_conv:
            raise ValueError("at least one conv state tensor is required")

        self.checkpoint_capacity = checkpoint_capacity
        self.endpoint_capacity = endpoint_capacity
        self.factor_allocator = factor_allocator
        self.temporal = torch.empty(
            (active_temporal.shape[0], checkpoint_capacity + 1)
            + tuple(active_temporal.shape[2:]),
            dtype=active_temporal.dtype,
            device=active_temporal.device,
        )
        self.conv = [
            torch.empty(
                (tensor.shape[0], endpoint_capacity + 1) + tuple(tensor.shape[2:]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            for tensor in active_conv
        ]
        self._checkpoint_generation = [0] * (checkpoint_capacity + 1)
        self._endpoint_generation = [0] * (endpoint_capacity + 1)
        self.clear()

    def commit(
        self,
        *,
        source_key: Hashable,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        active_slot: int,
        factor_span: ReplaySSMFactorSpan,
    ) -> Optional[ReplaySSMRecoveryBundle]:
        """Capture an endpoint, reusing its source checkpoint when possible.

        Returns ``None`` without changing ownership when either pool is full, so
        the caller can fall back to the existing full-state cache path.
        """
        if not self.factor_allocator.is_live(factor_span):
            raise ValueError("factor span is stale before recovery-bundle commit")
        if not self._free_endpoints:
            return None

        checkpoint = self._checkpoint_by_source.get(source_key)
        if checkpoint is not None:
            self._validate_checkpoint(checkpoint)
        elif not self._free_checkpoints:
            return None

        endpoint_id = self._free_endpoints.pop()
        self._endpoint_generation[endpoint_id] += 1
        if checkpoint is None:
            checkpoint_id = self._free_checkpoints.pop()
            self._checkpoint_generation[checkpoint_id] += 1
            checkpoint = ReplaySSMCheckpointRef(
                slot_id=checkpoint_id,
                generation=self._checkpoint_generation[checkpoint_id],
            )
            self.temporal[:, checkpoint_id].copy_(
                active_temporal[:, active_slot], non_blocking=True
            )
            self._checkpoint_by_source[source_key] = checkpoint
            self._checkpoint_source[checkpoint_id] = source_key
            self._checkpoint_refs[checkpoint_id] = 0

        if len(active_conv) != len(self.conv):
            raise ValueError("active conv tensor count does not match bundle pool")
        for dst, src in zip(self.conv, active_conv):
            dst[:, endpoint_id].copy_(src[:, active_slot], non_blocking=True)

        bundle = ReplaySSMRecoveryBundle(
            endpoint_id=endpoint_id,
            generation=self._endpoint_generation[endpoint_id],
            checkpoint=checkpoint,
            factor_span=factor_span,
        )
        self._endpoint_bundle[endpoint_id] = bundle
        self._endpoint_cache_refs[endpoint_id] = 1
        self._endpoint_reader_refs[endpoint_id] = 0
        self._checkpoint_refs[checkpoint.slot_id] += 1
        return bundle

    def acquire(self, bundle: ReplaySSMRecoveryBundle) -> None:
        self._validate_bundle(bundle)
        self.factor_allocator.acquire(bundle.factor_span)
        self._endpoint_reader_refs[bundle.endpoint_id] += 1

    def release_reader(self, bundle: ReplaySSMRecoveryBundle) -> None:
        self._validate_bundle(bundle, allow_orphan=True)
        endpoint_id = bundle.endpoint_id
        if self._endpoint_reader_refs[endpoint_id] == 0:
            raise ValueError(f"recovery endpoint {endpoint_id} reader released twice")
        self.factor_allocator.release_reader(bundle.factor_span)
        self._endpoint_reader_refs[endpoint_id] -= 1
        self._maybe_reclaim_endpoint(endpoint_id)

    def release_cache(self, bundle: ReplaySSMRecoveryBundle) -> None:
        self._validate_bundle(bundle, allow_orphan=True)
        endpoint_id = bundle.endpoint_id
        if self._endpoint_cache_refs[endpoint_id] == 0:
            raise ValueError(
                f"recovery endpoint {endpoint_id} cache ref released twice"
            )
        self.factor_allocator.release_cache(bundle.factor_span)
        self._endpoint_cache_refs[endpoint_id] -= 1
        self._maybe_reclaim_endpoint(endpoint_id)

    def restore(
        self,
        bundle: ReplaySSMRecoveryBundle,
        *,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        active_slot: int,
    ) -> None:
        """Restore the bundle's base checkpoint and endpoint conv snapshot."""
        self._validate_bundle(bundle, allow_orphan=True)
        checkpoint_id = bundle.checkpoint.slot_id
        active_temporal[:, active_slot].copy_(
            self.temporal[:, checkpoint_id], non_blocking=True
        )
        if len(active_conv) != len(self.conv):
            raise ValueError("active conv tensor count does not match bundle pool")
        for dst, src in zip(active_conv, self.conv):
            dst[:, active_slot].copy_(src[:, bundle.endpoint_id], non_blocking=True)

    def restore_many(
        self,
        bundles: list[ReplaySSMRecoveryBundle],
        *,
        active_temporal: torch.Tensor,
        active_conv: list[torch.Tensor],
        active_slots: torch.Tensor,
    ) -> None:
        """Restore one request batch with one indexed copy per state tensor."""
        if not bundles:
            return
        for bundle in bundles:
            self._validate_bundle(bundle, allow_orphan=True)
        if len(active_conv) != len(self.conv):
            raise ValueError("active conv tensor count does not match bundle pool")
        if active_slots.ndim != 1 or active_slots.numel() != len(bundles):
            raise ValueError("active slots must be one-dimensional and match bundles")

        device = active_temporal.device
        checkpoint_ids = torch.tensor(
            [bundle.checkpoint.slot_id for bundle in bundles],
            dtype=torch.long,
            device=device,
        )
        endpoint_ids = torch.tensor(
            [bundle.endpoint_id for bundle in bundles],
            dtype=torch.long,
            device=device,
        )
        active_slots = active_slots.to(device=device, dtype=torch.long)
        active_temporal[:, active_slots] = self.temporal[:, checkpoint_ids]
        for dst, src in zip(active_conv, self.conv):
            dst[:, active_slots] = src[:, endpoint_ids]

    def is_live(self, bundle: ReplaySSMRecoveryBundle) -> bool:
        try:
            self._validate_bundle(bundle, allow_orphan=True)
        except ValueError:
            return False
        return True

    def ref_counts(self, bundle: ReplaySSMRecoveryBundle) -> tuple[int, int]:
        self._validate_bundle(bundle, allow_orphan=True)
        endpoint_id = bundle.endpoint_id
        return (
            self._endpoint_cache_refs[endpoint_id],
            self._endpoint_reader_refs[endpoint_id],
        )

    def checkpoint_ref_count(self, checkpoint: ReplaySSMCheckpointRef) -> int:
        self._validate_checkpoint(checkpoint)
        return self._checkpoint_refs[checkpoint.slot_id]

    def available_checkpoint_size(self) -> int:
        return len(self._free_checkpoints)

    def has_checkpoint_source(self, source_key: Hashable) -> bool:
        """Whether ``source_key`` anchors a currently shared checkpoint."""
        checkpoint = self._checkpoint_by_source.get(source_key)
        return checkpoint is not None and self._checkpoint_refs[checkpoint.slot_id] > 0

    def available_endpoint_size(self) -> int:
        return len(self._free_endpoints)

    def storage_bytes(self) -> int:
        return self.temporal.numel() * self.temporal.element_size() + sum(
            tensor.numel() * tensor.element_size() for tensor in self.conv
        )

    def clear(self) -> None:
        for slot in range(1, self.checkpoint_capacity + 1):
            self._checkpoint_generation[slot] += 1
        for slot in range(1, self.endpoint_capacity + 1):
            self._endpoint_generation[slot] += 1
        self._free_checkpoints = list(range(1, self.checkpoint_capacity + 1))
        self._free_endpoints = list(range(1, self.endpoint_capacity + 1))
        self._checkpoint_by_source: dict[Hashable, ReplaySSMCheckpointRef] = {}
        self._checkpoint_source: list[Optional[Hashable]] = [None] * (
            self.checkpoint_capacity + 1
        )
        self._checkpoint_refs = [0] * (self.checkpoint_capacity + 1)
        self._endpoint_bundle: list[Optional[ReplaySSMRecoveryBundle]] = [None] * (
            self.endpoint_capacity + 1
        )
        self._endpoint_cache_refs = [0] * (self.endpoint_capacity + 1)
        self._endpoint_reader_refs = [0] * (self.endpoint_capacity + 1)

    def _validate_checkpoint(self, checkpoint: ReplaySSMCheckpointRef) -> None:
        slot = checkpoint.slot_id
        if not 1 <= slot <= self.checkpoint_capacity:
            raise ValueError(f"checkpoint slot {slot} is out of range")
        if self._checkpoint_generation[slot] != checkpoint.generation:
            raise ValueError(f"stale recovery checkpoint reference for slot {slot}")
        if self._checkpoint_refs[slot] == 0:
            raise ValueError(f"recovery checkpoint slot {slot} is not live")

    def _validate_bundle(
        self, bundle: ReplaySSMRecoveryBundle, *, allow_orphan: bool = False
    ) -> None:
        endpoint_id = bundle.endpoint_id
        if not 1 <= endpoint_id <= self.endpoint_capacity:
            raise ValueError(f"recovery endpoint {endpoint_id} is out of range")
        if self._endpoint_generation[endpoint_id] != bundle.generation:
            raise ValueError(f"stale recovery bundle for endpoint {endpoint_id}")
        if self._endpoint_bundle[endpoint_id] != bundle:
            raise ValueError(f"recovery endpoint {endpoint_id} is not live")
        if not allow_orphan and self._endpoint_cache_refs[endpoint_id] == 0:
            raise ValueError(f"recovery endpoint {endpoint_id} has no cache owner")
        self._validate_checkpoint(bundle.checkpoint)

    def _maybe_reclaim_endpoint(self, endpoint_id: int) -> None:
        if (
            self._endpoint_cache_refs[endpoint_id] != 0
            or self._endpoint_reader_refs[endpoint_id] != 0
        ):
            return
        bundle = self._endpoint_bundle[endpoint_id]
        assert bundle is not None
        self._endpoint_bundle[endpoint_id] = None
        self._free_endpoints.append(endpoint_id)

        checkpoint_id = bundle.checkpoint.slot_id
        self._checkpoint_refs[checkpoint_id] -= 1
        if self._checkpoint_refs[checkpoint_id] == 0:
            source_key = self._checkpoint_source[checkpoint_id]
            assert source_key is not None
            del self._checkpoint_by_source[source_key]
            self._checkpoint_source[checkpoint_id] = None
            self._free_checkpoints.append(checkpoint_id)
