"""Restore-once queue for Arm C ConvReplay endpoint materialization."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorPool,
    ReplaySSMConvReplayFactorRef,
    ReplaySSMConvReplayLifecycle,
)


@dataclass(frozen=True)
class ReplaySSMConvReplayRestoreResult:
    ref: ReplaySSMConvReplayFactorRef
    state: object
    consumer_ids: tuple[str, ...]
    restored: bool


class ReplaySSMConvReplayRestoreOnceQueue:
    """Aggregate consumers by endpoint and restore each endpoint once."""

    def __init__(self, *, pool: ReplaySSMConvReplayFactorPool) -> None:
        self.pool = pool
        self._pending: OrderedDict[
            tuple[str, int, int],
            tuple[ReplaySSMConvReplayFactorRef, list[str]],
        ] = OrderedDict()
        self._materialized: dict[
            tuple[str, int, int],
            ReplaySSMConvReplayRestoreResult,
        ] = {}
        self.restore_count = 0
        self.state_hit_count = 0

    def submit(
        self,
        ref: ReplaySSMConvReplayFactorRef,
        *,
        consumer_id: str,
    ) -> None:
        key = (
            ref.source.namespace,
            ref.source.token_length,
            ref.stop.token_length,
        )
        existing = self._materialized.get(key)
        if existing is not None:
            self.state_hit_count += 1
            return
        pending = self._pending.get(key)
        if pending is None:
            self._pending[key] = (ref, [consumer_id])
        else:
            pending[1].append(consumer_id)

    def drain(
        self,
        *,
        restore_callback: Callable[
            [ReplaySSMConvReplayFactorRef, object], object
        ],
        state_binding_factory: Callable[
            [ReplaySSMConvReplayFactorRef], object
        ],
    ) -> tuple[ReplaySSMConvReplayRestoreResult, ...]:
        """Materialize all pending endpoints and return one result per endpoint."""
        output = []
        while self._pending:
            key, (ref, consumers) = self._pending.popitem(last=False)
            self.pool.acquire(ref)
            restoring = self.pool.begin_restore(ref)
            restored = restoring.lifecycle != ReplaySSMConvReplayLifecycle.STATE_READY
            try:
                payload = (
                    self.pool.gather(ref)
                    if hasattr(self.pool, "gather")
                    else None
                )
                state = restore_callback(ref, payload)
                materialized = self.pool.finish_materialization(
                    restoring,
                    state_binding=state_binding_factory(ref),
                    state_ref=state,
                )
            except Exception:
                self.pool.release_reader(restoring)
                self.pool.fail_restore(restoring, retain=False)
                raise
            self.pool.release_reader(materialized)
            result = ReplaySSMConvReplayRestoreResult(
                ref=materialized,
                state=state,
                consumer_ids=tuple(consumers),
                restored=restored,
            )
            self._materialized[key] = result
            if restored:
                self.restore_count += 1
            self.state_hit_count += len(consumers)
            output.append(result)
        return tuple(output)
