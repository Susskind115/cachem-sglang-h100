"""Cost-aware composition policy for heterogeneous prefill batches."""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Optional, Sequence


logger = logging.getLogger(__name__)

LIFE_STATE_RID = re.compile(r"life_state_\d+")


@dataclass(frozen=True)
class PrefillCompositionSettings:
    mode: str = "baseline"
    replay_path: str | None = None
    hold_continuations: bool = False
    tiny_extend_tokens: int = 256
    fixed_batch_ms: float = 19.34
    marginal_ms_per_token: float = 0.020292
    min_split_saving_ms: float = 10.0


@dataclass(frozen=True)
class PrefillCompositionDecision:
    selected_requests: tuple[object, ...]
    split: bool = False
    replay: bool = False
    replay_ready: bool = False
    replay_sequence: int | None = None
    replay_rids: tuple[str, ...] = ()
    replay_missing_rids: tuple[str, ...] = ()
    would_split: bool = False
    tiny_count: int = 0
    other_count: int = 0
    other_extend_tokens: int = 0
    estimated_saving_ms: float = 0.0
    cost_eligible: bool = False
    inexact_count: int = 0


class PrefillCompositionPolicy:
    """Split tiny requests ahead of long work only when TTFT-sum benefits."""

    def __init__(self, settings: PrefillCompositionSettings):
        self.settings = settings
        self._replay_batches: tuple[tuple[str, ...], ...] = ()
        self._replay_cursor = 0
        self._replay_seen: set[str] = set()
        if settings.mode == "replay":
            self._load_replay(settings.replay_path)

    @staticmethod
    def _predicted_extend_tokens(request) -> int:
        probe = getattr(request, "deferix_prefill_probe", None)
        if probe is not None:
            return max(0, probe.estimated_extend)
        extend_range = getattr(request, "extend_range", None)
        if extend_range is not None:
            return max(0, extend_range.length)
        full_tokens = getattr(request, "full_untruncated_fill_ids", None)
        if full_tokens is None:
            origin_tokens = getattr(request, "origin_input_ids", None)
            output_tokens = getattr(request, "output_ids", None)
            if origin_tokens is None:
                return 0
            full_length = len(origin_tokens) + (
                len(output_tokens) if output_tokens is not None else 0)
        else:
            full_length = len(full_tokens)
        prefix = getattr(request, "prefix_indices", None)
        prefix_length = len(prefix) if prefix is not None else 0
        return max(0, full_length - prefix_length)

    def _load_replay(self, path):
        document = json.loads(Path(path).read_text())
        if document.get("schema") != 1:
            raise ValueError("Unsupported prefill batch replay schema")
        batches = document.get("batches")
        if not isinstance(batches, list) or not batches:
            raise ValueError("Prefill batch replay is empty")
        normalized = []
        for batch in batches:
            rids = batch.get("rids") if isinstance(batch, dict) else None
            if (
                not isinstance(rids, list)
                or not rids
                or any(type(rid) is not str for rid in rids)
                or len(set(rids)) != len(rids)
            ):
                raise ValueError("Prefill batch replay contains an invalid batch")
            normalized.append(tuple(rids))
        self._replay_batches = tuple(normalized)

    def decide(
        self,
        waiting_queue: Sequence[object],
        *,
        token_budget: int,
        max_requests: Optional[int],
        satisfied_rids: Sequence[str] = (),
    ) -> PrefillCompositionDecision:
        if self.settings.mode == "baseline":
            return PrefillCompositionDecision(tuple(waiting_queue))
        if self.settings.mode == "replay":
            return self._decide_replay(
                waiting_queue, satisfied_rids=satisfied_rids)

        window: list[object] = []
        extends: list[int] = []
        total_extend = 0
        request_limit = len(waiting_queue) if max_requests is None else min(
            int(max_requests), len(waiting_queue))
        for request in waiting_queue:
            if len(window) >= request_limit:
                break
            predicted = self._predicted_extend_tokens(request)
            if not window:
                window.append(request)
                extends.append(predicted)
                total_extend += predicted
                continue
            if total_extend + predicted > token_budget:
                break
            window.append(request)
            extends.append(predicted)
            total_extend += predicted

        tiny = [request for request, extend in zip(window, extends)
                if extend <= self.settings.tiny_extend_tokens]
        other = [request for request, extend in zip(window, extends)
                 if extend > self.settings.tiny_extend_tokens]
        other_tokens = sum(
            extend for extend in extends
            if extend > self.settings.tiny_extend_tokens)
        saving = (
            len(tiny) * self.settings.marginal_ms_per_token * other_tokens
            - len(other) * self.settings.fixed_batch_ms
        )
        cost_eligible = (
            bool(tiny)
            and bool(other)
            and total_extend <= token_budget
            and saving >= self.settings.min_split_saving_ms
        )
        inexact_count = 0
        for request in window:
            probe = getattr(request, "deferix_prefill_probe", None)
            if probe is not None and not probe.exact:
                inexact_count += 1
        would_split = cost_eligible and inexact_count == 0
        split = self.settings.mode == "split" and would_split
        selected = tiny if split else tuple(waiting_queue)
        return PrefillCompositionDecision(
            selected_requests=selected,
            split=split,
            would_split=would_split,
            tiny_count=len(tiny),
            other_count=len(other),
            other_extend_tokens=other_tokens,
            estimated_saving_ms=saving,
            cost_eligible=cost_eligible,
            inexact_count=inexact_count,
        )

    def _decide_replay(self, waiting_queue, *, satisfied_rids):
        waiting_by_rid = {str(request.rid): request for request in waiting_queue}
        satisfied = {str(rid) for rid in satisfied_rids}
        has_life_work = any(
            LIFE_STATE_RID.fullmatch(rid)
            for rid in (*waiting_by_rid, *satisfied)
        )
        if not has_life_work:
            return PrefillCompositionDecision(tuple(waiting_queue))
        if self._replay_cursor >= len(self._replay_batches):
            raise RuntimeError("Prefill batch replay exhausted before workload completion")
        sequence = self._replay_cursor
        target = self._replay_batches[sequence]
        missing = tuple(
            rid for rid in target
            if rid not in self._replay_seen
            and rid not in waiting_by_rid and rid not in satisfied
        )
        if missing:
            return PrefillCompositionDecision(
                selected_requests=(),
                replay=True,
                replay_ready=False,
                replay_sequence=sequence,
                replay_rids=target,
                replay_missing_rids=missing,
            )
        selected = tuple(
            waiting_by_rid[rid] for rid in target if rid in waiting_by_rid
        )
        self._replay_cursor += 1
        self._replay_seen.update(target)
        return PrefillCompositionDecision(
            selected_requests=selected,
            replay=True,
            replay_ready=True,
            replay_sequence=sequence,
            replay_rids=target,
        )


def log_prefill_composition_decision(decision: PrefillCompositionDecision) -> None:
    if decision.replay:
        logger.info(
            "Deferix prefill replay decision ready=%s sequence=%s rids=%s "
            "missing=%s selected=%s",
            decision.replay_ready,
            decision.replay_sequence,
            list(decision.replay_rids),
            list(decision.replay_missing_rids),
            [getattr(request, "rid", None) for request in decision.selected_requests],
        )
        return
    if decision.split or decision.would_split or (
        decision.cost_eligible and decision.inexact_count
    ):
        logger.info(
            "Deferix heterogeneous prefill decision executed=%s tiny=%d other=%d "
            "other_tokens=%d estimated_saving_ms=%.3f inexact=%d",
            decision.split,
            decision.tiny_count,
            decision.other_count,
            decision.other_extend_tokens,
            decision.estimated_saving_ms,
            decision.inexact_count,
        )
