"""Cost-aware composition policy for heterogeneous prefill batches."""

from dataclasses import dataclass
import logging
from typing import Optional, Sequence


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PrefillCompositionSettings:
    mode: str = "baseline"
    tiny_extend_tokens: int = 256
    fixed_batch_ms: float = 19.34
    marginal_ms_per_token: float = 0.020292
    min_split_saving_ms: float = 10.0


@dataclass(frozen=True)
class PrefillCompositionDecision:
    selected_requests: tuple[object, ...]
    split: bool = False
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

    def decide(
        self,
        waiting_queue: Sequence[object],
        *,
        token_budget: int,
        max_requests: Optional[int],
    ) -> PrefillCompositionDecision:
        if self.settings.mode == "baseline":
            return PrefillCompositionDecision(tuple(waiting_queue))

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


def log_prefill_composition_decision(decision: PrefillCompositionDecision) -> None:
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
