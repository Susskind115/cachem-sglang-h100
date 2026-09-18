"""Build multi-consumer suffix EXTEND batches from materialized Arm C States."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Sequence

from sglang.srt.mem_cache.replayssm_convreplay_catalog import (
    ReplaySSMConvReplayCatalogEntry,
    ReplaySSMConvReplayEndpointCatalog,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMPrefixStateBinding,
)


@dataclass(frozen=True)
class ReplaySSMConvReplaySuffixDemand:
    binding: ReplaySSMPrefixStateBinding
    consumer_id: str
    suffix_tokens: tuple[int, ...]


@dataclass(frozen=True)
class ReplaySSMConvReplaySuffixBatchRequest:
    consumer_id: str
    endpoint_token_length: int
    prefix_len: int
    suffix_tokens: tuple[int, ...]
    state_ref: object


@dataclass
class ReplaySSMConvReplaySuffixBatch:
    requests: tuple[ReplaySSMConvReplaySuffixBatchRequest, ...]
    entries: tuple[ReplaySSMConvReplayCatalogEntry, ...]

    @property
    def request_count(self) -> int:
        return len(self.requests)

    @property
    def active_tokens(self) -> int:
        return sum(len(request.suffix_tokens) for request in self.requests)

    @property
    def state_hit_count(self) -> int:
        return len(self.requests)

    @property
    def restore_count(self) -> int:
        return 0

    def endpoint_histogram(self) -> dict[int, int]:
        output: dict[int, int] = {}
        for request in self.requests:
            output[request.endpoint_token_length] = (
                output.get(request.endpoint_token_length, 0) + 1
            )
        return output


class ReplaySSMConvReplaySuffixBatchBuilder:
    """Group waiting consumers by materialized endpoint State."""

    def __init__(
        self,
        *,
        catalog: ReplaySSMConvReplayEndpointCatalog,
    ) -> None:
        self.catalog = catalog

    def build(
        self, demands: Sequence[ReplaySSMConvReplaySuffixDemand]
    ) -> ReplaySSMConvReplaySuffixBatch:
        grouped: OrderedDict[
            ReplaySSMPrefixStateBinding,
            tuple[ReplaySSMConvReplayCatalogEntry, list[ReplaySSMConvReplaySuffixDemand]],
        ] = OrderedDict()
        for demand in demands:
            if not demand.suffix_tokens:
                raise ValueError("ConvReplay suffix demand cannot be empty")
            existing = grouped.get(demand.binding)
            if existing is None:
                # acquire holds one Factor reader for every endpoint in this
                # EXTEND batch, independent of the number of consumers.
                entry = self.catalog.acquire(demand.binding)
                grouped[demand.binding] = (entry, [demand])
            else:
                existing[1].append(demand)

        requests = []
        entries = []
        for entry, endpoint_demands in grouped.values():
            entries.append(entry)
            endpoint = entry.binding.node.token_length
            for demand in endpoint_demands:
                requests.append(
                    ReplaySSMConvReplaySuffixBatchRequest(
                        consumer_id=demand.consumer_id,
                        endpoint_token_length=endpoint,
                        prefix_len=endpoint,
                        suffix_tokens=demand.suffix_tokens,
                        state_ref=entry.state_ref,
                    )
                )
        return ReplaySSMConvReplaySuffixBatch(
            requests=tuple(requests),
            entries=tuple(entries),
        )

    def release(self, batch: ReplaySSMConvReplaySuffixBatch) -> None:
        for entry in batch.entries:
            self.catalog.release(entry)
