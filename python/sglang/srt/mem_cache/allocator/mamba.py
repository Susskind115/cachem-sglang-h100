"""
Copyright 2026 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Slot allocator for the Mamba state pool.

Mamba caches one whole state tensor per request, so the allocator hands out
fixed-size slots (1 per request) rather than paged token KV indices.  The
underlying tensor storage lives in ``MambaPool``; this class owns only the
free-slot bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Iterator, Optional

import torch


class MambaSlotAllocator:
    """Manages the free-list of Mamba pool slot indices.

    Unlike ``BaseTokenToKVPoolAllocator`` which is designed for per-token KV
    pages, Mamba slots are request-level (typically 1 slot per request).
    We keep the interface minimal and do NOT inherit the KV base class.
    """

    def __init__(self, size: int, device: str):
        self.size = size
        self.device = device
        # Active preallocated batch for `alloc_group_begin` / `alloc_group_end`.
        # When non-None, `alloc(1)` consumes the next slot from this iterator
        # instead of calling `_do_alloc(1)` per request. Reset to None outside
        # a group window so `alloc` falls through to the per-call path.
        self._alloc_iter: Optional[Iterator] = None
        self.clear()

    def available_size(self) -> int:
        return len(self.free_slots)

    def schedulable_available_size(self) -> int:
        """Planner-facing free count. Identity to ``available_size`` for the
        static pool (slot-count and byte-coordinated views coincide); the shared
        ``UnifiedMambaSlotAllocator`` overrides it with the byte-coordinated view.
        Lets ``alloc_req_slots`` call it uniformly without a getattr fallback."""
        return self.available_size()

    def alloc_group_begin(self, num_reqs: int):
        """Pre-allocate a batch of slots for match_prefix to amortize overhead."""
        self._alloc_iter = None
        if num_reqs > 0:
            result = self._do_alloc(num_reqs)
            if result is not None:
                self._alloc_iter = iter(result.split(1))

    def alloc_group_end(self):
        """Return any unused pre-allocated slots from the current group."""
        if self._alloc_iter is not None:
            remaining = list(self._alloc_iter)
            if remaining:
                self.free(torch.cat(remaining))
        self._alloc_iter = None

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if self._alloc_iter is not None and need_size == 1:
            slot = next(self._alloc_iter, None)
            if slot is not None:
                return slot
        return self._do_alloc(need_size)

    def _do_alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if need_size > len(self.free_slots):
            return None
        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return select_index

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        self.free_slots = torch.cat((self.free_slots, free_index))

    def clear(self):
        # Slot 0 is reserved as a dummy write target for padded tokens.
        self.free_slots = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )


@dataclass(frozen=True)
class ReplaySSMFactorSpan:
    """Immutable reference to a frozen suffix in one ReplaySSM factor page."""

    page_id: int
    generation: int
    offset: int
    length: int


class ReplaySSMFactorPageAllocator:
    """Host-side allocator for fixed-size ReplaySSM factor pages.

    Page 0 is reserved for padded CUDA Graph rows. Real pages use a LIFO free
    list so their allocation order is independent from the state-slot allocator.
    """

    def __init__(self, size: int, *, shared_store=None):
        if size < 1:
            raise ValueError(f"factor page pool size must be >= 1, got {size}")
        self.size = size
        self.shared_store = shared_store
        self._generation = [0] * (size + 1)
        self.clear()

    def available_size(self) -> int:
        return len(self._free_pages)

    def alloc(
        self, need_size: int, owner: Optional[Hashable] = None
    ) -> Optional[list[int]]:
        if need_size < 0:
            raise ValueError(f"need_size must be >= 0, got {need_size}")
        if need_size == 0:
            return []
        if need_size > len(self._free_pages):
            return None
        if self.shared_store is None:
            pages = [self._free_pages.pop() for _ in range(need_size)]
        else:
            pages = []
            reserved_shared_pages = []
            first_persistent = self.shared_store.first_persistent_factor_page
            is_active_owner = (
                isinstance(owner, tuple)
                and len(owner) == 2
                and owner[0] == "request"
            )
            if is_active_owner:
                candidates = [
                    page
                    for page in self._free_pages
                    if page < first_persistent
                ]
            else:
                candidates = [
                    page
                    for page in self._free_pages
                    if page >= first_persistent
                ]
            for candidate in sorted(candidates):
                if not self.shared_store.reserve_factor(candidate):
                    continue
                if self.shared_store.is_persistent_factor_page(candidate):
                    reserved_shared_pages.append(candidate)
                pages.append(candidate)
                if len(pages) == need_size:
                    break
            if len(pages) != need_size:
                for page in reserved_shared_pages:
                    self.shared_store.release_factor(page)
                return None
            selected = set(pages)
            self._free_pages = [
                page for page in self._free_pages if page not in selected
            ]
        self._free_set.difference_update(pages)
        for page in pages:
            self._generation[page] += 1
            self._state[page] = "mutable"
            self._owner[page] = owner
        return pages

    def alloc_for_owners(self, owners: Iterable[Hashable]) -> Optional[list[int]]:
        owners = list(owners)
        # The first owner determines the allocation class. Current callers pass
        # homogeneous request-ring owners or persistent capture owners.
        pages = self.alloc(len(owners), owner=owners[0] if owners else None)
        if pages is not None:
            for page, owner in zip(pages, owners):
                self._owner[page] = owner
        return pages

    def bind_owner(self, page: int, owner: Hashable) -> None:
        self._validate_page(page)
        if self._state[page] != "mutable":
            raise ValueError(f"factor page {page} is not mutable")
        current = self._owner[page]
        if current is not None and current != owner:
            raise ValueError(
                f"factor page {page} is already owned by {current!r}, got {owner!r}"
            )
        self._owner[page] = owner

    def freeze(
        self,
        page: int,
        *,
        owner: Hashable,
        length: int,
        offset: int = 0,
    ) -> ReplaySSMFactorSpan:
        """Transfer a request-owned mutable page to one immutable cache ref."""
        self._validate_page(page)
        if self._state[page] != "mutable":
            raise ValueError(f"factor page {page} is not mutable")
        if self._owner[page] != owner:
            raise ValueError(
                f"factor page {page} owner mismatch: expected {self._owner[page]!r}, "
                f"got {owner!r}"
            )
        if offset < 0 or length <= 0:
            raise ValueError(
                f"factor span requires offset >= 0 and length > 0, got {offset=}, {length=}"
            )
        self._state[page] = "frozen"
        self._owner[page] = None
        self._cache_refs[page] = 1
        return ReplaySSMFactorSpan(
            page_id=page,
            generation=self._generation[page],
            offset=offset,
            length=length,
        )

    def acquire(self, span: ReplaySSMFactorSpan) -> None:
        self._validate_span(span)
        self._reader_refs[span.page_id] += 1

    def release_reader(self, span: ReplaySSMFactorSpan) -> None:
        self._validate_span(span, allow_orphan=True)
        page = span.page_id
        if self._reader_refs[page] == 0:
            raise ValueError(f"factor page {page} reader ref released twice")
        self._reader_refs[page] -= 1
        self._maybe_reclaim(page)

    def add_cache_ref(self, span: ReplaySSMFactorSpan) -> None:
        self._validate_span(span)
        self._cache_refs[span.page_id] += 1

    def release_cache(self, span: ReplaySSMFactorSpan) -> None:
        self._validate_span(span, allow_orphan=True)
        page = span.page_id
        if self._cache_refs[page] == 0:
            raise ValueError(f"factor page {page} cache ref released twice")
        self._cache_refs[page] -= 1
        self._maybe_reclaim(page)

    def is_live(self, span: ReplaySSMFactorSpan) -> bool:
        try:
            self._validate_span(span, allow_orphan=True)
        except ValueError:
            return False
        return True

    def ref_counts(self, span: ReplaySSMFactorSpan) -> tuple[int, int]:
        self._validate_span(span, allow_orphan=True)
        return self._cache_refs[span.page_id], self._reader_refs[span.page_id]

    def usage_counts(self) -> dict[str, int]:
        """Return mutually exclusive physical-page counts for memory policy."""
        return {
            state: sum(page_state == state for page_state in self._state[1:])
            for state in ("free", "mutable", "frozen")
        }

    def free(self, pages: Iterable[int]):
        for page in pages:
            page = int(page)
            self._validate_page(page)
            if self._state[page] == "free":
                raise ValueError(f"factor page {page} was freed twice")
            if self._state[page] != "mutable":
                raise ValueError(
                    f"factor page {page} is frozen; release its cache ref instead"
                )
            self._reclaim(page)

    def _validate_page(self, page: int) -> None:
        if not 1 <= page <= self.size:
            raise ValueError(f"factor page must be in [1, {self.size}], got {page}")

    def _validate_span(
        self, span: ReplaySSMFactorSpan, *, allow_orphan: bool = False
    ) -> None:
        self._validate_page(span.page_id)
        page = span.page_id
        if self._state[page] != "frozen":
            raise ValueError(f"factor span references non-frozen page {page}")
        if self._generation[page] != span.generation:
            raise ValueError(
                f"stale factor span for page {page}: generation {span.generation}, "
                f"current {self._generation[page]}"
            )
        if not allow_orphan and self._cache_refs[page] == 0:
            raise ValueError(f"factor page {page} has no cache owner")

    def _maybe_reclaim(self, page: int) -> None:
        if self._cache_refs[page] == 0 and self._reader_refs[page] == 0:
            self._reclaim(page)

    def _reclaim(self, page: int) -> None:
        if self.shared_store is not None:
            self.shared_store.release_factor(page)
        self._state[page] = "free"
        self._owner[page] = None
        self._cache_refs[page] = 0
        self._reader_refs[page] = 0
        self._free_pages.append(page)
        self._free_set.add(page)

    def clear(self):
        if self.shared_store is not None:
            self.shared_store.clear_factor()
        for page in range(1, self.size + 1):
            self._generation[page] += 1
        if self.shared_store is None:
            self._free_pages = list(range(1, self.size + 1))
        else:
            first_persistent = self.shared_store.first_persistent_factor_page
            self._free_pages = (
                list(range(first_persistent, self.size + 1))
                + list(range(1, first_persistent))
            )
        self._free_set = set(self._free_pages)
        self._state = ["reserved"] + ["free"] * self.size
        self._owner: list[Optional[Hashable]] = [None] * (self.size + 1)
        self._cache_refs = [0] * (self.size + 1)
        self._reader_refs = [0] * (self.size + 1)
