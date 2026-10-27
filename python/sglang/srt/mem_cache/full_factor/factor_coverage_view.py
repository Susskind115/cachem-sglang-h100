"""Event-driven host coverage snapshots over the existing sorted record index.

Publication, invalidation, clear and build must run on the serving thread. The
store must send every validity/content change through these hooks; mutations of
record bindings or tokens without a hook are outside this cache's contract.
The returned depths and primitive witnesses are caller-owned snapshots.
"""

from collections import defaultdict
from dataclasses import dataclass

from sglang.srt.mem_cache.full_factor.factor_aware_coverage import CoverageIndex


@dataclass(frozen=True)
class _GroupCoverage:
    prefix: tuple
    limit: int
    depth: int
    record_group: str | None
    generation: int | None


class IncrementalCoverageIndex(CoverageIndex):
    """Cache coverage per query group; use CoverageIndex for exact recomputation.

    Equal-depth witnesses may differ from CoverageIndex after a publication:
    a still-valid cached winner is retained even if the sorted index would
    select a newer equal-depth record. Depths remain identical.
    """

    def __init__(self, store):
        super().__init__(store)
        self._cache = {}
        self._dependents = defaultdict(set)
        self._stats = dict(cache_hits=0, cache_misses=0, recomputes=0,
                           invalidations=0, publication_checks=0,
                           publication_improvements=0, stale_rejections=0)

    def _forget(self, group, invalidated=False):
        cached = self._cache.pop(group, None)
        if cached is None:
            return
        if cached.record_group is not None:
            users = self._dependents[cached.record_group]
            users.discard(group)
            if not users:
                del self._dependents[cached.record_group]
        if invalidated:
            self._stats["invalidations"] += 1

    def invalidate(self, record_group):
        for group in tuple(self._dependents.get(record_group, ())):
            self._forget(group, invalidated=True)
        super().invalidate(record_group)

    def published(self, record):
        # CoverageIndex.published invokes our invalidate() for the old version.
        super().published(record)
        entry = self._by_group.get(record.group)
        if entry is None:
            return
        tokens = entry[0]
        for group, cached in tuple(self._cache.items()):
            if cached.depth == cached.limit:
                continue
            self._stats["publication_checks"] += 1
            end = cached.depth + 1
            if (len(tokens) >= end
                    and cached.prefix[cached.depth] == tokens[cached.depth]
                    and cached.prefix[:end] == tokens[:end]):
                self._forget(group, invalidated=True)
                self._stats["publication_improvements"] += 1

    def clear(self):
        super().clear()
        self._stats["invalidations"] += len(self._cache)
        self._cache.clear()
        self._dependents.clear()

    def report(self):
        return dict(self._stats, cached_groups=len(self._cache))

    def build(self, prefixes, limits):
        depths, witnesses = {}, {}
        missing_prefixes, missing_limits = {}, {}
        for group in tuple(self._cache):
            if group not in prefixes:
                self._forget(group)
        for group, raw_prefix in prefixes.items():
            prefix = tuple(raw_prefix)
            limit = max(0, min(int(limits[group]), len(prefix)))
            cached = self._cache.get(group)
            if cached is not None and (cached.prefix != prefix or cached.limit != limit):
                self._forget(group)
                cached = None
            if cached is not None and cached.record_group is not None:
                record = self.store.records.get(cached.record_group)
                if (record is None or not record.valid
                        or record.generation != cached.generation):
                    self._forget(group, invalidated=True)
                    self._stats["stale_rejections"] += 1
                    cached = None
            if cached is None:
                self._stats["cache_misses"] += 1
                missing_prefixes[group] = prefix
                missing_limits[group] = limit
                depths[group] = 0
                continue
            self._stats["cache_hits"] += 1
            depths[group] = cached.depth
            if cached.record_group is not None:
                witnesses[group] = dict(record_group=cached.record_group,
                                        generation=cached.generation, depth=cached.depth)

        if missing_prefixes:
            fresh_depths, fresh_witnesses = super().build(missing_prefixes, missing_limits)
            self._stats["recomputes"] += len(missing_prefixes)
            for group, prefix in missing_prefixes.items():
                witness = fresh_witnesses.get(group)
                cached = _GroupCoverage(prefix, missing_limits[group], fresh_depths[group],
                                        witness["record_group"] if witness else None,
                                        witness["generation"] if witness else None)
                self._cache[group] = cached
                if cached.record_group is not None:
                    self._dependents[cached.record_group].add(group)
                depths[group] = cached.depth
                if witness is not None:
                    witnesses[group] = dict(witness)
        return depths, {group: witnesses[group] for group in prefixes if group in witnesses}
