"""Host-only, by-value coverage evidence for independently stored Full Factors.

Witnesses contain no record, tree, slot, tensor, or GPU references. The caller
must revalidate them on the serving thread before using an async solver result;
even a valid witness does not replace the request-time tree match and route lease.
"""

from bisect import bisect_left, insort
from collections import defaultdict

from sglang.srt.mem_cache.token_prefix_match import match_token_prefix


def _eligible(store, record, depth):
    binding = getattr(record, "binding", None)
    return bool(
        depth > 0
        and getattr(record, "valid", False)
        and getattr(record, "tree", None) is not None
        and binding is not None
        and binding.group == record.group
        and binding.generation == record.generation
        and binding.source == 0
        and binding.stop == len(record.tokens)
        and depth <= len(record.slots)
        and store.valid(binding, depth)
    )


def _matching_depth(left, right, limit, known=0):
    """Use radix matching for bounded tuples; preserve other input contracts."""
    if (type(left) is tuple and type(right) is tuple
            and type(known) is int and known == 0 and type(limit) is int
            and 0 <= limit <= min(len(left), len(right))):
        return match_token_prefix(left, right, limit)
    low, high = known, limit
    while low < high:
        mid = (low + high + 1) // 2
        if left[:mid] == right[:mid]:
            low = mid
        else:
            high = mid - 1
    return low


class CoverageIndex:
    """Published, live record prefixes for host-only nearest-neighbor coverage.

    Mutations and queries must run on the same serving thread. A record with a
    shorter slot span is indexed by that span, not by its full token sequence.
    """

    def __init__(self, store):
        self.store = store
        self._entries = []
        self._by_group = {}

    def _remove(self, entry):
        position = bisect_left(self._entries, entry)
        if position < len(self._entries) and self._entries[position] == entry:
            self._entries.pop(position)
        if self._by_group.get(entry[1]) == entry:
            del self._by_group[entry[1]]

    def published(self, record):
        self.invalidate(record.group)
        if not record.tokens or not _eligible(self.store, record, 1):
            return
        entry = (tuple(record.tokens[:len(record.slots)]), record.group,
                 record.generation)
        insort(self._entries, entry)
        self._by_group[record.group] = entry

    def invalidate(self, record_group):
        entry = self._by_group.get(record_group)
        if entry is not None:
            self._remove(entry)

    def clear(self):
        self._entries.clear()
        self._by_group.clear()

    def _record(self, entry):
        record = self.store.records.get(entry[1])
        if (record is None or record.generation != entry[2]
                or tuple(record.tokens[:len(record.slots)]) != entry[0]
                or not _eligible(self.store, record, 1)):
            self._remove(entry)
            return None
        return record

    def build(self, prefixes, limits):
        depths, witnesses = {}, {}
        for group, raw_prefix in prefixes.items():
            prefix = tuple(raw_prefix)
            limit = max(0, min(int(limits[group]), len(prefix)))
            depth, winner = 0, None
            if limit:
                query = prefix[:limit]
                # In lexicographic order, the maximum LCP is attained by one
                # of the two adjacent valid keys. Stale entries are pruned and
                # the search is repeated around the same insertion point.
                for direction in (-1, 1):
                    while True:
                        position = bisect_left(self._entries, (query, "", -1))
                        offset = position - 1 if direction == -1 else position
                        if not 0 <= offset < len(self._entries):
                            break
                        entry = self._entries[offset]
                        record = self._record(entry)
                        if record is None:
                            continue
                        cap = min(limit, len(entry[0]))
                        matched = _matching_depth(prefix, entry[0], cap)
                        if matched > depth:
                            depth, winner = matched, record
                        break
            depths[group] = depth
            if winner is not None:
                witnesses[group] = dict(record_group=winner.group,
                                        generation=winner.generation, depth=depth)
        return depths, witnesses


def build_coverage(store, prefixes, limits):
    """Return per-group covered depths and primitive, picklable witnesses.

    Coverage is one continuous prefix [0, depth) from a single published record,
    never the union of records from different branches. A zero depth has no
    witness. The caller owns the returned dicts and must treat them as snapshots.
    """
    index = getattr(store, "coverage_index", None)
    if index is not None:
        return index.build(prefixes, limits)
    by_first = defaultdict(list)
    for record in store.records.values():
        if record.tokens and _eligible(store, record, 1):
            by_first[record.tokens[0]].append(record)

    depths, witnesses = {}, {}
    for group, raw_prefix in prefixes.items():
        prefix = tuple(raw_prefix)
        limit = max(0, min(int(limits[group]), len(prefix)))
        depth = 0
        winner = None
        if limit:
            join = prefix[:min(256, limit)]
            for record in by_first.get(prefix[0], ()):
                cap = min(limit, len(record.tokens), len(record.slots))
                if cap <= depth:
                    continue
                known = 0
                if cap >= len(join):
                    if record.tokens[:len(join)] != join:
                        matched = _matching_depth(prefix, record.tokens, len(join))
                        if matched > depth:
                            depth, winner = matched, record
                        continue
                    known = len(join)
                matched = _matching_depth(prefix, record.tokens, cap, known)
                if matched > depth:
                    depth, winner = matched, record
                if depth == limit:
                    break
        depths[group] = depth
        if winner is not None:
            witnesses[group] = dict(
                record_group=winner.group,
                generation=winner.generation,
                depth=depth,
            )
    return depths, witnesses


def coverage_still_valid(store, witnesses, prefixes):
    """Reject any stale credited witness, even if another record now covers it."""
    index = getattr(store, "coverage_index", None)
    if getattr(index, "native_coverage", False):
        return index.still_valid(witnesses, prefixes)
    for group, witness in witnesses.items():
        if group not in prefixes:
            return False
        try:
            record_group = witness["record_group"]
            generation = witness["generation"]
            depth = witness["depth"]
            record = store.records.get(record_group)
            if (
                record is None
                or record.generation != generation
                or not isinstance(depth, int)
                or depth > len(prefixes[group])
                or not _eligible(store, record, depth)
                or tuple(prefixes[group][:depth]) != record.tokens[:depth]
            ):
                return False
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
    return True
