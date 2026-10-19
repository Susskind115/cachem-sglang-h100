"""Small host-only comparison of published coverage indexing and brute scanning."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import json
import statistics
import time

from factor_aware_coverage import CoverageIndex, build_coverage, coverage_still_valid


@dataclass(frozen=True)
class Binding:
    group: str
    source: int
    stop: int
    generation: int


@dataclass
class Record:
    group: str
    tokens: tuple
    slots: tuple
    generation: int
    binding: Binding
    valid: bool = True
    tree: bool = True


class Store:
    def __init__(self):
        self.records = OrderedDict()
        self.coverage_index = CoverageIndex(self)

    def valid(self, binding, depth):
        record = self.records.get(binding.group)
        return bool(record and record.valid
                    and record.generation == binding.generation
                    and 0 < depth <= len(record.slots))


def measure(fn, repeats):
    durations = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        durations.append((time.perf_counter() - started) * 1000)
    return statistics.median(durations), result


def main(records, groups, repeats):
    store = Store()
    shared = tuple(range(256))
    prefixes = {f"family-{g}": shared + (g,) + tuple(range(257, 1024))
                for g in range(groups)}
    limits = {group: len(prefix) for group, prefix in prefixes.items()}
    started = time.perf_counter()
    for i in range(records):
        group = f"family-{i % groups}"
        prefix = prefixes[group]
        tokens = prefix[:768] + (i,) + prefix[769:]
        rid = f"record-{i}"
        record = Record(rid, tokens, tuple(range(len(tokens))), i + 1,
                        Binding(rid, 0, len(tokens), i + 1))
        store.records[rid] = record
        store.coverage_index.published(record)
    update_ms = (time.perf_counter() - started) * 1000

    def indexed():
        return build_coverage(store, prefixes, limits)

    def brute():
        store.coverage_index = None
        try:
            return build_coverage(store, prefixes, limits)
        finally:
            store.coverage_index = index

    index = store.coverage_index
    indexed_ms, indexed_result = measure(indexed, repeats)
    brute_ms, brute_result = measure(brute, repeats)
    assert indexed_result[0] == brute_result[0]
    assert coverage_still_valid(store, indexed_result[1], prefixes)
    print(json.dumps({
        "records": records, "groups": groups, "repeats": repeats,
        "index_population_ms": update_ms,
        "snapshot_median_ms": {"indexed": indexed_ms, "brute": brute_ms},
        "speedup": brute_ms / indexed_ms,
        "depths_equal": True,
        "note": "Synthetic host workload; not an online TTFT measurement.",
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1024)
    parser.add_argument("--groups", type=int, default=29)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    main(args.records, args.groups, args.repeats)
