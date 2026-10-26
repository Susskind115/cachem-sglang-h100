"""Repeatable CPU-only comparison of sorted and incremental coverage indexes."""

import argparse
import json
import random
import statistics
import time

from benchmark_factor_aware_coverage import Binding, Record, Store
from factor_aware_coverage import CoverageIndex, coverage_still_valid
from factor_coverage_view import IncrementalCoverageIndex


SEED = 62062


def timed(fn, repeats):
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples), result


def make_record(name, tokens, generation):
    return Record(name, tokens, tuple(range(len(tokens))), generation,
                  Binding(name, 0, len(tokens), generation))


def populate(index_type, tokens_by_record):
    store = Store()
    store.coverage_index = index_type(store)
    started = time.perf_counter()
    for i, tokens in tokens_by_record:
        record = make_record(f"record-{i}", tokens, i + 1)
        store.records[record.group] = record
        store.coverage_index.published(record)
    return store, (time.perf_counter() - started) * 1000


def main(records, groups, repeats):
    if records < 1 or groups < 1 or repeats < 1:
        raise ValueError("records, groups and repeats must all be positive")
    shared = tuple(range(256))
    prefixes = {f"family-{g}": shared + (g,) + tuple(range(257, 1024))
                for g in range(groups)}
    limits = {group: len(prefix) for group, prefix in prefixes.items()}
    order = list(range(records))
    random.Random(SEED).shuffle(order)
    tokens_by_record = [(i, prefixes[f"family-{i % groups}"][:768] + (i,)
                         + prefixes[f"family-{i % groups}"][769:]) for i in order]
    baseline, base_population = populate(CoverageIndex, tokens_by_record)
    cached, cached_population = populate(IncrementalCoverageIndex, tokens_by_record)

    def baseline_build():
        return baseline.coverage_index.build(prefixes, limits)

    def cached_build():
        return cached.coverage_index.build(prefixes, limits)

    base_cold, initial = timed(baseline_build, 1)
    cached_cold, first_cached = timed(cached_build, 1)
    assert initial[0] == first_cached[0]
    base_warm, initial = timed(baseline_build, repeats)
    cached_warm, first_cached = timed(cached_build, repeats)
    assert initial[0] == first_cached[0]
    assert coverage_still_valid(cached, first_cached[1], prefixes)

    # Identical single-record improvement; publication work stays on the update path.
    update_times = {}
    for name, store in (("sorted", baseline), ("incremental", cached)):
        target = prefixes["family-0"]
        record = make_record("improvement", target, records + 1)
        store.records[record.group] = record
        started = time.perf_counter()
        store.coverage_index.published(record)
        update_times[name] = (time.perf_counter() - started) * 1000

    base_after, final_base = timed(baseline_build, repeats)
    cached_after, final_cached = timed(cached_build, repeats)
    assert final_base[0] == final_cached[0]
    assert final_cached[0]["family-0"] == 1024
    assert coverage_still_valid(cached, final_cached[1], prefixes)

    events = []
    for j in range(repeats):
        target = prefixes[f"family-{j % groups}"]
        tokens = (target if j % 11 == 0 else target[:768] + (records + j,) + target[769:])
        events.append((f"update-{j}", tokens, records + j + 2))
    stream = {}
    for name, store in (("sorted", baseline), ("incremental", cached)):
        publish_samples, build_samples, combined_samples = [], [], []
        for group, tokens, generation in events:
            record = make_record(group, tokens, generation)
            store.records[group] = record
            start = time.perf_counter()
            store.coverage_index.published(record)
            after_publish = time.perf_counter()
            depths, witnesses = store.coverage_index.build(prefixes, limits)
            after_build = time.perf_counter()
            assert coverage_still_valid(store, witnesses, prefixes)
            publish_samples.append((after_publish - start) * 1000)
            build_samples.append((after_build - after_publish) * 1000)
            combined_samples.append((after_build - start) * 1000)
        stream[name] = dict(publish_median_ms=statistics.median(publish_samples),
                            build_median_ms=statistics.median(build_samples),
                            combined_median_ms=statistics.median(combined_samples),
                            combined_total_ms=sum(combined_samples), depths=depths)
    assert stream["sorted"].pop("depths") == stream["incremental"].pop("depths")
    print(json.dumps({
        "seed": SEED, "records": records, "groups": groups, "repeats": repeats,
        "population_ms": {"sorted": base_population, "incremental": cached_population},
        "first_build_ms": {"sorted": base_cold, "incremental": cached_cold},
        "warm_build_median_ms": {"sorted": base_warm, "incremental": cached_warm},
        "improvement_publication_ms": update_times,
        "after_publication_build_median_ms": {
            "sorted": base_after, "incremental": cached_after},
        "interleaved_publication_and_build": stream,
        "incremental_report": cached.coverage_index.report(),
        "note": "Synthetic CPU-only snapshots; no GPU or online TTFT measurement.",
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1024)
    parser.add_argument("--groups", type=int, default=29)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    main(args.records, args.groups, args.repeats)
