"""Bounded, pressure-only selection of whole Factor records for retirement."""

from itertools import islice


def select_cold_record(records, refs, serial, window=32, grace=8):
    # Ordered records already track reuse recency; do not walk the prefix tree.
    candidates = []
    inspected = 0
    fallback = None
    for record in islice(records.values(), window):
        inspected += 1
        if not record.valid or record.readers or record.binding is None:
            continue
        if fallback is None:
            fallback = record
        released = sum(refs[slot] == 1 for slot in record.slots)
        if released == 0:
            continue
        age = max(0, serial - record.last_used)
        decayed_uses = record.use_count / (1 + age / 32)
        # Grace is soft: protected readers are never victims, recent records
        # are considered only when no older reclaimable candidate exists.
        score = (age < grace, (1 + decayed_uses) / released, -age, record.generation)
        candidates.append((score, record, released))
    if candidates:
        _, record, released = min(candidates, key=lambda row: row[0])
        return record, dict(inspected=inspected, releasable=released, fallback=False)
    # Zero-yield removals can expose shared slots on the next decision. If
    # this bounded window is pinned, retain the original oldest-eligible walk.
    if fallback is None:
        for record in islice(records.values(), window, None):
            inspected += 1
            if record.valid and not record.readers and record.binding is not None:
                fallback = record
                break
    return fallback, dict(inspected=inspected, releasable=0, fallback=True)
