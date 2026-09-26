"""Reader-only reconciliation must preserve full-scan retirement decisions."""

from unittest.mock import patch
import random
import copy
import pickle

import pytest

from sglang.srt.mem_cache.convreplay_factor_transition import (
    FactorEntryMap,
    FactorInstall,
    FactorPlanTransition,
)
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorPool,
    ReplaySSMConvReplayFactorDescriptor,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId


def fixture(groups=8, views=100):
    pool = ReplaySSMConvReplayFactorPool(page_capacity=128)
    entries = FactorEntryMap()
    desired = {}
    events = []
    waiting = set()
    parents = {}
    for g in range(groups):
        group = f"g{g}"
        source = ReplaySSMLogicalNodeId(group, "source", 896)
        parent = pool.publish(
            ReplaySSMConvReplayFactorDescriptor(
                source, ReplaySSMLogicalNodeId(group, "parent", 1008)
            )
        )
        entries[group, 1008] = FactorInstall(pool, parent, prefix_identity="parent")
        desired[group, 1008] = (896, "parent")
        parents[group] = parent
    for group, parent in parents.items():
        for offset in range(1, views + 1):
            ref = pool.publish_view(
                parent, ReplaySSMLogicalNodeId(group, f"view-{offset}", 896 + offset)
            )
            entries[group, 896 + offset] = FactorInstall(
                pool, ref, prefix_identity=f"view-{offset}"
            )
    transition = FactorPlanTransition(
        entries,
        detach=lambda route, record: events.append(("detach", route)),
        release=lambda route, record: events.append(("release", route)),
        state_waiting=lambda: waiting,
    )
    transition.update(desired)
    transition.settle()
    return transition, pool, events, waiting


def test_stable_release_does_not_revalidate_ready_views():
    transition, pool, events, _ = fixture()
    view = transition.entries["g0", 941].ref
    pool.acquire(view)
    pool.release_reader(view)
    with patch.object(
        transition, "reusable", side_effect=AssertionError("Scanned stable views")
    ):
        transition.settle_released()
    assert len(transition.entries) == 808 and not events


def test_retirement_waits_for_last_reader_and_releases_pages():
    transition, pool, events, _ = fixture(groups=1)
    view = transition.entries["g0", 941].ref
    pool.acquire(view)
    transition.update({})
    transition.settle()
    assert transition.entries and transition._retiring
    assert any(event[0] == "detach" for event in events)
    pool.release_reader(view)
    transition.settle_released()
    assert not transition.entries and not transition._retiring
    assert pool.available_pages == 128


def test_state_dependency_change_revisits_obsolete_layout():
    transition, pool, _, waiting = fixture(groups=1)
    waiting.add("g0")
    transition.update({})
    transition.settle()
    assert len(transition.entries) == 101
    waiting.clear()
    transition.settle_released()
    assert not transition.entries and pool.available_pages == 128


def test_parent_readiness_and_same_size_replacement_are_observed():
    transition, pool, _, _ = fixture(groups=1)
    parent = transition.entries["g0", 1008]
    parent.phase = "binding"
    with patch.object(transition, "settle", wraps=transition.settle) as full:
        transition.settle_released()
        assert full.call_count == 1
    parent.phase = "ready"
    transition.settle_released()
    old = transition.entries["g0", 897]
    transition.entries["g0", 897] = FactorInstall(
        pool, old.ref, prefix_identity=old.prefix_identity
    )
    with patch.object(transition, "settle", wraps=transition.settle) as full:
        transition.settle_released()
        assert full.call_count == 1


def test_pressure_retirement_matches_full_reconciliation():
    transition, pool, _, waiting = fixture(groups=1)
    waiting.add("g0")
    transition.update({})
    transition.settle()
    assert transition.entries
    transition.settle(pressure=True)
    assert not transition.entries and pool.available_pages == 128


def test_plain_mapping_uses_full_scan():
    transition, _, _, _ = fixture(groups=1)
    transition.entries = dict(transition.entries)
    with patch.object(transition, "settle", wraps=transition.settle) as full:
        transition.settle_released()
        transition.settle_released()
        assert full.call_count == 2


def test_random_reader_and_plan_events_match_full_scan():
    left, lp, le, lw = fixture(groups=2, views=4)
    right, rp, re, rw = fixture(groups=2, views=4)
    held = []
    rng = random.Random(602611)
    for step in range(300):
        action = rng.choice(
            ("acquire", "release", "waiting", "plan", "phase", "view", "pressure")
        )
        if action == "acquire":
            routes = [route for route, r in left.entries.items() if r.phase == "ready"]
            if routes:
                route = rng.choice(routes)
                a, b = left.entries[route].ref, right.entries[route].ref
                lp.acquire(a)
                rp.acquire(b)
                held.append((a, b))
        elif action == "release" and held:
            a, b = held.pop(rng.randrange(len(held)))
            lp.release_reader(a)
            rp.release_reader(b)
        elif action == "waiting":
            group = rng.choice(("g0", "g1"))
            if group in lw:
                lw.remove(group)
                rw.remove(group)
            else:
                lw.add(group)
                rw.add(group)
        elif action == "plan":
            desired = {
                (g, 1008): (896, "parent") for g in ("g0", "g1") if rng.random() < 0.9
            }
            left.update(desired)
            right.update(desired)
        elif action == "phase":
            route = (rng.choice(("g0", "g1")), 1008)
            if route in left.entries and left.entries[route].phase != "retiring":
                phase = rng.choice(("ready", "binding"))
                left.entries[route].phase = phase
                right.entries[route].phase = phase
        elif action == "view":
            group = rng.choice(("g0", "g1"))
            route = (group, 1008)
            endpoint = 896 + rng.randrange(1, 100)
            if (
                route in left.entries
                and left.entries[route].phase == "ready"
                and (group, endpoint) not in left.entries
            ):
                for transition, pool in ((left, lp), (right, rp)):
                    parent = transition.entries[route]
                    ref = pool.publish_view(
                        parent.ref,
                        ReplaySSMLogicalNodeId(group, f"new-{step}", endpoint),
                    )
                    transition.entries[group, endpoint] = FactorInstall(
                        pool, ref, prefix_identity=f"new-{step}"
                    )
        if action == "pressure":
            left.settle(pressure=True)
            right.settle(pressure=True)
        else:
            left.settle()
            right.settle_released()
        assert {
            (r, e.phase, e.ref.source, e.ref.pages) for r, e in left.entries.items()
        } == {(r, e.phase, e.ref.source, e.ref.pages) for r, e in right.entries.items()}
        assert lp.memory_report() == rp.memory_report()
        assert le == re
    for a, b in held:
        lp.release_reader(a)
        rp.release_reader(b)
    left.update({})
    right.update({})
    lw.clear()
    rw.clear()
    left.settle()
    right.settle_released()
    assert not left.entries and not right.entries


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.__setitem__("a", 2),
        lambda d: d.__delitem__("a"),
        lambda d: d.pop("a"),
        lambda d: d.popitem(),
        lambda d: d.clear(),
        lambda d: d.update(a=2),
        lambda d: d.setdefault("b", 3),
        lambda d: d.__ior__({"b": 3}),
    ],
)
def test_mapping_mutations_advance_version(mutation):
    entries = FactorEntryMap(a=1)
    before = entries.version
    mutation(entries)
    assert entries.version > before


def test_mapping_copy_and_pickle_keep_mutation_tracking():
    original = FactorEntryMap(a=1)
    for entries in (copy.deepcopy(original), pickle.loads(pickle.dumps(original))):
        assert entries == original
        previous = entries.version
        entries["b"] = 2
        assert entries.version > previous
