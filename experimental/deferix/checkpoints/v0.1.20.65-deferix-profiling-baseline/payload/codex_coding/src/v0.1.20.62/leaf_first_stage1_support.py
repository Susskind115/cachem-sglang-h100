"""Shared independent P/C CPU fixtures for leaf-first stage1 (no timers)."""

from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import reclaim_candidate_reuse as current
import test_reclaim_candidate_eligibility as stage9

stage8 = stage9.stage8
transaction = stage8.transaction
DEFAULT_PARENT = (transaction.ROOT / "codex_coding/results/v0.1.20.62"
                  / "factor_leaf_first_stage1_20261018/parent")
cleanup = transaction.cleanup


@lru_cache(maxsize=None)
def load_parent_class(parent_dir):
    """Load the real frozen class, verifying its manifest hash before execution."""
    parent_dir = Path(parent_dir).resolve()
    relative = Path("codex_coding/src/v0.1.20.62/reclaim_candidate_reuse.py")
    source = parent_dir / "sources" / relative
    manifest = json.loads((parent_dir / "manifest.json").read_text())
    expected = manifest["sources"][str(transaction.ROOT / relative)]
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"frozen parent hash mismatch: {source}")
    name = "_leaf_first_stage1_parent_" + actual
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module.ReclaimCandidateReuse


def build_fixture(arm, parent_dir=DEFAULT_PARENT, *, configure=None,
                  tail_reclaim_headroom_pages=8, **kwargs):
    """Build native eligible cache; patch only its constructor's class lookup.

    arm is P/parent or C/current. kwargs are transaction.build_fixture options
    (groups, rows, pages, seed, tail). Caller owns cleanup and reclaim_scope.
    configure(fixture), if supplied, runs after setting the tail8 headroom.
    Native loss and service functions are never replaced.
    """
    if arm not in ("P", "parent", "C", "current"):
        raise ValueError("arm must be P/parent or C/current")
    cls = load_parent_class(parent_dir) if arm in ("P", "parent") else current.ReclaimCandidateReuse
    with patch.object(current, "ReclaimCandidateReuse", cls):
        fixture = transaction.build_fixture(stage9.ELIGIBLE, **kwargs)
    try:
        # Keep this historical fixture limited to the stage1 predicate change.
        # Stage2 uses its own fixture to exercise the structural frontier.
        helper = fixture.cache._reclaim_candidate_reuse
        if getattr(helper, "frontier", None) is not None:
            helper.frontier = None
        if getattr(helper, "physical", None) is not None:
            helper.physical = None
        fixture.cache.tail_reclaim_headroom_pages = tail_reclaim_headroom_pages
        assert type(fixture.cache._reclaim_candidate_reuse) is cls
        if configure is not None:
            configure(fixture)
        return fixture
    except BaseException:
        cleanup(fixture)
        raise


@contextmanager
def independent_pair(parent_dir=DEFAULT_PARENT, *, scope=True, **kwargs):
    with ExitStack() as stack:
        pair = []
        for arm in ("P", "C"):
            fixture = build_fixture(arm, parent_dir, **kwargs)
            stack.callback(cleanup, fixture)
            pair.append(fixture)
        left, right = pair
        assert left.tree is not right.tree
        assert left.cache.pool is not right.cache.pool
        assert left.cache.records is not right.cache.records
        assert left.cache.raw.data_ptr() != right.cache.raw.data_ptr()
        assert transaction.state_signature(left) == transaction.state_signature(right)
        if scope:
            for fixture in pair:
                stack.enter_context(fixture.cache.reclaim_scope())
        yield pair


@contextmanager
def maintenance_work(cache):
    """Count actual entry-loop page lookups separately from full proof work.

    Diagnostic use only: never include these wrappers in benchmark timing.
    """
    helper = cache._reclaim_candidate_reuse
    entry_codes = {type(helper).maintain.__code__}
    eligible_helper = getattr(type(helper), "_eligible", None)
    if eligible_helper is not None:
        entry_codes.add(eligible_helper.__code__)
    scan_helper = getattr(type(helper), "_scan_physical", None)
    if scan_helper is not None:
        entry_codes.add(scan_helper.__code__)
    original = cache._reclaim_pages
    counts = dict(calls=0, page_visits=0, cache_ref_reads=0, reader_ref_reads=0)

    class Reads(dict):
        def __init__(self, values, name):
            super().__init__(values)
            self.name = name

        def __getitem__(self, key):
            counts[self.name] += 1
            return super().__getitem__(key)

    def pages(record, keep_tokens=0):
        entry = sys._getframe(1).f_code in entry_codes
        if not entry:
            return original(record, keep_tokens)
        counts["calls"] += 1
        before = counts["cache_ref_reads"]
        try:
            # The production helper is read-only. Copies exist only during
            # this synchronous read, never across selection or reclamation.
            with patch.object(cache.pool, "_cache_refs", Reads(cache.pool._cache_refs, "cache_ref_reads")), \
                 patch.object(cache.pool, "_reader_refs", Reads(cache.pool._reader_refs, "reader_ref_reads")):
                return original(record, keep_tokens)
        finally:
            counts["page_visits"] += counts["cache_ref_reads"] - before

    with patch.object(cache, "_reclaim_pages", pages):
        yield counts
