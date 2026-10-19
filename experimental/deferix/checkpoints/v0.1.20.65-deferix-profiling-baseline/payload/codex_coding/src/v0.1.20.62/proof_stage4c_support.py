"""Native stage4c fixtures; only the complete parent candidate module is frozen.

Public API: build_fixture(P/C/oracle), cleanup, transaction, stage8,
independent_pair/triple, load_parent_candidate, verify_shared_dependencies.
No scope, validation, frontier, or physical cache is warmed by construction.
"""

import builtins
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
import sys
from types import FunctionType, ModuleType
from unittest.mock import patch

import static_stage4_support as static
import reclaim_candidate_reuse as current_candidate
import tree_factor_cache as current_tree

transaction, stage8, stage9 = static.transaction, static.stage8, static.stage9
cleanup = transaction.cleanup
SOURCE_DIR, CORE_PATH = static.SOURCE_DIR, static.CORE_PATH
DEFAULT_PARENT = (transaction.ROOT / "codex_coding/results/v0.1.20.62"
                  / "factor_proof_stage4c_20261018/parent")
PRODUCTION_ALLOWLIST = frozenset({SOURCE_DIR / "reclaim_candidate_reuse.py"})
HELPER_ALLOWLIST = frozenset(SOURCE_DIR / name for name in (
    "proof_stage4c_support.py", "test_proof_stage4c.py",
    "benchmark_proof_stage4c.py", "test_benchmark_proof_stage4c.py"))
GENERATED_VERSION = Path("main_lib/sglang/python/sglang/_version.py")
_sha, frozen_source = static._sha, static.frozen_source
# Packaging generates this file outside the snapshot. Record and pin it for
# the entire process, rather than silently excluding it from source checks.
GENERATED_VERSION_SHA256 = _sha(transaction.ROOT / GENERATED_VERSION)


def verify_shared_dependencies(parent_dir=DEFAULT_PARENT):
    """Check every loaded project source, including frozen and helper sources.

    Only the current candidate and explicitly named new helpers may differ.
    Generated packaging metadata is pinned separately and returned as evidence.
    """
    parent_dir = Path(parent_dir).resolve()
    manifest = static.base._manifest(parent_dir)
    paths = set()
    for module in tuple(sys.modules.values()):
        if not isinstance(module, ModuleType):
            continue
        metadata = vars(module)
        # Read actual module metadata, not torch.ops/classes' dynamic __getattr__.
        # A real source path that disappears must still fail verification.
        filename = metadata.get("__file__")
        if filename is None:
            filename = getattr(metadata.get("__spec__"), "origin", None)
        if isinstance(filename, (str, Path)):
            paths.add(Path(filename).resolve())
    paths.update(transaction.ROOT / p for p in (
        CORE_PATH, GENERATED_VERSION, SOURCE_DIR / "tree_factor_cache.py",
        SOURCE_DIR / "factor_reclaim_value.py", SOURCE_DIR / "reclaim_group_reuse.py"))
    verified, mismatches = {}, []
    for path in sorted(paths):
        if path.suffix != ".py" or not path.is_relative_to(transaction.ROOT):
            continue
        relative = path.relative_to(transaction.ROOT)
        expected = manifest.get(str(path))
        if path.is_relative_to(parent_dir / "sources"):
            original = transaction.ROOT / path.relative_to(parent_dir / "sources")
            expected = manifest.get(str(original))
        actual = _sha(path) if path.is_file() else None
        if relative in PRODUCTION_ALLOWLIST | HELPER_ALLOWLIST:
            expected = actual
        elif relative == GENERATED_VERSION:
            expected = GENERATED_VERSION_SHA256
        if expected is None or actual != expected:
            mismatches.append(str(relative))
        else:
            verified[str(relative)] = actual
    if mismatches:
        raise ValueError("stage4c shared source drift: " + ", ".join(mismatches))
    return verified


def load_parent_candidate(parent_dir=DEFAULT_PARENT):
    """Load all frozen candidate functions/globals; recheck hash on every call."""
    path = frozen_source(Path(parent_dir).resolve(), "reclaim_candidate_reuse.py")
    return _load_parent_candidate(path)


@lru_cache(maxsize=None)
def _load_parent_candidate(path):
    return static.base._load(path, "proof4c_candidate")


def _constructor(module):
    original = current_tree.TreeFullFactorCache.__init__
    original_import = builtins.__import__

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "reclaim_candidate_reuse" and level == 0:
            return module
        return original_import(name, globals, locals, fromlist, level)

    namespace = dict(original.__globals__)
    namespace["__builtins__"] = dict(vars(builtins), __import__=local_import)
    function = FunctionType(original.__code__, namespace, original.__name__,
                            original.__defaults__, original.__closure__)
    function.__kwdefaults__ = original.__kwdefaults__
    return function


def build_fixture(arm, parent_dir=DEFAULT_PARENT, *, configure=None,
                  tail_reclaim_headroom_pages=8, **kwargs):
    """Fresh native Tree/pool/adapter; kwargs match transaction.build_fixture.

    P binds only the original Tree constructor's local candidate import.
    C uses the same binding mechanism. Oracle uses native reference mode.
    The temporary constructor binding is synchronous and restored on failure.
    """
    if arm not in ("P", "parent", "C", "current", "oracle", "reference"):
        raise ValueError("arm must be P/parent, C/current, or oracle/reference")
    module = current_candidate if arm in ("C", "current") else load_parent_candidate(parent_dir)
    verify_shared_dependencies(parent_dir)
    mode = "reference" if arm in ("oracle", "reference") else stage9.ELIGIBLE
    with patch.object(current_tree.TreeFullFactorCache, "__init__", _constructor(module)):
        fixture = transaction.build_fixture(mode, **kwargs)
    try:
        fixture.cache.tail_reclaim_headroom_pages = tail_reclaim_headroom_pages
        fixture.stage4_arm = fixture.stage4c_arm = arm
        fixture.stage4c_candidate_module = module
        assert type(fixture.cache) is current_tree.TreeFullFactorCache
        helper = fixture.cache._reclaim_candidate_reuse
        assert helper is None if mode == "reference" else type(helper) is module.ReclaimCandidateReuse
        assert fixture.cache._reclaim_tree_facts is None
        assert fixture.cache.value_adapter._reclaim_reuse is None
        if configure is not None:
            configure(fixture)
        verify_shared_dependencies(parent_dir)
        return fixture
    except BaseException:
        cleanup(fixture)
        raise


@contextmanager
def _independent(arms, parent_dir=DEFAULT_PARENT, *, scope=True, **kwargs):
    with ExitStack() as stack:
        fixtures = []
        for arm in arms:
            fixture = build_fixture(arm, parent_dir, **kwargs)
            stack.callback(cleanup, fixture)
            for previous in fixtures:
                assert previous.tree is not fixture.tree
                assert type(previous.cache) is type(fixture.cache)
                assert type(previous.cache.pool) is type(fixture.cache.pool)
                assert type(previous.cache.value_adapter) is type(fixture.cache.value_adapter)
                for name in ("records", "_node_records"):
                    assert getattr(previous.cache, name) is not getattr(fixture.cache, name)
                assert previous.cache.pool is not fixture.cache.pool
                assert previous.cache.pool._cache_refs is not fixture.cache.pool._cache_refs
                assert previous.cache.raw.data_ptr() != fixture.cache.raw.data_ptr()
                stage8.equal(transaction.state_signature(previous),
                             transaction.state_signature(fixture), "stage4c initial state")
            fixtures.append(fixture)
        if scope:
            for fixture in fixtures:
                stack.enter_context(fixture.cache.reclaim_scope())
        yield fixtures


def independent_pair(parent_dir=DEFAULT_PARENT, **kwargs):
    return _independent(("P", "C"), parent_dir, **kwargs)


def independent_triple(parent_dir=DEFAULT_PARENT, **kwargs):
    return _independent(("P", "C", "oracle"), parent_dir, **kwargs)
