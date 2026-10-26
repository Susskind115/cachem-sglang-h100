"""Native stage4b fixtures with only the real parent group module frozen.

Public API: build_fixture(P/C/oracle), cleanup, transaction, stage8,
load_parent_group, independent_pair, independent_triple. Construction never
enters a reclaim scope or creates its group helper; callers own scope timing.
"""

import builtins
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import FunctionType, MethodType

import static_stage4_support as static
import reclaim_group_reuse as current_group
from factor_reclaim_value import FactorReclaimValueAdapter

transaction, stage8, stage9 = static.transaction, static.stage8, static.stage9
cleanup = transaction.cleanup
SOURCE_DIR, CORE_PATH = static.SOURCE_DIR, static.CORE_PATH
DEFAULT_PARENT = (transaction.ROOT / "codex_coding/results/v0.1.20.62"
                  / "factor_dynamic_stage4b_20261018/parent")
PRODUCTION_ALLOWLIST = frozenset({SOURCE_DIR / "reclaim_group_reuse.py"})
HELPER_ALLOWLIST = frozenset(SOURCE_DIR / name for name in (
    "dynamic_stage4b_support.py", "test_dynamic_stage4b.py",
    "benchmark_dynamic_stage4b.py", "test_benchmark_dynamic_stage4b.py",
    "profile_factor_dynamic.py", "probe_group_service_queries.py"))
_sha, frozen_source = static._sha, static.frozen_source
GENERATED_VERSION = Path("main_lib/sglang/python/sglang/_version.py")


def verify_shared_dependencies(parent_dir=DEFAULT_PARENT):
    """Hash every loaded project source, including tests and support modules.

    The static-stage4 allowlist and parent directory intentionally do not apply.
    No Tree/pool/value/static source is exempt from this contract.
    """
    manifest = static.base._manifest(Path(parent_dir).resolve())
    verified, mismatches = {}, []
    paths = {Path(module.__file__).resolve() for module in tuple(sys.modules.values())
             if getattr(module, "__file__", None)}
    paths.update(transaction.ROOT / path for path in (
        CORE_PATH, SOURCE_DIR / "tree_factor_cache.py",
        SOURCE_DIR / "reclaim_static_facts.py", SOURCE_DIR / "factor_reclaim_value.py"))
    for path in sorted(paths):
        if (path.suffix != ".py" or not path.is_file()
                or not path.is_relative_to(transaction.ROOT)
                or path.is_relative_to(transaction.ROOT / "codex_coding/results")):
            continue
        relative = path.relative_to(transaction.ROOT)
        if relative in PRODUCTION_ALLOWLIST | HELPER_ALLOWLIST:
            continue
        expected = manifest.get(str(path))
        if expected is None and relative == GENERATED_VERSION:
            # The snapshot excludes generated packaging metadata. Pin this
            # exact file to the recorded diagnostic hash instead of exempting it.
            probe = Path(parent_dir).resolve().parent / "query_probe/queries.json"
            expected = json.loads(probe.read_text())["provenance"]["sources_sha256"].get(str(relative))
        if expected is None or _sha(path) != expected:
            mismatches.append(str(relative))
        else:
            verified[str(relative)] = expected
    if mismatches:
        raise ValueError("stage4b shared source drift: " + ", ".join(mismatches))
    return verified


@lru_cache(maxsize=None)
def load_parent_group(parent_dir=DEFAULT_PARENT):
    """Return the hash-verified frozen module (class AND row calculator)."""
    path = frozen_source(Path(parent_dir).resolve(), "reclaim_group_reuse.py")
    return static.base._load(path, "dynamic4b_group")


def bind_group_scope(adapter, module):
    """Bind native scope code with a per-function import, identically in P/C.

    Nothing touches sys.modules['reclaim_group_reuse'], adapter type, _service,
    or proof guards. The helper constructor remains inside the native function.
    """
    original = FactorReclaimValueAdapter.reclaim_reuse_scope
    original_import = builtins.__import__

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "reclaim_group_reuse" and level == 0:
            return module
        return original_import(name, globals, locals, fromlist, level)

    namespace = dict(original.__globals__)
    namespace["__builtins__"] = dict(vars(builtins), __import__=local_import)
    function = FunctionType(original.__code__, namespace, original.__name__,
                            original.__defaults__, original.__closure__)
    function.__kwdefaults__ = original.__kwdefaults__
    adapter.reclaim_reuse_scope = MethodType(function, adapter)


def build_fixture(arm, parent_dir=DEFAULT_PARENT, *, configure=None,
                  tail_reclaim_headroom_pages=8, **kwargs):
    """Fresh native Tree/pool/adapter; oracle uses full-rebuild candidate mode.

    kwargs match transaction.build_fixture (groups, rows, pages, seed, tail).
    P/oracle use frozen ReclaimGroupReuse + calculate_group_rows; C uses current.
    All other source and class identities are shared, with independent state.
    """
    if arm not in ("P", "parent", "C", "current", "oracle", "reference"):
        raise ValueError("arm must be P/parent, C/current, or oracle/reference")
    module = current_group if arm in ("C", "current") else load_parent_group(parent_dir)
    verify_shared_dependencies(parent_dir)
    mode = "reference" if arm in ("oracle", "reference") else stage9.ELIGIBLE
    fixture = transaction.build_fixture(mode, **kwargs)
    try:
        fixture.cache.tail_reclaim_headroom_pages = tail_reclaim_headroom_pages
        fixture.stage4_arm = fixture.stage4b_arm = arm
        fixture.stage4b_group_module = module
        bind_group_scope(fixture.cache.value_adapter, module)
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
                assert previous.cache.records is not fixture.cache.records
                assert previous.cache.pool is not fixture.cache.pool
                assert previous.cache.pool._cache_refs is not fixture.cache.pool._cache_refs
                assert previous.cache.raw.data_ptr() != fixture.cache.raw.data_ptr()
                stage8.equal(transaction.state_signature(previous),
                             transaction.state_signature(fixture), "stage4b initial state")
            fixtures.append(fixture)
        if scope:
            for fixture in fixtures:
                stack.enter_context(fixture.cache.reclaim_scope())
        yield fixtures


def independent_pair(parent_dir=DEFAULT_PARENT, **kwargs):
    return _independent(("P", "C"), parent_dir, **kwargs)


def independent_triple(parent_dir=DEFAULT_PARENT, **kwargs):
    return _independent(("P", "C", "oracle"), parent_dir, **kwargs)
