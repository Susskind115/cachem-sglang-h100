"""Native stage3 CPU fixtures with frozen tree, reuse, and core pool methods.

Public API: build_fixture(P/C/oracle), independent_pair, cleanup, transaction,
stage8, load_parent_classes (tree, reuse, PhysicalPool), load_parent_core.
Fixture construction is untimed; callers own reclaim_scope and timing.
"""

import builtins
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import leaf_first_stage1_support as stage1
import tree_factor_cache as current_tree
from sglang.srt.mem_cache import replayssm_convreplay_factor as current_core
import test_full_factor_paged_cache as paged_fixture

current = stage1.current
stage8, stage9, transaction = stage1.stage8, stage1.stage9, stage1.transaction
cleanup = transaction.cleanup
SOURCE_DIR = Path("codex_coding/src/v0.1.20.62")
CORE_PATH = Path("main_lib/sglang/python/sglang/srt/mem_cache/replayssm_convreplay_factor.py")
DEFAULT_PARENT = (transaction.ROOT / "codex_coding/results/v0.1.20.62"
                  / "factor_physical_stage3_20261018/parent")
POOL_NAMES = ("ReplaySSMConvReplayFactorPool", "ReplaySSMConvReplayPhysicalFactorPool")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _manifest(parent_dir):
    return json.loads((Path(parent_dir) / "manifest.json").read_text())["sources"]


def frozen_source(parent_dir, filename):
    relative = Path(filename)
    if len(relative.parts) == 1:
        relative = SOURCE_DIR / relative
    parent_dir = Path(parent_dir).resolve()
    source = parent_dir / "sources" / relative
    expected = _manifest(parent_dir)[str(transaction.ROOT / relative)]
    if _sha(source) != expected:
        raise ValueError(f"frozen parent hash mismatch: {source}")
    return source


def _load(path, role, *, reuse=None):
    name = "_physical_stage3_parent_" + role + "_" + _sha(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if reuse is not None:
        def local_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "reclaim_candidate_reuse" and level == 0:
                return reuse
            return builtins.__import__(name, globals, locals, fromlist, level)
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=local_import)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_parent_core(parent_dir=DEFAULT_PARENT):
    """Keep both frozen pool classes, sharing all non-pool runtime identities.

    Methods retain their frozen code/globals and __class__ closure (super()).
    Sharing dataclasses prevents false inequality across live descriptors,
    lifecycle enums, page IDs, refs, reports, and tensor specs.
    """
    return _load_parent_core(Path(parent_dir).resolve())


@lru_cache(maxsize=None)
def _load_parent_core(parent_dir):
    module = _load(frozen_source(parent_dir, CORE_PATH), "core")
    for name in tuple(vars(module)):
        if not name.startswith("__") and name not in POOL_NAMES and hasattr(current_core, name):
            setattr(module, name, getattr(current_core, name))
    return module


def load_parent_classes(parent_dir=DEFAULT_PARENT):
    """Return frozen (TreeFullFactorCache, ReclaimCandidateReuse, PhysicalPool)."""
    return _load_parent_classes(Path(parent_dir).resolve())


@lru_cache(maxsize=None)
def _load_parent_classes(parent_dir):
    reuse = _load(frozen_source(parent_dir, "reclaim_candidate_reuse.py"), "reuse")
    tree = _load(frozen_source(parent_dir, "tree_factor_cache.py"), "tree", reuse=reuse)
    core = load_parent_core(parent_dir)
    return tree.TreeFullFactorCache, reuse.ReclaimCandidateReuse, getattr(core, POOL_NAMES[1])


def _clone(function, **overrides):
    clone = FunctionType(function.__code__, dict(function.__globals__, **overrides),
                         function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def _install_fact_type_gate(parent_tree):
    import tree_factor_facts

    # Only the builder's module-local lookup accepts both genuine tree classes.
    # Its native structural/content proofs and all global imports stay intact.
    tree_factor_facts.sys = SimpleNamespace(modules={
        "tree_factor_cache": SimpleNamespace(TreeFullFactorCache=(
            current_tree.TreeFullFactorCache, parent_tree))})


def verify_shared_dependencies(parent_dir=DEFAULT_PARENT):
    """Verify loaded shared production code against the snapshot manifest."""
    manifest = _manifest(Path(parent_dir).resolve())
    changed = {transaction.ROOT / CORE_PATH, *(transaction.ROOT / SOURCE_DIR / name for name in (
        "tree_factor_cache.py", "reclaim_candidate_reuse.py", "factor_physical_eligibility.py"))}
    verified, mismatches = {}, []
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if (path in changed or path.suffix != ".py" or not path.is_file()
                or not path.is_relative_to(transaction.ROOT)
                or path.is_relative_to(transaction.ROOT / "codex_coding/results")
                or path.name.startswith(("test_", "benchmark_"))
                or path.name.endswith("_support.py")):
            continue
        expected = manifest.get(str(path))
        if (expected is None and path.name == "_version.py"
                and path.read_text().startswith("# file generated by vcs-versioning")):
            continue
        if expected is None or _sha(path) != expected:
            mismatches.append(str(path))
        else:
            verified[str(path)] = expected
    if mismatches:
        raise ValueError("shared dependencies differ from frozen parent: " + ", ".join(mismatches))
    return verified


def build_fixture(arm, parent_dir=DEFAULT_PARENT, *, configure=None,
                  tail_reclaim_headroom_pages=8, **kwargs):
    """Build independent native P/C/oracle state; kwargs match transaction.

    P uses all three frozen classes, including allocation and mutation methods.
    oracle uses the same frozen core/tree with full rebuild candidate mode.
    No running P/C module class or factory is globally replaced.
    """
    if arm not in ("P", "parent", "C", "current", "oracle", "reference"):
        raise ValueError("arm must be P/parent, C/current, or oracle/reference")
    parent_tree, parent_reuse, parent_pool = load_parent_classes(Path(parent_dir).resolve())
    _install_fact_type_gate(parent_tree)
    parent = arm in ("P", "parent", "oracle", "reference")
    cls = parent_tree if parent else current_tree.TreeFullFactorCache
    pool_cls = parent_pool if parent else current_core.ReplaySSMConvReplayPhysicalFactorPool
    mode = "reference" if arm in ("oracle", "reference") else stage9.ELIGIBLE
    base = transaction.fixtures.TreeFactorCacheTests
    local_store = _clone(paged_fixture.store, ReplaySSMConvReplayPhysicalFactorPool=pool_cls)
    local_make_cache = _clone(base.make_cache, paged_store=local_store)

    class LocalFixture(base):
        make_cache = local_make_cache

        @classmethod
        def setUpClass(local_cls):
            base.setUpClass.__func__(local_cls)
            local_cls.cache_type = cls

    class FixtureView:
        TreeFactorCacheTests = LocalFixture

        def __getattr__(self, name):
            return getattr(transaction.fixtures, name)

        def __setattr__(self, name, value):
            setattr(transaction.fixtures, name, value)

        def __delattr__(self, name):
            delattr(transaction.fixtures, name)

    builder = _clone(transaction.build_fixture, fixtures=FixtureView())
    fixture = builder(mode, **kwargs)
    try:
        fixture.cache.tail_reclaim_headroom_pages = tail_reclaim_headroom_pages
        assert type(fixture.cache) is cls
        assert type(fixture.cache.pool) is pool_cls
        if mode != "reference":
            expected = parent_reuse if parent else current.ReclaimCandidateReuse
            assert type(fixture.cache._reclaim_candidate_reuse) is expected
        if configure is not None:
            configure(fixture)
        verify_shared_dependencies(parent_dir)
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
