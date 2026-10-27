"""CPU U3 differential contract using the real pinned restore and launcher ASTs.

Run: /home/wuhang/miniconda3/envs/cachem/bin/python -B \
codex_coding/src/v0.1.20.66/test_restore_entry_contract.py -v
Only entry methods execute; _restore_impl is an observed CPU boundary.
"""

import __future__
import ast
import contextlib
import copy
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
import unittest


ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "main_lib/sglang"
BASE = "2a1466ad0"
RUNTIME = "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
LAUNCHER = ("experimental/deferix/integration/u2_leases/support/"
            "codex_coding/src/v0.1.20.61/launch_full_factor.py")
MISSING = object()


def pinned(path):
    return subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=CORE,
                          check=True, capture_output=True, text=True).stdout


def methods(source, names):
    tree = ast.parse(source)
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "ReplaySSMConvReplayRuntimeManager")
    found = {node.name: node for node in owner.body
             if isinstance(node, ast.FunctionDef) and node.name in names}
    if set(names) != found.keys():
        raise RuntimeError(f"Core not synchronized: missing {set(names) - found.keys()}")
    return found


def functions(nodes, namespace):
    module = ast.Module(body=copy.deepcopy(list(nodes)), type_ignores=[])
    exec(compile(module, "<restore-contract-extracted>", "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def fields(batch):
    return tuple((name, hasattr(batch, name), copy.deepcopy(getattr(batch, name, None)))
                 for name in ("convreplay_restore_groups", "convreplay_restore_endpoints"))


class Store:
    def __init__(self, world):
        self.world = world

    def __bool__(self):
        return False

    def owns(self, group):
        self.world.hit("owns", group)
        return group == "owned"

    def restore(self, batch, readers):
        world = self.world
        world.hit("store.restore", batch is world.batch, fields(batch))
        for name in ("a", "b"):
            world.readers.append(name)
            world.hit("reader.acquire", name)
            readers.callback(world.release_reader, name)
        world.hit("store.ready")


class World:
    def __init__(self, old, new, wrapper, *, reference=False, mode="store",
                 groups=("owned", "native", "owned"), endpoints=(11, 22, None),
                 rids=("r0", "r1"), faults=()):
        self.log, self.readers, self.seen = [], [], []
        self.faults = {name: error for name, error in faults}
        self.batch = NS(payload=[], batch_size=3)
        for name, value in (("convreplay_restore_groups", groups),
                            ("convreplay_restore_endpoints", endpoints), ("rids", rids)):
            if value is not MISSING:
                setattr(self.batch, name, None if value is None else list(value))
        self.original_groups = getattr(self.batch, "convreplay_restore_groups", None)
        self.original_endpoints = getattr(self.batch, "convreplay_restore_endpoints", None)
        self.store = Store(self) if mode == "store" else None
        namespace = dict(copy=copy, contextlib=contextlib, ExitStack=contextlib.ExitStack,
                         profile_range=self.profile)
        extracted = functions([old] if reference else new.values(), namespace)
        body = extracted["restore" if reference else "_restore_runtime_batch"]

        def observed(runtime, batch):
            self.seen.append(batch)
            self.hit("runtime.restore", batch is self.batch, fields(batch),
                     batch.payload is self.batch.payload,
                     getattr(batch, "convreplay_restore_groups", None) is self.original_groups,
                     getattr(batch, "rids", None) is getattr(self.batch, "rids", None),
                     tuple(self.readers))
            return body(runtime, batch)

        cls = type("Reference" if reference else "Candidate", (), {})
        self.runtime = cls()
        self.runtime._restore_impl = self.impl
        self.runtime.release_route_lease = self.release
        if mode != "absent":
            self.runtime._full_factor_store = self.store
        if reference:
            entry = functions([wrapper], dict(namespace, STORE=self.store,
                                              restore_original=observed))["restore"]
            cls.restore = observed if self.store is None else entry
        else:
            cls.restore = extracted["restore"]
            cls._restore_runtime_batch = observed

    def hit(self, label, *args):
        self.log.append((label, *args))
        if label in self.faults:
            raise self.faults[label]

    def release_reader(self, name):
        self.readers.remove(name)
        self.hit(f"reader.release.{name}")

    @contextlib.contextmanager
    def profile(self, label):
        self.hit("profile.enter", label)
        try:
            yield
        finally:
            self.hit("profile.exit", label)

    def impl(self, batch):
        self.hit("impl", fields(batch), tuple(self.readers))
        batch.payload.append("impl")

    def release(self, rid):
        self.hit(f"lease.release.{rid}")

    def snapshot(self):
        return (self.log, fields(self.batch), [fields(batch) for batch in self.seen],
                self.batch.payload, self.original_groups, self.original_endpoints,
                self.readers)


class RestoreEntryContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = methods(pinned(RUNTIME), ("restore",))["restore"]
        cls.new = methods((CORE / RUNTIME).read_text(), ("restore", "_restore_runtime_batch"))
        wrappers = [node for node in ast.parse(pinned(LAUNCHER)).body
                    if isinstance(node, ast.FunctionDef) and node.name == "restore"]
        if len(wrappers) != 1:
            raise AssertionError("Expected exactly one pinned restore wrapper")
        cls.wrapper = wrappers[0]

    def run_pair(self, *, expected=None, faults=(), **options):
        pair = [World(self.old, self.new, self.wrapper, reference=reference,
                      faults=tuple((label, kind(label)) for label, kind in faults), **options)
                for reference in (True, False)]
        outcomes = []
        for world in pair:
            try:
                result = world.runtime.restore(world.batch)
            except BaseException as exc:
                self.assertIsNotNone(expected, f"Unexpected exception: {exc!r}")
                self.assertIs(type(exc), expected)
                if world.faults:
                    self.assertTrue(any(exc is fault for fault in world.faults.values()))
                outcomes.append((type(exc), str(exc),
                                 type(exc.__context__) if exc.__context__ else None))
            else:
                self.assertIsNone(expected, "Expected exception was swallowed")
                self.assertIsNone(result)
                outcomes.append(None)
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(pair[0].snapshot(), pair[1].snapshot())
        self.assertEqual(pair[1].readers, [])
        return pair[1]

    def labels(self, world):
        return [event[0] for event in world.log]

    def assert_clean(self, world):
        self.assertIsNone(world.batch.convreplay_restore_endpoints)
        self.assertIsNone(world.batch.convreplay_restore_groups)

    def test_old_body_ast_and_signature_unchanged(self):
        helper = copy.deepcopy(self.new["_restore_runtime_batch"])
        helper.name = "restore"
        self.assertEqual(ast.dump(self.old), ast.dump(helper))

    def test_mixed_filter_shallow_copy_and_order(self):
        world = self.run_pair()
        self.assert_clean(world)
        self.assertEqual(world.original_endpoints, [11, 22, None])
        self.assertEqual(world.batch.payload, ["impl"])
        self.assertEqual(self.labels(world), [
            "store.restore", "reader.acquire", "reader.acquire", "store.ready",
            "reader.release.b", "reader.release.a", "owns", "owns", "owns",
            "runtime.restore", "profile.enter", "impl", "profile.exit",
            "lease.release.r0", "lease.release.r1"])
        entry = next(event for event in world.log if event[0] == "runtime.restore")
        self.assertFalse(entry[1])
        self.assertEqual(entry[2][1][2], [None, 22, None])
        self.assertEqual(entry[3:], (True, True, True, ()))
        self.assert_clean(NS(batch=world.seen[0]))

    def test_all_owned_or_nonowned(self):
        for groups, filtered in ((("owned", "owned"), [None, None]),
                                 (("native", "native"), [11, 22])):
            with self.subTest(groups=groups):
                world = self.run_pair(groups=groups, endpoints=(11, 22))
                entry = next(e for e in world.log if e[0] == "runtime.restore")
                self.assertEqual(entry[2][1][2], filtered)
                self.assertIn("impl", self.labels(world))

    def test_missing_empty_groups_and_endpoints(self):
        for groups in (MISSING, None, (), ("owned", "native")):
            for endpoints in (MISSING, None, (), (11, 22)):
                with self.subTest(groups=groups, endpoints=endpoints):
                    error = (AttributeError if groups is MISSING else
                             AttributeError if groups and endpoints is MISSING else
                             TypeError if groups and endpoints is None else None)
                    world = self.run_pair(groups=groups, endpoints=endpoints, expected=error)
                    self.assert_clean(world)
                    if not error:
                        self.assertIs(world.seen[0] is world.batch, not bool(groups))

    def test_zip_truncation_and_missing_rids(self):
        world = self.run_pair(groups=("owned", "native"), endpoints=(11,), rids=MISSING)
        entry = next(e for e in world.log if e[0] == "runtime.restore")
        self.assertEqual(entry[2][1][2], [None])
        self.assertFalse(any(label.startswith("lease.") for label in self.labels(world)))

    def test_store_failure_before_and_after_reader_acquisition(self):
        for stage in ("store.restore", "store.ready"):
            for kind in (RuntimeError, KeyboardInterrupt):
                with self.subTest(stage=stage, kind=kind):
                    world = self.run_pair(faults=((stage, kind),), expected=kind)
                    self.assert_clean(world)
                    self.assertNotIn("runtime.restore", self.labels(world))
                    self.assertEqual(self.labels(world)[-2:], ["lease.release.r0", "lease.release.r1"])

    def test_exitstack_release_error_still_releases_remaining_reader(self):
        world = self.run_pair(faults=(("reader.release.b", RuntimeError),), expected=RuntimeError)
        self.assert_clean(world)
        self.assertEqual(self.labels(world)[-4:], ["reader.release.b", "reader.release.a",
                                                  "lease.release.r0", "lease.release.r1"])

    def test_old_restore_failure_releases_twice_and_cleans(self):
        for kind in (RuntimeError, KeyboardInterrupt):
            with self.subTest(kind=kind):
                world = self.run_pair(faults=(("impl", kind),), expected=kind)
                self.assert_clean(world)
                self.assert_clean(NS(batch=world.seen[0]))
                self.assertEqual(self.labels(world)[-4:], ["lease.release.r0", "lease.release.r1"] * 2)

    def test_release_failure_replaces_error_and_outer_finally_cleans(self):
        for stage in (None, "impl", "store.ready"):
            for rid in ("r0", "r1"):
                with self.subTest(stage=stage, rid=rid):
                    faults = (() if stage is None else ((stage, ValueError),))
                    world = self.run_pair(faults=(*faults, (f"lease.release.{rid}", RuntimeError)),
                                          expected=RuntimeError)
                    self.assert_clean(world)
                    if world.seen:
                        self.assertIsNotNone(world.seen[0].convreplay_restore_endpoints)
                    self.assertEqual(self.labels(world).count(f"lease.release.{rid}"),
                                     1 if stage == "store.ready" else 2)

    def test_no_store_uses_original_including_early_return_and_release_error(self):
        for mode in ("absent", "none"):
            for endpoints in (MISSING, None, (), (11, 22)):
                with self.subTest(mode=mode, endpoints=endpoints):
                    world = self.run_pair(mode=mode, endpoints=endpoints)
                    self.assertIs(world.seen[0], world.batch)
                    self.assertNotIn("store.restore", self.labels(world))
                    if endpoints is not MISSING and endpoints:
                        self.assert_clean(world)
                    else:
                        self.assertEqual(world.batch.convreplay_restore_groups, world.original_groups)
            for stage in ("impl", "lease.release.r0"):
                world = self.run_pair(mode=mode, faults=((stage, RuntimeError),), expected=RuntimeError)
                if stage == "impl":
                    self.assert_clean(world)
                else:
                    self.assertIs(world.batch.convreplay_restore_endpoints, world.original_endpoints)


if __name__ == "__main__":
    unittest.main()
