"""CPU-only U2 differential contract; run after the core helpers are synchronized.

Run: python -B codex_coding/src/v0.1.20.66/test_lease_entry_contract.py -v
Only selected AST functions execute: no SGLang imports, GPU, or server startup.
The oracle is the pinned old runtime body plus its real old launcher wrappers.
"""

import ast
import copy
import __future__
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
import unittest


ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "main_lib/sglang"
BASE = "87d96fc5a14e8e05a97cbc4cad665668f3a63f53"
RUNTIME = "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
LAUNCHER = (
    "experimental/deferix/integration/u1_prepare/support/"
    "codex_coding/src/v0.1.20.61/launch_full_factor.py"
)
ENTRY = ("acquire_route_lease", "release_route_lease")
HELPERS = ("_acquire_runtime_lease", "_release_runtime_lease")


def pinned(path):
    return subprocess.run(
        ["git", "show", f"{BASE}:{path}"], cwd=CORE,
        check=True, capture_output=True, text=True,
    ).stdout


def methods(source, names):
    tree = ast.parse(source)
    owners = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
              and any(isinstance(item, ast.FunctionDef) and item.name == ENTRY[0]
                      for item in node.body)]
    if len(owners) != 1:
        raise AssertionError("Expected one runtime class owning acquire_route_lease")
    found = {node.name: node for node in owners[0].body
             if isinstance(node, ast.FunctionDef) and node.name in names}
    missing = set(names) - found.keys()
    if missing:
        raise RuntimeError(f"Core not synchronized; missing helpers: {sorted(missing)}")
    return found


def functions(nodes, namespace=None):
    namespace = {} if namespace is None else namespace
    module = ast.Module(body=copy.deepcopy(list(nodes)), type_ignores=[])
    exec(compile(module, "<lease-contract-extracted>", "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def observed(fn, label):
    def call(runtime, *args, **kwargs):
        runtime.log.append((label, *args, *kwargs.values()))
        return fn(runtime, *args, **kwargs)
    return call


class Pool:
    def __init__(self, world, name):
        self.world, self.name, self.refs = world, name, {}

    def acquire(self, ref):
        self.world.call(f"{self.name}.acquire", ref.name)
        self.refs[ref.name] = self.refs.get(ref.name, 0) + 1

    def release_reader(self, ref):
        self.world.call(f"{self.name}.release", ref.name)
        assert self.refs.get(ref.name, 0) > 0, "reader underflow"
        self.refs[ref.name] -= 1


class Store:
    def __init__(self, world, owned, result):
        self.world, self.owned, self.result = world, owned, result
        self.leases = set()

    def __bool__(self):
        # A present store must be selected even when it is falsey.
        return False

    def owns(self, group):
        self.world.call("store.owns", group)
        return self.owned

    def acquire(self, rid, group, endpoint):
        self.world.call("store.acquire", rid, group, endpoint)
        if self.result:
            self.leases.add(rid)
        return self.result

    def release(self, rid):
        self.world.call("store.release", rid)
        self.leases.discard(rid)


class World:
    def __init__(self, cls, mode="store", owned=False, result=True,
                 factor=True, state=True, transition=None, ticket="ready",
                 factor_phase="ready", factor_transition=False):
        self.log, self.faults = [], {}
        self.factor_pool, self.state_pool = Pool(self, "factor"), Pool(self, "state")
        self.store = Store(self, owned, result) if mode == "store" else None
        runtime = self.runtime = cls()
        runtime.log = self.log
        runtime._route_key = lambda group, end: (group, end)
        runtime._active_route_leases = {}
        runtime._factors, runtime._state_replica_refs = {}, {}
        runtime.materialized_state_pool = self.state_pool
        if mode != "absent":
            runtime._full_factor_store = self.store
        if factor:
            ref = NS(name="factor-ref", source=NS(token_length=4))
            runtime._factors[("g", 8)] = NS(
                pool=self.factor_pool, ref=ref, phase=factor_phase)
        if state:
            for end in (4, 8):
                runtime._state_replica_refs[("g", end)] = NS(name=f"state-{end}")
        if transition is not None:
            entries = {} if ticket == "missing" else {("g", 4): NS(phase=ticket)}
            if transition != "missing":
                entries[("g", 8)] = NS(phase=transition)
            runtime._state_transition = NS(
                entries=entries, settle=lambda: self.call("state.settle"))
        if factor_transition:
            runtime._factor_transition = NS(
                settle_released=lambda: self.call("factor.settle"))
            runtime._factor_binding_waiters = ()

    def call(self, label, *args):
        self.log.append((label, *args))
        if label in self.faults:
            raise self.faults[label]

    def snapshot(self):
        active = {rid: tuple(getattr(value, "name", None) for value in lease)
                  for rid, lease in self.runtime._active_route_leases.items()}
        return (list(self.log), dict(self.factor_pool.refs), dict(self.state_pool.refs),
                active, set(self.store.leases) if self.store is not None else None)


class LeaseEntryContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = methods(pinned(RUNTIME), ENTRY)
        cls.new = methods((CORE / RUNTIME).read_text(), (*ENTRY, *HELPERS))
        launcher = ast.parse(pinned(LAUNCHER))
        wrappers = [node for node in launcher.body
                    if isinstance(node, ast.FunctionDef) and node.name in ("acquire", "release")]
        if {node.name for node in wrappers} != {"acquire", "release"}:
            raise AssertionError("Pinned launcher wrappers missing")
        old_ns = functions(cls.old.values())
        new_ns = functions(cls.new.values())
        cls.candidate = type("Candidate", (), {name: new_ns[name] for name in (*ENTRY, *HELPERS)})
        for entry, helper in zip(ENTRY, HELPERS):
            setattr(cls.candidate, helper, observed(new_ns[helper], f"runtime.{entry}"))
        cls.old_ns, cls.wrappers = old_ns, wrappers

    def pair(self, **options):
        new = World(self.candidate, **options)
        old_cls = type("Reference", (), {})
        old = World(old_cls, **options)
        original = {name: observed(self.old_ns[name], f"runtime.{name}") for name in ENTRY}
        ns = functions(self.wrappers, {
            "STORE": old.store, "acquire_original": original[ENTRY[0]],
            "release_original": original[ENTRY[1]],
        })
        for name, wrapper in zip(ENTRY, ("acquire", "release")):
            setattr(old_cls, name, ns[wrapper] if old.store is not None else original[name])
        return old, new

    def step(self, pair, method, *args, expected=None, error=None):
        outcomes = []
        for world in pair:
            if error:
                world.faults[error] = RuntimeError(error)
            try:
                value = getattr(world.runtime, method)(*args)
            except RuntimeError as exc:
                self.assertIs(exc, world.faults.get(error), "Exception identity changed")
                outcomes.append((type(exc), str(exc)))
            else:
                self.assertIsNone(error, "Expected exception was swallowed")
                self.assertIs(value, expected)
                outcomes.append(value)
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(pair[0].snapshot(), pair[1].snapshot())
        return pair[1]

    def acquire(self, pair, **kwargs):
        return self.step(pair, ENTRY[0], "rid", "g", 8, **kwargs)

    def release(self, pair, rid="rid", **kwargs):
        return self.step(pair, ENTRY[1], rid, **kwargs)

    def test_business_ast_and_signature_unchanged(self):
        for entry, helper in zip(ENTRY, HELPERS):
            with self.subTest(helper=helper):
                self.assertEqual(ast.dump(self.old[entry].args), ast.dump(self.new[helper].args))
                self.assertEqual([ast.dump(node) for node in self.old[entry].body],
                                 [ast.dump(node) for node in self.new[helper].body])
                self.assertEqual(ast.dump(self.old[entry].returns),
                                 ast.dump(self.new[helper].returns))

    def test_owned_dispatch_including_false_without_fallback(self):
        for result in (True, False):
            with self.subTest(result=result):
                pair = self.pair(owned=True, result=result)
                world = self.acquire(pair, expected=result)
                self.assertEqual(world.log, [("store.owns", "g"),
                                            ("store.acquire", "rid", "g", 8)])
                self.assertEqual(world.runtime._active_route_leases, {})
                self.assertEqual(world.factor_pool.refs, {})
                self.release(pair)
                self.assertEqual(world.log[-2:], [("store.release", "rid"),
                                                  ("runtime.release_route_lease", "rid")])

    def test_builtin_dispatch_and_no_store(self):
        for mode in ("store", "absent", "none"):
            with self.subTest(mode=mode):
                pair = self.pair(mode=mode)
                world = self.acquire(pair, expected=True)
                self.assertEqual(world.snapshot()[3], {
                    "rid": ("factor", "factor-ref", "state-4")})
                self.assertEqual(world.factor_pool.refs, {"factor-ref": 1})
                self.release(pair)
                self.assertEqual(world.runtime._active_route_leases, {})
                self.assertEqual(world.factor_pool.refs, {"factor-ref": 0})
                self.assertEqual(world.state_pool.refs, {"state-4": 0})

    def test_store_acquire_exceptions(self):
        for error in ("store.owns", "store.acquire"):
            with self.subTest(error=error):
                pair = self.pair(owned=True)
                world = self.acquire(pair, error=error)
                self.assertFalse(any(row[0].startswith("runtime.") for row in world.log))
                self.assertEqual(world.runtime._active_route_leases, {})
                self.assertEqual(world.factor_pool.refs, {})

    def test_repeated_request_ids(self):
        for owned in (False, True):
            with self.subTest(owned=owned):
                pair = self.pair(owned=owned)
                self.acquire(pair, expected=True)
                world = self.acquire(pair, expected=True)
                self.assertEqual(world.factor_pool.refs, {} if owned else {"factor-ref": 1})
                self.assertEqual(sum(row[0] == "store.acquire" for row in world.log),
                                 2 if owned else 0)
                self.release(pair)
                self.release(pair)
                self.assertEqual(world.runtime._active_route_leases, {})

    def test_owned_dispatch_precedes_existing_builtin_request(self):
        pair = self.pair()
        self.acquire(pair, expected=True)
        for world in pair:
            world.store.owned, world.store.result = True, False
        world = self.acquire(pair, expected=False)
        self.assertEqual(world.factor_pool.refs, {"factor-ref": 1})
        self.assertIn("rid", world.runtime._active_route_leases)
        self.release(pair)

    def test_release_order_unknown_request_and_settlement(self):
        pair = self.pair(transition="pending", factor_transition=True)
        self.acquire(pair, expected=True)
        world = self.release(pair)
        self.assertEqual(world.log[-6:], [
            ("store.release", "rid"), ("runtime.release_route_lease", "rid"),
            ("factor.release", "factor-ref"), ("state.release", "state-4"),
            ("factor.settle",), ("state.settle",)])
        self.release(pair, "unknown")
        self.assertEqual(world.log[-2:], [("store.release", "unknown"),
                                          ("runtime.release_route_lease", "unknown")])

    def test_builtin_acquire_failure_and_reader_rollback(self):
        for error in ("factor.acquire", "state.acquire"):
            with self.subTest(error=error):
                pair = self.pair()
                world = self.acquire(pair, error=error)
                self.assertEqual(world.runtime._active_route_leases, {})
                self.assertFalse(world.store.leases)
                self.assertEqual(world.state_pool.refs, {})
                self.assertEqual(world.factor_pool.refs,
                                 {"factor-ref": 0} if error == "state.acquire" else {})
                if error == "state.acquire":
                    self.assertEqual(world.log[-3:], [("factor.acquire", "factor-ref"),
                        ("state.acquire", "state-4"), ("factor.release", "factor-ref")])

    def test_release_exception_propagation(self):
        for error in ("store.release", "factor.release", "state.release",
                      "factor.settle", "state.settle"):
            with self.subTest(error=error):
                pair = self.pair(transition="pending", factor_transition=True)
                self.acquire(pair, expected=True)
                world = self.release(pair, error=error)
                self.assertEqual(world.log[-1][0], error)
                self.assertEqual(bool(world.runtime._active_route_leases),
                                 error == "store.release")

    def test_builtin_state_ready_priority_and_rejections(self):
        cases = [
            ({"transition": "ready", "factor_phase": "pending"}, True, "state-8"),
            ({"transition": "ready", "state": False}, False, None),
            ({"transition": "pending"}, True, "state-4"),
            ({"transition": "missing", "ticket": "pending"}, True, "state-4"),
            ({"transition": "missing", "ticket": "missing"}, False, None),
            ({"transition": "pending", "factor_phase": "pending"}, False, None),
            ({"transition": "pending", "factor": False}, False, None),
            ({"transition": "ready", "factor": False}, True, "state-8"),
            ({"factor": False}, True, "state-8"),
            ({"factor": False, "state": False}, False, None),
            ({"state": False}, True, None),
        ]
        for options, result, state_ref in cases:
            with self.subTest(options=options):
                pair = self.pair(**options)
                world = self.acquire(pair, expected=result)
                active = world.snapshot()[3]
                self.assertEqual("rid" in active, result)
                if result:
                    self.assertEqual(active["rid"][2], state_ref)
                if state_ref == "state-8":
                    self.assertEqual(world.factor_pool.refs, {})
                self.release(pair)


if __name__ == "__main__":
    unittest.main()
