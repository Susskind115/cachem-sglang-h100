"""U4 CPU lifecycle contract: pinned real bodies/wrappers, boundary fakes only.

Run: python -B codex_coding/src/v0.1.20.66/test_publication_entry_contract.py -v
Missing core helpers fail explicitly. No serving imports, GPU work or timing.
Does not validate store internals, real radix insertion/split, or concurrency.
"""

import __future__
import ast
import copy
from pathlib import Path
import subprocess
import sys
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "main_lib/sglang"
BASE = "2a1466ad0"
RUNTIME = "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
SUPPORT = "experimental/deferix/integration/u2_leases/support/codex_coding/src/"
PAYLOAD = ("experimental/deferix/checkpoints/v0.1.20.66-deferix-selected-pre-rebind/"
           "payload/codex_coding/src/")
PAIRS = dict(register_tree_spans_for_request="_register_runtime_tree_spans",
             finish_state_installs="_finish_runtime_state_installs",
             reset_runtime_state="_reset_runtime_state")
HOOKS = ("on_full_factor_insert_result", "on_full_factor_node_split")
MARKER = object()


def pinned(path):
    return subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=CORE,
                          check=True, capture_output=True, text=True).stdout


def extract(source, names, owner=False):
    tree = ast.parse(source)
    nodes = next(n.body for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "ReplaySSMConvReplayRuntimeManager") if owner else ast.walk(tree)
    return {n.name: n for n in nodes
            if isinstance(n, ast.FunctionDef) and n.name in names}


def compile_nodes(nodes, **namespace):
    module = ast.Module(body=copy.deepcopy(list(nodes)), type_ignores=[])
    exec(compile(module, "<publication-contract>", "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace


class Store:
    def __init__(self, world, native=False, finish=True, split=True):
        self.runtime = world.runtime
        self.requires_native_insert_result = native
        for name in ("publish", "publish_from_insert", "clear", "finish", "on_node_split"):
            if (name == "finish" and not finish) or (name == "on_node_split" and not split):
                continue
            setattr(self, name, lambda *args, name=name: world.hit("store." + name, *args))

    def __bool__(self):
        return False


class World:
    def __init__(self, suite, old=False, mode="normal", store="legacy", fault=None,
                 marker=False):
        self.log, self.fault = [], fault
        self.runtime = NS()
        self.tree, self.tokens, self.result = NS(), [1, 2], NS(prefix_len=2)
        self.parent, self.child = NS(), NS()
        self.request = NS(rid="r", extra_key=None, sampling_params=NS(custom_params={}))
        self.labels = [(self.tree, "tree"), (self.tokens, "tokens"),
                       (self.result, "insert-result"), (self.request, "request"),
                       (self.parent, "parent"), (self.child, "child")]
        runtime = self.runtime
        runtime._online_planner = object() if mode == "state" else None
        runtime._register_tree_states_for_request = lambda *a, **kw: self.hit(
            "state.publish", *a, kw.get("insert_result"))
        runtime._register_online_factor_spans = lambda *a: self.hit("factor.publish", *a)
        runtime._runtime_plan_catalog = NS(plans={None: NS(factors=[NS(source=0, stop=2)])})
        runtime._factors, runtime._state_replica_refs = {}, {}
        runtime._route_key = lambda group, endpoint: (group, endpoint)
        if mode == "invalid":
            self.request.sampling_params.custom_params = None
        if mode == "no_plan":
            runtime._runtime_plan_catalog.plans.clear()
        if mode == "no_factors":
            runtime._runtime_plan_catalog.plans[None].factors.clear()
        for name in ("factor", "state"):
            transition = NS(entries={})
            for method in ("cancel_owner", "settle_released", "settle", "retire"):
                setattr(transition, method, lambda *a, tag=name + "." + method: self.hit(tag, *a))
            setattr(runtime, "_" + name + "_transition", transition)
        if mode != "transition":
            runtime._factor_transition = None
        runtime._pending_graph_installs = mode == "pending"
        runtime._active_route_leases = mode == "readers"
        if mode == "async":
            runtime._online_planner = NS(async_planning=True,
                                        invalidate_async=lambda: self.hit("async.invalidate"))
        runtime._async_worker = NS(clear_pending=lambda: self.hit("async.clear"))
        for name in ("states", "state_prefix_identities", "state_prefix_targets",
                     "state_ready_events", "materialized_entries_by_route",
                     "tree_registered_factor_routes", "tree_registered_state_routes",
                     "group_access"):
            setattr(runtime, "_" + name, NS(clear=lambda tag=name: self.hit(tag + ".clear")))
        runtime._native_state = NS(reset=lambda: self.hit("native.reset"))
        runtime.materialized_state_pool = NS(clear=lambda: self.hit("pool.clear"))
        runtime.endpoint_catalog = NS(clear=lambda: self.hit("catalog.clear"))
        runtime._staging_warmed = True
        self.store = Store(self, native=store == "native", finish=store != "no_finish",
                           split=store != "no_split")
        if store == "foreign":
            self.store.runtime = NS()
        if store != "absent":
            runtime._full_factor_store = None if store == "none" else self.store
        namespace = dict(logger=NS(info=lambda *a: None))
        functions = compile_nodes((suite.old if old else suite.current).values(), **namespace)
        for public, helper in PAIRS.items():
            body = functions.get(public if old else helper)
            if body is None:
                continue

            def observed(rt, *args, body=body, tag=public, **kwargs):
                extra = (kwargs.get("insert_result"),) if tag == "register_tree_spans_for_request" else ()
                self.hit(tag + ".begin", *args, *extra)
                result = body(rt, *args, **kwargs)
                self.hit(tag + ".end")
                return MARKER if marker else result

            setattr(runtime, helper, MethodType(observed, runtime))
            if old:
                wrapper_name = {"register_tree_spans_for_request": "publish",
                                "finish_state_installs": "finish", "reset_runtime_state": "clear"}[public]
                ns = dict(STORE=self.store, full=NS(STORE=self.store),
                          publish_original=observed, original_finish=observed, clear_original=observed)
                entry = compile_nodes([suite.wrappers[wrapper_name]], **ns)[wrapper_name]
            else:
                entry = functions[public]
            setattr(runtime, public, MethodType(entry, runtime))
        for name, wrapper in zip(HOOKS, ("inserted", "split")):
            entry = compile_nodes([suite.wrappers[wrapper]], full=NS(STORE=self.store),
                                  base=NS(full=NS(STORE=self.store)))[wrapper] if old else functions.get(name)
            if entry is not None:
                setattr(runtime, name, MethodType(entry, runtime))

    def hit(self, tag, *args):
        self.log.append((tag, tuple(next((label for obj, label in self.labels if a is obj), a)
                                    for a in args)))
        if self.fault and tag == self.fault[0]:
            raise self.fault[1]

    def run(self, operation, result=None):
        args = {"register_tree_spans_for_request": (self.tree, self.request, self.tokens),
                "finish_state_installs": ("r",), "reset_runtime_state": (),
                HOOKS[0]: (self.tree, self.request, self.tokens, self.result if result is None else result),
                HOOKS[1]: (self.parent, self.child)}[operation]
        module = "sglang.srt.mem_cache.radix_cache"
        with patch.dict(sys.modules, {module: NS(RadixKey=lambda *a: a)}):
            try:
                value = getattr(self.runtime, operation)(*args)
                return self.log, ("return", value), self.runtime._staging_warmed
            except Exception as error:
                return self.log, ("raise", type(error), str(error),
                                  self.fault is not None and error is self.fault[1]), self.runtime._staging_warmed


class PublicationEntryContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = extract(pinned(RUNTIME), PAIRS, owner=True)
        cls.current = extract((CORE / RUNTIME).read_text(),
                              (*PAIRS, *PAIRS.values(), *HOOKS), owner=True)
        cls.wrappers = {}
        for path, names in ((SUPPORT + "v0.1.20.61/launch_full_factor.py", ("publish", "clear")),
                            (PAYLOAD + "v0.1.20.62/launch_toolmind_paged_full.py", ("finish",)),
                            (PAYLOAD + "v0.1.20.62/launch_tree_factor.py", ("split",))):
            cls.wrappers.update(extract(pinned(path), names))
        native = ("experimental/deferix/checkpoints/v0.1.20.66-deferix-selected-pre-rebind/"
                  "payload/codex_coding/src/v0.1.20.65/launch_native_information_reuse.py")
        cls.wrappers.update(extract(pinned(native), ("inserted",)))
        if set(cls.wrappers) != {"publish", "clear", "finish", "split", "inserted"}:
            raise AssertionError("Missing pinned lifecycle wrapper")

    def require_core(self):
        missing = set((*PAIRS, *PAIRS.values(), *HOOKS)) - self.current.keys()
        self.assertFalse(missing, f"Core not synchronized: missing {sorted(missing)}")

    def compare(self, operation, **options):
        self.require_core()
        old, new = World(self, old=True, **options), World(self, **options)
        expected, actual = old.run(operation), new.run(operation)
        self.assertEqual(actual, expected)
        return new, actual

    def test_original_bodies_preserved(self):
        self.require_core()
        for public, helper in PAIRS.items():
            with self.subTest(public=public):
                original = copy.deepcopy(self.old[public])
                original.name = helper
                self.assertEqual(ast.dump(original), ast.dump(self.current[helper]))

    def test_legacy_oracle_early_return_still_publishes(self):
        for mode in ("invalid", "no_plan", "no_factors", "transition", "state", "normal"):
            with self.subTest(mode=mode):
                world = World(self, old=True, mode=mode)
                log, outcome, _ = world.run("register_tree_spans_for_request")
                self.assertEqual(outcome, ("return", None))
                self.assertEqual(log[-1], ("store.publish", ("tree", "request", "tokens")))

    def test_register_early_normal_and_exceptions(self):
        self.require_core()
        for mode in ("invalid", "no_plan", "no_factors", "transition", "state", "normal"):
            for store in ("legacy", "native"):
                with self.subTest(mode=mode, store=store):
                    self.compare("register_tree_spans_for_request", mode=mode, store=store)
        for mode, tag in (("state", "state.publish"), ("transition", "factor.publish"),
                          ("normal", "store.publish")):
            with self.subTest(fault=tag):
                self.compare("register_tree_spans_for_request", mode=mode,
                             fault=(tag, RuntimeError(tag)))

    def test_finish_and_reset_order_returns_and_exceptions(self):
        self.require_core()
        for operation, modes, faults in (
            ("finish_state_installs", ("normal", "transition"),
             ("factor.cancel_owner", "factor.settle_released", "state.cancel_owner",
              "state.settle", "store.finish")),
            ("reset_runtime_state", ("normal", "pending", "readers", "async", "transition"),
             ("async.invalidate", "async.clear", "states.clear", "native.reset",
              "pool.clear", "catalog.clear", "store.clear"))):
            for mode in modes:
                with self.subTest(operation=operation, mode=mode):
                    self.compare(operation, mode=mode)
            for tag in faults:
                with self.subTest(operation=operation, fault=tag):
                    mode = "async" if tag.startswith("async.") else "transition"
                    self.compare(operation, mode=mode, fault=(tag, ValueError(tag)))
            world, (_, outcome, _) = self.compare(operation, marker=True)
            self.assertIs(outcome[1], MARKER if operation == "finish_state_installs" else None)

    def test_absent_store_and_optional_capabilities(self):
        self.require_core()
        for store in ("absent", "none", "no_finish"):
            for operation in PAIRS:
                with self.subTest(store=store, operation=operation):
                    old, new = World(self, old=True), World(self, store=store)
                    log, outcome, warmed = new.run(operation)
                    ref_log, ref_outcome, ref_warmed = old.run(operation)
                    remove = store != "no_finish" or operation == "finish_state_installs"
                    expected = [row for row in ref_log if not (remove and row[0].startswith("store."))]
                    self.assertEqual((log, outcome, warmed), (expected, ref_outcome, ref_warmed))

    def test_insert_split_identity_runtime_gates_and_native_single_publish(self):
        self.require_core()
        for hook in HOOKS:
            for store in ("native", "foreign", "absent", "none", "legacy", "no_split"):
                with self.subTest(hook=hook, store=store):
                    world = World(self, store=store)
                    log, outcome, _ = world.run(hook)
                    allowed = store not in ("foreign", "absent", "none")
                    allowed &= store == "native" if hook == HOOKS[0] else store != "no_split"
                    self.assertEqual(outcome, ("return", None))
                    if allowed:
                        reference = World(self, old=True, store=store).run(hook)
                        self.assertEqual((log, outcome), reference[:2])
                    else:
                        self.assertEqual(log, [])
        world = World(self, store="native", mode="state")
        with patch.dict(sys.modules, {"sglang.srt.mem_cache.radix_cache": NS(RadixKey=lambda *a: a)}):
            world.runtime.register_tree_spans_for_request(
                world.tree, world.request, world.tokens, insert_result=world.result)
        self.assertIn(("state.publish", ("tree", "request", "tokens", "insert-result")), world.log)
        for result in (world.result, NS(prefix_len=2)):
            world.run(HOOKS[0], result=result)
            self.assertIs(world.log[-1][1][-1], "insert-result" if result is world.result else result)
        self.assertEqual(sum(tag == "store.publish" for tag, _ in world.log), 0)
        self.assertEqual(sum(tag == "store.publish_from_insert" for tag, _ in world.log), 2)
        for hook, tag in ((HOOKS[0], "store.publish_from_insert"), (HOOKS[1], "store.on_node_split")):
            self.compare(hook, store="native", fault=(tag, RuntimeError(tag)))


if __name__ == "__main__":
    unittest.main()
