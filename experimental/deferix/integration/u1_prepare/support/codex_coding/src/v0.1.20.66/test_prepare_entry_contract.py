"""CPU-only prepare wiring differential; no SGLang import or performance claim.

Run: python -B codex_coding/src/v0.1.20.66/test_prepare_entry_contract.py -v
"""

import ast
import copy
import subprocess
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace


ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT / "main_lib/sglang"
RUNTIME_PATH = "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
OLD_COMMIT = "18de4791e2c6a660bc4fb44e5bf43a8c8bdc5a9b"
LAUNCHER_PATH = Path("codex_coding/src/v0.1.20.61/launch_full_factor.py")
FROZEN = (
    REPO
    / "experimental/deferix/checkpoints/v0.1.20.66-deferix-selected-pre-rebind"
    / "payload"
    / LAUNCHER_PATH
)
CAPTURE_KEYS = (
    "convreplay_capture_endpoint",
    "convreplay_capture_group",
    "convreplay_multi_state_captures",
    "convreplay_kv_keep_end",
)


def find_function(tree, name):
    matches = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"Expected one {name}, found {len(matches)}; "
            "the main-agent prepare entry/init edits may not be in place"
        )
    return matches[0]


def load_function(node, namespace):
    # Postponed annotations avoid importing runtime dependencies.
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[
            ast.alias(name="annotations")
        ], level=0), copy.deepcopy(node)],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), "<prepare-contract>", "exec"), namespace)
    return namespace[node.name]


def body_ast(node):
    return ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False)


class Transition:
    """Only the reserve protocol consumed by the extracted State method."""

    def __init__(self, runtime, case):
        self.runtime = runtime
        group, boundary = case.get("route", ("g", 64))
        identity = (-1,) if case.get("wrong_identity") else tuple(range(boundary))
        self.desired = {(group, boundary): identity}
        self.case = case

    def retarget_desired(self, route, capture_route, identity):
        self.runtime.events.append(("retarget", route, capture_route, identity))
        if self.case.get("retarget_rejected"):
            return False
        self.desired.pop(route)
        self.desired[capture_route] = identity
        return True

    def reserve(self, route, identity, rid):
        self.runtime.events.append(("reserve", route, identity, rid))
        if self.case.get("reserve_exception"):
            raise self.runtime.state_error
        if self.case.get("reserve_failure"):
            return None
        return SimpleNamespace(ref=("ref", route, rid))


class Store:
    def __init__(self, runtime, failure=False):
        self.runtime = runtime
        self.failure = failure
        self.calls = []
        self.seen = []

    def prepare(self, requests):
        self.calls.append(requests)
        snapshot = copy.deepcopy([request.sampling_params.custom_params for request in requests])
        self.seen.append(snapshot)
        self.runtime.events.append(("factor", snapshot))
        if self.failure:
            raise self.runtime.factor_error
        return "factor-return-must-not-escape"


def fixture(case):
    runtime = SimpleNamespace(
        events=[],
        state_error=RuntimeError("state failed"),
        factor_error=ValueError("factor failed"),
        model_runner=SimpleNamespace(server_args=SimpleNamespace(
            convreplay_multi_state_capture_kmax=2,
            mamba_cache_chunk_size=64,
            convreplay_state_capture=case.get("capture_policy", "exact"),
        )),
        _runtime_plan_catalog=SimpleNamespace(plans={}),
        _factor_transition=None,
        _state_replica_refs={},
        _state_prefix_identities={},
    )
    transition = Transition(runtime, case)

    def get_transition():
        runtime.events.append(("state",))
        if case.get("state_exception"):
            raise runtime.state_error
        return None if case.get("transition_none") else transition

    runtime._get_state_transition = get_transition
    custom = {key: "stale" for key in CAPTURE_KEYS}
    custom["convreplay_online_group"] = "g"
    if case.get("disabled"):
        custom["convreplay_disable_online_observation"] = True
    requests = [] if case.get("empty") else [SimpleNamespace(
        rid="r0",
        sampling_params=SimpleNamespace(custom_params=custom),
        prefix_indices=[],
        extend_range=SimpleNamespace(length=128),
        origin_input_ids=list(range(128)),
    )]
    return runtime, requests


class PrepareEntryContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_source = subprocess.run(
            ["git", "show", f"{OLD_COMMIT}:{RUNTIME_PATH}"],
            cwd=REPO, check=True, capture_output=True, text=True,
        ).stdout
        cls.old_state_node = find_function(ast.parse(old_source), "prepare_state_only_batch")
        frozen_lines = FROZEN.read_text().splitlines(keepends=True)
        cls.old_wrapper_node = find_function(
            ast.parse("".join(frozen_lines[104:113])), "prepare"
        )
        cls.old_init_node = find_function(
            ast.parse("".join(frozen_lines[25:50])), "init"
        )
        # Parse source without executing module imports or any GPU/server setup.
        runtime_tree = ast.parse((REPO / RUNTIME_PATH).read_text())
        cls.entry_node = find_function(runtime_tree, "prepare_state_only_batch")
        cls.state_node = find_function(runtime_tree, "_prepare_state_capture_batch")
        cls.launcher_tree = ast.parse((ROOT / LAUNCHER_PATH).read_text())
        cls.init_node = find_function(cls.launcher_tree, "init")

    def make_runtime(self, case, old=False, store_mode="attached"):
        runtime, requests = fixture(case)
        namespace = {"_token_prefix_identity": tuple}
        state = load_function(self.old_state_node if old else self.state_node, namespace)
        store = Store(runtime, failure=case.get("factor_exception", False))
        if old:
            if store_mode == "attached":
                entry = load_function(self.old_wrapper_node, {
                    "prepare_original": state, "STORE": store,
                })
            else:
                # FullFactor off had no launcher wrapper in the old deployment.
                entry = state
        else:
            runtime._prepare_state_capture_batch = MethodType(state, runtime)
            entry = load_function(self.entry_node, namespace)
            if store_mode != "absent":
                runtime._full_factor_store = store if store_mode == "attached" else None
        runtime.prepare_state_only_batch = MethodType(entry, runtime)
        return runtime, requests, store

    def observe(self, runtime, requests):
        try:
            result = runtime.prepare_state_only_batch(requests)
        except (RuntimeError, ValueError) as error:
            self.assertIs(error, runtime.state_error if isinstance(error, RuntimeError)
                          else runtime.factor_error)
            result = (type(error).__name__, str(error))
        return (
            result, runtime.events,
            [request.sampling_params.custom_params for request in requests],
            runtime._state_replica_refs, runtime._state_prefix_identities,
        )

    def test_state_business_body_ast_unchanged(self):
        self.assertEqual(body_ast(self.old_state_node), body_ast(self.state_node))
        self.assertEqual(ast.dump(self.old_state_node.args), ast.dump(self.state_node.args))

    def test_leftsnap_retarget_differential(self):
        for rejected in (False, True):
            with self.subTest(retarget_rejected=rejected):
                case = {"capture_policy": "leftsnap", "route": ("g", 80),
                        "retarget_rejected": rejected}
                old, old_requests, old_store = self.make_runtime(case, old=True)
                new, new_requests, new_store = self.make_runtime(case)
                self.assertEqual(self.observe(old, old_requests), self.observe(new, new_requests))
                for runtime, requests, store in ((old, old_requests, old_store),
                                                  (new, new_requests, new_store)):
                    self.assertEqual([event[0] for event in runtime.events],
                                     ["state", "retarget"] + ([] if rejected else ["reserve"]) + ["factor"])
                    self.assertEqual(runtime.events[1],
                                     ("retarget", ("g", 80), ("g", 64), tuple(range(64))))
                    self.assertEqual(len(store.calls), 1)
                    self.assertIs(store.calls[0], requests)
                    expected = {"convreplay_online_group": "g"}
                    if not rejected:
                        expected.update(convreplay_kv_keep_end=64,
                                        convreplay_multi_state_captures=[{"group": "g", "boundary": 64}])
                    self.assertEqual(store.seen, [[expected]])
                    self.assertEqual(list(runtime._state_replica_refs), [] if rejected else [("g", 64)])
                    self.assertEqual(runtime._state_prefix_identities,
                                     {} if rejected else {("g", 64): tuple(range(64))})

    def test_real_state_and_wrapper_differential(self):
        cases = {
            "normal": {},
            "transition_none": {"transition_none": True},
            "empty": {"empty": True},
            "disabled": {"disabled": True},
            "route_group": {"route": ("other", 64)},
            "route_interval": {"route": ("g", 192)},
            "route_alignment": {"route": ("g", 32)},
            "route_identity": {"wrong_identity": True},
            "reserve_failure": {"reserve_failure": True},
            "state_exception": {"state_exception": True},
            "reserve_exception": {"reserve_exception": True},
            "factor_exception": {"factor_exception": True},
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                old, old_requests, old_store = self.make_runtime(case, old=True)
                new, new_requests, new_store = self.make_runtime(case)
                self.assertEqual(self.observe(old, old_requests), self.observe(new, new_requests))
                should_call_factor = not (case.get("state_exception") or case.get("reserve_exception"))
                self.assertEqual(len(old_store.calls), int(should_call_factor))
                self.assertEqual(len(new_store.calls), int(should_call_factor))
                self.assertEqual(new.events[0], ("state",))
                if should_call_factor:
                    self.assertIs(old_store.calls[0], old_requests)
                    self.assertIs(new_store.calls[0], new_requests)
                    self.assertEqual(new.events[-1][0], "factor")
                if name in ("normal", "factor_exception"):
                    self.assertEqual(new_store.seen[0][0], {
                        "convreplay_online_group": "g",
                        "convreplay_kv_keep_end": 64,
                        "convreplay_multi_state_captures": [{"group": "g", "boundary": 64}],
                    })
                    self.assertTrue(new._state_replica_refs)
                elif name == "transition_none":
                    self.assertEqual(new_store.seen[0][0][CAPTURE_KEYS[0]], "stale")
                elif name not in ("empty", "state_exception", "reserve_exception"):
                    self.assertFalse(new._state_replica_refs)
                    for key in CAPTURE_KEYS:
                        self.assertNotIn(key, new_store.seen[0][0])

    def test_entry_preserves_requests_identity_and_order(self):
        # Isolate dispatch identity, including the State call's argument itself.
        for state_fails in (False, True):
            with self.subTest(state_fails=state_fails):
                runtime, requests, store = self.make_runtime({})
                seen = []

                def state_capture(argument):
                    seen.append(argument)
                    runtime.events.append(("state",))
                    if state_fails:
                        raise runtime.state_error
                    argument[0].sampling_params.custom_params = {"state_marker": 1}
                    return "state-return-must-not-escape"

                runtime._prepare_state_capture_batch = state_capture
                if state_fails:
                    with self.assertRaises(RuntimeError) as caught:
                        runtime.prepare_state_only_batch(requests)
                    self.assertIs(caught.exception, runtime.state_error)
                    self.assertEqual(store.calls, [])
                else:
                    self.assertIsNone(runtime.prepare_state_only_batch(requests))
                    self.assertIs(store.calls[0], requests)
                    self.assertEqual(store.seen, [[{"state_marker": 1}]])
                    self.assertEqual([event[0] for event in runtime.events], ["state", "factor"])
                self.assertEqual(len(seen), 1)
                self.assertIs(seen[0], requests)

    def test_full_factor_off_missing_and_none(self):
        for mode in ("absent", "none"):
            with self.subTest(store=mode):
                old, old_requests, _ = self.make_runtime({}, old=True, store_mode=mode)
                new, new_requests, store = self.make_runtime({}, store_mode=mode)
                self.assertEqual(self.observe(old, old_requests), self.observe(new, new_requests))
                self.assertEqual(store.calls, [])
                self.assertTrue(new._state_replica_refs)

    def init_namespace(self, stores):
        def construct(runtime, **kwargs):
            store = Store(runtime)
            stores.append(store)
            return store

        return {
            "init_original": lambda *args, **kwargs: None,
            "SKIP_LEGACY_INSTALL": False,
            "FullFactorCache": construct,
            "capture_mapping_capacity": lambda runtime: 128,
            "os": SimpleNamespace(environ={}),
        }

    def test_init_failure_and_single_success_binding(self):
        class BindingRuntime(SimpleNamespace):
            def __setattr__(self, name, value):
                if name == "_full_factor_store":
                    self.events.append("bind")
                    self.bindings.append(value)
                super().__setattr__(name, value)

        for stage in ("core", "guard", "construct", "success"):
            for existing in (False, True):
                with self.subTest(stage=stage, existing=existing):
                    runtime = BindingRuntime(events=[], bindings=[], _online_planner=None)
                    previous, completed = object(), object()
                    if existing:
                        runtime.__dict__["_full_factor_store"] = previous
                    error = RuntimeError(stage)

                    def core_init(instance, *args, **kwargs):
                        self.assertIs(instance, runtime)
                        instance.events.append("core")
                        if stage == "core":
                            raise error

                    def construct(instance, **kwargs):
                        self.assertIs(instance, runtime)
                        self.assertEqual(instance.bindings, [])
                        instance.events.append("construct")
                        if stage == "construct":
                            raise error
                        return completed

                    namespace = self.init_namespace([])
                    namespace.update(init_original=core_init, FullFactorCache=construct,
                                     SKIP_LEGACY_INSTALL=stage == "guard", STORE=previous)
                    init = load_function(self.init_node, namespace)
                    if stage == "success":
                        init(runtime)
                        self.assertEqual(runtime.events, ["core", "construct", "bind"])
                        self.assertEqual(runtime.bindings, [completed])
                        self.assertIs(runtime._full_factor_store, completed)
                        self.assertIs(namespace["STORE"], completed)
                    else:
                        with self.assertRaises(ValueError if stage == "guard" else RuntimeError) as caught:
                            init(runtime)
                        if stage != "guard":
                            self.assertIs(caught.exception, error)
                        self.assertEqual(runtime.events, ["core"] + (["construct"] if stage == "construct" else []))
                        self.assertEqual(runtime.bindings, [])
                        self.assertIs(namespace["STORE"], previous)
                        if existing:
                            self.assertIs(runtime._full_factor_store, previous)
                        else:
                            self.assertFalse(hasattr(runtime, "_full_factor_store"))

    def test_real_init_binds_each_runtime_store(self):
        stores = []
        namespace = self.init_namespace(stores)
        init = load_function(self.init_node, namespace)
        first, first_requests, _ = self.make_runtime({})
        second, second_requests, _ = self.make_runtime({})
        init(first)
        init(second)
        self.assertIs(first._full_factor_store, stores[0])
        self.assertIs(second._full_factor_store, stores[1])
        self.assertIsNot(stores[0], stores[1])
        for runtime, requests in ((first, first_requests), (second, second_requests),
                                  (first, first_requests)):
            runtime.prepare_state_only_batch(requests)
        self.assertEqual(len(stores[0].calls), 2)
        self.assertEqual(len(stores[1].calls), 1)
        self.assertTrue(all(item is first_requests for item in stores[0].calls))
        self.assertIs(stores[1].calls[0], second_requests)

        # The frozen init/wrapper demonstrates the global-STORE cross-talk hazard.
        old_stores = []
        old_namespace = self.init_namespace(old_stores)
        old_init = load_function(self.old_init_node, old_namespace)
        old_namespace["prepare_original"] = load_function(self.old_state_node, {
            "_token_prefix_identity": tuple,
        })
        old_prepare = load_function(self.old_wrapper_node, old_namespace)
        old_first, old_requests = fixture({})
        old_second, _ = fixture({})
        old_init(old_first)
        old_init(old_second)
        old_prepare(old_first, old_requests)
        self.assertEqual(old_stores[0].calls, [])
        self.assertIs(old_stores[1].calls[0], old_requests)

    def test_launcher_removes_global_prepare_monkeypatch(self):
        for node in ast.walk(self.launcher_tree):
            if isinstance(node, ast.FunctionDef):
                self.assertNotEqual(node.name, "prepare")
            if isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "prepare_original")
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    self.assertNotEqual(ast.unparse(target), "Runtime.prepare_state_only_batch")


if __name__ == "__main__":
    unittest.main()
