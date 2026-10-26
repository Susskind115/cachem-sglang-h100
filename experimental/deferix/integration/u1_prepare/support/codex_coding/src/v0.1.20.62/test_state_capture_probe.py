"""CPU differential tests of real prepare/reserve branches, with no CUDA import."""

import ast
from contextlib import redirect_stderr
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import launch_state_capture_probe as launch
from state_capture_probe import EXPECTED_RIDS, StateCaptureProbe, TARGETS, install


ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache"
spec = importlib.util.spec_from_file_location("probe_transition_cpu", CACHE / "convreplay_plan_transition.py")
transition_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = transition_module
spec.loader.exec_module(transition_module)
StatePlanTransition = transition_module.StatePlanTransition


def prepare_function(calls):
    tree = ast.parse((CACHE / "replayssm_convreplay_runtime.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "ReplaySSMConvReplayRuntimeManager")
    node = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name == "_prepare_state_capture_batch")

    def identity(tokens):
        calls.append(("hash", len(tokens)))
        return f"identity:{len(tokens)}"

    namespace = dict(_token_prefix_identity=identity)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(CACHE / "replayssm_convreplay_runtime.py"),
                 "exec"), namespace)
    return namespace["_prepare_state_capture_batch"]


class Pool:
    def __init__(self, calls, *, capacity=272, free=272, failures=0):
        self.calls, self.capacity, self.free = calls, capacity, free
        self.failures, self.serial = failures, 0

    def available_size(self):
        self.calls.append("available_size")
        return self.free

    def reserve(self):
        self.calls.append("allocate")
        if self.failures or self.free == 0:
            self.failures = max(0, self.failures - 1)
            return None
        self.serial += 1
        self.free -= 1
        return NS(slot_id=self.serial, generation=7)

    def ref_counts(self, ref):
        self.calls.append(("ref_counts", ref.slot_id))
        return 0, 0

    def discard_reserved(self, ref):
        self.calls.append(("discard", ref.slot_id))
        self.free += 1

    release_cache = discard_reserved


def transition(calls, **pool_options):
    class TracedTransition(StatePlanTransition):
        def settle(self, **kwargs):
            calls.append("settle")
            return super().settle(**kwargs)

        def _record(self, action, ticket):
            calls.append(("lifecycle", action, ticket.route, ticket.owner))
            super()._record(action, ticket)

    def extra():
        calls.append("extra_units")
        return 0

    result = TracedTransition(Pool(calls, **pool_options), 272,
                             detach=lambda t: calls.append(("detach", t.route)),
                             release=lambda t: calls.append(("release", t.route)),
                             extra_units=extra, reclaim=lambda: calls.append("reclaim"))
    result.generation = 10
    return result


def request(rid="life_state_9", *, prefix=0, end=14000, length=15000, group=None, custom=None):
    values = {} if custom is None else deepcopy(custom)
    if group is not None:
        values["convreplay_online_group"] = group
    return NS(rid=rid, prefix_indices=range(prefix), extend_range=NS(length=end-prefix),
              origin_input_ids=range(length), sampling_params=NS(custom_params=values))


def runtime(calls, state, probe=None, *, kmax=4, chunk=64, policy="exact", catalog=None):
    def get_transition():
        calls.append("get_transition")
        return state

    return NS(_get_state_transition=get_transition, _state_capture_probe=probe,
              model_runner=NS(server_args=NS(convreplay_multi_state_capture_kmax=kmax,
                                            mamba_cache_chunk_size=chunk,
                                            convreplay_state_capture=policy)),
              _runtime_plan_catalog=NS(plans={} if catalog is None else catalog),
              _factor_transition=None, _state_replica_refs={}, _state_prefix_identities={})


def fixture(*, observed=True, route=None, **options):
    calls = []
    state = transition(calls)
    route = tuple(TARGETS["A"]["route"]) if route is None else route
    state.desired = {route: f"identity:{route[1]}"}
    targets = {"A": dict(route=route, rids=("life_state_9", "life_state_17"))}
    probe = StateCaptureProbe(targets=targets) if observed else None
    return calls, state, probe, runtime(calls, state, probe, **options), prepare_function(calls), route


class PrepareTests(unittest.TestCase):
    def test_empty_or_duplicate_completion_never_claims_complete_coverage(self):
        probe = StateCaptureProbe()
        self.assertFalse(probe.snapshot(payload=True)["coverage"]["target_coverage_complete"])
        calls, state, probe, rt, prepare, route = fixture()
        for rid in ("life_state_9", "life_state_17"):
            req = request(rid, group=route[0])
            prepare(rt, [req])
            probe.completed(req)
        self.assertTrue(probe.snapshot(payload=True)["coverage"]["target_coverage_complete"])
        probe.completed(req)
        payload = probe.snapshot(payload=True)
        self.assertFalse(payload["coverage"]["target_coverage_complete"])
        self.assertEqual(payload["coverage"]["duplicate_completed_rids"], ["life_state_17"])

    def decision(self, *, prefix=0, end=14000, length=15000, group=True, chunk=64,
                 kmax=4, route=None, identity=None, absent=False, disabled=False):
        calls, state, probe, rt, prepare, route = fixture(route=route, chunk=chunk, kmax=kmax)
        if identity is not None:
            state.desired[route] = identity
        if absent:
            state.desired.clear()
        req = request(prefix=prefix, end=end, length=length,
                      group=route[0] if group else None,
                      custom=dict(convreplay_disable_online_observation=disabled))
        prepare(rt, [req])
        self.assertEqual(len(probe.records), 1)
        return probe.records[0], calls, state, probe

    def test_real_first_reject_order_and_unknown_values(self):
        cases = [
            (dict(group=False, prefix=1, end=2), "GROUP", 0),
            (dict(end=8192), "INTERVAL", 0),
            (dict(prefix=13000, end=14000), "INTERVAL", 0),
            (dict(length=12000), "INTERVAL", 0),
            (dict(prefix=1), "ALIGN_REL", 0),
            (dict(route=("group", 12929), chunk=1), "ALIGN_64", 0),
            (dict(identity="mismatch"), "IDENTITY", 1),
            (dict(absent=True), "TARGET_ABSENT", 0),
            (dict(disabled=True), "OBS_DISABLED", 0),
            (dict(), "RESERVED_NEW", 1),
        ]
        for options, code, hashes in cases:
            with self.subTest(code=code, options=options):
                record, calls, _, _ = self.decision(**options)
                self.assertEqual(record["decision"]["code"], code)
                self.assertEqual(sum(isinstance(c, tuple) and c[0] == "hash" for c in calls), hashes)
                self.assertEqual(set(record), {"at", "rid", "target", "generation", "span",
                                               "scope", "used", "decision"})
                self.assertEqual(record["generation"], 10)
                if code in ("TARGET_ABSENT", "OBS_DISABLED"):
                    self.assertIsNone(record["used"])
                if code == "OBS_DISABLED":
                    self.assertIsNone(record["span"])
                    self.assertIsNone(record["scope"])
                self.assertNotIn("identity_match", record["decision"])

    def test_no_transition_covers_all_target_rows_without_inspecting_span(self):
        calls = []
        probe = StateCaptureProbe()
        reqs = [request("life_state_4"), request("life_state_9")]
        for req in reqs:
            del req.prefix_indices, req.extend_range, req.origin_input_ids
        prepare_function(calls)(runtime(calls, None, probe), reqs)
        self.assertEqual([r["decision"]["code"] for r in probe.records], ["NO_TRANSITION"] * 2)
        for row, record in enumerate(probe.records):
            self.assertEqual(record["at"], [1, row])
            self.assertTrue(all(record[name] is None for name in ("generation", "span", "scope", "used")))
        self.assertEqual(calls, ["get_transition"])

    def test_endpoints_bypass_both_alignment_and_exhausted_batch_quota(self):
        for prefix, end in ((12929, 14000), (0, 12929)):
            calls, state, probe, rt, prepare, route = fixture(route=("z", 12929), chunk=7, kmax=1)
            state.desired[("a", 448)] = "identity:448"
            req = request(prefix=prefix, end=end, group="z")
            # Use another request to consume the batch's one middle slot.
            first = request("filler", prefix=0, end=896, length=896, group="a")
            prepare(rt, [first, req])
            record = probe.records[0]
            self.assertEqual(record["used"], 1)
            self.assertEqual(record["decision"]["code"], "RESERVED_NEW")
            self.assertNotIn("convreplay_multi_state_captures", req.sampling_params.custom_params)

    def test_batch_shared_kmax_and_legacy_per_request_quota(self):
        for kmax in (1, 0):
            calls, state, probe, rt, prepare, route = fixture(route=("online-frontier-z", 128), kmax=kmax)
            state.desired[("online-frontier-a", 64)] = "identity:64"
            rt._runtime_plan_catalog.plans = {"online-frontier-a": None, "online-frontier-z": None}
            req = request(prefix=0, end=256)
            prepare(rt, [req])
            record = probe.records[0]
            self.assertEqual(record["decision"]["code"], "KMAX")
            self.assertEqual(record["used"], 1 if kmax else 0)
            self.assertEqual(record["scope"], 4)
            self.assertEqual(record["decision"]["witness"]["legacy_used"], not bool(kmax))
            self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0] == "hash"], [("hash", 64)])

    def test_scope_uses_actual_producer_without_family_fallback(self):
        calls, state, probe, rt, prepare, route = fixture()
        req = request()
        req._convreplay_online_event = dict(family_id=route[0])
        prepare(rt, [req])
        req._convreplay_online_event["producer_group"] = route[0]
        prepare(rt, [req])
        self.assertEqual([r["scope"] for r in probe.records], [0, 2])
        self.assertEqual([r["decision"]["code"] for r in probe.records], ["GROUP", "RESERVED_NEW"])

    def test_multi_chunk_complete_all_six_targets_and_detached_snapshot(self):
        calls = []
        state, probe = transition(calls), StateCaptureProbe()
        state.desired = {tuple(spec["route"]): f"identity:{spec['route'][1]}" for spec in TARGETS.values()}
        rt, prepare = runtime(calls, state, probe), prepare_function(calls)
        for name, spec in TARGETS.items():
            for rid in spec["rids"]:
                req = request(rid, end=4096, group=spec["route"][0])
                prepare(rt, [req])
                req.prefix_indices = range(4096)
                req.extend_range.length = 10000
                prepare(rt, [req])
                probe.completed(req)
        full = probe.snapshot(payload=True)
        self.assertEqual(len(full["records"]), 12)
        self.assertTrue(full["coverage"]["target_coverage_complete"])
        self.assertFalse(full["coverage"]["workload_complete"])
        for rid in probe.by_rid:
            self.assertEqual(len(full["admissions_by_rid"][rid]), 2)
        full["records"].clear()
        self.assertEqual(len(probe.records), 12)
        partial = probe.snapshot(payload=False)
        self.assertEqual((partial["records"], partial["admissions_by_rid"], partial["completed_rids"]),
                         ([], {}, []))
        json.dumps(probe.snapshot(payload=True), allow_nan=False)

    def test_differential_actual_calls_lifecycle_allocation_and_intents(self):
        outcomes = []
        for observed in (False, True):
            calls, state, probe, rt, prepare, route = fixture(observed=observed, route=("online-frontier-z", 128))
            state.pool.failures = 1
            rt._runtime_plan_catalog.plans = {"online-frontier-z": None, "online-frontier-a": None}
            state.desired[("online-frontier-a", 64)] = "identity:64"
            reqs = [request(end=256, length=256), request("life_state_17", end=256, length=256)]
            for _ in range(2):
                prepare(rt, reqs)
            for ticket in tuple(state.entries.values()):
                state.captured(ticket)
                state.publish(ticket)
            prepare(rt, reqs)
            state.desired.clear()
            state.settle()
            outcomes.append((calls, deepcopy(state.counts), [r.sampling_params.custom_params for r in reqs],
                             state.pool.free, dict(state.entries)))
            if observed:
                self.assertEqual(probe.records[0]["used"], 1)
                self.assertEqual(probe.records[2]["decision"]["code"], "REUSED_RESERVED")
        self.assertEqual(outcomes[0], outcomes[1])


class ReserveTests(unittest.TestCase):
    def test_all_reserve_returns_and_actual_capacity_operands(self):
        for kind in ("desired", "existing_owner", "existing_captured", "existing_ready", "reuse",
                     "budget", "pool", "retry", "retire_retry", "new"):
            outcomes = []
            for observed in (False, True):
                with self.subTest(kind=kind, observed=observed):
                    calls = []
                    state = transition(calls)
                    route, identity = ("g", 128), "identity"
                    state.desired[route] = identity
                    if kind.startswith("existing") or kind == "reuse":
                        ticket = state.reserve(route, identity, "other" if kind == "existing_owner" else "owner")
                        if kind == "existing_captured":
                            state.captured(ticket)
                        elif kind == "existing_ready":
                            state.captured(ticket)
                            state.publish(ticket)
                    if kind == "desired":
                        state.desired.clear()
                    elif kind == "budget":
                        state.budget = 0
                    elif kind == "pool":
                        state.pool.failures = 100
                    elif kind == "retry":
                        state.pool.failures = 1
                    elif kind == "retire_retry":
                        # Keep an obsolete ready ticket through settle; only
                        # reserve's pressure loop can make the third attempt.
                        old_route = ("g", 64)
                        state.desired[old_route] = "old"
                        old = state.reserve(old_route, "old", "old-owner")
                        state.captured(old)
                        state.publish(old)
                        del state.desired[old_route]
                        state.pool.failures = 2
                    calls.clear()
                    diagnostic = {} if observed else None
                    ticket = state.reserve(route, identity, "owner", diagnostic=diagnostic)
                    outcomes.append((list(calls), dict(state.counts), ticket is not None, state.pool.free))
                    if observed:
                        code = {"desired": "RESERVE_DESIRED", "budget": "RESERVE_CAPACITY",
                                "pool": "RESERVE_CAPACITY", "reuse": "REUSED_RESERVED"}.get(kind)
                        code = code or ("RESERVE_EXISTING" if kind.startswith("existing") else "RESERVED_NEW")
                        self.assertEqual(diagnostic["code"], code)
                        attempts = diagnostic.get("attempts", [])
                        if kind in ("budget", "pool", "retry", "retire_retry"):
                            self.assertEqual(len(attempts), 3 if kind == "retire_retry" else 2)
                            for attempt in attempts:
                                over = attempt["capacity"] - attempt["free"] + attempt["extra"] + 1 > attempt["budget"]
                                self.assertEqual(over, attempt["status"] == "BUDGET")
                        if kind in ("retry", "retire_retry"):
                            self.assertEqual(attempts[-1]["status"], "ALLOCATED")
            self.assertEqual(outcomes[0], outcomes[1], kind)


def control_fixture(rank=0, cap=272):
    """Real installer/control composition with lightweight serving owners."""
    calls = []
    snapshots = []
    hooks = NS(rank=lambda: rank, ENABLED=False)
    accounting = NS(memory_snapshot=lambda rt: dict(spc_relax={}))

    class Runtime:
        def __init__(self):
            self._online_planner = NS(policy="unified", enable_factors=False, async_planning=False,
                                      global_allocator="greedy", _unified_planner=NS(
                                          config=NS(max_local_budget_state_equivalents=cap)))
            self.model_runner = NS(server_args=NS(convreplay_state_capture="exact"))

        prepare_state_only_batch = prepare_function(calls)

    class Req:
        def init_next_round_input(self):
            command = self.sampling_params.custom_params.get("lifecycle_control")
            if command == "start":
                hooks.ENABLED = True
            if command in ("start", "stop"):
                snapshots.append(accounting.memory_snapshot(hooks.RUNTIME))
            if command == "stop":
                hooks.ENABLED = False
            return "prepared"

    class Cache:
        def cache_finished_req(self, req):
            calls.append(("finish", req.rid))
            return "finished"

    hooks.Runtime, hooks.Req, hooks.UnifiedRadixCache = Runtime, Req, Cache
    return NS(base=NS(budget=NS(hooks=hooks, accounting=accounting))), hooks, accounting, snapshots


class LauncherTests(unittest.TestCase):
    def test_errors_before_route_hash_and_reserve_are_staged_and_fail_closed(self):
        class BadLength:
            def __len__(self):
                raise RuntimeError("metadata failure")

        class BadSlice:
            def __len__(self):
                return 15000

            def __getitem__(self, key):
                raise RuntimeError("identity input failure")

        def fail():
            raise RuntimeError("operation failure")

        for stage in ("get_state_transition", "request_metadata", "identity",
                      "reserve.settle", "reserve.pool_reserve"):
            with self.subTest(stage=stage):
                base, hooks, _, _ = control_fixture()
                install(base, "targeted")
                hooks.RUNTIME = hooks.Runtime()
                calls = []
                state = transition(calls)
                route = tuple(TARGETS["A"]["route"])
                state.desired[route] = f"identity:{route[1]}"
                probe = StateCaptureProbe(expected_rids=("life_state_9",))
                hooks.RUNTIME.__dict__.update(vars(runtime(calls, state, probe)))
                req = request(group=route[0])
                if stage == "get_state_transition":
                    hooks.RUNTIME._get_state_transition = fail
                elif stage == "request_metadata":
                    req.prefix_indices = BadLength()
                elif stage == "identity":
                    req.origin_input_ids = BadSlice()
                elif stage == "reserve.settle":
                    state.settle = fail
                else:
                    state.pool.reserve = fail
                with self.assertRaises(RuntimeError):
                    hooks.RUNTIME.prepare_state_only_batch([req])
                payload = probe.snapshot(payload=True)
                self.assertEqual(payload["errors"][0]["stage"], stage)
                self.assertEqual(payload["coverage"]["target_admissions"], 1)
                self.assertEqual(payload["coverage"]["error_count"], 1)
                self.assertFalse(payload["coverage"]["target_coverage_complete"])
                self.assertFalse(payload["coverage"]["workload_complete"])
                if stage == "get_state_transition":
                    self.assertEqual(payload["records"], [])
                    self.assertEqual(payload["errors"][0]["unresolved_target_admissions"][0]["rid"],
                                     "life_state_9")
                else:
                    record = payload["records"][0]
                    self.assertEqual(record["decision"]["code"], "ERROR")
                    self.assertEqual(record["decision"]["witness"]["stage"], stage)
                    if stage == "request_metadata":
                        self.assertIsNone(record["span"])
                        self.assertIsNone(record["used"])

    def test_control_start_zero_stop_payload_inventory_suppressed_and_full_rids(self):
        base, hooks, accounting, snapshots = control_fixture()
        install(base, "targeted", argv=["--state-capture-probe", "targeted"])
        hooks.RUNTIME = hooks.Runtime()
        control = request("control", custom=dict(lifecycle_control="start"))
        self.assertEqual(hooks.Req.init_next_round_input(control), "prepared")
        start = snapshots[0]["spc_relax"]["state_capture_probe"]
        self.assertEqual(start["coverage"]["record_count"], 0)
        self.assertEqual(start["coverage"]["prepare_count"], 0)
        self.assertEqual(start["admissions_by_rid"], {})
        self.assertTrue(start["enabled"])
        probe = hooks.RUNTIME._state_capture_probe
        calls = []
        state = transition(calls)
        state.desired = {tuple(spec["route"]): f"identity:{spec['route'][1]}" for spec in TARGETS.values()}
        rt = runtime(calls, state, probe)
        for rid in EXPECTED_RIDS:
            target = probe.by_rid.get(rid)
            req = request(rid, group=None if target is None else TARGETS[target]["route"][0])
            hooks.Runtime.prepare_state_only_batch(rt, [req])
            self.assertEqual(hooks.UnifiedRadixCache().cache_finished_req(req), "finished")
        inventory = accounting.memory_snapshot(hooks.RUNTIME)["spc_relax"]["state_capture_probe"]
        self.assertEqual(inventory["records"], [])
        self.assertEqual(inventory["admissions_by_rid"], {})
        control.sampling_params.custom_params["lifecycle_control"] = "stop"
        hooks.Req.init_next_round_input(control)
        stop = snapshots[1]["spc_relax"]["state_capture_probe"]
        self.assertTrue(stop["payload_included"])
        self.assertTrue(stop["coverage"]["workload_complete"])
        self.assertTrue(stop["coverage"]["target_coverage_complete"])
        self.assertEqual(len(stop["records"]), 6)
        self.assertEqual(stop["completed_rids"], list(EXPECTED_RIDS))
        self.assertIsNone(hooks.RUNTIME._state_capture_probe)
        json.dumps(stop, allow_nan=False)
        self.assertEqual(start["records"], [])

    def test_other_ranks_and_off_leave_observer_none(self):
        for rank, mode in ((0, "off"), (1, "targeted"), (2, "targeted"), (3, "targeted")):
            base, hooks, accounting, snapshots = control_fixture(rank)
            install(base, mode)
            hooks.RUNTIME = hooks.Runtime()
            req = request("control", custom=dict(lifecycle_control="start"))
            hooks.Req.init_next_round_input(req)
            self.assertIsNone(hooks.RUNTIME._state_capture_probe)
            info = accounting.memory_snapshot(hooks.RUNTIME)["spc_relax"]["state_capture_probe"]
            self.assertEqual(info["mode"], "disabled")
            self.assertFalse(info["enabled"])
            self.assertEqual(info["rank"], rank)

    def test_bootstrap_default_off_forwarding_and_contract_rejections(self):
        for cap in (4, 272):
            for mode in (None, "off", "targeted"):
                base = object()
                argv = ["--spc-local-state-cap", str(cap), "--candidate-maintenance", "spc"]
                if mode:
                    argv += ["--state-capture-probe", mode]
                with patch.object(launch.dynamic, "bootstrap", return_value=base) as bootstrap, patch(
                    "state_capture_probe.install"
                ) as installer:
                    self.assertIs(launch.bootstrap(argv), base)
                    self.assertNotIn("--state-capture-probe", bootstrap.call_args.args[0])
                    self.assertEqual(installer.call_args.args, (base, mode or "off"))
        for args in (("--convreplay-state-capture", "leftsnap"), ("--spc-local-state-cap", "5"),
                     ("--candidate-maintenance", "lazy")):
            argv = ["--state-capture-probe", "targeted", "--candidate-maintenance", "spc", *args]
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit), patch.object(
                launch.dynamic, "bootstrap"
            ) as bootstrap:
                launch.bootstrap(argv)
            bootstrap.assert_not_called()

    def test_runtime_contract_and_install_idempotence(self):
        for cap in (4, 272):
            base, hooks, _, _ = control_fixture(cap=cap)
            install(base, "targeted")
            installed = hooks.Runtime.__init__
            install(base, "targeted")
            self.assertIs(hooks.Runtime.__init__, installed)
            hooks.Runtime()
            with self.assertRaisesRegex(ValueError, "already installed"):
                install(base, "off")
        base, hooks, _, _ = control_fixture(cap=5)
        install(base, "targeted")
        with self.assertRaisesRegex(ValueError, "local4/local272"):
            hooks.Runtime()


if __name__ == "__main__":
    unittest.main(verbosity=2)
