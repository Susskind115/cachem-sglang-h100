"""Real CPU FullFactor lease parity; no timing or performance claims.

Run with cachem Python, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=1, MAX_JOBS=1.
State real-pool coverage is absent: it remains with contract/existing unit tests.
Only cold capture/publication and lease ownership are exercised; no planner or
valuation refresh is invoked. Each side gets a fresh serial process/node IDs.
"""

import ast
from contextlib import redirect_stdout
import inspect
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import MethodType
import unittest


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prepare_factor_differential import SELECTED_FLAGS, freeze, record_state
import benchmark_native_information_reuse as benchmark
import test_prepare_entry_contract as contract


REPO = ROOT / "main_lib/sglang"
RUNTIME_PATH = "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
OLD_COMMIT = "87d96fc5a"
WRAPPER = REPO / (
    "experimental/deferix/integration/u1_prepare/support/"
    "codex_coding/src/v0.1.20.61/launch_full_factor.py"
)
GAP = "State real CPU pool not covered; contract/existing unit coverage only"


def snapshot(cache, runtime):
    """Capture physical references and logical leases without object addresses."""
    result = {}
    for name in ("pending", "records", "leases", "continuations", "_deferred"):
        records = getattr(cache, name)
        if isinstance(records, dict):
            result[name] = freeze({key: record_state(record, cache.pool)
                                   for key, record in records.items()})
        else:
            result[name] = freeze([record_state(record, cache.pool)
                                   for record in records])
    for name in ("_cache_refs", "_reader_refs", "_own_reader_refs"):
        result[name] = freeze(getattr(cache.pool, name))
    result.update(
        mapping=freeze(cache.slots), gate_mapping=freeze(cache.gate_slots),
        available_pages=cache.pool.available_pages, free=freeze(tuple(cache.free)),
        memory=freeze(cache.pool.memory_report()),
        runtime_leases=freeze(runtime._active_route_leases),
    )
    return result


def entries(runtime, cache, side):
    from sglang.srt.mem_cache import replayssm_convreplay_runtime as module

    runtime_type, = (value for value in vars(module).values()
                    if inspect.isclass(value)
                    and "prepare_state_only_batch" in vars(value))
    # The CPU tree fixture has a minimal namespace rather than a server Runtime.
    runtime._active_route_leases = {}
    runtime._factor_transition = None
    runtime._full_factor_store = cache
    if side == "new":
        for name in ("_acquire_runtime_lease", "_release_runtime_lease"):
            if not callable(getattr(runtime_type, name, None)):
                raise AssertionError(f"Required main-agent Runtime helper absent: {name}")
            setattr(runtime, name, MethodType(getattr(runtime_type, name), runtime))
        return (MethodType(runtime_type.acquire_route_lease, runtime),
                MethodType(runtime_type.release_route_lease, runtime))

    source = subprocess.run(
        ["git", "show", f"{OLD_COMMIT}:{RUNTIME_PATH}"], cwd=REPO,
        check=True, text=True, capture_output=True,
    ).stdout
    old_tree = ast.parse(source)
    wrapper_tree = ast.parse(WRAPPER.read_text())
    old_acquire = contract.load_function(
        contract.find_function(old_tree, "acquire_route_lease"), dict(vars(module)))
    old_release = contract.load_function(
        contract.find_function(old_tree, "release_route_lease"), dict(vars(module)))
    namespace = dict(STORE=cache, acquire_original=old_acquire,
                     release_original=old_release)
    acquire = contract.load_function(contract.find_function(wrapper_tree, "acquire"),
                                     dict(namespace))
    release = contract.load_function(contract.find_function(wrapper_tree, "release"),
                                     dict(namespace))
    return MethodType(acquire, runtime), MethodType(release, runtime)


class LeaseFactorDifferential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name, value in (("CUDA_VISIBLE_DEVICES", ""),
                            ("OMP_NUM_THREADS", "1"), ("MAX_JOBS", "1")):
            if os.environ.get(name) != value:
                raise RuntimeError(f"Run with {name}={value!r}")

    def exercise(self, side):
        api = benchmark.backend()
        self.assertTrue(inspect.isbuiltin(api.extension.get_hash))
        cache_type = benchmark.native_class()
        for name, value in SELECTED_FLAGS.items():
            setattr(cache_type, name, value)
        fixture = benchmark.build(128, "cold")
        cache, runtime = fixture.cache, fixture.cache.runtime
        self.assertIsInstance(cache, cache_type)
        for name, value in SELECTED_FLAGS.items():
            self.assertIs(getattr(cache, name), value)
        acquire, release = entries(runtime, cache, side)
        receipts = {}
        cold = benchmark.request(fixture, fixture.tokens, "cold")
        try:
            self.assertFalse(cache.records)
            cache.prepare([cold])
            self.assertIn(cold.rid, cache.pending)
            api.hooks.support.fill_span(cache, cache.pending[cold.rid].slots, 5)
            benchmark.publish(fixture, cold, benchmark.insert(fixture, cold))
            cache.finish(cold.rid)
            self.assertEqual(len(cache.records), 1)
            group, record = next(iter(cache.records.items()))
            self.assertTrue(cache.owns(group))
            receipts["cold_publish"] = snapshot(cache, runtime)

            self.assertTrue(acquire("reader", group, 128))
            self.assertIn("reader", cache.leases)
            self.assertTrue(cache.pool.has_readers(cache.leases["reader"].ref))
            receipts["acquire"] = snapshot(cache, runtime)
            self.assertTrue(acquire("reader", group, 128))
            receipts["repeat_acquire"] = snapshot(cache, runtime)
            self.assertEqual(receipts["acquire"], receipts["repeat_acquire"])

            self.assertTrue(acquire("reader", group, 64))
            self.assertIn("reader", cache.leases)
            protected_ref = cache.leases["reader"].ref
            self.assertTrue(cache.pool.has_readers(protected_ref))
            receipts["rebind_endpoint"] = snapshot(cache, runtime)

            before_fault = snapshot(cache, runtime)
            original_acquire = cache.pool.acquire
            calls = []

            def fail_acquire(ref):
                calls.append(freeze(ref))
                raise RuntimeError("injected pool.acquire failure")

            cache.pool.acquire = fail_acquire
            try:
                with self.assertRaisesRegex(RuntimeError, "injected pool.acquire failure"):
                    acquire("fault", group, 96)
            finally:
                cache.pool.acquire = original_acquire
            self.assertEqual(len(calls), 1)
            self.assertNotIn("fault", cache.leases)
            receipts["acquire_fault_rollback"] = snapshot(cache, runtime)
            # A rolled-back temporary view still increments retired_chains.
            # Compare physical ownership exactly; retain memory counters for
            # the old/new differential rather than treating them as live refs.
            for name in before_fault:
                if name != "memory":
                    self.assertEqual(before_fault[name],
                                     receipts["acquire_fault_rollback"][name], name)

            cache.invalidate(record.binding)
            self.assertFalse(record.valid)
            self.assertTrue(cache.pool.has_readers(protected_ref))
            receipts["withdraw_reader_protected"] = snapshot(cache, runtime)
            release("reader")
            self.assertNotIn("reader", cache.leases)
            with self.assertRaisesRegex(ValueError, "retired.*reference"):
                cache.pool.has_readers(protected_ref)
            self.assertFalse(cache._deferred)
            receipts["release_drain"] = snapshot(cache, runtime)
            release("reader")
            release("fault")
            receipts["repeat_release"] = snapshot(cache, runtime)
            self.assertEqual(receipts["release_drain"], receipts["repeat_release"])
            benchmark.guard(fixture)
        finally:
            release("reader")
            release("fault")
            cache.finish(cold.rid)
            cache.clear()
            fixture.assert_drained()
        self.assertFalse(runtime._active_route_leases)
        receipts["assert_drained"] = snapshot(cache, runtime)
        return receipts

    def test_real_cpu_lease_states_match(self):
        receipts = []
        for side in ("old", "new"):
            child = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--lease-side", side],
                cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                capture_output=True, timeout=180,
            )
            self.assertEqual(child.returncode, 0,
                             f"{side}: {child.stderr.decode(errors='replace')}")
            receipts.append(pickle.loads(child.stdout))
        self.assertEqual(tuple(receipts[0]), tuple(receipts[1]))
        for phase in receipts[0]:
            with self.subTest(phase=phase):
                self.assertEqual(receipts[0][phase], receipts[1][phase])
        print(f"PASS: {len(receipts[0])} real CPU FullFactor lease states; {GAP}")


if __name__ == "__main__":
    if "--lease-side" in sys.argv:
        side = sys.argv[sys.argv.index("--lease-side") + 1]
        if side not in ("old", "new"):
            raise ValueError(side)
        LeaseFactorDifferential.setUpClass()
        case = LeaseFactorDifferential("test_real_cpu_lease_states_match")
        with redirect_stdout(sys.stderr):
            receipt = case.exercise(side)
        sys.stdout.buffer.write(pickle.dumps(receipt))
    else:
        unittest.main()
