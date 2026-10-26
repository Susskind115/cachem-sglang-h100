"""CPU Factor-state parity for the frozen wrapper and explicit Runtime entry.

Run with the cachem environment on PATH, CUDA_VISIBLE_DEVICES='',
OMP_NUM_THREADS=1 and MAX_JOBS=1. This is a state test, with no timing claims.
State transition is deliberately absent; State control-flow parity is separate.
Without an online planner, pressure uses conservative candidate fallback with
the explicit no_online_observer reason, not a valid cost-valuation snapshot.
"""

from dataclasses import fields, is_dataclass
from contextlib import redirect_stdout
import inspect
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import MethodType
import unittest


ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "codex_coding/src/v0.1.20.65"))

import benchmark_native_information_reuse as benchmark
import test_prepare_entry_contract as contract


SELECTED_FLAGS = {
    "use_lightweight_withdraw_delta": True,
    "use_lightweight_split_publish": True,
    "use_native_sequence_identity": True,
    "use_ready_prefix_inheritance": True,
    "use_withdraw_fact_count_fix": True,
    "use_cross_transaction_group_rows": True,
}


def freeze(value):
    """Keep typed identities and mapping values, never Python object addresses."""
    if is_dataclass(value):
        return (type(value).__name__, tuple(
            (field.name, freeze(getattr(value, field.name))) for field in fields(value)
        ))
    if isinstance(value, dict):
        return tuple(sorted(((freeze(key), freeze(item)) for key, item in value.items()),
                            key=repr))
    if isinstance(value, (tuple, list)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((freeze(item) for item in value), key=repr))
    if isinstance(value, benchmark.backend().hooks.torch.Tensor):
        return (str(value.dtype), tuple(value.shape), freeze(value.tolist()))
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported state snapshot type: {type(value).__name__}")


def record_state(record, pool):
    from full_factor_paged_cache import PagedTokenSpan

    span = PagedTokenSpan(pool, record.ref)
    return {
        "fields": {name: freeze(getattr(record, name, None)) for name in (
            "group", "ref", "binding", "tokens", "valid", "readers",
            "captured", "published", "span_start", "span_stop",
        )},
        "slots": tuple(record.slots),
        "raw_mapping": tuple(span),
        "gate_mapping": tuple(span.gate_slot(index) for index in range(len(span))),
    }


def snapshot(cache):
    counters = benchmark.counts(cache)
    for name, values in vars(cache).items():
        if name.endswith("stats") and isinstance(values, dict):
            counters.update({f"{name}.{key}": value for key, value in values.items()
                             if type(value) is int
                             and not str(key).endswith(("_ms", "_ns"))})
    result = {
        "pending": {key: record_state(value, cache.pool)
                    for key, value in cache.pending.items()},
        "records": {key: record_state(value, cache.pool)
                    for key, value in cache.records.items()},
        "leases": {key: record_state(value, cache.pool)
                   for key, value in cache.leases.items()},
        "continuations": {key: record_state(value, cache.pool)
                          for key, value in cache.continuations.items()},
        "deferred": tuple(record_state(value, cache.pool) for value in cache._deferred),
        "mapping": freeze(cache.slots),
        "gate_mapping": freeze(cache.gate_slots),
        "owners": freeze(cache.pool._cache_refs),
        "readers": freeze(cache.pool._reader_refs),
        "own_readers": freeze(cache.pool._own_reader_refs),
        "available_pages": cache.pool.available_pages,
        "free": freeze(tuple(cache.free)),
        "memory": freeze(cache.pool.memory_report()),
        "counters": counters,
    }
    return result


class PrepareFactorDifferential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name, expected in (("CUDA_VISIBLE_DEVICES", ""),
                               ("OMP_NUM_THREADS", "1"), ("MAX_JOBS", "1")):
            if os.environ.get(name) != expected:
                raise RuntimeError(f"Run with {name}={expected!r}")
        if "--factor-path" not in sys.argv:
            return
        api = benchmark.backend()
        if not inspect.isbuiltin(api.extension.get_hash):
            raise AssertionError("The real nativehash extension is required")
        # These are launcher-controlled class flags, consumed during init.
        # Each child owns its classes; no parent or sibling fixture is changed.
        cache_type = benchmark.native_class()
        for name, expected in SELECTED_FLAGS.items():
            setattr(cache_type, name, expected)
            if getattr(cache_type, name) is not expected:
                raise AssertionError(f"Selected class control changed: {name}")
        contract.PrepareEntryContract.setUpClass()
        from sglang.srt.mem_cache import replayssm_convreplay_runtime as runtime_module

        cls.runtime_type, = (value for value in vars(runtime_module).values()
                             if inspect.isclass(value)
                             and "prepare_state_only_batch" in vars(value))
        cls.old_state = staticmethod(contract.load_function(
            contract.PrepareEntryContract.old_state_node,
            {"_token_prefix_identity": runtime_module._token_prefix_identity},
        ))

    def entry(self, cache, old):
        runtime = cache.runtime
        runtime._get_state_transition = lambda: None
        runtime._full_factor_store = cache
        if old:
            wrapper = contract.load_function(
                contract.PrepareEntryContract.old_wrapper_node,
                {"prepare_original": self.old_state, "STORE": cache},
            )
            return MethodType(wrapper, runtime)
        runtime._prepare_state_capture_batch = MethodType(
            self.runtime_type._prepare_state_capture_batch, runtime,
        )
        return MethodType(self.runtime_type.prepare_state_only_batch, runtime)

    def run_path(self, old):
        for name, expected in SELECTED_FLAGS.items():
            self.assertIs(getattr(benchmark.native_class(), name), expected, name)
        fixture = benchmark.build(128, "cold")
        api, cache = benchmark.backend(), fixture.cache
        prepare = self.entry(cache, old)
        receipts = {}
        requests = []
        reader = "pinned-reader"

        def capture(tokens, rid):
            req = benchmark.request(fixture, tokens, rid)
            requests.append(req)
            prepare([req])
            self.assertIn(rid, cache.pending)
            api.hooks.support.fill_span(cache, cache.pending[rid].slots, 5)
            benchmark.publish(fixture, req, benchmark.insert(fixture, req))
            cache.finish(rid)
            return req

        try:
            self.assertEqual(cache.information_features, frozenset(benchmark.FEATURES))
            for name, expected in SELECTED_FLAGS.items():
                self.assertIs(getattr(cache, name), expected, name)
            benchmark.guard(fixture)
            prepare([])
            receipts["empty"] = snapshot(cache)

            capture(tuple(range(16)), "pinned")
            pinned = next(iter(cache._node_records.values()))
            self.assertTrue(cache.acquire(reader, pinned.group, 16))
            self.assertGreater(cache.pool.memory_report().reader_refs, 0)
            cold_pages = cache.pool.available_pages
            self.assertGreater(cold_pages, 0)
            capture(tuple(range(1000, 1000 + cold_pages * 16)), "cold")
            self.assertEqual(cache.pool.available_pages, 0)
            self.assertGreater(cache.pool.memory_report().cache_refs, 0)
            receipts["full_with_reader"] = snapshot(cache)

            cold_refs = {record.ref for record in cache._node_records.values()
                         if record is not pinned}
            self.assertTrue(cold_refs)
            before = cache.stats["reclaim_freed_tokens"]
            value_before = cache.value_adapter.report()
            candidates_before = cache.candidates.report()
            reclaim_before = cache.stats["reclaim_calls"]
            incoming = benchmark.request(fixture, tuple(range(3000, 3032)), "pressure")
            requests.append(incoming)
            prepare([incoming])
            self.assertIn(incoming.rid, cache.pending)
            freed = cache.stats["reclaim_freed_tokens"] - before
            self.assertGreater(freed, 0, "prepare must actually reclaim Factor capacity")
            self.assertGreaterEqual(freed, 32)
            self.assertTrue(any(not cache.pool.is_live(ref) for ref in cold_refs))
            self.assertTrue(cache.pool.is_live(pinned.ref))
            self.assertIn(reader, cache.leases)
            self.assertTrue(cache.pool.has_readers(pinned.ref))
            self.assertGreater(cache.pool.memory_report().reader_refs, 0)
            value_after = cache.value_adapter.report()
            candidates_after = cache.candidates.report()
            pressure = {
                "snapshot_captures": value_after.get("snapshot_captures", 0)
                                     - value_before.get("snapshot_captures", 0),
                "reclaim_calls": cache.stats["reclaim_calls"] - reclaim_before,
                "fallback_calls": candidates_after["fallback_calls"]
                                  - candidates_before["fallback_calls"],
                "fallback_selections": candidates_after["fallback_selections"]
                                       - candidates_before["fallback_selections"],
                "known_losses": value_after.get("known_losses", 0)
                                - value_before.get("known_losses", 0),
                "snapshot_reason": cache.value_adapter.snapshot.reason,
                "unknown_reasons": {
                    reason: count - value_before["unknown_reasons"].get(reason, 0)
                    for reason, count in value_after["unknown_reasons"].items()
                    if count != value_before["unknown_reasons"].get(reason, 0)
                },
            }
            self.assertGreater(pressure["snapshot_captures"], 0)
            self.assertGreater(pressure["reclaim_calls"], 0)
            self.assertGreater(pressure["fallback_selections"], 0)
            self.assertEqual(pressure["known_losses"], 0)
            self.assertEqual(pressure["snapshot_reason"], "no_online_observer")
            self.assertGreater(pressure["unknown_reasons"].get("no_online_observer", 0), 0)
            receipts["pressure_pending"] = snapshot(cache)
            receipts["pressure_pending"]["valuation"] = pressure

            api.hooks.support.fill_span(cache, cache.pending[incoming.rid].slots, 9)
            benchmark.publish(fixture, incoming, benchmark.insert(fixture, incoming))
            cache.finish(incoming.rid)
            receipts["pressure_published"] = snapshot(cache)
            benchmark.guard(fixture)
        finally:
            for req in requests:
                cache.finish(req.rid)
            cache.release(reader)
            cache.clear()
            fixture.assert_drained()
        receipts["drained"] = snapshot(cache)
        print(f"{'frozen-wrapper' if old else 'runtime-entry'}: "
              f"capacity_pages={cache.pool.page_capacity}, "
              f"reclaimed_tokens={freed}, pressure={pressure}, assert_drained=PASS")
        return receipts

    def test_real_factor_pressure_matches_frozen_wrapper(self):
        # Fresh serial processes reset native tree IDs, allowing exact identity
        # comparisons without replacing nativehash or normalizing bindings.
        receipts = []
        for mode in ("old", "current"):
            child = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--factor-path", mode],
                capture_output=True, timeout=120,
            )
            self.assertEqual(child.returncode, 0, child.stderr.decode(errors="replace"))
            receipts.append(pickle.loads(child.stdout))
            for line in child.stderr.decode(errors="replace").splitlines():
                if "assert_drained=PASS" in line:
                    print(line)
        old, current = receipts
        self.assertEqual(old.keys(), current.keys())
        for phase in old:
            with self.subTest(phase=phase):
                for name in old[phase]:
                    with self.subTest(state=name):
                        self.assertEqual(old[phase][name], current[phase][name])


if __name__ == "__main__":
    if "--factor-path" in sys.argv:
        with redirect_stdout(sys.stderr):
            PrepareFactorDifferential.setUpClass()
            receipts = PrepareFactorDifferential().run_path(old=sys.argv[-1] == "old")
        pickle.dump(receipts, sys.stdout.buffer)
    else:
        unittest.main(verbosity=2)
