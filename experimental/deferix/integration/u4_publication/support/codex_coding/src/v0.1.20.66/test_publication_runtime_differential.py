"""U4 real CPU publication/split/finish parity, without timing claims.

Run with cachem Python, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=1, MAX_JOBS=1,
and SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32. Each side runs serially in
a fresh process. No online planner or real State transition is covered.
"""

import ast
from contextlib import redirect_stdout
import inspect
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import MethodType, SimpleNamespace
import unittest


sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_lease_factor_differential import snapshot as lease_snapshot
from test_prepare_factor_differential import SELECTED_FLAGS, freeze
import benchmark_native_information_reuse as benchmark
import test_prepare_entry_contract as contract


ROOT = HERE.parents[2]
REPO = ROOT / "main_lib/sglang"
PIN = "2a1466ad0"
SUPPORT = "experimental/deferix/integration/u2_leases/support/"
CHECKPOINT = REPO / (
    "experimental/deferix/checkpoints/"
    "v0.1.20.66-deferix-selected-pre-rebind/payload/codex_coding/src"
)
ENTRY_NAMES = ("register_tree_spans_for_request", "on_full_factor_insert_result",
               "on_full_factor_node_split", "finish_state_installs")


def pinned(path):
    return subprocess.run(["git", "show", f"{PIN}:{path}"], cwd=REPO,
                          check=True, text=True, capture_output=True).stdout


def entries(runtime, cache, side):
    from sglang.srt.mem_cache import replayssm_convreplay_runtime as module

    runtime_type, = (value for value in vars(module).values()
                    if inspect.isclass(value) and "prepare_state_only_batch" in vars(value))
    runtime._active_route_leases = {}
    runtime._factor_transition = runtime._state_transition = None
    runtime._online_planner = None
    runtime._runtime_plan_catalog = SimpleNamespace(plans={})
    runtime._full_factor_store = cache
    if side == "new":
        for name in (*ENTRY_NAMES, "_register_runtime_tree_spans",
                     "_finish_runtime_state_installs"):
            method = getattr(runtime_type, name, None)
            if not callable(method):
                raise AssertionError(f"Required U4 core entry/helper absent: {name}")
            setattr(runtime, name, MethodType(method, runtime))
        return

    old = ast.parse(pinned(contract.RUNTIME_PATH))

    def load(source, name, namespace):
        return contract.load_function(contract.find_function(ast.parse(source), name), namespace)

    original = lambda name: contract.load_function(
        contract.find_function(old, name), dict(vars(module)))
    full = SimpleNamespace(STORE=cache)
    publish = load(pinned(SUPPORT + "codex_coding/src/v0.1.20.61/launch_full_factor.py"),
                   "publish", dict(STORE=cache,
                                   publish_original=original(ENTRY_NAMES[0])))
    inserted = load((CHECKPOINT / "v0.1.20.65/launch_native_information_reuse.py").read_text(),
                    "inserted", dict(full=full))
    split = load((CHECKPOINT / "v0.1.20.62/launch_tree_factor.py").read_text(),
                 "split", dict(base=SimpleNamespace(full=full)))
    finish = load((CHECKPOINT / "v0.1.20.62/launch_toolmind_paged_full.py").read_text(),
                  "finish", dict(full=full, original_finish=original("finish_state_installs")))
    for name, method in zip(ENTRY_NAMES, (publish, inserted, split, finish)):
        setattr(runtime, name, MethodType(method, runtime))


def snapshot(fixture):
    cache = fixture.cache
    result = lease_snapshot(cache, cache.runtime)
    nodes, queue = [], [fixture.tree.tree_core.root_node]
    while queue:
        node = queue.pop()
        nodes.append((node.id, None if node.parent is None else node.parent.id,
                      tuple(node.key.token_ids), freeze(node.key.extra_key),
                      tuple((kind.name, freeze(node.component_data[kind].value))
                            for kind in fixture.tree.tree_core.component_types)))
        queue.extend(node.children.values())
    result.update(
        tree=tuple(sorted(nodes)),
        node_records=freeze({key: record.group for key, record in cache._node_records.items()}),
        payload=freeze({key: fixture.payload(record.ref)
                        for key, record in cache.records.items()}),
        counters=freeze(benchmark.counts(cache)),
        candidates=freeze(cache.candidates.report()),
    )
    return result


class PublicationRuntimeDifferential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name, expected in (("CUDA_VISIBLE_DEVICES", ""), ("OMP_NUM_THREADS", "1"),
                               ("MAX_JOBS", "1"),
                               ("SGLANG_CONVREPLAY_IDENTITY_MODE", "sglang_uint32")):
            if os.environ.get(name) != expected:
                raise RuntimeError(f"Run with {name}={expected!r}")

    def exercise(self, side):
        api = benchmark.backend()
        self.assertTrue(inspect.isbuiltin(api.extension.get_hash))
        cache_type = benchmark.native_class()
        for name, value in SELECTED_FLAGS.items():
            setattr(cache_type, name, value)
        receipts = {}
        for scenario in ("cold_split", "interior"):
            fixture = benchmark.build(128, "cold")
            cache, runtime = fixture.cache, fixture.cache.runtime
            self.assertIsInstance(cache, cache_type)
            for name, value in SELECTED_FLAGS.items():
                self.assertIs(getattr(cache, name), value)
            entries(runtime, cache, side)
            # Replace the fixture's direct store callback with the tested entry.
            fixture.req_pool._convreplay_runtime_manager.on_full_factor_node_split = (
                runtime.on_full_factor_node_split)

            def save(phase):
                receipts[f"{scenario}.{phase}"] = snapshot(fixture)

            def publish(req, result, tokens=None):
                tokens = req.origin_input_ids if tokens is None else tokens
                runtime.register_tree_spans_for_request(fixture.tree, req, tokens)
                self.assertIn(req.rid, cache.pending)
                runtime.on_full_factor_insert_result(fixture.tree, req, tokens, result)

            def prepare(req, value):
                cache.prepare([req])
                self.assertIn(req.rid, cache.pending)
                api.hooks.support.fill_span(cache, cache.pending[req.rid].slots, value)

            try:
                length = 112 if scenario == "cold_split" else 128
                cold = benchmark.request(fixture, fixture.tokens[:length], "cold")
                if scenario == "interior":
                    cold.set_extend_range(0, 33)
                prepare(cold, 5)
                save("cold_capture")
                inserted = benchmark.insert(fixture, cold)
                publish(cold, inserted, cold.origin_input_ids[:33]
                        if scenario == "interior" else None)
                self.assertNotIn(cold.rid, cache.pending)
                self.assertTrue(cache.records)
                runtime.finish_state_installs(cold.rid)
                save("cold_publish")

                if scenario == "cold_split":
                    fixture.endpoint_node(fixture.tokens[:57])
                    self.assertEqual(sorted((r.span_start, r.span_stop)
                                            for r in cache._node_records.values()),
                                     [(0, 57), (57, 112)])
                    save("real_split")
                    match = fixture.match(fixture.tokens[:112], endpoint=112)
                    self.assertTrue(match.convreplay_restore_accepted)
                    leaf = fixture.tree.tree_core.node_by_id(match.last_device_node)
                    record = cache._node_records[leaf.id]
                    warm = benchmark.request(fixture, fixture.tokens, "warm")
                    warm.prefix_indices, warm.last_node = match.device_indices, match.last_device_node
                    warm.set_extend_range(112, 128)
                    warm.sampling_params.custom_params.update(
                        convreplay_restore_group=record.group, convreplay_restore_endpoint=112)
                    self.assertTrue(cache.acquire(warm.rid, record.group, 112))
                    cache.observe_match(fixture.tree, warm, match)
                    cache.prepare([warm])
                    self.assertIn(warm.rid, cache.pending)
                    api.hooks.support.fill_span(cache, cache.pending[warm.rid].slots[112:], 9)
                    publish(warm, benchmark.insert(fixture, warm, prefix=match.device_indices))
                    runtime.finish_state_installs(warm.rid)
                    self.assertEqual(max(r.span_stop for r in cache.records.values()), 128)
                    save("publish_after_split")
                else:
                    self.assertEqual(cache.information_stats[
                        "publish_fallback_effective_endpoint"], 1)
                    node = fixture.endpoint_node(fixture.tokens[:33])
                    self.assertEqual(cache._node_records[node.id].span_stop, 33)
                    save("interior_fallback")

                aborted = benchmark.request(fixture, tuple(range(1000, 1064)), "unpublished")
                available = cache.pool.available_pages
                prepare(aborted, 11)
                self.assertLess(cache.pool.available_pages, available)
                save("unpublished_capture")
                runtime.finish_state_installs(aborted.rid)
                self.assertNotIn(aborted.rid, cache.pending)
                self.assertEqual(cache.pool.available_pages, available)
                save("finish_cancel")
                runtime.finish_state_installs(aborted.rid)
                self.assertEqual(receipts[f"{scenario}.finish_cancel"], snapshot(fixture))
                benchmark.guard(fixture)
            finally:
                for rid in set(cache.pending) | set(cache.leases) | set(cache.continuations):
                    runtime.finish_state_installs(rid)
                cache.clear()
                fixture.assert_drained()
            save("drained")
        return receipts

    def test_real_cpu_publication_states_match(self):
        receipts = []
        for side in ("old", "new"):
            child = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--publication-side", side],
                cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                capture_output=True, timeout=180)
            self.assertEqual(child.returncode, 0,
                             f"{side}: {child.stderr.decode(errors='replace')}")
            receipts.append(pickle.loads(child.stdout))
        self.assertEqual(tuple(receipts[0]), tuple(receipts[1]))
        for phase in receipts[0]:
            with self.subTest(phase=phase):
                self.assertEqual(receipts[0][phase], receipts[1][phase])
        print(f"PASS: {len(receipts[0])} real CPU U4 states; no State transition/planner coverage")


if __name__ == "__main__":
    if "--publication-side" in sys.argv:
        side = sys.argv[sys.argv.index("--publication-side") + 1]
        if side not in ("old", "new"):
            raise ValueError(side)
        PublicationRuntimeDifferential.setUpClass()
        case = PublicationRuntimeDifferential("test_real_cpu_publication_states_match")
        with redirect_stdout(sys.stderr):
            receipt = case.exercise(side)
        sys.stdout.buffer.write(pickle.dumps(receipt))
    else:
        unittest.main()
