"""Untimed CPU integration of the bootstrap-selected factory and runtime hooks.

PATH=/home/wuhang/miniconda3/envs/cachem/bin:$PATH \
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
/home/wuhang/miniconda3/envs/cachem/bin/python -B \
codex_coding/src/v0.1.20.65/test_native_information_production.py

Each mode gets a fresh interpreter. Reuse the hooks/NT5 CPU resource boundary;
retain real Runtime core initialization, legacy State registration, Req/tree,
Factor ownership and actual launcher callbacks. Routing policy selection is
fixed, and CUDA accounting is omitted. No model execution, State capture
arithmetic, outer model-resource constructor, GPU, or timing is certified.
"""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).resolve()
CONFIG = ROOT / "codex_coding/results/v0.1.20.65/records_scan_profile_20261020/event_configuration.json"
sys.dont_write_bytecode = True


def worker(mode):
    template = json.loads(CONFIG.read_text())["launch_templates"]["full_factor"]
    os.environ.update(template["environment"])
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", MAX_JOBS="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        LIFECYCLE_INSTRUMENT="0", LIFECYCLE_NSYS="0",
        SGLANG_CONVREPLAY_IDENTITY_MODE="sglang_uint32")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    for name in ("DEFERIX_NATIVE_INFORMATION_REUSE", "DEFERIX_NATIVE_INFORMATION_FEATURES",
                 "DEFERIX_NATIVE_TREE_FULL_FACTOR", "DEFERIX_NATIVE_PREFIX_INVARIANTS"):
        os.environ.pop(name, None)
    for directory in ("main_lib/sglang/python", "codex_coding/src/v0.1.20.61",
                      "codex_coding/src/v0.1.20.62"):
        sys.path.insert(0, str(ROOT / directory))

    import torch
    from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager

    core_init = ReplaySSMConvReplayRuntimeManager.__init__
    import launch_records_event_scope as records
    from launch_native_information_reuse import bootstrap

    argv = list(template["argv"][2:])
    if mode != "default":
        argv.extend(("--native-information-reuse", mode))
    original = records.bootstrap

    def cpu_accounting(options):
        entry = original(options)
        entry.base.budget.accounting.memory_snapshot = lambda runtime: {"cpu_accounting": True}
        return entry

    with patch.object(records, "bootstrap", side_effect=cpu_accounting):
        entry = bootstrap(argv)
    full = entry.base.full
    import test_native_tree_hooks as hooks
    from test_full_factor_paged_cache import store as cpu_store, fill_span
    from sglang.srt.mem_cache.base_prefix_cache import DecLockRefParams
    from tree_factor_cache import TreeFullFactorCache

    enabled = mode == "on"
    assert (full.FullFactorCache.__name__ == "NativeInformationFullFactorCache") == enabled
    if not enabled:
        assert full.FullFactorCache is TreeFullFactorCache
    if not enabled:
        assert full.Runtime.on_full_factor_request_match.__module__ == (
            "sglang.srt.mem_cache.replayssm_convreplay_runtime")
    assert full.Runtime.on_full_factor_insert_result.__module__ == (
        "sglang.srt.mem_cache.replayssm_convreplay_runtime")

    # Same small CPU pool as NT5, with a real Runtime rather than bound methods
    # on a namespace. Do not run the model/GPU resource constructor chain.
    resources = cpu_store(pages=32)
    args = NS(enable_convreplay_online_planner=True, convreplay_online_state_only=True,
              convreplay_online_planner_policy="unified", convreplay_online_cache_budget=4,
              convreplay_online_async_planner=False,
              convreplay_online_ab_cost_path=argv[argv.index("--convreplay-online-ab-cost-path") + 1],
              mamba_cache_chunk_size=64)
    runtime = full.Runtime.__new__(full.Runtime)
    core_init(runtime, NS(server_args=args))
    runtime.shared_factor_pool = resources.pool
    runtime.hot_arena = resources.runtime.hot_arena
    cache = full.FullFactorCache(runtime)
    full.STORE = cache
    runtime._full_factor_store = cache
    tree, allocator, pool = hooks.fixture(hybrid=True)
    pool._convreplay_runtime_manager = runtime
    assert not hasattr(runtime, "_native_state")
    assert runtime._factor_transition is None
    assert not cache.value_adapter.use_incremental_records
    assert not cache.value_adapter.use_record_events
    assert not cache.value_adapter.use_record_input_proof
    assert bool(getattr(cache, "requires_native_insert_result", False)) == enabled
    requests, publications, events = [], [], []

    def request(rid, length):
        req = hooks.request(tree, pool, range(length), rid)
        req.extra_key = "production-tenant"
        requests.append(req)
        return req

    def publish(req, value):
        stop, prefix = req.extend_range.end, len(req.prefix_indices)
        cache.prepare([req])
        capture = cache.pending[req.rid]
        fill_span(cache, capture.slots[prefix:], value)
        origin = req.origin_input_ids
        # The scheduler appends the sampled token before caching the prefill KV.
        req.output_ids.append(12345)
        assert req.origin_input_ids is origin
        if enabled:
            assert cache._information_capture_matches(req, capture)
        values = torch.cat((req.prefix_indices.clone(), allocator.alloc(stop - prefix)))
        pool.write((req.req_pool_idx, slice(0, stop)), values)
        req.kv_committed_len = stop
        req.kv.kv_allocated_len = stop
        req.mamba_last_track_seqlen = stop
        start = len(events)
        tree.cache_unfinished_req(req)
        expected = ["state", "factor-insert"] if enabled else ["state", "factor-old"]
        assert events[start:] == [(name, req.rid) for name in expected], events[start:]
        assert req.rid not in cache.pending
        node = tree.tree_core.node_by_id(req.last_node)
        owner = cache._node_records[node.id]
        assert owner.valid and cache.valid(owner.binding, stop)
        assert type(owner.tokens) is tuple and owner.ref.stop.prefix_hash.startswith("sha256:")
        assert not hasattr(runtime, "_native_state")
        publications.append(dict(rid=req.rid, order=expected, output_length=len(req.output_ids),
                                 stop=stop, state_calls=1))
        tree.dec_lock_ref(req.last_node, DecLockRefParams(swa_uuid_for_lock=req.swa_uuid_for_lock))
        return owner

    state = runtime._register_tree_states_for_request
    old_publish = cache.publish

    def state_registration(*args, **kwargs):
        events.append(("state", args[1].rid))
        return state(*args, **kwargs)

    def old_publication(t, req, tokens):
        events.append(("factor-old", req.rid))
        return old_publish(t, req, tokens)

    try:
        with ExitStack() as stack:
            # Policy computation is independent of this producer/consumer test.
            stack.enter_context(patch.object(runtime, "prepare_natural_route", return_value=False))
            stack.enter_context(patch.object(runtime, "maybe_route_request", return_value=False))
            state_calls = stack.enter_context(patch.object(runtime, "_register_tree_states_for_request",
                                                           side_effect=state_registration))
            old_calls = stack.enter_context(patch.object(cache, "publish", side_effect=old_publication))
            if enabled:
                inserted = cache.publish_from_insert

                def insertion(t, req, tokens, result):
                    events.append(("factor-insert", req.rid))
                    return inserted(t, req, tokens, result)

                insert_calls = stack.enter_context(patch.object(cache, "publish_from_insert",
                                                                 side_effect=insertion))
                match_calls = stack.enter_context(patch.object(cache, "observe_match", wraps=cache.observe_match))
            cold = request("cold", 19)
            cold.init_next_round_input(tree)
            cold.set_extend_range(0, 19)
            cold_owner = publish(cold, 5)
            cache.finish(cold.rid)
            tree._evict_component_device_leaf(cold_owner.node.id, hooks.support.ComponentType.MAMBA,
                {ct: 0 for ct in hooks.support.ComponentType})
            warm = request("warm", 23)
            warm.init_next_round_input(tree)
            assert len(warm.prefix_indices) == 19 and warm.rid in cache.leases
            if enabled:
                lease = cache.leases[warm.rid]
                assert lease._information_match[0] is warm
                assert lease._information_match[2] is warm.origin_input_ids
                assert match_calls.call_count == 2
                assert cache.information_stats["matched_leases"] == 1
            # Scheduler protects the matched KV before the next insertion.
            tree.inc_lock_ref(warm.last_node)
            warm.set_extend_range(19, 23)
            warm_owner = publish(warm, 9)
            assert state_calls.call_count == 2
            if enabled:
                assert insert_calls.call_count == 2 and old_calls.call_count == 0
                assert cache.information_stats["publish_capture_checks_inherited"] == 2
                assert cache.information_stats["publish_rematches_avoided"] == 2
                assert cache.information_stats["parent_content_checks_avoided"] == 1
            else:
                assert old_calls.call_count == 2
            assert cache.acquire("payload-audit", warm_owner.group, 23)
            view = cache.leases["payload-audit"]
            for position, slot in enumerate(view.slots):
                gate = view.slots.gate_slot(position)
                base = 5 if position < 19 else 9
                for target, address, expected in ((cache.raw, slot, base),
                        (cache.g, gate, base + 1), (cache.beta, gate, base + 2)):
                    assert bool((target[address // 16, :, :, address % 16] == expected).all())
            cache.finish("payload-audit")
            cache.finish(warm.rid)
            tree.sanity_check()
            assert not torch.cuda.is_initialized()
            return dict(mode=mode, factory=type(cache).__name__, publications=publications,
                        actual_runtime=True, legacy_state_body=True, native_state=False,
                        hooks=enabled, payload_verified=True, gpu=False, timed=False,
                        state_capture_arithmetic=False, model_resource_constructor=False)
    finally:
        for req in requests:
            cache.finish(req.rid)
        cache.clear()
        assert cache.pool.available_pages == cache.pool.page_capacity
        assert cache.pool.memory_report().reader_refs == 0
        assert not tree._convreplay_logical_binding_owners
        full.STORE = None


class ProductionIntegrationTests(unittest.TestCase):
    def test_bootstrap_factory_and_runtime_callbacks(self):
        for mode in ("default", "off", "on"):
            with self.subTest(mode=mode):
                result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--worker", mode],
                    cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
                    text=True, capture_output=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                print(result.stdout, end="", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker(sys.argv[2]), sort_keys=True), flush=True)
    else:
        unittest.main(verbosity=2)
