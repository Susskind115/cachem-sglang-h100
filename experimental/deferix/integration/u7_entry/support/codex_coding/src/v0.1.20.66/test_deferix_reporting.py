"""U7 CPU-only flat-report parity; synthetic counters are not measurements."""

import ast
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
import torch
from sglang.srt.mem_cache.full_factor import reporting
from sglang.srt.mem_cache.full_factor.linear_state_prior import LinearStatePriorConfig
from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode


@dataclass
class ArenaReport:
    backing_bytes: int
    state_capacity: int


@dataclass
class OwnershipReport:
    capacity_bytes: int
    page_capacity: int


def extract(filename, names, namespace):
    path = ROOT / "codex_coding/src/v0.1.20.62" / filename
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return NS(**{name: namespace[name] for name in names})


def fixture():
    backing = torch.zeros(272 * 512, dtype=torch.uint8, device="cpu")
    temporal = backing.view(torch.float32).view(1, 272, 128)
    raw = backing.view(torch.bfloat16).view(2176, 1, 2, 16)
    spec = NS(layers=1, conv_dim=2, conv_dtype=torch.bfloat16, page_tokens=16)
    g, beta = (torch.zeros(7, dtype=torch.float32) for _ in range(2))
    ownership = OwnershipReport(backing.numel(), raw.shape[0])
    factors = NS(spec=spec, conv_inputs=raw, factor_g=g, factor_beta=beta,
                 page_capacity=raw.shape[0], capacity_bytes=g.nbytes + beta.nbytes,
                 memory_report=lambda: ownership)
    store_report = dict(reclaim_context="node", tokens=0)
    adapter = NS(use_record_input_proof=True, use_incremental_records=True,
                 use_record_events=False, records_check_mode="fixture")
    store = NS(raw=raw, g=g, beta=beta, capacity=34816,
               zero_state=torch.zeros(3), zero_conv=torch.zeros(5),
               slots=torch.zeros(2, dtype=torch.int64), gate_slots=torch.zeros(4, dtype=torch.int32),
               stats={"direct_graph_torch_bytes": 64}, report=lambda: dict(store_report),
               direct_library=NS(graphs={8192: object(), 128: object()}), value_adapter=adapter,
               use_restore_identity_reuse=True, use_boundary_identity_reuse=False,
               use_radix_fact_view=True, use_fact_event_ledger=False, use_topology_delta=True,
               _restore_identity_cache={"r": (None, [128, 256])},
               use_cross_transaction_group_rows=True, use_lightweight_split_publish=False,
               use_lightweight_withdraw_delta=True, use_withdraw_fact_count_fix=False,
               use_ready_prefix_inheritance=True, information_features={"fixture"},
               information_stats={"hits": 0}, use_native_state=True,
               use_native_sequence_identity=True)
    pool = NS(temporal=temporal, conv=[torch.zeros(1, 272, 2)], capacity=272,
              available_size=lambda: 269)
    arena_report = ArenaReport(backing.numel(), pool.capacity)
    arena = NS(backing=backing, protected_state_slots=16, report=lambda: arena_report)
    comm = NS(max_pull_size=32, max_push_size=64, disabled=False, _graph_counter=2,
              config=NS(graph={"enabled": True}, eager={"enabled": False}))
    graph = NS(capture_num_tokens=[128, 8192], max_num_tokens=8192,
               backend=NS(_graphs={}), gdn_graph_stats={"captures": 0})
    planner = NS(_unified_planner=NS(config=NS(max_local_budget_state_equivalents=16)),
                 families={"family": object()}, global_allocator="dp", async_planning=True,
                 budget_state_equivalents=272, _ab_planner=object(),
                 use_ready_prefix_inheritance=False, use_native_sequence_identity=True)
    runner = NS(tp_rank=0, model=NS(parameters=lambda: (), buffers=lambda: ()),
                token_to_kv_pool=NS(size=64, get_kv_size_bytes=lambda: (256, 128)),
                req_to_token_pool=NS(mamba_pool=NS(mamba_cache=NS(mem_usage_bytes=lambda: 96))),
                server_args=NS(disable_overlap_schedule=True, convreplay_state_capture="leftsnap"),
                prefill_cuda_graph_runner=graph, tp_group=NS(ca_comm=comm))
    return NS(_full_factor_store=store, _full_factor_shared_budget=272,
              _full_factor_token_capacity=34816, materialized_state_pool=pool,
              hot_arena=arena, shared_factor_pool=factors, model_runner=runner,
              conv_window_pool=NS(windows=torch.zeros(11)),
              install_graph_states=[NS(staging_bytes=32, metadata_bytes=8)],
              _online_planner=planner,
              _runtime_plan_catalog=NS(plans={"family": NS(selected_lattice_states=(128, 256))}),
              shared_storage=NS(snapshot=lambda: {"state_slots": 3, "factor_pages": 0}),
              _deferix_observer=NS(peak_state_slots=5, head_stats={}, kv_reclaim_calls={"evict": 0},
                                   measurements={}),
              _deferix_config=NS(state_prior_mode="tail", state_prior_strength=3.0, audited=False),
              _planner_execution="async", _async_worker=NS(execution_mode="thread"),
              _planner_execution_stats={"submitted": 0}, use_plan_identity_reuse=True,
              _plan_identity_cache={"p": (None, [128])}, candidate_maintenance="fixture",
              state_planner="fixture", group_rows_key_rebind={"enabled": False})


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.runtime = r = fixture()
        stack = self.enterContext(ExitStack())
        for name in ("init", "_lazy_init"):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError("CUDA init")))
        # Deliberately synthetic allocator values, shared by both report paths.
        for name, value in dict(memory_allocated=1 << 20, memory_reserved=2 << 20,
                                max_memory_allocated=3 << 20, max_memory_reserved=4 << 20,
                                mem_get_info=(5 << 20, 8 << 20)).items():
            stack.enter_context(patch.object(torch.cuda, name, return_value=value))
        stack.enter_context(patch.dict(os.environ, FACTOR_MEMORY_METHOD="full_factor"))
        full = NS(STORE=r._full_factor_store)
        first = extract("launch_memory_comparison.py",
                        ("nbytes", "model_storage_bytes", "memory_snapshot"),
                        dict(torch=torch, os=os, asdict=asdict, full=full,
                             hooks=NS(rank=lambda: r.model_runner.tp_rank),
                             PEAK_STATE_SLOTS=r._deferix_observer.peak_state_slots))
        old = extract("launch_toolmind_paged_full.py", ("memory_snapshot",),
                      dict(asdict=asdict, full=full, IS_FULL=True, FACTOR_CAPACITY=34816,
                           STATE_EQUIVALENTS=272, KV_RECLAIM_CALLS=r._deferix_observer.kv_reclaim_calls,
                           budget=NS(original_snapshot=first.memory_snapshot, accounting=first)))
        self.base, self.old = first.memory_snapshot(r), old.memory_snapshot(r)
        self.new = reporting.memory_snapshot(r)

    def test_all_legacy_fields_and_shared_bytes(self):
        r, new = self.runtime, self.new
        storage = r.hot_arena.backing.untyped_storage().data_ptr()
        for tensor in (r.materialized_state_pool.temporal, r._full_factor_store.raw):
            self.assertEqual(tensor.untyped_storage().data_ptr(), storage)
            self.assertEqual(tensor.device.type, "cpu")
        independent = [r._full_factor_store.g, r._full_factor_store.beta,
                       r._full_factor_store.zero_state, r._full_factor_store.zero_conv,
                       r._full_factor_store.slots, r._full_factor_store.gate_slots,
                       r.conv_window_pool.windows, *r.materialized_state_pool.conv]
        pointers = [tensor.untyped_storage().data_ptr() for tensor in independent]
        self.assertEqual(len(set([storage, *pointers])), len(pointers) + 1)
        self.assertLessEqual(self.base.keys(), self.old.keys())
        for key, value in self.old.items():
            with self.subTest(field=key):
                self.assertIn(key, new)
                self.assertEqual(new[key], value)
        self.assertEqual(new["components"]["shared_state_factor_arena_bytes"], 272 * 512)
        self.assertEqual(new["components"]["persistent_state_arena_bytes"], 0)
        self.assertEqual(new["budget_accounting"]["state_to_factor_tokens"], 128)
        self.assertIsNone(new["budget_accounting"]["full_factor_raw_bytes"])
        self.assertEqual(new["torch_allocated_bytes"],
                         sum(new["components"].values()) + new["other_allocated_bytes"])

    def test_added_fields_reflect_owner_attributes(self):
        r = self.runtime
        s, p, c = r._full_factor_store, r._online_planner, r._deferix_config
        graph, comm = r.model_runner.prefill_cuda_graph_runner, r.model_runner.tp_group.ca_comm
        ar = dict(class_=type(comm).__name__)
        ar = {"class": ar["class_"], "max_pull_size": comm.max_pull_size,
              "max_push_size": comm.max_push_size,
              "config": {name: getattr(comm.config, name) for name in ("graph", "eager")}}
        expected = dict(
            custom_all_reduce_v2=dict(ar, disabled=comm.disabled, graph_inputs_registered=comm._graph_counter),
            prefill_graph=dict(buckets=graph.capture_num_tokens, shapes=[], stats=graph.gdn_graph_stats),
            planner_execution=dict(mode=r._planner_execution, snapshot_protocol="versioned_snapshot",
                                   local_executor=r._async_worker.execution_mode, background_worker=True,
                                   counters=r._planner_execution_stats),
            replay_execution=dict(state_capture=r.model_runner.server_args.convreplay_state_capture,
                                  buckets=graph.capture_num_tokens, graph_max_tokens=graph.max_num_tokens,
                                  ar=ar, ar_disabled=comm.disabled, async_planner=p.async_planning,
                                  ab_enabled=p._ab_planner is not None,
                                  factor_reclaim_context=s.report()["reclaim_context"],
                                  linear_state_prior=asdict(LinearStatePriorConfig(
                                      mode=c.state_prior_mode, strength=c.state_prior_strength)),
                                  planner_execution=r._planner_execution, snapshot_planning=p.async_planning,
                                  candidate_maintenance=r.candidate_maintenance,
                                  state_planner=r.state_planner, audited=c.audited),
            boundary_identity_reuse=dict(plan=r.use_plan_identity_reuse,
                                         restore=s.use_restore_identity_reuse, tree=s.use_boundary_identity_reuse),
            boundary_identity_contract=dict(identity_mode=prefix_identity_mode(),
                                            use_radix_fact_view=s.use_radix_fact_view,
                                            use_fact_event_ledger=s.use_fact_event_ledger,
                                            use_topology_delta=s.use_topology_delta,
                                            use_record_input_proof=s.value_adapter.use_record_input_proof),
            boundary_identity_cache=dict(plan_groups=len(r._plan_identity_cache),
                                         plan_endpoints=sum(len(v[1]) for v in r._plan_identity_cache.values()),
                                         restore_prefixes=len(s._restore_identity_cache),
                                         restore_endpoints=sum(len(v[1]) for v in s._restore_identity_cache.values())),
            ready_prefix_inheritance=dict(enabled=s.use_ready_prefix_inheritance,
                                           planner_enabled=p.use_ready_prefix_inheritance),
            records_incremental=s.value_adapter.use_incremental_records,
            records_event_scope=s.value_adapter.use_record_events,
            records_check_mode=s.value_adapter.records_check_mode,
            native_information_reuse=dict(enabled=True, features=sorted(s.information_features),
                                           identity_mode=prefix_identity_mode(), counters=s.information_stats,
                                           native_state=s.use_native_state),
            native_sequence_identity=dict(enabled=s.use_native_sequence_identity,
                                           identity_mode=prefix_identity_mode(),
                                           cache_policy_changed=False, retained_native_buffers=False,
                                           planner_integer_input=p.use_native_sequence_identity),
            group_rows_key_rebind=r.group_rows_key_rebind)
        for name in ("cross_transaction_group_rows", "lightweight_split_publish",
                     "lightweight_withdraw_delta", "withdraw_fact_count_fix"):
            expected[name] = dict(enabled=getattr(s, "use_" + name))
        self.assertEqual({key: value for key, value in self.new.items() if key not in self.old}, expected)
        del r.candidate_maintenance, r.state_planner, c.audited, r.group_rows_key_rebind
        absent = reporting.memory_snapshot(r)
        for name in ("candidate_maintenance", "state_planner", "audited"):
            self.assertNotIn(name, absent["replay_execution"])
        self.assertNotIn("group_rows_key_rebind", absent)


if __name__ == "__main__":
    unittest.main(verbosity=2)
