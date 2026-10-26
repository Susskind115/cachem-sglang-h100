"""CPU reproduction of stored-but-unreachable Full Factor alternatives.

Run: CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
     /home/wuhang/miniconda3/envs/cachem/bin/python -B
     codex_coding/src/v0.1.20.62/probe_factor_reclaim_route_zero.py
"""

from array import array
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import sys
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def run_probe(summary):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide all GPUs for this probe")
    import test_full_factor_paged_cache as pool_fixtures
    from test_full_factor_chunk_capture import request
    from test_factor_reclaim_value import Runtime, calibration, family
    from factor_reclaim_value import FactorReclaimValueAdapter
    from full_factor_paged_cache import PagedFullFactorCache
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.components.mamba_component import (
        _CONVREPLAY_LOGICAL_SPAN_DEPENDENCIES_KEY as DEPENDENCIES,
        _CONVREPLAY_LOGICAL_SPAN_KEY as ROUTE,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

    summary["stage"] = "real_cpu_tree_setup"
    # Reuse the CPU setup from test_real_tree_split_dependencies_coverage_and_namespace.
    sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))
    with patch.dict(sys.modules, {
        "sglang.test.test_utils": SimpleNamespace(CustomTestCase=unittest.TestCase)
    }):
        import test_unified_radix_cache_unittest as tree_fixtures

    original_req_pool = tree_fixtures.HybridReqToTokenPool

    def cpu_req_pool(*args, **kwargs):
        kwargs["speculative_num_draft_tokens"] = None
        return original_req_pool(*args, **kwargs)

    with (
        patch.object(tree_fixtures, "get_device", return_value="cpu"),
        patch.object(tree_fixtures, "HybridReqToTokenPool", side_effect=cpu_req_pool),
    ):
        tree, allocator, req_pool = tree_fixtures.build_fixture(
            tree_fixtures.CacheConfig(
                components=(ComponentType.FULL, ComponentType.MAMBA),
                num_layers=2, full_attention_layer_ids=(1,),
                head_num=1, head_dim=2, mamba_intermediate_size=8,
                mamba_num_heads=1, mamba_head_dim=2, mamba_state_size=2,
            )
        )
    cache = pool_fixtures.store(pages=8)
    require(type(cache) is PagedFullFactorCache, "Use the actual paged cache")
    require(cache.raw.device.type == "cpu", "Factor storage must be CPU")
    tokens = tuple(range(32))
    kv_indices = allocator.alloc(len(tokens))
    require(kv_indices is not None and kv_indices.device.type == "cpu", "CPU KV allocation")
    summary["stage"] = "insert_physical_state_then_evict"
    mamba_value = req_pool.mamba_allocator.alloc(1)
    require(mamba_value is not None, "Initial physical Mamba allocation must succeed")
    tree.insert(InsertParams(
        key=RadixKey(array("q", tokens)), value=kv_indices, mamba_value=mamba_value,
    ))
    initial_endpoint = tree.match_prefix(MatchPrefixParams(
        key=RadixKey(array("q", tokens)), convreplay_restore_endpoint=len(tokens),
        cow_mamba=False, req=None,
    ))
    require(initial_endpoint.convreplay_restore_accepted, "Initial Full-KV endpoint must exist")
    initial_leaf = tree.tree_core.node_by_id(initial_endpoint.last_device_node)
    require(initial_leaf.component_data[ComponentType.MAMBA].value is not None,
            "Initial physical Mamba State must be present")
    tracker = {component: 0 for component in ComponentType}
    tree._evict_component_device_leaf(initial_leaf.id, ComponentType.MAMBA, tracker)
    require(initial_leaf.component_data[ComponentType.MAMBA].value is None,
            "Physical Mamba State must be evicted before Factor publication")
    summary["initial_state_eviction"] = {component.name: count for component, count in tracker.items()}
    # These callbacks are the Full Factor launcher's actual validity/retirement hooks.
    req_pool._convreplay_runtime_manager = SimpleNamespace(
        has_logical_span=cache.valid,
        invalidate_logical_span=cache.invalidate,
        has_source_state=lambda _: False,
    )
    observer = Runtime({"observed": family(tokens, counts=((32, 32, 1),))})
    for name in ("_online_planner", "_state_transition", "_state_replica_refs",
                 "_state_prefix_identities", "_states"):
        setattr(cache.runtime, name, getattr(observer, name))
    cache.runtime.planner_inventory = observer.planner_inventory
    costs = calibration()
    adapter = FactorReclaimValueAdapter(cache, costs=costs)
    summary["setup"] = {
        "tree_class": type(tree).__name__, "cache_class": type(cache).__name__,
        "device": str(cache.raw.device), "tokens": list(tokens), "namespace": None,
        "factor_page_capacity": cache.pool.page_capacity,
        "physical_mamba_inserted": True, "physical_mamba_evicted_before_publication": True,
        "calibration": asdict(costs),
        "demand": {"endpoint": 32, "suffix": 32, "count": 1},
        "observer": "existing synthetic CPU demand/READY-inventory fixture; no READY States",
        "capture": "actual prepare/publish lifecycle; synthetic CPU factor payload, no model execution",
    }

    def normal_match():
        result = tree.match_prefix(MatchPrefixParams(
            key=RadixKey(array("q", tokens)), cow_mamba=False, req=None,
        ))
        node = tree.tree_core.node_by_id(result.best_match_node)
        component = node.component_data[ComponentType.MAMBA]
        route = component.metadata.get(ROUTE)
        return {
            "device_indices": result.device_indices.tolist(),
            "device_index_count": len(result.device_indices),
            "full_kv_hit_length": result.full_kv_hit_length,
            "best_match_node": int(result.best_match_node),
            "route": asdict(route) if route is not None else None,
            "physical_mamba_present": component.value is not None,
            "convreplay_restore_accepted": result.convreplay_restore_accepted,
            "cow_mamba": False, "req": None, "explicit_restore_endpoint": None,
        }

    def full_kv_node():
        result = tree.match_prefix(MatchPrefixParams(
            key=RadixKey(array("q", tokens)), convreplay_restore_endpoint=len(tokens),
            cow_mamba=False, req=None,
        ))
        require(result.convreplay_restore_accepted, "Explicit endpoint must have Full-KV")
        require(result.device_indices.tolist() == kv_indices.tolist(), "Full-KV remains intact")
        node = tree.tree_core.node_by_id(result.last_device_node)
        require(node.component_data[ComponentType.MAMBA].value is None,
                "Physical Mamba State must not mask logical routing")
        return node

    def capture(rid):
        req = request(rid, len(tokens), origin=tokens)
        cache.prepare([req])
        record = cache.pending[rid]
        pool_fixtures.fill_span(cache, record.slots, 5)
        cache.publish(tree, req, req.origin_input_ids)
        require(cache.valid(record.binding, len(tokens)), "Published record must be valid")
        require(not record.readers, "Whole retirement must not be reader-blocked")
        return record

    summary["stage"] = "initial_full_kv_without_state"
    leaf = full_kv_node()
    summary["initial_match"] = normal_match()
    require(summary["initial_match"]["device_index_count"] == 0, "Initial query must miss")

    summary["stage"] = "publish_a"
    a = capture("A")
    summary["after_a_match"] = normal_match()
    require(summary["after_a_match"]["route"]["group"] == a.group, "A must own initial route")
    require(summary["after_a_match"]["device_index_count"] == 32, "A must provide a logical hit")
    adapter.refresh()
    summary["a_only_loss_ms"] = adapter.loss(a, 0)
    require(summary["a_only_loss_ms"] == 2.0, "Fixture must establish positive isolated value")

    summary["stage"] = "publish_b_and_value"
    b = capture("B")
    require(a.tokens == b.tokens and a.group != b.group, "Same content, distinct records")
    require(set(a.ref.pages).isdisjoint(b.ref.pages), "Independent full captures must not share pages")
    metadata = leaf.component_data[ComponentType.MAMBA].metadata
    summary["before_retire"] = {
        "a_group": a.group, "b_group": b.group,
        "a_valid": cache.valid(a.binding, 32), "b_valid": cache.valid(b.binding, 32),
        "a_pages": [asdict(page) for page in a.ref.pages],
        "b_pages": [asdict(page) for page in b.ref.pages],
        "current_route": asdict(metadata[ROUTE]),
        "dependencies": [asdict(binding) for binding in metadata[DEPENDENCIES].values()],
        "normal_match": normal_match(),
    }
    require(metadata[ROUTE] == b.binding, "B must overwrite the actual route")
    adapter.coverage_changed()
    adapter.refresh()
    summary["b_loss_ms"] = adapter.loss(b, 0)
    summary["valuation_before_retire"] = adapter.report()
    summary["rows_by_record"] = {
        record.group: [asdict(row) for row in rows]
        for record, rows in zip(adapter.snapshot.records, adapter.snapshot.rows_by_record)
    }
    require(adapter.snapshot.reason is None and adapter.snapshot.demand_rows == 1,
            "Known positive empirical demand must exist")
    require(adapter.snapshot.ready_states == 0, "READY States must not explain zero")
    require(summary["b_loss_ms"] == 0.0, "B must have zero loss because A ties its coverage")
    require(summary["before_retire"]["normal_match"]["device_index_count"] == 32,
            "B must provide the normal tree hit before retirement")

    summary["stage"] = "retire_b"
    free_before = cache.pool.available_pages
    cache.reclaim_record(b, required_pages=1)
    summary["after_retire"] = {
        "a_in_records": cache.records.get(a.group) is a,
        "a_valid": cache.valid(a.binding, 32), "a_pool_live": cache.pool.is_live(a.ref),
        "a_lifecycle": cache.pool._lifecycle(a.ref).name,
        "b_in_records": b.group in cache.records, "b_valid": b.valid,
        "current_route": asdict(metadata[ROUTE]) if ROUTE in metadata else None,
        "dependencies": [asdict(binding) for binding in metadata.get(DEPENDENCIES, {}).values()],
        "freed_pages": cache.pool.available_pages - free_before,
        "normal_match": normal_match(),
    }
    require(summary["after_retire"]["a_valid"] and summary["after_retire"]["a_pool_live"],
            "Alternative A must remain valid and physically live")
    require(not summary["after_retire"]["b_in_records"] and not b.valid, "B must retire")
    require(metadata.get(ROUTE) is None, "Retirement must not restore A's route")
    require(a.binding in metadata[DEPENDENCIES].values(), "A remains a dependency only")
    require(summary["after_retire"]["normal_match"]["device_index_count"] == 0,
            "Actual normal tree lookup must lose the logical hit")
    full_kv_node()
    summary["full_kv_still_available_after_retire"] = True
    summary["confirmed_false_zero"] = True
    summary["status"] = "reproduced"
    summary["stage"] = "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="factor_route_zero_diagnosis_r1")
    args = parser.parse_args()
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("--tag must be one directory name")
    output = RESULTS / args.tag / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = output.open("x")
    except FileExistsError:
        parser.error(f"Refusing to overwrite existing evidence: {output}")
    summary = {
        "status": "not_reproduced", "confirmed_false_zero": False,
        "stage": "imports", "scope": "CPU tree-routing diagnostic; synthetic costs, no GPU/performance evidence",
        "command": "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/wuhang/miniconda3/envs/cachem/bin/python -B codex_coding/src/v0.1.20.62/probe_factor_reclaim_route_zero.py --tag " + shlex.quote(args.tag),
        "tag": args.tag,
    }
    summary["argv"] = sys.argv
    with stream:
        try:
            run_probe(summary)
        except Exception as error:
            summary["error"] = {"type": type(error).__name__, "message": str(error),
                                "traceback": traceback.format_exc()}
        stream.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": summary["status"], "stage": summary["stage"],
                      "summary": str(output), "error": summary.get("error")}))
    return 0 if summary["confirmed_false_zero"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
