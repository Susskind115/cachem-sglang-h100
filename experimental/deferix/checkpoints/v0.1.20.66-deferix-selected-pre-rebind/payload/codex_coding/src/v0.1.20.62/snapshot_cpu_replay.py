"""Replay real tree facts/_capture valuation over frozen READY inventory.

The original inventory producer, pool traversal and registration/refresh entry
paths are outside this boundary. Schema 1 lacks proof of original tree identities.
"""

from array import array
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT/"main_lib/sglang/python",ROOT/"codex_coding/src/v0.1.20.61"):
    if str(path) not in sys.path:
        sys.path.insert(0,str(path))

from snapshot_cpu_capture import REPLAY_BOUNDARY, TOPOLOGY_INVARIANTS, semantic_snapshot, supported_topology


def _proof_status(capsule):
    schema = capsule["schema"]
    if schema == 1:
        return "legacy_schema1_original_invariants_unproven"
    if schema != 2:
        raise AssertionError(f"Unsupported CPU capsule schema: {schema}")
    proof = capsule.get("topology_proof", {})
    if (capsule.get("replay_boundary") != REPLAY_BOUNDARY or proof.get("version") != 1
            or any(proof.get("invariants", {}).get(name) is not True for name in TOPOLOGY_INVARIANTS)
            or proof.get("records") != len(capsule["records"])
            or proof.get("nodes") != len(capsule["nodes"])
            or proof.get("canonical") != len(capsule["canonical"])):
        raise AssertionError("Schema 2 requires complete original topology proof and frozen-inventory boundary")
    return "capture_asserted_original_invariants"


def reconstruct(capsule):
    """Reconstruct valuation fields; inventory construction is deliberately excluded."""
    from factor_reclaim_value import FactorReclaimValueAdapter, CostCalibration, SnapshotLimits
    from full_factor_cache import Record
    from tree_factor_cache import TreeFullFactorCache
    from sglang.srt.mem_cache.base_prefix_cache import ConvReplayLogicalSpanBinding
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType, UnifiedTreeCore, UnifiedTreeNode
    from sglang.srt.mem_cache.convreplay_demand_profile import GroupDemandProfile, DemandSnapshot
    from sglang.srt.mem_cache.convreplay_demand_posterior import DemandPosteriorConfig

    proof_status = _proof_status(capsule)
    nodes = {}
    for row in capsule["nodes"]:
        node = UnifiedTreeNode((ComponentType.FULL,ComponentType.MAMBA))
        node.id = row["id"]
        node.key = RadixKey(array("q",row["tokens"]),row["extra_key"])
        assert node.key.is_bigram == row["is_bigram"]
        node.component_data[ComponentType.FULL].value = True if row["full"] else None
        nodes[node.id] = node
    for row in capsule["nodes"]:
        node = nodes[row["id"]]
        node.parent = nodes[row["parent"]] if row["parent"] is not None else None
        node.children = {key:nodes[child] for key,child in row["children"]}
    core = UnifiedTreeCore.__new__(UnifiedTreeCore)
    core._node_arena = nodes
    core.root_node = nodes[capsule["root_id"]]
    core.page_size = capsule["page_size"]
    tree = NS(tree_core=core)
    store = TreeFullFactorCache.__new__(TreeFullFactorCache)
    store._reclaim_tree_facts = None
    store.records = {}
    for row in capsule["records"]:
        record = Record(row["group"],row["tokens"],range(row["slots_length"]),row["generation"],
                        valid=row["valid"],readers=row["readers"],tree=tree)
        record.node = nodes[row["node_id"]]
        record.node_id = row["node_id"]
        record.span_start,record.span_stop = row["span_start"],row["span_stop"]
        record._extra_key = row["extra_key"]
        record.binding = ConvReplayLogicalSpanBinding(*row["binding"])
        record.ref = NS(stop=ReplaySSMLogicalNodeId(**row["ref_stop"]))
        record._tree_prefix_tokens = record.tokens if row["prefix_receipt"] else None
        record._tree_edge_key = record.node.key if row["key_receipt"] else None
        store.records[record.group] = record
    store._node_records = {node_id:store.records[group] for node_id,group in capsule["canonical"]}
    store._ownership_version,store._cost_version = capsule["ownership_version"],capsule["cost_version"]
    if capsule["schema"] == 2:
        _, _, proof = supported_topology(store)
        if proof != capsule["topology_proof"]:
            raise AssertionError("Reconstructed topology differs from original proof")
    families = {}
    for row in capsule["families"]:
        profile = GroupDemandProfile.__new__(GroupDemandProfile)
        profile.__dict__.update(row["profile"])
        profile._snapshot_cache = DemandSnapshot(**row["profile_snapshot"]) if row["profile_snapshot"] else None
        families[row["group"]] = NS(planning_prefix=row["planning_prefix"], common_prefix=row["common_prefix"],
                                    prompt_lengths=row["prompt_lengths"],demand_profile=profile)
    inventory = {group:NS(states={e:None for e in endpoints},state_prefix_identities=ids)
                 for group,endpoints,ids in capsule["ready"]}
    runtime = NS(planner_inventory=lambda:inventory)
    planner = NS(families=families)
    store.runtime = runtime
    adapter = FactorReclaimValueAdapter(store,costs=CostCalibration(**capsule["costs"]),
        limits=SnapshotLimits(**capsule["limits"]),demand_config=DemandPosteriorConfig(**capsule["demand_config"]))
    adapter.use_coverage_summary = capsule["use_coverage_summary"]
    context = NS(adapter=adapter,runtime=runtime,planner=planner,epoch=capsule["epoch"],capsule=capsule,
                 replay_boundary=REPLAY_BOUNDARY,topology_proof_status=proof_status)
    reset(context)
    return context


def reset(context):
    from sglang.srt.mem_cache.convreplay_demand_profile import DemandSnapshot

    adapter, capsule = context.adapter,context.capsule
    for key,value in capsule["adapter_cache"].items():
        if key == "_demand":
            value = tuple((g,p,DemandSnapshot(**d)) for g,p,d in value) if value is not None else None
        elif isinstance(value,dict):
            value = value.copy()
        setattr(adapter,key,value)
    for row in capsule["families"]:
        profile = context.planner.families[row["group"]].demand_profile
        profile._snapshot_cache = DemandSnapshot(**row["profile_snapshot"]) if row["profile_snapshot"] else None
    adapter._stats = Counter()
    adapter._valuation_contexts = {}


def execute(context):
    """Run real valuation with captured READY values, excluding inventory production."""
    return context.adapter._capture(context.runtime,context.planner,context.epoch)


def verify(context):
    import tree_factor_facts

    original = tree_factor_facts.use_record_fact_cache
    try:
        snapshots = []
        for enabled in (False,True):
            tree_factor_facts.use_record_fact_cache = enabled
            reset(context)
            result = execute(context)
            semantic = semantic_snapshot(result)
            assert semantic == context.capsule["expected"], "Offline versus online snapshot differs"
            snapshots.append(semantic)
        assert snapshots[0] == snapshots[1]
        return dict(online_equal=True,on_off_equal=True,records=len(result.records),
                    demand_rows=result.demand_rows,ready_states=result.ready_states,
                    replay_boundary=context.replay_boundary,
                    topology_proof_status=context.topology_proof_status)
    finally:
        tree_factor_facts.use_record_fact_cache = original
