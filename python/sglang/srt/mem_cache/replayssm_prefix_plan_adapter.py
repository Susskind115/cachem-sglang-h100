"""Translate a Planner V2 chain plan into the runtime desired-layout contract."""

from __future__ import annotations

from collections.abc import Sequence

from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMDesiredPlan,
    ReplaySSMEdgeMode,
    ReplaySSMStateTier,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMReplicaTier,
)

_STATE_TIER = {
    ReplaySSMStateTier.HBM: ReplaySSMReplicaTier.HBM,
    ReplaySSMStateTier.DRAM: ReplaySSMReplicaTier.DRAM,
}

_FACTOR_TIER = {
    ReplaySSMEdgeMode.FACTOR_HBM: ReplaySSMReplicaTier.HBM,
    ReplaySSMEdgeMode.FACTOR_DRAM: ReplaySSMReplicaTier.DRAM,
}


def desired_plan_to_layout(
    *,
    plan: ReplaySSMDesiredPlan,
    nodes: Sequence[ReplaySSMLogicalNodeId],
    edges: Sequence[ReplaySSMLogicalEdgeId],
    block: ReplaySSMPrefixBlockConfig,
    compatibility: ReplaySSMCompatibilityKey,
) -> ReplaySSMDesiredLayout:
    nodes = tuple(nodes)
    edges = tuple(edges)
    if (
        len(nodes) != len(edges) + 1
        or len(plan.node_state) != len(nodes)
        or len(plan.edge_mode) != len(nodes)
    ):
        raise ValueError("Planner and runtime chain array lengths do not match")
    if not nodes:
        raise ValueError("runtime chain must contain ROOT")
    namespace = nodes[0].namespace
    if any(node.namespace != namespace for node in nodes):
        raise ValueError("runtime chain nodes must share one namespace")
    if plan.node_state[0] is not None or plan.edge_mode[0] is not None:
        raise ValueError("ROOT cannot have persistent State or incoming edge mode")
    for index, edge in enumerate(edges):
        if edge.parent != nodes[index] or edge.child != nodes[index + 1]:
            raise ValueError("runtime edges do not form the supplied canonical chain")

    states = {}
    factors = {}
    endpoint_states = set()
    endpoint_factors = set()
    for index in range(1, len(nodes)):
        node = nodes[index]
        edge = edges[index - 1]
        state_tier = plan.node_state[index]
        edge_mode = plan.edge_mode[index]
        if state_tier is not None:
            if edge_mode is not None:
                raise ValueError("a planned State cannot retain its incoming edge mode")
            states[node] = frozenset({_STATE_TIER[state_tier]})
            if not block.is_state_candidate(node):
                endpoint_states.add(node)
            continue
        if edge_mode is None:
            raise ValueError("a non-State boundary requires an edge mode")
        factor_tier = _FACTOR_TIER.get(edge_mode)
        if factor_tier is None:
            if edge_mode != ReplaySSMEdgeMode.RECOMPUTE:
                raise ValueError(f"unsupported planner edge mode: {edge_mode}")
            continue
        factors[edge] = frozenset({factor_tier})
        if edge.token_length < block.factor_block_size:
            endpoint_factors.add(edge)

    return ReplaySSMDesiredLayout(
        epoch=plan.generation,
        namespace=namespace,
        compatibility=compatibility,
        block=block,
        state_replicas=states,
        factor_replicas=factors,
        endpoint_states=frozenset(endpoint_states),
        endpoint_factors=frozenset(endpoint_factors),
    )
