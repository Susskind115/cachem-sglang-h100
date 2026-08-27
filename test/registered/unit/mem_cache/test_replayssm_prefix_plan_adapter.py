from itertools import pairwise

import pytest
from sglang.srt.mem_cache.replayssm_prefix_plan_adapter import (
    desired_plan_to_layout,
)
from sglang.srt.mem_cache.replayssm_prefix_planner import (
    ReplaySSMDesiredPlan,
    ReplaySSMEdgeMode,
    ReplaySSMPlannerResourceUsage,
    ReplaySSMStateTier,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMReplicaTier,
)


def _compat():
    return ReplaySSMCompatibilityKey(
        model_id="qwen3.5-9b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="fp32",
        layer_group="all-gdn",
    )


def _node(length):
    return ReplaySSMLogicalNodeId("chain", f"prefix-{length}", length)


def _plan(node_state, edge_mode):
    return ReplaySSMDesiredPlan(
        generation=7,
        node_state=tuple(node_state),
        edge_mode=tuple(edge_mode),
        segments=(),
        predicted_restore_cost=1.0,
        priced_objective=2.0,
        usage=ReplaySSMPlannerResourceUsage(10, 20),
        lambda_hbm=0.1,
        lambda_dram=0.2,
        workload_confidence=0.9,
    )


def test_desired_plan_maps_states_factors_recompute_and_endpoint():
    nodes = (_node(0), _node(16), _node(32), _node(40))
    edges = tuple(
        ReplaySSMLogicalEdgeId(parent, child) for parent, child in pairwise(nodes)
    )
    plan = _plan(
        (None, None, ReplaySSMStateTier.DRAM, None),
        (
            None,
            ReplaySSMEdgeMode.FACTOR_HBM,
            None,
            ReplaySSMEdgeMode.FACTOR_DRAM,
        ),
    )
    layout = desired_plan_to_layout(
        plan=plan,
        nodes=nodes,
        edges=edges,
        block=ReplaySSMPrefixBlockConfig(16, state_stride=32),
        compatibility=_compat(),
    )
    assert layout.epoch == 7
    assert layout.state_replicas == {nodes[2]: frozenset({ReplaySSMReplicaTier.DRAM})}
    assert layout.factor_replicas == {
        edges[0]: frozenset({ReplaySSMReplicaTier.HBM}),
        edges[2]: frozenset({ReplaySSMReplicaTier.DRAM}),
    }
    assert layout.endpoint_factors == frozenset({edges[2]})


def test_desired_plan_adapter_rejects_state_with_incoming_edge_mode():
    nodes = (_node(0), _node(16))
    edges = (ReplaySSMLogicalEdgeId(nodes[0], nodes[1]),)
    plan = _plan(
        (None, ReplaySSMStateTier.HBM),
        (None, ReplaySSMEdgeMode.RECOMPUTE),
    )
    with pytest.raises(ValueError, match="incoming edge"):
        desired_plan_to_layout(
            plan=plan,
            nodes=nodes,
            edges=edges,
            block=ReplaySSMPrefixBlockConfig(16),
            compatibility=_compat(),
        )


def test_desired_plan_adapter_rejects_mismatched_chain_shape():
    with pytest.raises(ValueError, match="array lengths"):
        desired_plan_to_layout(
            plan=_plan((None,), (None,)),
            nodes=(_node(0), _node(16)),
            edges=(ReplaySSMLogicalEdgeId(_node(0), _node(16)),),
            block=ReplaySSMPrefixBlockConfig(16),
            compatibility=_compat(),
        )
