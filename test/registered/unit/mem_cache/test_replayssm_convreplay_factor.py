import pytest
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ARM_C_PAYLOAD_COMPONENTS,
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayFactorPool,
    ReplaySSMConvReplayLifecycle,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixStateBinding,
)


def _compat():
    return ReplaySSMCompatibilityKey(
        model_id="qwen3.5-35b",
        model_revision="r1",
        tp_rank=0,
        tp_size=1,
        dtype="bf16",
        layer_group="all-gdn",
    )


def _node(length):
    return ReplaySSMLogicalNodeId("dsg", f"prefix-{length}", length)


def _state_binding(node):
    return ReplaySSMPrefixStateBinding(node=node, compatibility=_compat())


def test_convreplay_descriptor_has_arbitrary_endpoint_and_arm_c_payload_only():
    descriptor = ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(333))
    assert descriptor.token_length == 13
    assert descriptor.page_count == 1
    assert descriptor.payload_components == ARM_C_PAYLOAD_COMPONENTS
    assert "factor_d" not in descriptor.payload_components
    assert "factor_k" not in descriptor.payload_components


def test_convreplay_pool_accounts_pages_as_state_equivalents_and_shares_refs():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=8)
    ref = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(448))
    )
    assert len(ref.pages) == 8
    assert ref.memory_state_equivalents == 1.0
    assert pool.available_pages == 0
    pool.acquire(ref)
    report = pool.memory_report()
    assert report.factor_chains == 1
    assert report.factor_pages == 8
    assert report.reader_refs == 8
    pool.release_reader(ref)
    pool.release_cache(ref)
    assert not pool.is_live(ref)
    assert pool.available_pages == 8


def test_convreplay_restore_once_materializes_state_for_later_consumers():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=1)
    ref = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(336))
    )
    restoring = pool.begin_restore(ref)
    assert restoring.restore_count == 1
    materialized = pool.finish_materialization(
        restoring, state_binding=_state_binding(_node(336))
    )
    assert materialized.lifecycle == ReplaySSMConvReplayLifecycle.STATE_READY
    assert pool.state_binding(materialized).node.token_length == 336
    # A second consumer must reuse the State rather than replay the chain.
    assert pool.begin_restore(materialized).restore_count == 1
    assert pool.memory_report().restore_once_chains == 1


def test_convreplay_materialization_separates_logical_binding_and_state_ref():
    class LiveStatePool:
        def __init__(self, live_ref):
            self.live_ref = live_ref

        def is_live(self, ref):
            return ref is self.live_ref

    pool = ReplaySSMConvReplayFactorPool(page_capacity=1)
    ref = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(336))
    )
    restoring = pool.begin_restore(ref)
    state_ref = object()
    with pytest.raises(ValueError, match="State replica ref"):
        pool.finish_materialization(
            restoring,
            state_binding=_state_binding(_node(336)),
            state_pool=LiveStatePool(state_ref),
        )
    materialized = pool.finish_materialization(
        restoring,
        state_binding=_state_binding(_node(336)),
        state_ref=state_ref,
        state_pool=LiveStatePool(state_ref),
    )
    assert materialized.materialized_state.node.token_length == 336
    assert materialized.materialized_state_ref is state_ref


def test_convreplay_failed_restore_can_retire_or_retain_for_retry():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=1)
    ref = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(321))
    )
    restoring = pool.begin_restore(ref)
    retained = pool.fail_restore(restoring, retain=True)
    assert retained.lifecycle == ReplaySSMConvReplayLifecycle.FAILED
    with pytest.raises(RuntimeError, match="cannot start restore"):
        pool.begin_restore(retained)
    retired = pool.fail_restore(retained, retain=False)
    assert retired.lifecycle == ReplaySSMConvReplayLifecycle.RETIRED
    assert pool.available_pages == 1


def test_convreplay_rejects_materialization_of_wrong_state():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=1)
    ref = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(331))
    )
    restoring = pool.begin_restore(ref)
    with pytest.raises(ValueError, match="match the Factor stop"):
        pool.finish_materialization(restoring, state_binding=_state_binding(_node(332)))
