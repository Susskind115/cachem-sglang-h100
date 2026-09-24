from types import SimpleNamespace

import pytest
import torch
import sglang.srt.mem_cache.replayssm_convreplay_runtime as convreplay_runtime
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ARM_C_PAGE_TOKENS,
    ARM_C_PAYLOAD_COMPONENTS,
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayFactorPool,
    ReplaySSMConvReplayLifecycle,
    ReplaySSMConvReplayPhysicalFactorPool,
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_convreplay_install_graph import (
    ReplaySSMConvReplayInstallGraphState,
    install_staging_to_pool,
)
from sglang.srt.mem_cache.replayssm_convreplay_catalog import (
    ReplaySSMConvReplayEndpointCatalog,
)
from sglang.srt.model_executor.gdn_convreplay_restore_graph import (
    ReplaySSMConvReplayRestoreGraphLibrary,
    ReplaySSMConvReplayRestoreGraphState,
    canonical_convreplay_restore_lengths,
    select_convreplay_restore_bucket,
    split_convreplay_restore_segments,
)
from sglang.srt.model_executor.gdn_convreplay_install_graph import (
    capture_convreplay_staging,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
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


def test_convreplay_runtime_separates_capture_and_restore_slots():
    class Pool:
        def get_mamba_indices(self, req_indices):
            return req_indices + 100

        def translate_mamba_indices(self, indices):
            return indices

    class ModelRunner:
        req_to_token_pool = Pool()

    class ForwardBatch:
        req_pool_indices = torch.tensor([0, 1, 2])
        mamba_track_indices = torch.tensor([23, 24, 25])

    manager = ReplaySSMConvReplayRuntimeManager(ModelRunner())
    assert manager.shared_factor_pool is None
    assert manager.install_graph_state is None
    assert manager._capture_slots(ForwardBatch()).tolist() == [23, 24, 25]
    assert manager._restore_slots(ForwardBatch()).tolist() == [100, 101, 102]


def test_convreplay_prepare_natural_route_binds_ready_factor():
    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace())
    input_ids = list(range(330))
    endpoint = 320
    view = SimpleNamespace(
        endpoint=endpoint,
        suffix_tokens=10,
        route_method=SimpleNamespace(value="CONVREPLAY_THEN_RECOMPUTE"),
        factor_stop=endpoint,
    )
    manager._runtime_plan_catalog.plans = {
        "group-a": SimpleNamespace(
            plan_id="plan-a",
            group_id="group-a",
            prefix_identity=convreplay_runtime._token_prefix_identity(
                input_ids[:endpoint]
            ),
            endpoint_views=(view,),
        )
    }
    request = SimpleNamespace(
        origin_input_ids=input_ids,
        sampling_params=SimpleNamespace(custom_params={}),
    )

    assert not manager.prepare_natural_route(request)
    assert request.sampling_params.custom_params == {}

    manager._factors[("group-a", endpoint)] = object()
    assert manager.prepare_natural_route(request)
    assert request.sampling_params.custom_params == {
        "convreplay_restore_endpoint": endpoint,
        "convreplay_restore_group": "group-a",
    }


def test_convreplay_tensor_spec_allows_fp32_beta_for_correctness_probe():
    bf16_spec = ReplaySSMConvReplayTensorSpec(layers=2, conv_dim=8, heads_v=3)
    fp32_spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=3,
        beta_dtype=torch.float32,
    )
    expected_extra = 2 * 3 * ARM_C_PAGE_TOKENS * 2
    assert fp32_spec.bytes_per_page - bf16_spec.bytes_per_page == expected_extra


def test_convreplay_install_graph_state_starts_disabled_and_resets_metadata():
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=3,
        head_dim=2,
        beta_dtype=torch.float32,
    )
    state = ReplaySSMConvReplayInstallGraphState.allocate(
        spec=spec,
        max_tokens=32,
        device="cpu",
    )
    assert state.capture_enabled.item() == 0
    assert state.destination_slots.tolist() == [-1, -1]
    assert state.conv_inputs.shape == (2, 8, 32)
    assert state.factor_beta.dtype == torch.float32

    state.prepare(
        valid_tokens=17,
        destination_slots=[4, 7],
        generation=3,
        source_state_slot=2,
    )
    assert state.capture_enabled.item() == 1
    assert state.valid_tokens.item() == 17
    assert state.page_count.item() == 2
    assert state.destination_slots.tolist() == [4, 7]
    assert state.generation.item() == 3
    assert state.source_state_slot.item() == 2
    assert state.capture_offset.item() == 0
    with pytest.raises(RuntimeError, match="pending install"):
        state.prepare(
            valid_tokens=16,
            destination_slots=[1],
            generation=4,
            source_state_slot=2,
        )

    state.reset()
    assert state.capture_enabled.item() == 0
    assert state.valid_tokens.item() == 0
    assert state.page_count.item() == 0
    assert state.destination_slots.tolist() == [-1, -1]
    assert state.generation.item() == -1
    assert state.source_state_slot.item() == -1


def test_convreplay_runtime_preallocates_install_graph_storage():
    temporal = torch.zeros((2, 3, 8, 8, 8), dtype=torch.float32)
    conv = torch.zeros((2, 3, 8, 3), dtype=torch.bfloat16)
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_install_graph=True,
            convreplay_factor_pool_pages=8,
            convreplay_install_max_tokens=32,
            convreplay_materialized_state_capacity=16,
        ),
        req_to_token_pool=SimpleNamespace(
            mamba_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(temporal=temporal, conv=[conv])
            )
        ),
    )
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    assert manager.shared_factor_pool.page_capacity == 8
    assert manager.install_graph_state.max_tokens == 32
    assert manager.install_graph_state.capture_enabled.item() == 0
    assert manager.install_graph_state.staging_bytes > 0


def test_convreplay_install_staging_packs_reserved_shared_pages():
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=3,
        head_dim=2,
        conv_window=3,
        beta_dtype=torch.float32,
    )
    pool = ReplaySSMConvReplayPhysicalFactorPool(
        page_capacity=2,
        spec=spec,
        device="cpu",
    )
    descriptor = ReplaySSMConvReplayFactorDescriptor(
        source=_node(320),
        stop=_node(337),
    )
    ref = pool.publish(descriptor)
    state = ReplaySSMConvReplayInstallGraphState.allocate(
        spec=spec,
        max_tokens=32,
        device="cpu",
    )
    slots = [pool.page_slot(page) for page in ref.pages]
    state.prepare(
        valid_tokens=17,
        destination_slots=slots,
        generation=ref.pages[0].generation,
        source_state_slot=0,
    )
    state.conv_inputs[:, :, :17].copy_(
        torch.arange(2 * 8 * 17, dtype=torch.bfloat16).reshape(2, 8, 17)
    )
    state.base_conv.copy_(
        torch.arange(2 * 8 * 3, dtype=torch.bfloat16).reshape(2, 8, 3)
    )
    state.factor_g[:, :, :17].copy_(
        torch.arange(2 * 3 * 17, dtype=torch.float32).reshape(2, 3, 17)
    )
    state.factor_beta[:, :, :17].copy_(state.factor_g[:, :, :17] + 1)
    install_staging_to_pool(state=state, pool=pool, ref=ref)
    payload = pool.gather(ref)
    assert torch.equal(payload.conv_inputs, state.conv_inputs[:, :, :17])
    assert torch.equal(payload.base_conv, state.base_conv)
    assert torch.equal(payload.factor_g, state.factor_g[:, :, :17])
    assert torch.equal(payload.factor_beta, state.factor_beta[:, :, :17])


def test_convreplay_runtime_prepares_graph_install_without_live_session():
    temporal = torch.zeros((2, 3, 8, 8, 8), dtype=torch.float32)
    conv = torch.zeros((2, 3, 8, 3), dtype=torch.bfloat16)
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_install_graph=True,
            convreplay_factor_pool_pages=8,
            convreplay_install_max_tokens=32,
            convreplay_materialized_state_capacity=16,
            convreplay_mixed_row_capture=True,
            tp_size=1,
        ),
        req_to_token_pool=SimpleNamespace(
            mamba_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(temporal=temporal, conv=[conv])
            )
        ),
    )
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    temporal[:, 0].fill_(1.0)
    conv[:, 0].fill_(2.0)
    dummy_ref = manager.materialized_state_pool.capture(active_slot=0)
    assert dummy_ref is not None
    temporal[:, 1].fill_(3.0)
    conv[:, 1].fill_(4.0)
    source_ref = manager.materialized_state_pool.capture(active_slot=1)
    assert source_ref is not None
    source_storage = manager.materialized_state_pool.storage_index(source_ref)
    manager._states[("group-a", 384)] = (
        manager.materialized_state_pool.temporal[:, source_storage].detach(),
        manager.materialized_state_pool.conv[0][:, source_storage].detach(),
    )
    manager._state_replica_refs[("group-a", 384)] = source_ref
    manager.conv_window_pool.publish_state_window_at_state_slot(
        namespace="convreplay-runtime-tp1:group=group-a",
        token_length=384,
        state_slot_id=source_ref.slot_id,
        window=manager._states[("group-a", 384)][1],
    )
    assert (
        manager.install_source_conv(1).data_ptr()
        == manager.materialized_state_pool.conv[0][1].data_ptr()
    )
    factor = SimpleNamespace(
        factor_id="factor-a",
        source=384,
        stop=400,
        length=16,
    )
    manager._runtime_plan_catalog.plans = {
        "group-a": SimpleNamespace(
            plan_id="plan-a",
            group_id="group-a",
            factors=(factor,),
            endpoint_views=(),
        )
    }
    batch = SimpleNamespace(
        convreplay_capture_endpoint=None,
        convreplay_capture_group="group-a",
        convreplay_capture_source=None,
        convreplay_capture_stop=None,
        convreplay_capture_row=None,
        convreplay_online_groups=[None, "group-a"],
        convreplay_capture_endpoints=None,
        convreplay_capture_session=None,
        convreplay_profile_capture=False,
        convreplay_payload_audit=False,
        batch_size=2,
        extend_prefix_lens_cpu=[100, 320],
        extend_seq_lens=torch.tensor([50, 80], dtype=torch.int32),
        extend_start_loc=torch.tensor([0, 50], dtype=torch.int32),
    )
    manager.begin_capture(batch)
    assert batch.convreplay_capture_session is None
    assert batch.convreplay_capture_row == 1
    assert batch.convreplay_capture_source == 384
    assert batch.convreplay_capture_stop == 400
    assert manager.install_graph_state.prepared
    assert manager.install_graph_state.capture_offset.item() == 114
    assert (
        manager.install_graph_state.source_state_slot.item()
        == source_storage
    )
    assert manager._pending_graph_install is not None
    assert manager._pending_graph_install.ref.token_length == 16


def test_convreplay_prepare_natural_route_keeps_row_family_identity():
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_online_planner=True,
            convreplay_online_state_only=False,
        ),
        req_to_token_pool=SimpleNamespace(),
    )
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    request = SimpleNamespace(
        origin_input_ids=list(range(576)),
        sampling_params=SimpleNamespace(custom_params={}),
    )

    assert not manager.prepare_natural_route(request)
    custom = request.sampling_params.custom_params
    assert custom["convreplay_online_group"].startswith("online-")
    assert custom["convreplay_online_source"] == 576
    assert custom["convreplay_online_endpoint"] == 576


@pytest.mark.parametrize("skip_eager_materialize", [False, True])
def test_convreplay_mixed_batch_prepares_multiple_factor_rows(
    monkeypatch, skip_eager_materialize
):
    if skip_eager_materialize:
        monkeypatch.setenv("CONVREPLAY_SKIP_EAGER_FACTOR_MATERIALIZATION", "1")
    else:
        monkeypatch.delenv("CONVREPLAY_SKIP_EAGER_FACTOR_MATERIALIZATION", raising=False)
    temporal = torch.zeros((2, 4, 8, 8, 8), dtype=torch.float32)
    conv = torch.zeros((2, 4, 8, 3), dtype=torch.bfloat16)
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_install_graph=True,
            convreplay_factor_pool_pages=8,
            convreplay_install_max_tokens=32,
            convreplay_materialized_state_capacity=16,
            convreplay_mixed_row_capture=True,
            tp_size=1,
        ),
        req_to_token_pool=SimpleNamespace(
            mamba_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(temporal=temporal, conv=[conv])
            )
        ),
    )
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    plans = {}
    for row, (group, source, stop) in enumerate(
        (("group-a", 100, 112), ("group-b", 200, 212))
    ):
        temporal[:, row].fill_(float(row + 1))
        conv[:, row].fill_(float(row + 11))
        state_ref = manager.materialized_state_pool.capture(active_slot=row)
        assert state_ref is not None
        storage = manager.materialized_state_pool.storage_index(state_ref)
        route = (group, source)
        manager._states[route] = (
            manager.materialized_state_pool.temporal[:, storage].detach(),
            manager.materialized_state_pool.conv[0][:, storage].detach(),
        )
        manager._state_replica_refs[route] = state_ref
        manager.conv_window_pool.publish_state_window_at_state_slot(
            namespace=f"convreplay-runtime-tp1:group={group}",
            token_length=source,
            state_slot_id=state_ref.slot_id,
            window=manager._states[route][1],
        )
        plans[group] = SimpleNamespace(
            plan_id=f"plan-{group}",
            group_id=group,
            factors=(
                SimpleNamespace(
                    factor_id=f"factor-{group}",
                    source=source,
                    stop=stop,
                    length=stop - source,
                ),
            ),
            endpoint_views=(),
        )
    manager._runtime_plan_catalog.plans = plans
    batch = SimpleNamespace(
        convreplay_capture_endpoint=None,
        convreplay_capture_group="group-a",
        convreplay_capture_source=100,
        convreplay_capture_stop=112,
        convreplay_capture_row=0,
        convreplay_capture_groups=["group-a", "group-b"],
        convreplay_capture_rows=[0, 1],
        convreplay_capture_sources=[100, 200],
        convreplay_capture_stops=[112, 212],
        convreplay_capture_endpoint_rows=[[112], [212]],
        convreplay_capture_endpoints=[112],
        convreplay_online_groups=["group-a", "group-b"],
        convreplay_capture_session=None,
        convreplay_profile_capture=False,
        convreplay_payload_audit=False,
        batch_size=2,
        extend_prefix_lens_cpu=[0, 0],
        extend_seq_lens=torch.tensor([250, 250], dtype=torch.int32),
        extend_start_loc=torch.tensor([0, 50], dtype=torch.int32),
    )

    manager.begin_capture(batch)

    assert len(manager._pending_graph_installs) == 2
    assert [state.capture_offset.item() for state in manager.install_graph_states[:2]] == [
        100,
        250,
    ]
    assert [pending.group for pending in manager._pending_graph_installs] == [
        "group-a",
        "group-b",
    ]
    assert [pending.endpoints for pending in manager._pending_graph_installs] == [
        (112,), (212,)
    ]
    assert [pending.materialize_endpoints for pending in manager._pending_graph_installs] == (
        [(), ()] if skip_eager_materialize else [(112,), (212,)]
    )


def test_convreplay_mixed_batch_captures_matched_prefix_states():
    temporal = torch.zeros((2, 3, 8, 8, 8), dtype=torch.float32)
    conv = torch.zeros((2, 3, 8, 3), dtype=torch.bfloat16)
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_install_graph=True,
            convreplay_factor_pool_pages=8,
            convreplay_install_max_tokens=32,
            convreplay_materialized_state_capacity=16,
            convreplay_mixed_row_capture=True,
            tp_size=1,
        ),
        req_to_token_pool=SimpleNamespace(
            get_mamba_indices=lambda indices: torch.tensor([0, 1, 2]),
            translate_mamba_indices=lambda indices: indices,
            mamba_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(temporal=temporal, conv=[conv])
            )
        ),
    )
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    for row in range(3):
        temporal[:, row].fill_(float(row + 1))
        conv[:, row].fill_(float(row + 11))
    batch = SimpleNamespace(
        convreplay_capture_endpoint=None,
        convreplay_capture_group=None,
        convreplay_state_capture_rows=[0, 1, 2],
        convreplay_state_capture_endpoints=[64, 128, 128],
        convreplay_state_capture_groups=["group-a", "group-b", "group-b"],
        convreplay_online_groups=["group-a", "group-b", "group-b"],
        req_pool_indices=torch.tensor([10, 11, 12]),
        batch_size=3,
        extend_prefix_lens_cpu=[64, 128, 128],
        extend_seq_lens=torch.tensor([192, 128, 128], dtype=torch.int32),
        extend_start_loc=torch.tensor([0, 192, 320], dtype=torch.int32),
    )

    manager._capture_matched_prefix_state(batch)

    assert set(manager._states) == {("group-a", 64), ("group-b", 128)}
    assert torch.equal(manager._states[("group-a", 64)][0], temporal[:, 0])
    assert torch.equal(manager._states[("group-a", 64)][1], conv[:, 0])
    assert torch.equal(manager._states[("group-b", 128)][0], temporal[:, 1])
    assert torch.equal(manager._states[("group-b", 128)][1], conv[:, 1])
    assert (
        manager._state_replica_refs[("group-a", 64)].slot_id
        != manager._state_replica_refs[("group-b", 128)].slot_id
    )
    assert batch.convreplay_capture_endpoint is None
    assert batch.convreplay_capture_group is None
    assert batch.convreplay_state_capture_rows is None
    assert batch.convreplay_state_capture_endpoints is None
    assert batch.convreplay_state_capture_groups is None
    assert manager._matched_state_intent_count == 3
    assert manager._matched_state_capture_count == 2
    assert manager._matched_state_duplicate_count == 1
    assert manager._matched_state_waiting_count == 0
    assert manager._matched_state_pool_full_count == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton staging requires CUDA")
def test_convreplay_install_staging_uses_relative_offset_and_source_slot():
    device = "cuda"
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=3,
        head_dim=2,
        conv_window=3,
        beta_dtype=torch.float32,
    )
    state = ReplaySSMConvReplayInstallGraphState.allocate(
        spec=spec,
        max_tokens=16,
        device=device,
    )
    state.prepare(
        valid_tokens=16,
        destination_slots=[0],
        generation=1,
        source_state_slot=3,
        capture_offset=64,
    )

    raw = torch.arange(80 * 8, device=device, dtype=torch.bfloat16).reshape(80, 8)
    a = torch.randn(80, 3, device=device, dtype=torch.bfloat16)
    b = torch.randn(80, 3, device=device, dtype=torch.bfloat16)
    a_log = torch.randn(3, device=device, dtype=torch.float32)
    dt_bias = torch.randn(3, device=device, dtype=torch.float32)
    source_conv = torch.arange(5 * 8 * 3, device=device, dtype=torch.bfloat16).reshape(
        5, 8, 3
    )

    capture_convreplay_staging(
        raw_mixed_qkv=raw,
        a=a,
        b=b,
        a_log=a_log,
        dt_bias=dt_bias,
        source_conv=source_conv,
        layer_index=1,
        state=state,
    )

    assert torch.equal(state.conv_inputs[1], raw[64:80].t())
    assert torch.equal(state.base_conv[1], source_conv[3])
    x = a[64:80].float() + dt_bias
    softplus = torch.where(
        x <= 20.0,
        torch.log1p(torch.exp(x)),
        x,
    )
    expected_g = -torch.exp(a_log) * softplus
    expected_beta = torch.sigmoid(b[64:80].float())
    assert torch.allclose(state.factor_g[1].t(), expected_g, atol=1e-6, rtol=1e-5)
    assert torch.allclose(
        state.factor_beta[1].t(), expected_beta, atol=1e-6, rtol=1e-5
    )


def test_convreplay_runtime_batches_state_staging_by_endpoint():
    temporal_cache = torch.zeros((2, 6, 1, 2, 2), dtype=torch.float32)
    conv_cache = torch.zeros((2, 6, 3, 1), dtype=torch.bfloat16)

    class Pool:
        mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=temporal_cache, conv=[conv_cache])
        )

        def get_mamba_indices(self, req_indices):
            return req_indices + 1

        def translate_mamba_indices(self, indices):
            return indices

    runner = SimpleNamespace(req_to_token_pool=Pool())
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    manager._states = {
        ("g10", 10): (
            torch.full((2, 1, 2, 2), 1.0),
            torch.full((2, 3, 1), 2.0, dtype=torch.bfloat16),
        ),
        ("g20", 20): (
            torch.full((2, 1, 2, 2), 3.0),
            torch.full((2, 3, 1), 4.0, dtype=torch.bfloat16),
        ),
    }
    batch = SimpleNamespace(
        convreplay_restore_endpoints=[10, 20, 10],
        convreplay_restore_groups=["g10", "g20", "g10"],
        convreplay_restore_native=False,
        batch_size=3,
        req_pool_indices=torch.tensor([0, 1, 2]),
        mamba_track_indices=None,
        mamba_recovery_state_indices=None,
        mamba_cow_src_indices=None,
        mamba_cow_dst_indices=None,
    )
    manager.restore(batch)
    assert torch.equal(
        temporal_cache[:, 1], manager._states[("g10", 10)][0]
    )
    assert torch.equal(
        temporal_cache[:, 2], manager._states[("g20", 20)][0]
    )
    assert torch.equal(
        temporal_cache[:, 3], manager._states[("g10", 10)][0]
    )
    assert torch.equal(conv_cache[:, 1], manager._states[("g10", 10)][1])
    assert torch.equal(conv_cache[:, 2], manager._states[("g20", 20)][1])
    assert torch.equal(conv_cache[:, 3], manager._states[("g10", 10)][1])
    assert manager.restore_count == 3
    assert manager.restored_requests == 3


def test_convreplay_runtime_restores_ready_factor_then_optionally_materializes(
    monkeypatch,
):
    temporal_cache = torch.zeros((2, 4, 4, 2, 2), dtype=torch.float32)
    conv_cache = torch.zeros((2, 4, 8, 3), dtype=torch.bfloat16)

    class Pool:
        mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=temporal_cache, conv=[conv_cache])
        )

        def get_mamba_indices(self, req_indices):
            return req_indices + 1

        def translate_mamba_indices(self, indices):
            return indices

    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_convreplay_install_graph=False,
            enable_convreplay_restore_graph=False,
            tp_size=1,
        ),
        model_config=SimpleNamespace(model_path="test"),
        dtype=torch.bfloat16,
        tp_rank=0,
        req_to_token_pool=Pool(),
    )
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    manager._states[("g336", 320)] = (
        torch.ones((2, 4, 2, 2), dtype=torch.float32),
        torch.ones((2, 8, 3), dtype=torch.bfloat16),
    )
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=4,
        head_dim=2,
        beta_dtype=torch.float32,
    )
    factor_pool = ReplaySSMConvReplayPhysicalFactorPool(
        page_capacity=1,
        spec=spec,
        device="cpu",
    )
    ref = factor_pool.publish_captured(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(336)),
        conv_inputs=torch.ones((2, 8, 16), dtype=torch.bfloat16),
        base_conv=torch.ones((2, 8, 3), dtype=torch.bfloat16),
        factor_g=torch.ones((2, 4, 16), dtype=torch.float32),
        factor_beta=torch.ones((2, 4, 16), dtype=torch.float32),
    )
    manager._grouped_conv_weights = torch.zeros((2, 8, 4), dtype=torch.bfloat16)
    manager._grouped_conv_bias = torch.zeros((2, 8), dtype=torch.bfloat16)
    manager._register_factor_endpoints(
        pool=factor_pool,
        parent=ref,
        group="g336",
        endpoints=(336,),
        ready_event=None,
    )

    def fake_restore(**kwargs):
        kwargs["destination_state"].copy_(kwargs["source_state"] + 1)

    monkeypatch.setattr(
        convreplay_runtime,
        "run_grouped_convreplay_restore",
        fake_restore,
    )
    batch = SimpleNamespace(
        convreplay_restore_endpoints=[336, 336],
        convreplay_restore_groups=["g336", "g336"],
        convreplay_restore_native=False,
        batch_size=2,
        req_pool_indices=torch.tensor([0, 1]),
        mamba_track_indices=None,
        mamba_recovery_state_indices=None,
        mamba_cow_src_indices=None,
        mamba_cow_dst_indices=None,
        convreplay_profile_restore=False,
    )
    manager.restore(batch)

    assert torch.equal(
        temporal_cache[:, 1], manager._states[("g336", 320)][0] + 1
    )
    assert torch.equal(
        temporal_cache[:, 2], manager._states[("g336", 320)][0] + 1
    )
    assert ("g336", 336) not in manager._states
    transient = manager._factors[("g336", 336)].ref
    assert transient.lifecycle == ReplaySSMConvReplayLifecycle.READY
    assert transient.restore_count == 1

    manager._restore_factor_state("g336", 336, materialize=True)
    assert ("g336", 336) in manager._states
    materialized = manager._factors[("g336", 336)].ref
    assert materialized.lifecycle == ReplaySSMConvReplayLifecycle.STATE_READY
    assert materialized.restore_count == 2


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


def test_convreplay_transient_restore_returns_factor_to_ready():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=1)
    ref = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(336))
    )

    first = pool.finish_restore(pool.begin_restore(ref))
    assert first.lifecycle == ReplaySSMConvReplayLifecycle.READY
    assert first.restore_count == 1

    second = pool.finish_restore(pool.begin_restore(first))
    assert second.lifecycle == ReplaySSMConvReplayLifecycle.READY
    assert second.restore_count == 2


def test_convreplay_reserved_factor_requires_ready_publication():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=1)
    reserved = pool.reserve(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(336))
    )

    assert reserved.lifecycle == ReplaySSMConvReplayLifecycle.CAPTURED
    with pytest.raises(RuntimeError, match="cannot start restore"):
        pool.begin_restore(reserved)

    ready = pool.mark_ready(reserved)
    restoring = pool.begin_restore(ready)
    assert restoring.lifecycle == ReplaySSMConvReplayLifecycle.RESTORING


def test_convreplay_materialization_has_pending_lifecycle():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=1)
    ref = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(336))
    )
    restoring = pool.begin_restore(ref)
    binding = _state_binding(_node(336))

    pending = pool.begin_materialization(
        restoring,
        state_binding=binding,
        state_ref=336,
    )
    assert pending.lifecycle == ReplaySSMConvReplayLifecycle.MATERIALIZING

    ready = pool.finish_materialization(
        pending,
        state_binding=binding,
        state_ref=336,
    )
    assert ready.lifecycle == ReplaySSMConvReplayLifecycle.STATE_READY


def test_convreplay_runtime_retires_a_replaceable_factor_family():
    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace())
    pool = _physical_pool(capacity=2)
    parent = pool.reserve(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(352))
    )
    manager._register_factor_endpoints(
        pool=pool,
        parent=parent,
        group="replaceable-family",
        endpoints=(336, 352),
        ready_event=None,
    )

    assert pool.available_pages == 0
    assert manager._retire_factor_family(
        pool=pool,
        group="replaceable-family",
        source=320,
        stop=352,
    )
    assert pool.available_pages == 2
    assert manager._factors == {}

    replacement = pool.reserve(
        ReplaySSMConvReplayFactorDescriptor(source=_node(320), stop=_node(352))
    )
    assert replacement.pages[0].generation > parent.pages[0].generation


def test_convreplay_same_endpoint_families_must_not_replace_each_other():
    """Full native ToolBench has many prefixes at the same endpoint length."""

    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace())
    shared_pool = _physical_pool(capacity=2)
    first_descriptor = ReplaySSMConvReplayFactorDescriptor(
        source=ReplaySSMLogicalNodeId("native", "group-a/state-320", 320),
        stop=ReplaySSMLogicalNodeId("native", "group-a/state-336", 336),
    )
    second_descriptor = ReplaySSMConvReplayFactorDescriptor(
        source=ReplaySSMLogicalNodeId("native", "group-b/state-320", 320),
        stop=ReplaySSMLogicalNodeId("native", "group-b/state-336", 336),
    )
    first = shared_pool.publish(first_descriptor)
    second = shared_pool.publish(second_descriptor)

    manager._register_factor_endpoints(
        pool=shared_pool,
        parent=first,
        group="group-a",
        endpoints=(336,),
        ready_event=None,
    )
    manager._register_factor_endpoints(
        pool=shared_pool,
        parent=second,
        group="group-b",
        endpoints=(336,),
        ready_event=None,
    )

    assert shared_pool.is_live(first)
    assert shared_pool.is_live(second)
    assert set(manager._factors) == {("group-a", 336), ("group-b", 336)}
    assert manager._factors[("group-a", 336)].ref is first
    assert manager._factors[("group-b", 336)].ref is second


def test_convreplay_hot_eviction_uses_lru_group_families():
    class FactorPool:
        def __init__(self):
            self.retired = []

        def memory_report(self):
            return SimpleNamespace(reader_refs=0)

        def is_live(self, ref):
            return ref not in self.retired

        def retire(self, ref):
            self.retired.append(ref)

    class StatePool:
        def __init__(self):
            self.released = []

        def ref_counts(self, ref):
            return 1, 0

        def is_live(self, ref):
            return ref not in self.released

        def release_cache(self, ref):
            self.released.append(ref)

    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace())
    old_factor_pool = FactorPool()
    new_factor_pool = FactorPool()
    state_pool = StatePool()
    manager.materialized_state_pool = state_pool
    old_ref = object()
    new_ref = object()
    manager._factors[("old", 336)] = SimpleNamespace(
        pool=old_factor_pool,
        ref=old_ref,
        ready_event=None,
    )
    manager._factors[("new", 336)] = SimpleNamespace(
        pool=new_factor_pool,
        ref=new_ref,
        ready_event=None,
    )
    state = (
        torch.zeros(1, dtype=torch.float32),
        torch.zeros(1, dtype=torch.bfloat16),
    )
    manager._states[("old", 320)] = state
    manager._states[("new", 320)] = state
    manager._state_replica_refs[("old", 320)] = old_ref
    manager._state_replica_refs[("new", 320)] = new_ref
    manager._touch_group("old")
    manager._touch_group("new")

    assert manager._evict_coldest_group(exclude="new")

    assert ("old", 336) not in manager._factors
    assert ("old", 320) not in manager._states
    assert old_factor_pool.retired == [old_ref]
    assert state_pool.released == [old_ref]
    assert ("new", 336) in manager._factors
    assert ("new", 320) in manager._states


def test_convreplay_hot_eviction_skips_active_factor_readers():
    class FactorPool:
        def memory_report(self):
            return SimpleNamespace(reader_refs=1)

    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace())
    manager._factors[("busy", 336)] = SimpleNamespace(
        pool=FactorPool(),
        ref=object(),
        ready_event=None,
    )
    manager._touch_group("busy")

    assert not manager._evict_coldest_group()
    assert ("busy", 336) in manager._factors


def test_convreplay_restore_graph_segments_full_chunks_and_exact_tail():
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=4,
        head_dim=2,
        beta_dtype=torch.float32,
    )
    assert select_convreplay_restore_bucket(17, (16, 32, 64, 128)) == 32
    assert select_convreplay_restore_bucket(144) == 256
    with pytest.raises(ValueError, match="exceeds captured buckets"):
        select_convreplay_restore_bucket(272)
    assert split_convreplay_restore_segments(16) == (16,)
    assert split_convreplay_restore_segments(30) == (16, 14)
    assert split_convreplay_restore_segments(48) == (48,)
    assert split_convreplay_restore_segments(63) == (48, 15)
    assert split_convreplay_restore_segments(144) == (144,)
    assert split_convreplay_restore_segments(256) == (256,)
    assert split_convreplay_restore_segments(272) == (256, 16)
    state = ReplaySSMConvReplayRestoreGraphState.allocate(
        spec=spec,
        bucket_tokens=17,
        device="cpu",
    )
    source = torch.arange(2 * 4 * 2 * 2, dtype=torch.float32).reshape(2, 4, 2, 2)
    conv_inputs = torch.ones((2, 8, 17), dtype=torch.bfloat16)
    base_conv = torch.full((2, 8, 3), 2, dtype=torch.bfloat16)
    factor_g = torch.full((2, 4, 17), 3, dtype=torch.float32)
    factor_beta = torch.full((2, 4, 17), 4, dtype=torch.float32)

    state.prepare(
        source_state=source,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
        factor_g=factor_g,
        factor_beta=factor_beta,
    )

    assert state.valid_tokens == 17
    assert torch.equal(state.source_state, source)
    assert torch.equal(state.conv_inputs[:, :, :17], conv_inputs)
    assert torch.equal(state.endpoint_conv, conv_inputs[:, :, -3:])


def test_convreplay_catalog_publishes_live_capture_pool_views():
    shared_pool = ReplaySSMConvReplayFactorPool(page_capacity=8)
    session_pool = ReplaySSMConvReplayFactorPool(page_capacity=16)
    parent = session_pool.publish(
        ReplaySSMConvReplayFactorDescriptor(
            source=_node(320),
            stop=_node(464),
        )
    )
    view = session_pool.publish_view(parent, _node(336))
    restoring = session_pool.begin_restore(view)
    state_ref = object()
    materialized = session_pool.finish_materialization(
        restoring,
        state_binding=_state_binding(view.stop),
        state_ref=state_ref,
    )

    catalog = ReplaySSMConvReplayEndpointCatalog(pool=shared_pool)
    catalog.attach_pool(session_pool)
    entry = catalog.publish(materialized, state_ref=state_ref)

    assert entry.pool is session_pool
    assert catalog.lookup(_state_binding(view.stop)) is entry
    acquired = catalog.acquire(_state_binding(view.stop))
    catalog.release(acquired)
    catalog.clear()
    assert catalog.lookup(_state_binding(view.stop)) is None


def test_convreplay_canonical_restore_lengths_cover_tails_and_chunks():
    assert canonical_convreplay_restore_lengths(16) == tuple(range(1, 16)) + (16,)
    assert canonical_convreplay_restore_lengths(48) == (
        tuple(range(1, 16)) + (16, 32, 48)
    )
    assert canonical_convreplay_restore_lengths(128) == (
        tuple(range(1, 16)) + tuple(range(16, 129, 16))
    )
    with pytest.raises(ValueError, match="canonical restore length"):
        canonical_convreplay_restore_lengths(0)


def test_convreplay_restore_graph_warm_captures_only_required_segments():
    library = ReplaySSMConvReplayRestoreGraphLibrary.__new__(
        ReplaySSMConvReplayRestoreGraphLibrary
    )
    captured = []
    library._graph = captured.append

    library.warm((30, 63, 128, 144, 272, 30))

    assert captured == [16, 14, 48, 15, 128, 144, 256]


def test_convreplay_runtime_canonical_restore_warm_runs_once():
    manager = ReplaySSMConvReplayRuntimeManager(
        SimpleNamespace(
            server_args=SimpleNamespace(convreplay_install_max_tokens=48)
        )
    )
    warmed = []

    class Library:
        captured_lengths = ()
        total_capture_ms = 0.0

        def warm_canonical(self, max_tokens):
            warmed.append(("canonical", max_tokens))

        def warm(self, lengths):
            warmed.append(("requested", lengths))

    manager._restore_library = lambda pool: Library()
    manager._prewarm_restore_graphs(
        pool=object(), source=320, endpoints=(353, 384)
    )
    manager._prewarm_restore_graphs(
        pool=object(), source=320, endpoints=(368,)
    )

    assert warmed == [
        ("canonical", 48),
        ("requested", (48,)),
    ]


def test_convreplay_runtime_records_weights_without_pending_install():
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=4,
        head_dim=2,
        beta_dtype=torch.float32,
    )
    state = ReplaySSMConvReplayInstallGraphState.allocate(
        spec=spec,
        max_tokens=16,
        device="cpu",
    )
    manager = ReplaySSMConvReplayRuntimeManager(
        SimpleNamespace(server_args=SimpleNamespace())
    )
    manager.install_graph_state = state

    manager.record_install_layer_weights(
        layer_index=1,
        conv_weights=torch.ones((8, 4)),
        conv_bias=None,
    )

    assert not manager.install_weights_complete
    manager.record_install_layer_weights(
        layer_index=0,
        conv_weights=torch.ones((8, 4)),
        conv_bias=None,
    )
    assert manager.install_weights_complete


def test_convreplay_startup_prewarm_requires_complete_weights():
    manager = ReplaySSMConvReplayRuntimeManager(
        SimpleNamespace(
            server_args=SimpleNamespace(
                enable_convreplay_restore_graph=True,
                convreplay_install_max_tokens=16,
            )
        )
    )
    manager.shared_factor_pool = object()
    assert not manager.maybe_prewarm_canonical_restore_graphs()


def test_convreplay_startup_prewarm_uses_complete_weights_once():
    manager = ReplaySSMConvReplayRuntimeManager(
        SimpleNamespace(
            server_args=SimpleNamespace(
                enable_convreplay_restore_graph=True,
                convreplay_install_max_tokens=16,
            )
        )
    )
    manager.shared_factor_pool = object()
    manager._install_conv_weights = [object(), object()]
    manager._install_conv_bias = [object(), object()]
    warmed = []

    class Library:
        captured_lengths = ()
        total_capture_ms = 0.0

        def warm_canonical(self, max_tokens):
            warmed.append(max_tokens)

    manager._restore_library = lambda pool: Library()

    assert manager.maybe_prewarm_canonical_restore_graphs()
    assert not manager.maybe_prewarm_canonical_restore_graphs()
    assert warmed == [16]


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


def _physical_pool(capacity=4):
    spec = ReplaySSMConvReplayTensorSpec(
        layers=2,
        conv_dim=8,
        heads_v=3,
        conv_window=3,
    )
    return ReplaySSMConvReplayPhysicalFactorPool(
        page_capacity=capacity,
        spec=spec,
        device=torch.device("cpu"),
    )


def test_convreplay_physical_pool_captures_and_gathers_arbitrary_stop():
    pool = _physical_pool()
    tokens = 33
    conv_inputs = torch.arange(
        pool.spec.layers * pool.spec.conv_dim * tokens,
        dtype=torch.bfloat16,
    ).reshape(pool.spec.layers, pool.spec.conv_dim, tokens)
    base_conv = torch.full(
        (pool.spec.layers, pool.spec.conv_dim, pool.spec.conv_window),
        -1.0,
        dtype=torch.bfloat16,
    )
    factor_g = torch.arange(
        pool.spec.layers * pool.spec.heads_v * tokens,
        dtype=torch.float32,
    ).reshape(pool.spec.layers, pool.spec.heads_v, tokens)
    factor_beta = torch.arange(
        pool.spec.layers * pool.spec.heads_v * tokens,
        dtype=torch.bfloat16,
    ).reshape(pool.spec.layers, pool.spec.heads_v, tokens)

    ref = pool.publish_captured(
        ReplaySSMConvReplayFactorDescriptor(
            source=_node(320),
            stop=_node(353),
        ),
        conv_inputs=conv_inputs,
        base_conv=base_conv,
        factor_g=factor_g,
        factor_beta=factor_beta,
    )
    assert len(ref.pages) == 3
    gathered = pool.gather(ref, token_length=17)
    assert tuple(gathered.conv_inputs.shape) == (2, 8, 17)
    assert tuple(gathered.factor_g.shape) == (2, 3, 17)
    assert tuple(gathered.factor_beta.shape) == (2, 3, 17)
    assert torch.equal(gathered.conv_inputs, conv_inputs[:, :, :17])
    assert torch.equal(gathered.factor_g, factor_g[:, :, :17])
    assert torch.equal(gathered.factor_beta, factor_beta[:, :, :17])
    assert torch.equal(gathered.base_conv, base_conv)
    assert not hasattr(pool, "factor_d")
    assert not hasattr(pool, "factor_k")
    assert pool.capacity_bytes == 4 * pool.spec.bytes_per_page


def test_convreplay_physical_retirement_reuses_slot_with_new_generation():
    pool = _physical_pool(capacity=1)
    spec = pool.spec
    conv_inputs = torch.zeros(
        (spec.layers, spec.conv_dim, 16), dtype=spec.conv_dtype
    )
    base_conv = torch.zeros(
        (spec.layers, spec.conv_dim, spec.conv_window), dtype=spec.conv_dtype
    )
    factor_g = torch.zeros(
        (spec.layers, spec.heads_v, 16), dtype=spec.gate_dtype
    )
    factor_beta = torch.zeros(
        (spec.layers, spec.heads_v, 16), dtype=spec.beta_dtype
    )
    descriptor = ReplaySSMConvReplayFactorDescriptor(
        source=_node(320),
        stop=_node(336),
    )
    first = pool.publish_captured(
        descriptor,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
        factor_g=factor_g,
        factor_beta=factor_beta,
    )
    pool.release_cache(first)
    assert not pool.is_live(first)
    second = pool.publish_captured(
        descriptor,
        conv_inputs=conv_inputs,
        base_conv=base_conv,
        factor_g=factor_g,
        factor_beta=factor_beta,
    )
    assert second.pages[0].generation > first.pages[0].generation
    with pytest.raises(ValueError, match="stale or unknown"):
        pool.gather(first)


def test_convreplay_endpoint_views_share_pages_but_keep_lifecycles():
    pool = ReplaySSMConvReplayFactorPool(page_capacity=8)
    parent = pool.publish(
        ReplaySSMConvReplayFactorDescriptor(
            source=_node(320),
            stop=_node(448),
        )
    )
    first = pool.publish_view(parent, _node(336))
    second = pool.publish_view(parent, _node(352))
    report = pool.memory_report()
    assert report.factor_chains == 3
    assert report.factor_pages == 8
    assert report.factor_state_equivalents == 1.0
    assert pool.available_pages == 0

    first_restoring = pool.begin_restore(first)
    first_done = pool.finish_materialization(
        first_restoring,
        state_binding=_state_binding(_node(336)),
    )
    assert first_done.lifecycle == ReplaySSMConvReplayLifecycle.STATE_READY
    second_restoring = pool.begin_restore(second)
    assert second_restoring.restore_count == 1
    assert pool.memory_report().factor_pages == 8


@pytest.mark.parametrize("parent_lifecycle", [
    ReplaySSMConvReplayLifecycle.CAPTURED,
    ReplaySSMConvReplayLifecycle.READY,
    ReplaySSMConvReplayLifecycle.RESTORING,
    ReplaySSMConvReplayLifecycle.MATERIALIZING,
    ReplaySSMConvReplayLifecycle.STATE_READY,
])
def test_new_endpoint_view_does_not_inherit_parent_endpoint_work(parent_lifecycle):
    pool = ReplaySSMConvReplayFactorPool(page_capacity=2)
    original = pool.reserve(ReplaySSMConvReplayFactorDescriptor(
        source=_node(2304), stop=_node(2323),
    ))
    parent = original
    if parent_lifecycle != ReplaySSMConvReplayLifecycle.CAPTURED:
        parent = pool.mark_ready(parent)
    if parent_lifecycle in (
        ReplaySSMConvReplayLifecycle.RESTORING,
        ReplaySSMConvReplayLifecycle.MATERIALIZING,
        ReplaySSMConvReplayLifecycle.STATE_READY,
    ):
        parent = pool.begin_restore(parent)
    if parent_lifecycle in (
        ReplaySSMConvReplayLifecycle.MATERIALIZING,
        ReplaySSMConvReplayLifecycle.STATE_READY,
    ):
        parent = pool.begin_materialization(
            parent, state_binding=_state_binding(_node(2323)), state_ref=123,
        )
    if parent_lifecycle == ReplaySSMConvReplayLifecycle.STATE_READY:
        parent = pool.finish_materialization(
            parent, state_binding=_state_binding(_node(2323)), state_ref=123,
        )

    # The canonical pool state must govern readiness, even with an older handle.
    view = pool.publish_view(original, _node(2322))
    assert view.pages == parent.pages
    assert pool.available_pages == 0
    assert view.restore_count == 0
    assert view.materialized_state is None
    assert view.materialized_state_ref is None
    if parent_lifecycle == ReplaySSMConvReplayLifecycle.CAPTURED:
        assert view.lifecycle == ReplaySSMConvReplayLifecycle.CAPTURED
        with pytest.raises(RuntimeError, match="cannot start restore"):
            pool.begin_restore(view)
        view = pool.mark_ready(view)
    else:
        assert view.lifecycle == ReplaySSMConvReplayLifecycle.READY
    restoring = pool.begin_restore(view)
    restored = pool.finish_restore(restoring)
    assert restored.lifecycle == ReplaySSMConvReplayLifecycle.READY
    assert restored.restore_count == 1
    assert pool._lifecycle(parent) == parent_lifecycle


def test_runtime_endpoint_view_keeps_payload_ready_event(monkeypatch):
    from unittest.mock import Mock
    from sglang.srt.mem_cache.base_prefix_cache import ConvReplayLogicalSpanBinding

    pool = _physical_pool(capacity=2)
    parent = pool.publish(ReplaySSMConvReplayFactorDescriptor(
        source=_node(320), stop=_node(352),
    ))
    parent = pool.begin_materialization(
        pool.begin_restore(parent), state_binding=_state_binding(_node(352)),
    )
    ready_event = Mock()
    ready_event.query.return_value = False
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kwargs: stream)
    manager = ReplaySSMConvReplayRuntimeManager(SimpleNamespace())
    manager.has_logical_span = lambda binding, endpoint: True
    manager._factors[("group", 352)] = convreplay_runtime._ReadyConvReplayFactor(
        pool=pool, ref=parent, ready_event=ready_event, prefix_identity="prefix",
    )
    binding = ConvReplayLogicalSpanBinding("group", 320, 352, parent.pages[0].generation)
    assert manager.ensure_logical_factor_view(binding, 351)
    view = manager._factors[("group", 351)]
    assert view.ref.lifecycle == ReplaySSMConvReplayLifecycle.READY
    assert view.ready_event is ready_event
    consumed = manager._ensure_factor_ready(("group", 351), view)
    stream.wait_event.assert_called_once_with(ready_event)
    assert consumed.ready_event is ready_event
    assert manager._factors[("group", 352)].ref.lifecycle == ReplaySSMConvReplayLifecycle.MATERIALIZING
