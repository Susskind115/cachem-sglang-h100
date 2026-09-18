from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.attention.linear.kernels import gdn_triton
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.replayssm_prefix_model_adapter import (
    ReplaySSMModelRecomputeAdapter,
    ReplaySSMModelRestoreRequest,
    ReplaySSMSegmentedFactorCaptureRequest,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMPrefixRuntime
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMDesiredLayout,
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMPrefixBlockConfig,
    ReplaySSMReplicaTier,
    ReplaySSMRestoreProgram,
    ReplaySSMRestoreStep,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner


def _node(length):
    return ReplaySSMLogicalNodeId("model-replay", f"prefix-{length}", length)


def _execution(target_length=12):
    program = ReplaySSMRestoreProgram(
        catalog_epoch=1,
        compatibility=ReplaySSMCompatibilityKey(
            model_id="qwen3.5-9b",
            model_revision="r1",
            tp_rank=0,
            tp_size=1,
            dtype="fp32",
            layer_group="all-gdn",
        ),
        target=_node(target_length),
        steps=(ReplaySSMRestoreStep(mode="root_state", start=_node(0), end=_node(0)),),
        expected_cost=0,
    )
    return SimpleNamespace(program=program)


def test_triton_factor_capture_can_advance_state_while_recording_factor(monkeypatch):
    calls = []
    marker = object()

    def capture(**kwargs):
        calls.append(kwargs)
        return marker

    monkeypatch.setattr(gdn_triton, "fused_sigmoid_gating_delta_rule_update", capture)
    tensor = torch.zeros(1)
    result = TritonGDNKernel().factor_capture_extend(
        tensor,
        tensor,
        tensor,
        tensor,
        tensor,
        A_log=tensor,
        dt_bias=tensor,
        ssm_states=tensor,
        cache_indices=tensor,
        query_start_loc=tensor,
        factor_d=tensor,
        factor_k=tensor,
        factor_g=tensor,
        factor_page_indices=tensor,
        update_state=True,
    )

    assert result is marker
    assert calls[0]["cache_factor"]
    assert not calls[0]["disable_state_update"]


def test_dummy_factor_capture_warmup_marks_forward_batch():
    runner = ModelRunner.__new__(ModelRunner)
    runner._replayssm_factor_capture_warmup_tokens = 7
    batch = SimpleNamespace(
        mamba_factor_capture_tokens=None,
        mamba_factor_capture_update_state=False,
    )

    assert runner.prepare_dummy_forward_batch(batch) is batch
    assert batch.mamba_factor_capture_tokens == 7
    assert batch.mamba_factor_capture_update_state


def test_model_recompute_adapter_builds_no_write_block_forward():
    initialized = []
    executed = []
    request = ReplaySSMModelRestoreRequest(
        execution=_execution(),
        active_slot=3,
        req_pool_index=5,
        token_ids=torch.arange(12),
        kv_indices=100 + torch.arange(12),
    )
    adapter = ReplaySSMModelRecomputeAdapter(
        request=request,
        device="cpu",
        init_forward_metadata=initialized.append,
        run_model=executed.append,
        model_is_mrope=True,
    )
    adapter.recompute(start=_node(4), end=_node(8), active_slot=3)
    assert initialized == executed
    batch = executed[0]
    assert batch.forward_mode == ForwardMode.EXTEND
    assert batch.replayssm_prefix_recompute
    assert batch.capture_hidden_mode == CaptureHiddenMode.NULL
    assert batch.input_ids.tolist() == [4, 5, 6, 7]
    assert batch.out_cache_loc.tolist() == [104, 105, 106, 107]
    assert batch.extend_prefix_lens_cpu == [4]
    assert batch.extend_seq_lens_cpu == [4]
    assert batch.positions.tolist() == [4, 5, 6, 7]
    assert batch.mrope_positions.tolist() == [[4, 5, 6, 7]] * 3


def test_model_recompute_adapter_can_delegate_complete_forward_execution():
    initialized = []
    executed = []
    request = ReplaySSMModelRestoreRequest(
        execution=_execution(),
        active_slot=3,
        req_pool_index=5,
        token_ids=torch.arange(12),
        kv_indices=100 + torch.arange(12),
    )
    adapter = ReplaySSMModelRecomputeAdapter(
        request=request,
        device="cpu",
        init_forward_metadata=initialized.append,
        run_model=lambda batch: None,
        execute_forward=executed.append,
        model_is_mrope=False,
    )

    adapter.recompute(start=_node(4), end=_node(8), active_slot=3)

    assert initialized == []
    assert len(executed) == 1
    assert executed[0].replayssm_prefix_recompute


def test_model_runner_recompute_prefers_graph_and_falls_back_eager():
    events = []
    batch = SimpleNamespace(
        input_ids=torch.arange(4),
        positions=torch.arange(4),
        input_embeds=None,
        replace_embeds=None,
        replace_positions=None,
        mamba_factor_capture_tokens=None,
    )

    class GraphRunner:
        def __init__(self, eligible):
            self.eligible = eligible

        def can_run_graph(self, forward_batch):
            events.append("can_graph")
            return self.eligible

        def execute(self, forward_batch, **kwargs):
            events.append(("graph", kwargs))
            return "graph-result"

    runner = ModelRunner.__new__(ModelRunner)
    runner.prefill_cuda_graph_runner = GraphRunner(True)
    runner._replayssm_recompute_graph_logged = True
    runner._replayssm_recompute_eager_logged = True
    runner.support_pp = False
    runner.is_generation = True
    runner.attn_backend = SimpleNamespace(
        init_forward_metadata=lambda forward_batch: events.append("metadata")
    )
    runner.model = SimpleNamespace(
        forward=lambda *args, **kwargs: events.append("eager") or "eager-result"
    )

    assert runner._execute_replayssm_recompute_forward(batch) == "graph-result"
    assert events == ["can_graph", ("graph", {})]

    events.clear()
    runner.prefill_cuda_graph_runner = GraphRunner(False)
    assert runner._execute_replayssm_recompute_forward(batch) == "eager-result"
    assert events == ["can_graph", "metadata", "eager"]

    events.clear()
    runner.prefill_cuda_graph_runner = GraphRunner(True)
    batch.mamba_factor_capture_tokens = 16
    assert runner._execute_replayssm_recompute_forward(batch) == "eager-result"
    assert events == ["metadata", "eager"]


def test_model_restore_request_rejects_payload_shorter_than_program_target():
    with pytest.raises(ValueError, match="program target"):
        ReplaySSMModelRestoreRequest(
            execution=_execution(target_length=13),
            active_slot=1,
            req_pool_index=0,
            token_ids=torch.arange(12),
            kv_indices=torch.arange(12),
        )


def test_async_factor_initial_requires_mixed_prefix_extend():
    with pytest.raises(ValueError, match="requires mixed prefix extend"):
        ReplaySSMModelRestoreRequest(
            execution=_execution(),
            active_slot=1,
            req_pool_index=0,
            token_ids=torch.arange(12),
            kv_indices=torch.arange(12),
            async_factor_initial=True,
        )


def test_factor_initial_accepts_suffix_only_extend():
    request = ReplaySSMModelRestoreRequest(
        execution=_execution(target_length=8),
        active_slot=1,
        req_pool_index=0,
        token_ids=torch.arange(12),
        kv_indices=torch.arange(12),
        attention_prefix_length=8,
        mixed_extend_start_length=8,
        async_factor_initial=True,
    )

    assert request.mixed_extend_start_length == request.attention_prefix_length


def test_model_runner_releases_deferred_factor_restore_executions():
    released = []
    runner = ModelRunner.__new__(ModelRunner)
    runner._replayssm_pending_factor_restores = [
        (
            SimpleNamespace(query=lambda ready=ready: ready),
            SimpleNamespace(release=lambda index=index: released.append(index)),
        )
        for index, ready in enumerate((True, False))
    ]

    runner._reap_replayssm_async_factor_restores()

    assert released == [0]
    assert len(runner._replayssm_pending_factor_restores) == 1


def test_qwen35_full_attention_disables_kv_write_only_for_prefix_recompute(monkeypatch):
    from sglang.srt.models import qwen3_5

    monkeypatch.setattr(qwen3_5, "_is_cuda", False)
    monkeypatch.setattr(qwen3_5, "_is_hip", False)
    monkeypatch.setattr(qwen3_5, "_is_xpu", False)
    monkeypatch.setattr(qwen3_5, "_is_cpu", False)
    monkeypatch.setattr(qwen3_5, "_is_npu", False)
    calls = []

    class FakeLayer:
        attn_output_gate = False

        def forward_prepare_native(self, *, positions, hidden_states):
            return hidden_states, hidden_states, hidden_states, None

        def attn(self, q, k, v, forward_batch, *, save_kv_cache):
            calls.append(save_kv_cache)
            return q

        def o_proj(self, output):
            return output, None

    for recompute in (False, True):
        qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention(
            FakeLayer(),
            positions=torch.arange(2),
            hidden_states=torch.ones(2, 4),
            forward_batch=SimpleNamespace(
                forward_mode=SimpleNamespace(
                    is_extend_or_draft_extend_or_mixed=lambda: True
                ),
                replayssm_prefix_recompute=recompute,
            ),
        )
    assert calls == [True, False]


def test_model_runner_consumes_restore_request_before_main_extend():
    events = []

    class Execution:
        program = _execution().program

        def release(self):
            events.append("release")

    request = ReplaySSMModelRestoreRequest(
        execution=Execution(),
        active_slot=1,
        req_pool_index=0,
        token_ids=torch.arange(12),
        kv_indices=100 + torch.arange(12),
    )

    class Runtime:
        def execute_restore(self, execution, *, active_slot, recompute, dot_dtype):
            events.append(("execute", active_slot, dot_dtype))
            recompute.recompute(start=_node(4), end=_node(8), active_slot=active_slot)

    class AttentionBackend:
        def init_forward_metadata(self, batch):
            events.append(("metadata", batch.extend_prefix_lens_cpu))

    class Model:
        def forward(self, input_ids, positions, batch):
            events.append(("model", input_ids.tolist(), positions.tolist()))

    class Runner:
        _maybe_execute_replayssm_prefix_restore = (
            ModelRunner._maybe_execute_replayssm_prefix_restore
        )

        server_args = SimpleNamespace(pp_size=1, tp_size=1)
        req_to_token_pool = SimpleNamespace(replayssm_prefix_runtime=Runtime())
        attn_backend = AttentionBackend()
        model = Model()
        model_config = SimpleNamespace(model_is_mrope=False)
        device = "cpu"

    batch = SimpleNamespace(
        replayssm_prefix_restore_requests=[request],
        forward_mode=ForwardMode.EXTEND,
        forward_metadata_ready=True,
    )
    Runner()._maybe_execute_replayssm_prefix_restore(batch)
    assert events == [
        ("execute", 1, torch.float32),
        ("metadata", [4]),
        ("model", [4, 5, 6, 7], [4, 5, 6, 7]),
        "release",
    ]
    assert batch.replayssm_prefix_restore_requests is None
    assert not batch.forward_metadata_ready


def test_model_runner_batches_exact_hbm_state_restore_requests():
    events = []

    class Execution:
        program = _execution(target_length=8).program

        def __init__(self, index):
            self.index = index

        def release(self):
            events.append(("release", self.index))

    requests = [
        ReplaySSMModelRestoreRequest(
            execution=Execution(index),
            active_slot=index + 1,
            req_pool_index=index,
            token_ids=torch.arange(8),
            kv_indices=100 + torch.arange(8),
        )
        for index in range(3)
    ]

    class Runtime:
        def try_execute_hbm_state_load_batch(self, batch_requests):
            events.append(
                ("batch", tuple(request.active_slot for request in batch_requests))
            )
            return True

    class Runner:
        _maybe_execute_replayssm_prefix_restore = (
            ModelRunner._maybe_execute_replayssm_prefix_restore
        )

        server_args = SimpleNamespace(pp_size=1, tp_size=1)
        req_to_token_pool = SimpleNamespace(replayssm_prefix_runtime=Runtime())
        attn_backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
        model = SimpleNamespace(forward=lambda *args: None)
        model_config = SimpleNamespace(model_is_mrope=False)
        device = "cpu"

    batch = SimpleNamespace(
        replayssm_prefix_restore_requests=requests,
        forward_mode=ForwardMode.EXTEND,
        forward_metadata_ready=True,
    )

    Runner()._maybe_execute_replayssm_prefix_restore(batch)

    assert events == [
        ("batch", (1, 2, 3)),
        ("release", 0),
        ("release", 1),
        ("release", 2),
    ]
    assert batch.replayssm_prefix_restore_requests is None
    assert not batch.forward_metadata_ready


def test_model_runner_captures_segmented_factor_after_main_extend(monkeypatch):
    events = []
    parent = _node(8)
    child = _node(12)
    edge = ReplaySSMLogicalEdgeId(parent, child)
    compatibility = _execution(target_length=8).program.compatibility
    layout = ReplaySSMDesiredLayout(
        epoch=2,
        namespace="model-replay",
        compatibility=compatibility,
        block=ReplaySSMPrefixBlockConfig(4),
        state_replicas={parent: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )

    class Execution:
        program = _execution(target_length=8).program

        def release(self):
            events.append("release")

    restore = ReplaySSMModelRestoreRequest(
        execution=Execution(),
        active_slot=2,
        req_pool_index=0,
        token_ids=torch.arange(12),
        kv_indices=100 + torch.arange(12),
        desired_layout=layout,
    )
    capture = ReplaySSMSegmentedFactorCaptureRequest(restore=restore, edge=edge)

    class Runtime:
        def execute_restore(self, execution, *, active_slot, recompute, dot_dtype):
            events.append(("restore", active_slot))

        def reconcile(self, desired):
            events.append(("reconcile", desired.epoch))

    class Runner:
        _maybe_execute_replayssm_segmented_factor_capture = (
            ModelRunner._maybe_execute_replayssm_segmented_factor_capture
        )

        server_args = SimpleNamespace(pp_size=1, tp_size=1)
        req_to_token_pool = SimpleNamespace(replayssm_prefix_runtime=Runtime())
        attn_backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
        model = SimpleNamespace(forward=lambda *args: None)
        model_config = SimpleNamespace(model_is_mrope=False)
        device = "cpu"

    monkeypatch.setattr(
        ReplaySSMModelRecomputeAdapter,
        "capture_factor",
        lambda self, candidate, *, active_slot: events.append(
            ("capture", candidate, active_slot)
        ),
    )
    batch = SimpleNamespace(
        replayssm_segmented_factor_capture_requests=[capture],
        forward_metadata_ready=True,
    )

    Runner()._maybe_execute_replayssm_segmented_factor_capture(batch)

    assert events == [
        ("restore", 2),
        ("capture", edge, 2),
        ("reconcile", 2),
        "release",
    ]
    assert batch.replayssm_segmented_factor_capture_requests is None
    assert not batch.forward_metadata_ready


def test_model_runner_captures_desired_target_state_before_reconcile():
    events = []
    compatibility = _execution(target_length=8).program.compatibility
    node = _node(8)
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="model-replay",
        compatibility=compatibility,
        block=ReplaySSMPrefixBlockConfig(8),
        state_replicas={node: frozenset({ReplaySSMReplicaTier.HBM})},
        factor_replicas={},
    )

    class Execution:
        program = _execution(target_length=8).program

        def release(self):
            events.append("release")

    request = ReplaySSMModelRestoreRequest(
        execution=Execution(),
        active_slot=1,
        req_pool_index=0,
        token_ids=torch.arange(8),
        kv_indices=100 + torch.arange(8),
        desired_layout=layout,
    )

    class Runtime:
        def execute_restore(self, execution, *, active_slot, recompute, dot_dtype):
            events.append("execute")

        def capture_desired_state(self, *, layout, node, active_slot):
            events.append(("capture", node.token_length, active_slot))

        def reconcile(self, desired):
            events.append(("reconcile", desired.epoch))

    class Runner:
        _maybe_execute_replayssm_prefix_restore = (
            ModelRunner._maybe_execute_replayssm_prefix_restore
        )

        server_args = SimpleNamespace(pp_size=1, tp_size=1)
        req_to_token_pool = SimpleNamespace(replayssm_prefix_runtime=Runtime())
        attn_backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
        model = SimpleNamespace(forward=lambda *args: None)
        model_config = SimpleNamespace(model_is_mrope=False)
        device = "cpu"

    batch = SimpleNamespace(
        replayssm_prefix_restore_requests=[request],
        forward_mode=ForwardMode.EXTEND,
        forward_metadata_ready=True,
    )
    Runner()._maybe_execute_replayssm_prefix_restore(batch)
    assert events == [
        "execute",
        ("capture", 8, 1),
        ("reconcile", 1),
        "release",
    ]


def test_model_recompute_lazily_captures_factor_pages_and_restores_mapping(
    monkeypatch,
):
    allocator = ReplaySSMFactorPageAllocator(size=3)
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    factor_d = torch.zeros(1, 4, 1, 4, 1)
    factor_k = torch.ones(1, 4, 1, 4, 1)
    factor_g = torch.zeros(1, 4, 1, 4)
    conv_inputs = torch.zeros(1, 4, 1, 4)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=8,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=temporal,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
    )
    edge = ReplaySSMLogicalEdgeId(_node(0), _node(8))
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="model-replay",
        compatibility=_execution().program.compatibility,
        block=ReplaySSMPrefixBlockConfig(8),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM})},
    )
    request = ReplaySSMModelRestoreRequest(
        execution=_execution(target_length=8),
        active_slot=1,
        req_pool_index=0,
        token_ids=torch.arange(8),
        kv_indices=100 + torch.arange(8),
        desired_layout=layout,
    )
    old_allocation = allocator.alloc(1, owner=("request", "active"))
    assert old_allocation is not None
    old_page = old_allocation[0]
    mapping = torch.tensor([old_page], dtype=torch.int32)
    cache = SimpleNamespace(
        temporal=temporal,
        replayssm_d=factor_d,
        replayssm_k=factor_k,
        replayssm_g=factor_g,
    )
    req_pool = SimpleNamespace(
        replayssm_factor_page_allocator=allocator,
        req_index_to_replayssm_factor_page_mapping=mapping,
        mamba_pool=SimpleNamespace(mamba_cache=cache),
    )
    capture_lengths = []

    def run_model(batch):
        capture_lengths.append(batch.mamba_factor_capture_tokens)
        page = int(mapping[0])
        factor_d[:, page].fill_(1)

    def recover(**kwargs):
        page = int(kwargs["factor_page_indices"][0])
        length = int(kwargs["factor_lengths"][0])
        temporal[:, 1].add_(factor_d[:, page, :, :length].sum())

    monkeypatch.setattr(
        "sglang.kernels.ops.attention.fla.replayssm_factor_recovery."
        "recover_replayssm_factor_suffix_all_layers",
        recover,
    )
    adapter = ReplaySSMModelRecomputeAdapter(
        request=request,
        device="cpu",
        init_forward_metadata=lambda batch: None,
        run_model=run_model,
        model_is_mrope=False,
        req_to_token_pool=req_pool,
        prefix_runtime=runtime,
    )
    adapter.recompute(start=_node(0), end=_node(8), active_slot=1)
    assert capture_lengths == [4, 4]
    assert temporal[:, 1].item() == 8
    assert mapping.tolist() == [old_page]
    assert runtime.reconcile(layout).complete
    record = runtime.snapshot().records[0]
    assert record.payload.token_length == 8


def test_model_recompute_captures_contiguous_factor_edges_in_one_forward(monkeypatch):
    allocator = ReplaySSMFactorPageAllocator(size=3)
    temporal = torch.zeros(1, 2, 1, 1, 1)
    conv = [torch.zeros(1, 2, 1, 3)]
    factor_d = torch.zeros(1, 4, 1, 4, 1)
    factor_k = torch.ones(1, 4, 1, 4, 1)
    factor_g = torch.zeros(1, 4, 1, 4)
    conv_inputs = torch.zeros(1, 4, 1, 4)
    runtime = ReplaySSMPrefixRuntime(
        prefix_block_size=4,
        state_capacity=1,
        factor_allocator=allocator,
        active_temporal=temporal,
        active_conv=conv,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        conv_inputs=conv_inputs,
    )
    edges = (
        ReplaySSMLogicalEdgeId(_node(0), _node(4)),
        ReplaySSMLogicalEdgeId(_node(4), _node(8)),
    )
    layout = ReplaySSMDesiredLayout(
        epoch=1,
        namespace="model-replay",
        compatibility=_execution().program.compatibility,
        block=ReplaySSMPrefixBlockConfig(4),
        state_replicas={},
        factor_replicas={edge: frozenset({ReplaySSMReplicaTier.HBM}) for edge in edges},
    )
    request = ReplaySSMModelRestoreRequest(
        execution=_execution(target_length=8),
        active_slot=1,
        req_pool_index=0,
        token_ids=torch.arange(8),
        kv_indices=100 + torch.arange(8),
        desired_layout=layout,
    )
    mapping = torch.tensor([0], dtype=torch.int32)
    cache = SimpleNamespace(
        temporal=temporal,
        replayssm_d=factor_d,
        replayssm_k=factor_k,
        replayssm_g=factor_g,
    )
    req_pool = SimpleNamespace(
        replayssm_factor_page_allocator=allocator,
        req_index_to_replayssm_factor_page_mapping=mapping,
        mamba_pool=SimpleNamespace(mamba_cache=cache),
    )
    forwards = []

    def run_model(batch):
        forwards.append(batch)
        pages = batch.mamba_factor_capture_page_indices.flatten().tolist()
        for page in pages:
            factor_d[:, page].fill_(1)
        temporal[:, 1].add_(8)

    monkeypatch.setattr(
        "sglang.kernels.ops.attention.fla.replayssm_factor_recovery."
        "recover_replayssm_factor_suffix_all_layers",
        lambda **kwargs: pytest.fail("multi-page capture must not recover per page"),
    )
    adapter = ReplaySSMModelRecomputeAdapter(
        request=request,
        device="cpu",
        init_forward_metadata=lambda batch: None,
        run_model=run_model,
        model_is_mrope=False,
        req_to_token_pool=req_pool,
        prefix_runtime=runtime,
    )
    adapter.recompute(start=_node(0), end=_node(8), active_slot=1)

    assert len(forwards) == 1
    assert forwards[0].mamba_factor_capture_tokens == 8
    assert forwards[0].mamba_factor_capture_page_indices.shape == (1, 2)
    assert forwards[0].mamba_factor_capture_update_state
    assert temporal[:, 1].item() == 8
    assert mapping.tolist() == [0]
    assert runtime.reconcile(layout).complete
    assert len(runtime.snapshot().records) == 2
