from types import SimpleNamespace

import pytest
import torch
from sglang.srt.mem_cache.replayssm_prefix_model_adapter import (
    ReplaySSMModelRecomputeAdapter,
    ReplaySSMModelRestoreRequest,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMLogicalNodeId,
    ReplaySSMRestoreProgram,
    ReplaySSMRestoreStep,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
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
    assert batch.input_ids.tolist() == [4, 5, 6, 7]
    assert batch.out_cache_loc.tolist() == [104, 105, 106, 107]
    assert batch.extend_prefix_lens_cpu == [4]
    assert batch.extend_seq_lens_cpu == [4]
    assert batch.positions.tolist() == [4, 5, 6, 7]
    assert batch.mrope_positions.tolist() == [[4, 5, 6, 7]] * 3


def test_model_restore_request_rejects_payload_shorter_than_program_target():
    with pytest.raises(ValueError, match="program target"):
        ReplaySSMModelRestoreRequest(
            execution=_execution(target_length=13),
            active_slot=1,
            req_pool_index=0,
            token_ids=torch.arange(12),
            kv_indices=torch.arange(12),
        )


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
    )
    Runner()._maybe_execute_replayssm_prefix_restore(batch)
    assert events == [
        ("execute", 1, torch.float32),
        ("metadata", [4]),
        ("model", [4, 5, 6, 7], [4, 5, 6, 7]),
        "release",
    ]
    assert batch.replayssm_prefix_restore_requests is None
