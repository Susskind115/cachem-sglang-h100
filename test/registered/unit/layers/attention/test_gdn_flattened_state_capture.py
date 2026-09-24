"""Flattened ConvReplay State-capture tensor semantics."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.mamba.flattened_state_capture_triton import (
    capture_flattened_state,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    build_prefill_registry,
)
from sglang.srt.model_executor.forward_batch_info import (
    _flattened_state_capture_offsets,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
)


def _forward_batch():
    return SimpleNamespace(
        convreplay_state_capture_queue_valid=torch.tensor([True, True, False]),
        convreplay_state_capture_queue_row=torch.tensor([0, 0, 0]),
        convreplay_state_capture_queue_boundary=torch.tensor([320, 704, 0]),
        convreplay_state_capture_queue_dst_slot=torch.tensor([7, 8, 9]),
        convreplay_state_capture_queue_conv_end=torch.tensor([320, 704, 0]),
        convreplay_state_capture_queue_checkpoint_source=torch.tensor([5, 11, 0]),
    )


def test_flattened_capture_offsets_across_requests():
    # Request 0: two boundaries; request 1: none; request 2: one boundary.
    conv_ends, sources = _flattened_state_capture_offsets(
        prefix_lens=[0, 128, 320],
        extend_lens=[789, 22, 1099],
        rows=[0, 0, 2, 0],
        boundaries=[320, 704, 1408, 0],
        valid=[True, True, True, False],
        chunk_size=64,
    )
    assert conv_ends == [320, 704, 789 + 22 + 1088, 0]
    assert sources == [5, 11, 13 + 1 + 17, 0]


def test_flattened_capture_offsets_no_items():
    assert _flattened_state_capture_offsets([], [], [], [], [], 64) == ([], [])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton capture requires CUDA"
)
def test_flattened_capture_exact_and_preserves_invalid_slot():
    device = "cuda"
    batch = _forward_batch()
    tokens = 789
    channels = 5
    window = 3
    mixed_qkv = (
        torch.arange(tokens * channels, dtype=torch.bfloat16)
        .reshape(channels, tokens)
        .to(device)
    )
    conv_states = torch.full(
        (10, channels, window), -1.0, dtype=torch.bfloat16, device=device
    )
    h = torch.arange(13 * 2 * 3 * 4, dtype=torch.float32, device=device).reshape(
        1, 13, 2, 3, 4
    )
    ssm_states = torch.full((10, 2, 3, 4), -1.0, dtype=torch.bfloat16, device=device)
    capture_flattened_state(
        mixed_qkv,
        h,
        conv_states,
        ssm_states,
        batch.convreplay_state_capture_queue_valid.to(device),
        batch.convreplay_state_capture_queue_conv_end.to(device),
        batch.convreplay_state_capture_queue_checkpoint_source.to(device),
        batch.convreplay_state_capture_queue_dst_slot.to(device),
    )

    expected_320 = mixed_qkv[:, 317:320]
    expected_704 = mixed_qkv[:, 701:704]
    assert torch.equal(conv_states[7], expected_320)
    assert torch.equal(conv_states[8], expected_704)
    assert torch.equal(conv_states[9], torch.full_like(conv_states[9], -1.0))
    assert torch.equal(ssm_states[7], h[0, 5].to(torch.bfloat16))
    assert torch.equal(ssm_states[8], h[0, 11].to(torch.bfloat16))
    assert torch.equal(ssm_states[9], torch.full_like(ssm_states[9], -1.0))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton capture requires CUDA"
)
def test_flattened_capture_graph_replay_skips_invalid_payloads():
    device = "cuda"
    raw = torch.arange(789 * 5, device=device, dtype=torch.float32).reshape(5, 789)
    h = torch.arange(13 * 2 * 3 * 4, device=device, dtype=torch.float32).reshape(
        1, 13, 2, 3, 4
    )
    conv = torch.full((10, 5, 3), -1.0, device=device)
    ssm = torch.full((10, 2, 3, 4), -1.0, device=device)
    valid = torch.zeros(2, device=device, dtype=torch.bool)
    ends = torch.tensor([320, 0], device=device)
    sources = torch.tensor([5, 0], device=device)
    destinations = torch.tensor([7, 9], device=device)
    capture_flattened_state(raw, h, conv, ssm, valid, ends, sources, destinations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_flattened_state(raw, h, conv, ssm, valid, ends, sources, destinations)
    graph.replay()
    assert torch.all(conv == -1)
    assert torch.all(ssm == -1)
    valid[0] = True
    graph.replay()
    assert torch.equal(conv[7], raw[:, 317:320])
    assert torch.equal(ssm[7], h[0, 5])
    assert torch.all(conv[9] == -1)
    assert torch.all(ssm[9] == -1)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton capture requires CUDA"
)
def test_flattened_capture_mixed_batch_multiple_states_per_request():
    ends, sources = _flattened_state_capture_offsets(
        prefix_lens=[0, 128, 320],
        extend_lens=[789, 22, 1099],
        rows=[0, 0, 2, 0],
        boundaries=[320, 704, 1408, 0],
        valid=[True, True, True, False],
        chunk_size=64,
    )
    device = "cuda"
    raw = torch.arange(1910 * 5, device=device, dtype=torch.float32).reshape(5, 1910)
    h = torch.arange(32 * 2 * 3 * 4, device=device, dtype=torch.float32).reshape(
        1, 32, 2, 3, 4
    )
    conv = torch.full((12, 5, 3), -1.0, device=device)
    ssm = torch.full((12, 2, 3, 4), -1.0, device=device)
    capture_flattened_state(
        raw,
        h,
        conv,
        ssm,
        torch.tensor([True, True, True, False], device=device),
        torch.tensor(ends, device=device),
        torch.tensor(sources, device=device),
        torch.tensor([7, 8, 9, 10], device=device),
    )
    for slot, end, source in zip((7, 8, 9), ends[:3], sources[:3]):
        assert torch.equal(conv[slot], raw[:, end - 3 : end])
        assert torch.equal(ssm[slot], h[0, source])
    assert torch.all(conv[10] == -1)
    assert torch.all(ssm[10] == -1)


def test_prefill_registry_allocates_fixed_flattened_queue_buffers():
    registry = build_prefill_registry(
        device=torch.device("cpu"),
        max_bs=2,
        max_num_token=1024,
        cache_loc_dtype=torch.int64,
        enable_mamba_track=True,
        convreplay_state_capture_kmax=2,
        share_pool=False,
    )

    expected = {
        "convreplay_state_capture_queue_valid": torch.bool,
        "convreplay_state_capture_queue_row": torch.int64,
        "convreplay_state_capture_queue_boundary": torch.int64,
        "convreplay_state_capture_queue_dst_slot": torch.int64,
        "convreplay_state_capture_queue_conv_end": torch.int64,
        "convreplay_state_capture_queue_checkpoint_source": torch.int64,
    }
    for name, dtype in expected.items():
        assert registry.has_slot(name)
        buffer = registry.get_slot(name).buffer
        assert buffer.shape == (2,)
        assert buffer.dtype == dtype


def test_runtime_publishes_flattened_scratch_states(monkeypatch):
    temporal = torch.zeros((2, 3, 4, 5, 5), dtype=torch.float32)
    conv = torch.zeros((2, 3, 4, 3), dtype=torch.bfloat16)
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
            ),
        ),
    )
    manager = ReplaySSMConvReplayRuntimeManager(runner)
    temporal[:, 1].fill_(2.0)
    conv[:, 1].fill_(3.0)
    batch = SimpleNamespace(
        convreplay_state_capture_queue_valid=torch.tensor([True, False]),
        convreplay_state_capture_queue_groups=["group-a", ""],
        convreplay_state_capture_queue_boundary=torch.tensor([64, 0]),
        convreplay_state_capture_queue_dst_slot=torch.tensor([1, 0]),
        convreplay_state_capture_queue_used=1,
        convreplay_state_capture_queue_host=(("group-a", 64, 1),),
    )

    def forbid_d2h(_tensor):
        raise AssertionError("State publication must use host queue metadata")

    monkeypatch.setattr(torch.Tensor, "tolist", forbid_d2h)

    manager._publish_flattened_state_captures(batch)

    route = ("group-a", 64)
    assert route in manager._states
    assert torch.equal(manager._states[route][0], temporal[:, 1])
    assert torch.equal(manager._states[route][1], conv[:, 1])


def test_runtime_skips_empty_capture_without_reading_gpu_valid():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    batch = SimpleNamespace(
        convreplay_state_capture_queue_valid=torch.tensor([True]),
        convreplay_state_capture_queue_groups=["unused"],
        convreplay_state_capture_queue_used=0,
        convreplay_state_capture_queue_host=(),
    )
    manager._publish_flattened_state_captures(batch)


def test_runtime_rejects_missing_host_queue_for_active_capture():
    manager = object.__new__(ReplaySSMConvReplayRuntimeManager)
    batch = SimpleNamespace(
        convreplay_state_capture_queue_valid=torch.tensor([True]),
        convreplay_state_capture_queue_groups=["group-a"],
        convreplay_state_capture_queue_used=1,
    )
    with pytest.raises(RuntimeError, match="host queue"):
        manager._publish_flattened_state_captures(batch)
