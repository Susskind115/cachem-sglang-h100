"""Flattened ConvReplay State-capture tensor semantics."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    build_prefill_registry,
)
from sglang.srt.mem_cache.replayssm_convreplay_runtime import (
    ReplaySSMConvReplayRuntimeManager,
)


def _forward_batch():
    return SimpleNamespace(
        extend_prefix_lens=torch.tensor([0], dtype=torch.int64),
        extend_seq_lens=torch.tensor([789], dtype=torch.int64),
        extend_start_loc=torch.tensor([0], dtype=torch.int64),
        convreplay_state_capture_queue_valid=torch.tensor([True, True, False]),
        convreplay_state_capture_queue_row=torch.tensor([0, 0, 0]),
        convreplay_state_capture_queue_boundary=torch.tensor([320, 704, 0]),
        convreplay_state_capture_queue_dst_slot=torch.tensor([7, 8, 9]),
    )


def test_flattened_conv_capture_uses_raw_windows_and_preserves_invalid_slot():
    backend = object.__new__(GDNAttnBackend)
    tokens = 789
    channels = 5
    window = 3
    mixed_qkv = torch.arange(tokens * channels, dtype=torch.bfloat16).reshape(
        channels, tokens
    )
    conv_states = torch.full((10, channels, window), -1.0, dtype=torch.bfloat16)

    with patch(
        "sglang.srt.layers.attention.linear.gdn_backend.get_server_args",
        return_value=SimpleNamespace(mamba_cache_chunk_size=64),
    ):
        backend._capture_flattened_conv_states(
            _forward_batch(), mixed_qkv, conv_states
        )

    expected_320 = mixed_qkv[:, 317:320]
    expected_704 = mixed_qkv[:, 701:704]
    assert torch.equal(conv_states[7], expected_320)
    assert torch.equal(conv_states[8], expected_704)
    assert torch.equal(conv_states[9], torch.full_like(conv_states[9], -1.0))


def test_flattened_ssm_capture_selects_intermediate_checkpoints():
    backend = object.__new__(GDNAttnBackend)
    checkpoints = 13
    h = torch.arange(
        checkpoints * 2 * 3 * 4, dtype=torch.float32
    ).reshape(1, checkpoints, 2, 3, 4)
    ssm_states = torch.full((10, 2, 3, 4), -1.0, dtype=torch.float32)

    with patch(
        "sglang.srt.layers.attention.linear.gdn_backend.get_server_args",
        return_value=SimpleNamespace(mamba_cache_chunk_size=64),
    ):
        backend._capture_flattened_ssm_states(_forward_batch(), h, ssm_states)

    assert torch.equal(ssm_states[7], h[0, 5])
    assert torch.equal(ssm_states[8], h[0, 11])
    assert torch.equal(ssm_states[9], torch.full_like(ssm_states[9], -1.0))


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
    }
    for name, dtype in expected.items():
        assert registry.has_slot(name)
        buffer = registry.get_slot(name).buffer
        assert buffer.shape == (2,)
        assert buffer.dtype == dtype


def test_runtime_publishes_flattened_scratch_states():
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
    )

    manager._publish_flattened_state_captures(batch)

    route = ("group-a", 64)
    assert route in manager._states
    assert torch.equal(manager._states[route][0], temporal[:, 1])
    assert torch.equal(manager._states[route][1], conv[:, 1])
