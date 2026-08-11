"""ReplaySSM capture must bind the pointer-stable logical metadata plane."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def _make_capture_backend(bs: int) -> MambaAttnBackendBase:
    backend = object.__new__(MambaAttnBackendBase)
    backend.device = torch.device("cpu")
    backend.topk = 0
    backend.pad_slot_id = -1
    backend._fused_state_indices_ok = True
    backend._fused_replayssm_metadata_requested = True
    backend._in_graph_replayssm_metadata_requested = True

    mamba_pool = SimpleNamespace(
        enable_linear_replayssm=True,
        linear_replayssm_factor_pool_mode="fixed",
        linear_replayssm_cache_len=16,
        replayssm_is_kda=False,
        replayssm_write_pos=torch.zeros(bs, dtype=torch.int32),
    )
    backend.req_to_token_pool = SimpleNamespace(
        mamba_pool=mamba_pool,
        req_index_to_mamba_index_mapping=torch.arange(bs, dtype=torch.int32),
    )

    backend.state_indices_list = [
        torch.zeros(size, dtype=torch.int32) for size in range(1, bs + 1)
    ]
    backend.replayssm_write_pos_list = [
        torch.zeros(size, dtype=torch.int32) for size in range(1, bs + 1)
    ]
    backend.replayssm_force_flush_list = [
        torch.zeros(size, dtype=torch.int32) for size in range(1, bs + 1)
    ]
    backend.replayssm_factor_page_indices_list = None
    backend.replayssm_logical_mask_list = [
        torch.zeros(size, dtype=torch.bool) for size in range(1, bs + 1)
    ]
    backend.replayssm_logical_checkpoint_indices_list = [
        torch.zeros(size, dtype=torch.int32) for size in range(1, bs + 1)
    ]
    backend.replayssm_logical_conv_indices_list = [
        torch.zeros(size, dtype=torch.int32) for size in range(1, bs + 1)
    ]
    backend.mamba_track_indices_buf = torch.zeros(bs, dtype=torch.int64)
    backend.query_start_loc_list = [
        torch.zeros(size + 1, dtype=torch.int32) for size in range(1, bs + 1)
    ]
    backend.cached_cuda_graph_decode_query_start_loc = torch.arange(
        bs + 1, dtype=torch.int32
    )
    backend.retrieve_next_token_list = []
    backend.retrieve_next_sibling_list = []
    backend.retrieve_parent_token_list = []
    return backend


def test_capture_binds_logical_static_buffers() -> None:
    bs = 3
    backend = _make_capture_backend(bs)

    def fake_fused_metadata(**kwargs):
        kwargs["out_state_indices"].copy_(
            kwargs["mamba_index_mapping"][kwargs["req_pool_indices"].long()]
        )
        return kwargs["out_state_indices"]

    with (
        patch(
            "sglang.srt.layers.attention.hybrid_linear_attn_backend."
            "fused_replayssm_replay_metadata",
            side_effect=fake_fused_metadata,
        ),
        patch(
            "sglang.srt.layers.attention.hybrid_linear_attn_backend.get_exec",
            return_value=SimpleNamespace(
                mamba=SimpleNamespace(mamba_track_interval=16)
            ),
        ),
    ):
        metadata = backend._replay_metadata(
            bs=bs,
            req_pool_indices=torch.arange(bs, dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens_cpu=None,
            num_padding=0,
            in_capture=True,
        )

    expected = (
        backend.replayssm_logical_mask_list[bs - 1],
        backend.replayssm_logical_checkpoint_indices_list[bs - 1],
        backend.replayssm_logical_conv_indices_list[bs - 1],
    )
    actual = (
        metadata.replayssm_logical_mask,
        metadata.replayssm_logical_checkpoint_indices,
        metadata.replayssm_logical_conv_indices,
    )
    for captured, static in zip(actual, expected):
        assert captured is static
        assert captured.data_ptr() == static.data_ptr()
